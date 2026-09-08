import copy
import csv
import math
import os
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, List, Optional

import numpy as np
import ot
import torch
import torch.nn.functional as F
from ot.sliced import sliced_wasserstein_distance
from torch.utils.data import DataLoader, Subset

from ..fl.server import FedAvgAggregator
from .metrics_mixin import DefenseMetricsMixin


class WassersteinDefense(DefenseMetricsMixin, FedAvgAggregator):
    """
    Server-side defense using composite Wasserstein anomaly scores,
    adaptive conformal thresholds, and soft-weighted aggregation.
    """

    DEFENSE_LOG_HEADERS = [
        "round",
        "client_id",
        "w2_raw",
        "w3_raw",
        "anomaly_score",
        "effective_threshold",
        "weight",
        "is_flagged",
        "timestamp",
    ]

    ROUND_SUMMARY_HEADERS = [
        "round",
        "n_clients",
        "n_flagged",
        "population_threshold",
        "avg_weight_flagged",
        "avg_weight_clean",
        "main_accuracy",
        "timestamp",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        defense_cfg = kwargs.get("defense_cfg")
        if defense_cfg is None and len(args) >= 4:
            defense_cfg = args[3]
        self.config = defense_cfg if defense_cfg is not None else {}
        self.experiment_config = kwargs.get("experiment_config", {})

        output_dir = kwargs.get("output_dir", "results/wasserstein_defense")
        os.makedirs(output_dir, exist_ok=True)

        self.conformal_alpha = float(self.config.get("conformal_alpha", 0.20))
        self.w2_weight = float(self.config.get("w2_weight", 0.4))
        self.w3_weight = float(self.config.get("w3_weight", 0.6))
        self.weight_decay_rate = float(self.config.get("weight_decay_rate", 6.0))
        self.max_flagged_weight = float(self.config.get("max_flagged_weight", 0.10))
        self.warmup_min_scores = int(self.config.get("warmup_rounds", 10))
        self.score_history_window = int(self.config.get("score_history_window", 100))
        self.n_sliced_projections = int(self.config.get("n_sliced_projections", 50))
        self.confidence_bins = int(self.config.get("confidence_bins", 50))
        self.sliced_seed = int(self.config.get("sliced_seed", 42))
        self.burn_in_rounds = int(self.config.get("burn_in_rounds", 20))
        self.burn_in_seed_start_round = int(
            self.config.get("burn_in_seed_start_round", 11)
        )
        self.threshold_cap_sigma = float(self.config.get("threshold_cap_sigma", 3.0))
        self.threshold_floor_sigma = float(
            self.config.get("threshold_floor_sigma", 0.5)
        )
        self.probe_subset_size = int(self.config.get("probe_subset_size", 1000))

        self._model_template = copy.deepcopy(self.model).cpu()
        self.score_history: Deque[float] = deque(maxlen=self.score_history_window)

        self.running_w2_mean = 0.0
        self.running_w2_m2 = 0.0
        self.running_w2_count = 0
        self.running_w3_mean = 0.0
        self.running_w3_m2 = 0.0
        self.running_w3_count = 0
        self.running_score_mean = 0.0
        self.running_score_m2 = 0.0
        self.running_score_count = 0

        # Raw (w2, w3) pairs observed in the seeding window of the burn-in phase.
        # Held apart from the live statistics so early rounds cannot contaminate them.
        self._burn_in_observations: List[tuple] = []
        self._burn_in_seeded = False

        self._probe_loader: Optional[DataLoader] = None

        defense_log_path = os.path.join(output_dir, "defense_log.csv")
        self._defense_log_file = open(defense_log_path, "w", newline="")
        self._defense_log_writer = csv.writer(self._defense_log_file)
        self._defense_log_writer.writerow(self.DEFENSE_LOG_HEADERS)
        self._defense_log_file.flush()

        round_summary_path = os.path.join(output_dir, "round_summary.csv")
        self._round_summary_file = open(round_summary_path, "w", newline="")
        self._round_summary_writer = csv.writer(self._round_summary_file)
        self._round_summary_writer.writerow(self.ROUND_SUMMARY_HEADERS)
        self._round_summary_file.flush()

        print(
            "Initialized WassersteinDefense "
            f"(conformal_alpha={self.conformal_alpha}, "
            f"w2_weight={self.w2_weight}, w3_weight={self.w3_weight}, "
            f"burn_in_rounds={self.burn_in_rounds}, "
            f"threshold_floor_sigma={self.threshold_floor_sigma}, "
            f"threshold_cap_sigma={self.threshold_cap_sigma}, "
            f"probe_subset_size={self.probe_subset_size})."
        )
        print(f"WassersteinDefense logging to: {defense_log_path}")
        print(f"WassersteinDefense round summary: {round_summary_path}")

    def aggregate(self) -> Dict[str, torch.Tensor]:
        if not self.received_updates:
            return self.get_params()

        current_round = self.round_counter + 1
        in_burn_in = current_round <= self.burn_in_rounds
        if not in_burn_in and not self._burn_in_seeded:
            self._seed_from_burn_in()

        client_ids = list(self.received_updates.keys())
        global_params = self.get_params()
        reference_softmax = self._collect_softmax(global_params)
        population_threshold = (
            float("inf") if in_burn_in else self._compute_population_threshold()
        )

        decisions: List[Dict] = []
        for client_id in client_ids:
            client_params = self.received_updates[client_id]["params"]
            client_softmax = self._collect_softmax(client_params)

            w2_raw = self._w2_sliced(reference_softmax, client_softmax)
            w3_raw = self._w3_confidence(reference_softmax, client_softmax)
            w2_norm = self._normalize_signal(w2_raw, self.running_w2_mean, self.running_w2_std)
            w3_norm = self._normalize_signal(w3_raw, self.running_w3_mean, self.running_w3_std)
            anomaly_score = self.w2_weight * w2_norm + self.w3_weight * w3_norm

            effective_threshold = population_threshold

            if math.isinf(effective_threshold):
                weight = 1.0
                is_flagged = 0
            elif anomaly_score <= effective_threshold:
                weight = 1.0
                is_flagged = 0
            else:
                excess = (anomaly_score - effective_threshold) / (
                    effective_threshold + 1e-8
                )
                # A negative threshold flips the sign of excess, so the exponent is
                # bounded on both sides: 0.0 keeps a flagged client from being
                # up-weighted, -500 stays inside float range.
                exponent = -self.weight_decay_rate * excess
                exponent = max(min(exponent, 0.0), -500.0)
                weight = max(math.exp(exponent), 0.01)
                weight = min(weight, self.max_flagged_weight)
                is_flagged = 1

            decisions.append(
                {
                    "client_id": client_id,
                    "w2_raw": w2_raw,
                    "w3_raw": w3_raw,
                    "anomaly_score": anomaly_score,
                    "effective_threshold": effective_threshold,
                    "weight": weight,
                    "is_flagged": is_flagged,
                }
            )

        averaged_params = self._weighted_aggregate(client_ids, decisions)
        self.set_params({k: v.to(self.device) for k, v in averaged_params.items()})

        self._update_state_after_round(decisions, current_round, in_burn_in)
        self._log_round(client_ids, decisions, population_threshold)

        rejected_client_ids = {
            d["client_id"] for d in decisions if d["is_flagged"] == 1
        }
        # round_counter is owned and advanced by DefenseMetricsMixin.update_defense_metrics.
        # Incrementing it here as well made it advance twice per federated round, which
        # halved every round-based parameter (burn_in_rounds in particular).
        self.update_defense_metrics(set(client_ids), rejected_client_ids)
        self.received_updates = {}
        return averaged_params

    def close(self) -> None:
        if self._defense_log_file and not self._defense_log_file.closed:
            self._defense_log_file.close()
        if self._round_summary_file and not self._round_summary_file.closed:
            self._round_summary_file.close()
        if hasattr(super(), "close"):
            super().close()

    @property
    def running_w2_std(self) -> float:
        return self._running_std(self.running_w2_count, self.running_w2_m2)

    @property
    def running_w3_std(self) -> float:
        return self._running_std(self.running_w3_count, self.running_w3_m2)

    @property
    def running_score_std(self) -> float:
        return self._running_std(self.running_score_count, self.running_score_m2)

    def _compute_population_threshold(self) -> float:
        n = len(self.score_history)
        if n < self.warmup_min_scores:
            return float("inf")

        level = min((1.0 - self.conformal_alpha) * (1.0 + 1.0 / n), 1.0)
        threshold = float(
            np.quantile(np.asarray(self.score_history, dtype=np.float64), level)
        )

        floor = self._min_threshold()
        if floor is not None and threshold < floor:
            return floor

        cap = self._max_threshold()
        if cap is not None and threshold > cap:
            return cap
        return threshold

    def _max_threshold(self) -> Optional[float]:
        """Ceiling that stops the quantile exploding after false-positive episodes."""
        if self.running_score_count < 2:
            return None
        return self.running_score_mean + self.threshold_cap_sigma * self.running_score_std

    def _min_threshold(self) -> Optional[float]:
        """
        Floor that stops the quantile ratcheting downward. Only unflagged clients
        enter score_history, so the history is censored from above and each round's
        quantile is biased low, which flags more clients and censors harder still.
        """
        if self.running_score_count < 2:
            return None
        return (
            self.running_score_mean
            + self.threshold_floor_sigma * self.running_score_std
        )

    def _seed_from_burn_in(self) -> None:
        """
        Initialise the conformal history and running statistics from the burn-in
        seeding window only. Any earlier observation is discarded.
        """
        self._burn_in_seeded = True
        if not self._burn_in_observations:
            print(
                "WassersteinDefense: burn-in ended with no seeding observations; "
                "threshold stays inactive until history accumulates."
            )
            return

        for w2_raw, w3_raw in self._burn_in_observations:
            self._update_running_stat(w2_raw, "w2")
            self._update_running_stat(w3_raw, "w3")

        # Scores are recomputed against the seeded statistics so the history and
        # all subsequent scores live on the same normalised scale.
        self.score_history.clear()
        for w2_raw, w3_raw in self._burn_in_observations:
            score = self._composite_score(w2_raw, w3_raw)
            self.score_history.append(score)
            self._update_running_score(score)

        print(
            f"WassersteinDefense: seeded conformal history with "
            f"{len(self.score_history)} scores from burn-in rounds "
            f"{self.burn_in_seed_start_round}-{self.burn_in_rounds}."
        )

    def _composite_score(self, w2_raw: float, w3_raw: float) -> float:
        w2_norm = self._normalize_signal(
            w2_raw, self.running_w2_mean, self.running_w2_std
        )
        w3_norm = self._normalize_signal(
            w3_raw, self.running_w3_mean, self.running_w3_std
        )
        return self.w2_weight * w2_norm + self.w3_weight * w3_norm

    def _normalize_signal(self, value: float, mean: float, std: float) -> float:
        return (value - mean) / (std + 1e-8)

    def _update_state_after_round(
        self, decisions: List[Dict], current_round: int, in_burn_in: bool
    ) -> None:
        collect_seed = (
            in_burn_in and current_round >= self.burn_in_seed_start_round
        )

        for decision in decisions:
            if in_burn_in:
                # Burn-in: scores are computed and logged only. Nothing enters the
                # conformal history or the running statistics.
                if collect_seed:
                    self._burn_in_observations.append(
                        (decision["w2_raw"], decision["w3_raw"])
                    )
            else:
                # Admit every score, flagged or not. Excluding flagged clients
                # censors the history from above, so the quantile ratchets down
                # and FPR explodes. At a 10% attacker ratio the contamination
                # of the conformal set is small relative to that feedback loop.
                self._update_running_stat(decision["w2_raw"], "w2")
                self._update_running_stat(decision["w3_raw"], "w3")
                self.score_history.append(decision["anomaly_score"])
                self._update_running_score(decision["anomaly_score"])

    def _update_running_score(self, value: float) -> None:
        self.running_score_count += 1
        delta = value - self.running_score_mean
        self.running_score_mean += delta / self.running_score_count
        delta2 = value - self.running_score_mean
        self.running_score_m2 += delta * delta2

    def _update_running_stat(self, value: float, signal: str) -> None:
        if signal == "w2":
            self.running_w2_count += 1
            delta = value - self.running_w2_mean
            self.running_w2_mean += delta / self.running_w2_count
            delta2 = value - self.running_w2_mean
            self.running_w2_m2 += delta * delta2
        else:
            self.running_w3_count += 1
            delta = value - self.running_w3_mean
            self.running_w3_mean += delta / self.running_w3_count
            delta2 = value - self.running_w3_mean
            self.running_w3_m2 += delta * delta2

    @staticmethod
    def _running_std(count: int, m2: float) -> float:
        if count < 2:
            return 1.0
        return float(math.sqrt(m2 / count))

    def _weighted_aggregate(
        self, client_ids: List[int], decisions: List[Dict]
    ) -> Dict[str, torch.Tensor]:
        weights = {d["client_id"]: d["weight"] for d in decisions}
        total_weight = sum(weights[cid] for cid in client_ids)
        if total_weight <= 0:
            total_weight = 1.0

        first_id = client_ids[0]
        averaged_params: Dict[str, torch.Tensor] = {}

        for name in self.received_updates[first_id]["params"].keys():
            stacked = torch.stack(
                [
                    self.received_updates[cid]["params"][name].float()
                    for cid in client_ids
                ]
            ).to(self.device)

            if "num_batches_tracked" in name:
                averaged_params[name] = stacked[0]
                continue

            weight_tensor = torch.tensor(
                [weights[cid] for cid in client_ids],
                device=self.device,
                dtype=stacked.dtype,
            )
            while weight_tensor.ndim < stacked.ndim:
                weight_tensor = weight_tensor.view(-1, *([1] * (stacked.ndim - 1)))

            weighted = (stacked * weight_tensor).sum(dim=0) / total_weight
            averaged_params[name] = weighted

        return averaged_params

    def _log_round(
        self,
        client_ids: List[int],
        decisions: List[Dict],
        population_threshold: float,
    ) -> None:
        round_num = self.round_counter + 1
        timestamp = datetime.now(timezone.utc).isoformat()

        for decision in decisions:
            threshold_value = decision["effective_threshold"]
            self._defense_log_writer.writerow(
                [
                    round_num,
                    decision["client_id"],
                    f"{decision['w2_raw']:.8f}",
                    f"{decision['w3_raw']:.8f}",
                    f"{decision['anomaly_score']:.8f}",
                    "" if math.isinf(threshold_value) else f"{threshold_value:.8f}",
                    f"{decision['weight']:.8f}",
                    decision["is_flagged"],
                    timestamp,
                ]
            )
        self._defense_log_file.flush()

        flagged_weights = [d["weight"] for d in decisions if d["is_flagged"] == 1]
        clean_weights = [d["weight"] for d in decisions if d["is_flagged"] == 0]
        main_metrics = self.evaluate()
        main_accuracy = main_metrics["metrics"].get(
            "main_accuracy", main_metrics["metrics"].get("accuracy", float("nan"))
        )
        self._round_summary_writer.writerow(
            [
                round_num,
                len(client_ids),
                sum(d["is_flagged"] for d in decisions),
                "" if math.isinf(population_threshold) else f"{population_threshold:.8f}",
                self._format_optional_mean(flagged_weights),
                self._format_optional_mean(clean_weights),
                f"{main_accuracy:.8f}" if main_accuracy == main_accuracy else "",
                timestamp,
            ]
        )
        self._round_summary_file.flush()

    @staticmethod
    def _format_optional_mean(values: List[float]) -> str:
        if not values:
            return ""
        return f"{float(np.mean(values)):.8f}"

    def _get_probe_loader(self) -> DataLoader:
        """
        Fixed probe subset used for every anomaly score. One forward pass runs per
        client per round, so the full test set dominates defense runtime; a frozen
        random subset cuts that cost with negligible effect on the distances.
        The full test loader is still used for main accuracy and ASR.
        """
        if self._probe_loader is not None:
            return self._probe_loader

        if self.testloader is None:
            raise RuntimeError("WassersteinDefense requires a test loader.")

        dataset = self.testloader.dataset
        if self.probe_subset_size <= 0 or self.probe_subset_size >= len(dataset):
            self._probe_loader = self.testloader
            return self._probe_loader

        rng = np.random.default_rng(self.sliced_seed)
        indices = rng.choice(
            len(dataset), size=self.probe_subset_size, replace=False
        ).tolist()
        batch_size = getattr(self.testloader, "batch_size", 64) or 64
        self._probe_loader = DataLoader(
            Subset(dataset, indices), batch_size=batch_size, shuffle=False
        )
        print(
            f"WassersteinDefense: probing on a fixed subset of "
            f"{len(indices)}/{len(dataset)} test samples."
        )
        return self._probe_loader

    def _collect_softmax(self, params: Dict[str, torch.Tensor]) -> np.ndarray:
        model = copy.deepcopy(self._model_template)
        model.load_state_dict({k: v.to(self.device) for k, v in params.items()})
        model.to(self.device)
        model.eval()

        softmax_rows: List[np.ndarray] = []
        with torch.no_grad():
            for batch in self._get_probe_loader():
                inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
                inputs = inputs.to(self.device)
                outputs = model(inputs)
                if outputs.ndim == 3:
                    outputs = outputs[:, :, -1]
                probs = F.softmax(outputs, dim=1)
                softmax_rows.append(probs.cpu().numpy())

        if not softmax_rows:
            raise RuntimeError("Probe dataloader produced no batches.")
        return np.concatenate(softmax_rows, axis=0)

    def _w2_sliced(self, reference: np.ndarray, client: np.ndarray) -> float:
        return float(
            sliced_wasserstein_distance(
                reference,
                client,
                n_projections=self.n_sliced_projections,
                seed=self.sliced_seed,
            )
        )

    def _w3_confidence(self, reference: np.ndarray, client: np.ndarray) -> float:
        ref_confidence = reference.max(axis=1)
        client_confidence = client.max(axis=1)
        bins = np.linspace(0.0, 1.0, self.confidence_bins + 1)
        bin_centers = ((bins[:-1] + bins[1:]) / 2.0).astype(np.float64)
        ref_weights = self._histogram_weights(ref_confidence, bins)
        client_weights = self._histogram_weights(client_confidence, bins)
        return float(
            ot.wasserstein_1d(
                bin_centers,
                bin_centers,
                ref_weights,
                client_weights,
            )
        )

    @staticmethod
    def _histogram_weights(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(values, bins=bins)
        weights = counts.astype(np.float64)
        total = weights.sum()
        if total <= 0:
            return np.ones(len(weights), dtype=np.float64) / len(weights)
        return weights / total
