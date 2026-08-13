import copy
import csv
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Set, Union

import numpy as np
import ot
import torch
import torch.nn as nn
import torch.nn.functional as F
from ot.sliced import sliced_wasserstein_distance
from torch.utils.data import DataLoader


class WassersteinDiagnostic:
    """
    Passive observer that measures Wasserstein distances between global and
    per-client prediction distributions on a fixed probe dataset.

    Does not modify training, aggregation, or the live global model.
    """

    CSV_HEADERS = [
        "round",
        "client_id",
        "is_malicious",
        "w1_marginal",
        "w2_per_input",
        "w3_confidence",
        "timestamp",
        "joint_flag",
    ]

    ROUND_SUMMARY_HEADERS = [
        "round",
        "n_malicious_selected",
        "n_benign_selected",
        "avg_w1_malicious",
        "avg_w2_malicious",
        "avg_w3_malicious",
        "avg_w1_benign",
        "avg_w2_benign",
        "avg_w3_benign",
        "joint_flag_tp",
        "joint_flag_fp",
        "joint_flag_fn",
        "joint_flag_tn",
        "tpr",
        "fpr",
        "timestamp",
    ]

    CLIENT_PROFILE_HEADERS = [
        "client_id",
        "total_appearances",
        "malicious_flag",
        "avg_w1",
        "avg_w2",
        "avg_w3",
        "avg_joint_flag",
        "min_w3",
        "max_w3",
        "std_w3",
    ]

    def __init__(
        self,
        probe_dataloader: DataLoader,
        malicious_client_ids: Iterable[int],
        results_dir: str,
        device: Union[torch.device, str],
        model: nn.Module,
        n_sliced_projections: int = 50,
        confidence_bins: int = 50,
        sliced_seed: int = 42,
        joint_w2_threshold: float = 0.090,
        joint_w3_threshold: float = 0.019,
    ) -> None:
        self.probe_dataloader = probe_dataloader
        self.malicious_client_ids: Set[int] = set(malicious_client_ids)
        self.device = torch.device(device)
        self._model_template = copy.deepcopy(model).cpu()
        self.n_sliced_projections = n_sliced_projections
        self.confidence_bins = confidence_bins
        self.sliced_seed = sliced_seed
        self.joint_w2_threshold = joint_w2_threshold
        self.joint_w3_threshold = joint_w3_threshold

        self._client_w1: Dict[int, List[float]] = defaultdict(list)
        self._client_w2: Dict[int, List[float]] = defaultdict(list)
        self._client_w3: Dict[int, List[float]] = defaultdict(list)
        self._client_joint: Dict[int, List[int]] = defaultdict(list)

        os.makedirs(results_dir, exist_ok=True)
        self.results_dir = results_dir
        self.csv_path = os.path.join(results_dir, "wasserstein_scores.csv")
        self.round_summary_path = os.path.join(
            results_dir, "wasserstein_round_summary.csv"
        )
        self.client_profile_path = os.path.join(
            results_dir, "wasserstein_client_profile.csv"
        )

        self._csv_file = open(self.csv_path, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(self.CSV_HEADERS)
        self._csv_file.flush()

        self._round_summary_file = open(self.round_summary_path, "w", newline="")
        self._round_summary_writer = csv.writer(self._round_summary_file)
        self._round_summary_writer.writerow(self.ROUND_SUMMARY_HEADERS)
        self._round_summary_file.flush()

        print(f"WassersteinDiagnostic logging to: {self.csv_path}")
        print(f"WassersteinDiagnostic round summary: {self.round_summary_path}")
        print(f"WassersteinDiagnostic client profile: {self.client_profile_path}")

    def observe_round(
        self,
        round_num: int,
        global_params: Dict[str, torch.Tensor],
        client_updates: Dict[int, Dict],
    ) -> None:
        """
        Observe all client updates collected for ``round_num`` before aggregation.

        Args:
            round_num: 1-based federated round index.
            global_params: Current global model weights (read-only).
            client_updates: Mapping client_id -> {'params': state_dict, 'length': int}.
        """
        reference_softmax = self._collect_softmax(global_params)
        round_observations: List[Dict] = []

        for client_id, update in client_updates.items():
            client_params = update["params"]
            client_softmax = self._collect_softmax(client_params)

            w1_marginal = self._w1_marginal(reference_softmax, client_softmax)
            w2_per_input = self._w2_sliced(reference_softmax, client_softmax)
            w3_confidence = self._w3_confidence(reference_softmax, client_softmax)
            joint_flag = self._compute_joint_flag(w2_per_input, w3_confidence)

            is_malicious = int(client_id in self.malicious_client_ids)
            timestamp = datetime.now(timezone.utc).isoformat()

            self._csv_writer.writerow(
                [
                    round_num,
                    client_id,
                    is_malicious,
                    f"{w1_marginal:.8f}",
                    f"{w2_per_input:.8f}",
                    f"{w3_confidence:.8f}",
                    timestamp,
                    joint_flag,
                ]
            )
            print(
                f"[WassersteinDiagnostic] round={round_num} client_id={client_id} "
                f"malicious={is_malicious} "
                f"w1_marginal={w1_marginal:.6f} "
                f"w2_per_input={w2_per_input:.6f} "
                f"w3_confidence={w3_confidence:.6f} "
                f"joint_flag={joint_flag}"
            )

            round_observations.append(
                {
                    "client_id": client_id,
                    "is_malicious": is_malicious,
                    "w1_marginal": w1_marginal,
                    "w2_per_input": w2_per_input,
                    "w3_confidence": w3_confidence,
                    "joint_flag": joint_flag,
                }
            )

            self._client_w1[client_id].append(w1_marginal)
            self._client_w2[client_id].append(w2_per_input)
            self._client_w3[client_id].append(w3_confidence)
            self._client_joint[client_id].append(joint_flag)

        self._csv_file.flush()
        self._write_round_summary(round_num, round_observations)

    def close(self) -> None:
        self._write_client_profile()

        if self._csv_file and not self._csv_file.closed:
            self._csv_file.close()
        if self._round_summary_file and not self._round_summary_file.closed:
            self._round_summary_file.close()

    def _compute_joint_flag(
        self, w2_per_input: float, w3_confidence: float
    ) -> int:
        if (
            w2_per_input >= self.joint_w2_threshold
            and w3_confidence >= self.joint_w3_threshold
        ):
            return 1
        return 0

    def _write_round_summary(
        self, round_num: int, observations: List[Dict]
    ) -> None:
        malicious_obs = [o for o in observations if o["is_malicious"] == 1]
        benign_obs = [o for o in observations if o["is_malicious"] == 0]

        n_malicious_selected = len(malicious_obs)
        n_benign_selected = len(benign_obs)

        avg_w1_malicious = self._mean_or_null(
            [o["w1_marginal"] for o in malicious_obs]
        )
        avg_w2_malicious = self._mean_or_null(
            [o["w2_per_input"] for o in malicious_obs]
        )
        avg_w3_malicious = self._mean_or_null(
            [o["w3_confidence"] for o in malicious_obs]
        )
        avg_w1_benign = self._mean_or_null(
            [o["w1_marginal"] for o in benign_obs]
        )
        avg_w2_benign = self._mean_or_null(
            [o["w2_per_input"] for o in benign_obs]
        )
        avg_w3_benign = self._mean_or_null(
            [o["w3_confidence"] for o in benign_obs]
        )

        joint_flag_tp = sum(
            1 for o in malicious_obs if o["joint_flag"] == 1
        )
        joint_flag_fn = sum(
            1 for o in malicious_obs if o["joint_flag"] == 0
        )
        joint_flag_fp = sum(1 for o in benign_obs if o["joint_flag"] == 1)
        joint_flag_tn = sum(1 for o in benign_obs if o["joint_flag"] == 0)

        tpr = (
            joint_flag_tp / (joint_flag_tp + joint_flag_fn)
            if (joint_flag_tp + joint_flag_fn) > 0
            else None
        )
        fpr = (
            joint_flag_fp / (joint_flag_fp + joint_flag_tn)
            if (joint_flag_fp + joint_flag_tn) > 0
            else None
        )

        timestamp = datetime.now(timezone.utc).isoformat()
        self._round_summary_writer.writerow(
            [
                round_num,
                n_malicious_selected,
                n_benign_selected,
                self._format_nullable_float(avg_w1_malicious),
                self._format_nullable_float(avg_w2_malicious),
                self._format_nullable_float(avg_w3_malicious),
                self._format_nullable_float(avg_w1_benign),
                self._format_nullable_float(avg_w2_benign),
                self._format_nullable_float(avg_w3_benign),
                joint_flag_tp,
                joint_flag_fp,
                joint_flag_fn,
                joint_flag_tn,
                self._format_nullable_float(tpr),
                self._format_nullable_float(fpr),
                timestamp,
            ]
        )
        self._round_summary_file.flush()

    def _write_client_profile(self) -> None:
        with open(self.client_profile_path, "w", newline="") as profile_file:
            writer = csv.writer(profile_file)
            writer.writerow(self.CLIENT_PROFILE_HEADERS)

            for client_id in sorted(self._client_w3.keys()):
                w1_values = self._client_w1[client_id]
                w2_values = self._client_w2[client_id]
                w3_values = self._client_w3[client_id]
                joint_values = self._client_joint[client_id]

                writer.writerow(
                    [
                        client_id,
                        len(w3_values),
                        int(client_id in self.malicious_client_ids),
                        f"{float(np.mean(w1_values)):.8f}",
                        f"{float(np.mean(w2_values)):.8f}",
                        f"{float(np.mean(w3_values)):.8f}",
                        f"{float(np.mean(joint_values)):.8f}",
                        f"{float(np.min(w3_values)):.8f}",
                        f"{float(np.max(w3_values)):.8f}",
                        f"{float(np.std(w3_values)):.8f}",
                    ]
                )

    @staticmethod
    def _mean_or_null(values: List[float]) -> Optional[float]:
        if not values:
            return None
        return float(np.mean(values))

    @staticmethod
    def _format_nullable_float(value: Optional[float]) -> str:
        if value is None:
            return ""
        return f"{value:.8f}"

    def _collect_softmax(
        self, params: Dict[str, torch.Tensor]
    ) -> np.ndarray:
        model = copy.deepcopy(self._model_template)
        model.load_state_dict(
            {k: v.to(self.device) for k, v in params.items()}
        )
        model.to(self.device)
        model.eval()

        softmax_rows: List[np.ndarray] = []
        with torch.no_grad():
            for batch in self.probe_dataloader:
                inputs = self._extract_inputs(batch)
                inputs = inputs.to(self.device)
                outputs = model(inputs)

                if outputs.ndim == 3:
                    outputs = outputs[:, :, -1]

                probs = F.softmax(outputs, dim=1)
                softmax_rows.append(probs.cpu().numpy())

        if not softmax_rows:
            raise RuntimeError("Probe dataloader produced no batches.")

        return np.concatenate(softmax_rows, axis=0)

    @staticmethod
    def _extract_inputs(batch) -> torch.Tensor:
        if isinstance(batch, (list, tuple)):
            return batch[0]
        if isinstance(batch, dict):
            return batch["inputs"] if "inputs" in batch else batch["x"]
        raise TypeError(f"Unsupported probe batch type: {type(batch)}")

    def _w1_marginal(
        self, reference: np.ndarray, client: np.ndarray
    ) -> float:
        ref_marginal = reference.mean(axis=0)
        client_marginal = client.mean(axis=0)
        ref_marginal = self._normalize_distribution(ref_marginal)
        client_marginal = self._normalize_distribution(client_marginal)

        support = np.arange(ref_marginal.shape[0], dtype=np.float64)
        return float(
            ot.wasserstein_1d(
                support,
                support,
                ref_marginal,
                client_marginal,
            )
        )

    def _w2_sliced(
        self, reference: np.ndarray, client: np.ndarray
    ) -> float:
        return float(
            sliced_wasserstein_distance(
                reference,
                client,
                n_projections=self.n_sliced_projections,
                seed=self.sliced_seed,
            )
        )

    def _w3_confidence(
        self, reference: np.ndarray, client: np.ndarray
    ) -> float:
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
    def _normalize_distribution(weights: np.ndarray) -> np.ndarray:
        weights = np.asarray(weights, dtype=np.float64)
        total = weights.sum()
        if total <= 0:
            uniform = np.ones_like(weights, dtype=np.float64) / len(weights)
            return uniform
        return weights / total

    @staticmethod
    def _histogram_weights(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(values, bins=bins)
        weights = counts.astype(np.float64)
        total = weights.sum()
        if total <= 0:
            return np.ones(len(weights), dtype=np.float64) / len(weights)
        return weights / total
