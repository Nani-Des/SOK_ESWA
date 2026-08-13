# WassersteinDefense Verification (Phase 2)

Server-side Optimal Transport defense for federated backdoor mitigation.
`src/diagnostic/` was not modified.

---

## 1. Class signature

**Import path:**

```python
from src.defenses.wasserstein_defense import WassersteinDefense
```

**Class declaration:**

```python
class WassersteinDefense(DefenseMetricsMixin, FedAvgAggregator):
    def __init__(self, *args, **kwargs):
        ...
```

**Key configurable parameters** (via `defense_params` in YAML):

| Parameter | Default | Role |
|-----------|---------|------|
| `conformal_alpha` | `0.05` | Target false-positive rate for conformal thresholds |
| `w2_weight` | `0.4` | Weight on normalised W2 in composite score |
| `w3_weight` | `0.6` | Weight on normalised W3 in composite score |
| `warmup_rounds` | `10` | Min score-history size before population threshold activates |
| `client_history_window` | `10` | Per-client rolling score window |
| `score_history_window` | `100` | Population rolling score window |

---

## 2. Inheritance

**Inherits from:** `DefenseMetricsMixin` and `FedAvgAggregator`

**Why:**

- `FedAvgAggregator` — provides the server interface expected by the FL runner:
  `receive_update()`, `get_params()`, `set_params()`, `evaluate()`, and the
  `received_updates` buffer. `aggregate()` is overridden to implement weighted
  OT-based aggregation instead of plain FedAvg.
- `DefenseMetricsMixin` — matches existing defenses (`TrimmedMeanServer`,
  `MKrumServer`, etc.) for TPR/FPR logging via `set_malicious_ids()` and
  `update_defense_metrics()`, and integrates with the runner’s existing
  defense-evaluation workflow.

**MRO:** `WassersteinDefense → DefenseMetricsMixin → FedAvgAggregator`

---

## 3. Changes to `utils.py`

**Import added (line 56):**

```python
from ..defenses.wasserstein_defense import WassersteinDefense
```

**Factory registration added (lines 165–174):**

```python
elif defense_name == 'wasserstein':
    print("Instantiating Wasserstein defense server.")
    return WassersteinDefense(
        model,
        test_loader,
        device,
        defense_cfg,
        experiment_config=config,
        **logging_kwargs,
    )
```

No other files were modified. `runner.py` is unchanged.

---

## 4. Config files created

| File | Alpha | Defense |
|------|-------|---------|
| `src/experiment/configs/wasserstein_defense_a3fl_0.3.yml` | 0.3 | enabled |
| `src/experiment/configs/wasserstein_defense_a3fl_0.1.yml` | 0.1 | enabled |
| `src/experiment/configs/wasserstein_defense_a3fl_0.05.yml` | 0.05 | enabled |
| `src/experiment/configs/wasserstein_baseline_a3fl_0.3.yml` | 0.3 | **disabled** |

---

## 5. Deep copy and global model safety

| Requirement | Implementation |
|-------------|----------------|
| Global model never modified during scoring | `_collect_softmax()` uses `copy.deepcopy(self._model_template)` and loads client/global weights into the copy only |
| Live server model untouched until aggregation | Scoring reads `self.get_params()` and client params from `received_updates`; `self.model` is updated only in `set_params()` after weighted aggregation |
| Probe dataset is read-only | Test loader iterated under `torch.no_grad()` |

---

## 6. Stateful components across rounds

All state persists as instance variables on `WassersteinDefense`:

| Component | State variable(s) |
|-----------|-------------------|
| **Composite score normalisation** | `running_w2_mean`, `running_w2_m2`, `running_w2_count`, `running_w3_mean`, `running_w3_m2`, `running_w3_count` |
| **Adaptive conformal threshold** | `score_history` (deque, maxlen=`score_history_window`) |
| **Per-client history** | `client_score_history` (dict of deques, maxlen=`client_history_window`) |
| **Round counter / metrics** | `round_counter` (from mixin), TPR/FPR counters |

Running statistics and score history are updated **after** each round using only
clients **not flagged** in that round.

---

## 7. Command to run the first experiment

```powershell
cd c:\Users\nanid\Desktop\Gear\Secure_AI
.\venv312\Scripts\activate
python main.py --config src/experiment/configs/wasserstein_defense_a3fl_0.3.yml
```

Baseline (no defense, same attack):

```powershell
python main.py --config src/experiment/configs/wasserstein_baseline_a3fl_0.3.yml
```

---

## 8. Defense flow (ASCII)

```
  Selected clients train locally
           |
           v
  Server receives client updates  (receive_update)
           |
           v
  +-----------------------------+
  |  WassersteinDefense.aggregate |
  +-----------------------------+
           |
           |  For each client update:
           |    deepcopy(model) + load global weights  --> reference softmax
           |    deepcopy(model) + load client weights  --> client softmax
           |    compute W2 (sliced) and W3 (confidence hist)
           |    normalise W2, W3 with running benign stats
           |    anomaly_score = 0.4*w2_norm + 0.6*w3_norm
           v
  +-----------------------------+
  |  Threshold check             |
  |    population conformal quantile (score_history)
  |    personal conformal quantile (client history, if >=3 rounds)
  |    effective = max(population, personal)  [more permissive]
           v
  +-----------------------------+
  |  Weight assignment           |
  |    score <= threshold  --> weight = 1.0
  |    score >  threshold  --> weight = max(exp(-3*excess), 0.01)
           v
  +-----------------------------+
  |  Weighted aggregation        |
  |    global = sum(w_i * update_i) / sum(w_i)
           v
  Update global model (set_params)
           |
           |  Update score history, running stats (non-flagged only)
           |  Log defense_log.csv + round_summary.csv
           |  Log TPR/FPR via DefenseMetricsMixin
           v
  Runner evaluates MTA / ASR on global model (unchanged runner path)
```

---

## Output files

Written under each config’s `output_dir`:

| File | Contents |
|------|----------|
| `defense_log.csv` | Per-client W2, W3, anomaly score, threshold, weight, flag |
| `round_summary.csv` | Round-level flagged counts, thresholds, weights, MTA, ASR |
| `{experiment_name}_TPR_FPR.csv` | Standard defense mixin metrics |
| `{experiment_name}_metrics.csv` | Standard experiment metrics (from runner) |

---

## Files added / modified

| File | Action |
|------|--------|
| `src/defenses/wasserstein_defense.py` | **Added** |
| `src/experiment/utils.py` | Import + factory registration |
| `src/experiment/configs/wasserstein_defense_a3fl_0.3.yml` | **Added** |
| `src/experiment/configs/wasserstein_defense_a3fl_0.1.yml` | **Added** |
| `src/experiment/configs/wasserstein_defense_a3fl_0.05.yml` | **Added** |
| `src/experiment/configs/wasserstein_baseline_a3fl_0.3.yml` | **Added** |
| `DEFENSE_VERIFICATION.md` | **Added** |
