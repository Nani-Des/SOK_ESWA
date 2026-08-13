# Diagnostic V2 Verification

Analytical extensions to `WassersteinDiagnostic` only. No attack, aggregation,
defense, or training logic was modified.

---

## 1. Updated CSV headers for all three output files

### `wasserstein_scores.csv`

```
round,client_id,is_malicious,w1_marginal,w2_per_input,w3_confidence,timestamp,joint_flag
```

Existing columns are unchanged in name and order. `joint_flag` is appended as
the new last column after `timestamp`.

### `wasserstein_round_summary.csv`

```
round,n_malicious_selected,n_benign_selected,avg_w1_malicious,avg_w2_malicious,avg_w3_malicious,avg_w1_benign,avg_w2_benign,avg_w3_benign,joint_flag_tp,joint_flag_fp,joint_flag_fn,joint_flag_tn,tpr,fpr,timestamp
```

Written incrementally after each round. Nullable fields (`avg_*_malicious`, `tpr`
when no malicious clients selected; `fpr` when no benign clients selected) are
written as empty cells.

### `wasserstein_client_profile.csv`

```
client_id,total_appearances,malicious_flag,avg_w1,avg_w2,avg_w3,avg_joint_flag,min_w3,max_w3,std_w3
```

Written once when `close()` is called at experiment end. One row per unique
`client_id` observed across all rounds.

---

## 2. Class signature with threshold parameters

**Import path:**

```python
from src.diagnostic.wasserstein_probe import WassersteinDiagnostic
```

**Updated `__init__` signature:**

```python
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
```

---

## 3. `joint_flag` uses `>=` (not `>`)

Implementation in `_compute_joint_flag`:

```python
if (
    w2_per_input >= self.joint_w2_threshold
    and w3_confidence >= self.joint_w3_threshold
):
    return 1
return 0
```

Both conditions must be satisfied for `joint_flag = 1`.

---

## 4. Command to run the experiment

From the project root with the Python 3.12 environment activated:

```powershell
cd c:\Users\nanid\Desktop\Gear\Secure_AI
.\venv312\Scripts\activate
python main.py --config src/experiment/configs/diagnostic_a3fl_noniid.yml
```

Config change applied: `data_params.alpha: 0.1` (was `0.05`). All other config
values unchanged.

---

## 5. `wasserstein_scores.csv` format preservation

| Requirement | Status |
|-------------|--------|
| Existing column names unchanged | **Confirmed** |
| Existing column order unchanged | **Confirmed** |
| `joint_flag` appended as new last column | **Confirmed** — after `timestamp` |
| Per-client rows still written incrementally each round | **Confirmed** |
| No attack / aggregation / defense changes | **Confirmed** |
| `runner.py` not modified | **Confirmed** |

**Before (V1):**

```
round,client_id,is_malicious,w1_marginal,w2_per_input,w3_confidence,timestamp
```

**After (V2):**

```
round,client_id,is_malicious,w1_marginal,w2_per_input,w3_confidence,timestamp,joint_flag
```

---

## Output file locations

With `output_dir: results/diagnostic`:

| File | When written |
|------|----------------|
| `results/diagnostic/wasserstein_scores.csv` | Each client, each round (flush after round) |
| `results/diagnostic/wasserstein_round_summary.csv` | One row per round (flush after round) |
| `results/diagnostic/wasserstein_client_profile.csv` | Once at experiment end (`close()`) |

---

## Files modified

| File | Change |
|------|--------|
| `src/diagnostic/wasserstein_probe.py` | `joint_flag`, round summary, client profile |
| `src/experiment/configs/diagnostic_a3fl_noniid.yml` | `alpha: 0.1` |
| `DIAGNOSTIC_V2_VERIFICATION.md` | This document |
