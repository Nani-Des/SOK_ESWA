# Diagnostic Verification: Wasserstein Probe

Passive observation tool for measuring Wasserstein distances between global and
per-client prediction distributions. No training, aggregation, or defense logic
is modified.

---

## 1. `runner.py` modifications

| Location | Lines | Change |
|----------|-------|--------|
| Import | **151** | Lazy import inside `diagnostic_params.enabled` block: `from ..diagnostic.wasserstein_probe import WassersteinDiagnostic` |
| Before training loop | **147–159** | Initialise `WassersteinDiagnostic` when `diagnostic_params.enabled: true`, using the test loader as probe data, `malicious_ids`, `output_dir`, `device`, and a deep copy of `self.server.model` |
| After client updates, before aggregation | **221–226** | Call `wasserstein_diag.observe_round(...)` with `current_global_params` and `self.server.received_updates` |
| After experiment loop | **253–254** | Call `wasserstein_diag.close()` to flush and close the CSV |

**Insertion point rationale:** Lines 221–226 sit immediately after all selected
clients have called `self.server.receive_update(...)` and **before**
`self.server.aggregate()` (line 231). All round updates are available; the
global model and aggregation outcome are untouched.

---

## 2. `WassersteinDiagnostic` import path and signature

**Import path:**

```python
from src.diagnostic.wasserstein_probe import WassersteinDiagnostic
```

**Class signature:**

```python
class WassersteinDiagnostic:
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
    ) -> None: ...

    def observe_round(
        self,
        round_num: int,
        global_params: Dict[str, torch.Tensor],
        client_updates: Dict[int, Dict],
    ) -> None: ...

    def close(self) -> None: ...
```

**Source file:** `src/diagnostic/wasserstein_probe.py`

---

## 3. POT usage by level

POT is imported in `src/diagnostic/wasserstein_probe.py`:

```python
import ot
from ot.sliced import sliced_wasserstein_distance
```

| Level | Metric | POT function | Description |
|-------|--------|--------------|-------------|
| **Level 1** | `w1_marginal` | `ot.wasserstein_1d` | Wasserstein distance between marginal class distributions (mean softmax over all probe inputs). Support: class indices `0 … C-1`. |
| **Level 2** | `w2_per_input` | `ot.sliced.sliced_wasserstein_distance` | Sliced Wasserstein distance between the full per-input softmax matrices `(N, C)`. |
| **Level 3** | `w3_confidence` | `ot.wasserstein_1d` | Wasserstein distance between histogrammed max-softmax (confidence) distributions (50 bins on `[0, 1]`). |

**Install dependency:**

```bash
pip install POT
```

Also listed in `requirements.txt` as `POT`.

> **Note:** POT requires a compatible Python (3.8–3.12 recommended) with either
> a prebuilt wheel or Microsoft C++ Build Tools on Windows. Python 3.14 may
> not have prebuilt POT wheels yet.

---

## 4. CSV output

**Path:** `results/diagnostic/wasserstein_scores.csv`  
(when `output_dir: results/diagnostic` in config)

**Column headers (exact):**

```
round,client_id,is_malicious,w1_marginal,w2_per_input,w3_confidence,timestamp
```

Rows are appended and flushed after **each round**, not at experiment end.

**Console output (one line per client per round):**

```
[WassersteinDiagnostic] round=1 client_id=3 malicious=1 w1_marginal=0.001234 w2_per_input=0.012345 w3_confidence=0.003456
```

---

## 5. Command to run

From the project root:

```powershell
pip install POT
python main.py --config src/experiment/configs/diagnostic_a3fl_noniid.yml
```

Config summary (`diagnostic_a3fl_noniid.yml`):

- CIFAR-10, Dirichlet non-IID (`alpha: 0.5`)
- 100 clients, 10 per round, 50 rounds
- A3FL attack, clients `[0,1,2,3,4]`, target label 7, active rounds 0–50
- Defense disabled, device CPU
- `diagnostic_params.enabled: true`
- `output_dir: results/diagnostic`

---

## 6. Safety checklist

| Requirement | Status | How |
|-------------|--------|-----|
| Probe dataset is read-only | **Confirmed** | `probe_dataloader` is iterated with `torch.no_grad()`; no writes to dataset or loader |
| Global model is never modified | **Confirmed** | Live `self.server.model` is never passed to training in the diagnostic; each observation uses `copy.deepcopy(self._model_template)` and loads weights via `load_state_dict` on the copy only |
| Aggregation is unchanged | **Confirmed** | Diagnostic runs after `receive_update` and before `aggregate()`; no changes to `receive_update`, `aggregate`, attack clients, or defense servers |
| CSV written incrementally | **Confirmed** | Header written at init; each `observe_round` appends rows and calls `self._csv_file.flush()` |
| No filtering / weighting / defense logic | **Confirmed** | Pure measurement and logging only; no influence on which updates are aggregated |

---

## Files added

| File | Purpose |
|------|---------|
| `src/diagnostic/__init__.py` | Package export |
| `src/diagnostic/wasserstein_probe.py` | `WassersteinDiagnostic` implementation |
| `src/experiment/configs/diagnostic_a3fl_noniid.yml` | Diagnostic experiment config |
| `DIAGNOSTIC_VERIFICATION.md` | This document |

## Files modified

| File | Purpose |
|------|---------|
| `src/experiment/runner.py` | Passive integration hook |
| `requirements.txt` | Added `POT` dependency |
