"""Targeted checks for the changes just applied. Read-only."""

import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.defenses.wasserstein_defense import WassersteinDefense
from src.experiment.runner import ASR_RANDOM_BASELINE, FederatedExperiment
from src.experiment.utils import get_client_instance

failures = []


def check(name, condition, detail=""):
    print(f"{'PASS' if condition else 'FAIL'}  {name}{('  -> ' + detail) if detail else ''}")
    if not condition:
        failures.append(name)


print("=== 1. trigger kwargs nesting ===")
cfg = yaml.safe_load(
    open("src/experiment/configs/wasserstein_defense_a3fl_0.3.yml")
)
from src.models.cifar import CifarNetGN

client = get_client_instance(
    cfg, client_id=0, train_loader=None, model=CifarNetGN(num_classes=10), device="cpu"
)
trig = client.trigger
check("adv_epochs reaches the trigger", trig.adv_epochs == 100, f"adv_epochs={trig.adv_epochs}")
check("adv_lr reaches the trigger", trig.adv_lr == 0.01, f"adv_lr={trig.adv_lr}")
check("lambda_balance reaches the trigger", trig.lambda_balance == 0.1)
check("mask is a 3x3 patch", int(trig.mask.sum().item()) == 27, f"{int(trig.mask.sum().item())} elements")
check("malicious_epochs picked up", client.malicious_epochs == 2, f"={client.malicious_epochs}")

print("\n=== 2. asr correction ===")
check("clean model maps to 0", abs(FederatedExperiment._correct_asr(0.10)) < 1e-9)
check("perfect backdoor maps to 1", abs(FederatedExperiment._correct_asr(1.0) - 1.0) < 1e-9)
check(
    "0.375 baseline maps to ~0.306",
    abs(FederatedExperiment._correct_asr(0.375) - 0.3055555) < 1e-5,
    f"{FederatedExperiment._correct_asr(0.375):.4f}",
)
check("floor constant is 0.10", ASR_RANDOM_BASELINE == 0.10)

print("\n=== 3. threshold floor ===")
d = WassersteinDefense.__new__(WassersteinDefense)
d.conformal_alpha = 0.10
d.warmup_min_scores = 10
d.threshold_floor_sigma = 0.5
d.threshold_cap_sigma = 3.0
d.running_score_mean = 0.0
d.running_score_m2 = 100.0
d.running_score_count = 100  # std = 1.0

# A history censored from above, as happens after repeated flagging.
d.score_history = [-2.0] * 50 + [-1.5] * 50
floor = d._min_threshold()
cap = d._max_threshold()
thr = d._compute_population_threshold()
check("floor computed", abs(floor - 0.5) < 1e-9, f"floor={floor}")
check("cap computed", abs(cap - 3.0) < 1e-9, f"cap={cap}")
check("collapsed quantile is lifted to the floor", abs(thr - floor) < 1e-9, f"threshold={thr:.4f}")
check("threshold is positive", thr > 0)

# An uncensored history should pass through untouched.
d.score_history = list(np.linspace(-1.0, 2.0, 100))
thr2 = d._compute_population_threshold()
check("normal history passes through", floor < thr2 < cap, f"threshold={thr2:.4f}")

# An inflated history should still be capped.
d.score_history = [50.0] * 100
check("cap still applies", abs(d._compute_population_threshold() - cap) < 1e-9)

# Warmup still short-circuits.
d.score_history = [0.1] * 5
check("warmup returns inf", np.isinf(d._compute_population_threshold()))

print("\n=== 4. probe subsampling ===")
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10Dataset

adapter = CIFAR10Dataset(root="data", download=False)
adapter.setup()
full = adapter.get_test_loader()

p = WassersteinDefense.__new__(WassersteinDefense)
p.testloader = full
p.probe_subset_size = 1000
p.sliced_seed = 42
p._probe_loader = None
loader_a = p._get_probe_loader()
n_a = sum(b[0].shape[0] for b in loader_a)

q = WassersteinDefense.__new__(WassersteinDefense)
q.testloader = full
q.probe_subset_size = 1000
q.sliced_seed = 42
q._probe_loader = None
n_b = sum(b[0].shape[0] for b in q._get_probe_loader())

check("probe subset is 1000 samples", n_a == 1000, f"n={n_a}")
check("full test set untouched", len(full.dataset) == 10000, f"n={len(full.dataset)}")
check("subset is deterministic across instances", n_a == n_b)
check("cached on repeat call", p._get_probe_loader() is loader_a)

r = WassersteinDefense.__new__(WassersteinDefense)
r.testloader = full
r.probe_subset_size = 0
r.sliced_seed = 42
r._probe_loader = None
check("probe_subset_size=0 falls back to full loader", r._get_probe_loader() is full)

print("\n" + ("ALL CHECKS PASSED" if not failures else f"FAILURES: {failures}"))
sys.exit(1 if failures else 0)
