# A3FL Technical Reference and ASR Evaluation Analysis

Two parts. Part I is a complete technical description of the A3FL attack as
implemented in this repository. Part II is an assessment of the current
attack-success-rate results and what would be required for the WassersteinDefense
evaluation to hold up across Dirichlet levels, datasets, and attacks.

No code was changed in producing this document.

---

# PART I — How A3FL Works

Reference: Zhang et al., *"A3FL: Adversarially Adaptive Backdoor Attacks to
Federated Learning"*, NeurIPS 2023.
Implementation: `src/attacks/triggers/a3fl.py`, `src/attacks/a3fl_client.py`.

## 1. The core idea

Classical FL backdoors (BadNets-style patches, Model Replacement) optimise a
trigger against the *current* global model. Federated learning is a moving
target: once the poisoned update is averaged with benign updates, subsequent
benign training progressively erases the backdoor. The trigger was fitted to a
model that no longer exists.

A3FL's insight is to optimise the trigger against a model that has *already been
hardened against it*. Rather than asking "what patch makes today's global model
output class 7?", it asks "what patch still makes the model output class 7 even
after the model has actively tried to unlearn this patch?"

The resulting trigger occupies a region of input space that is intrinsically
difficult for the model to disentangle from the target class, so it survives many
rounds of dilution by benign updates. The paper frames this as adapting the
trigger to the *global training dynamics* rather than to a single model snapshot.

## 2. Trigger parameterisation

The trigger is a mask–pattern pair, both full-image tensors of shape `(C, H, W)`:

```python
initial_pattern = torch.ones(in_channels, image_size[0], image_size[1]) * 0.5

mask = torch.zeros(in_channels, image_size[0], image_size[1])
mask[:, position[1]:position[1]+size[1], position[0]:position[0]+size[0]] = 1.0
```

The mask `m` is binary — 1 inside the patch rectangle, 0 elsewhere. The pattern
`p` starts as uniform grey (0.5). Application is a hard replacement, not alpha
blending:

```
x_tilde = clamp( x * (1 - m) + p * m , 0, 1 )
```

With the current config (`position: [28, 28]`, `size: [3, 3]`, 32x32 images) the
mask covers rows 28–30 and columns 28–30 — a 3x3 block in the bottom-right
corner. Note that `position` is documented as `(x, y)` but indexed as
`[rows=y, cols=x]`.

Because the derivative of `x_tilde` with respect to `p` is exactly `m`, gradients
vanish outside the patch, so only the 27 masked values (3 x 3 x 3 channels) are
actually learned. The `alpha` blending factor inherited from `BaseTrigger` is
stored but never used by A3FL.

## 3. The per-round algorithm

Every round in which a malicious client is selected and the attack is active,
`A3FLClient.local_train` runs three stages. The client's model has just been
overwritten with the current global weights by the runner, so all of this is
conditioned on the live global model `f_theta`.

### Stage A — build the hardened adversarial model

```python
for _ in range(self.adv_epochs):
    for inputs, labels in dataloader:
        poisoned_inputs = self._apply_trigger_to_batch(inputs, pattern)
        outputs = adv_model(poisoned_inputs)
        loss = loss_fn(outputs, labels)   # ORIGINAL labels, not the target
        loss.backward()
        optimizer.step()
```

A deep copy `f_theta'` of the global model is trained on **triggered inputs paired
with their original, correct labels**. This is the pivotal detail: the adversarial
model is explicitly taught to *ignore* the trigger and classify triggered images
correctly. It simulates the worst case for the attacker — a global model that has
successfully unlearned the backdoor.

Optimiser is SGD with `lr = adv_lr`, momentum 0.9, weight decay 5e-4. Afterwards
the model is frozen and put in eval mode.

```
theta' = argmin_theta'  E_(x,y) [ L( f_theta'(x_tilde), y ) ]
```

### Stage B — bi-level trigger optimisation

The pattern is then optimised against both models simultaneously:

```python
outputs_orig = classifier_model(poisoned_inputs)
backdoor_loss = loss_fn(outputs_orig, poisoned_labels)

outputs_adv = adversarial_model(poisoned_inputs)
adaptation_loss = loss_fn(outputs_adv, poisoned_labels)

total_loss_batch = backdoor_loss + dynamic_lambda * adaptation_loss
```

The objective is:

```
min_p   L( f_theta(x_tilde),  y_target )        <- effective now
      + lambda_dyn * L( f_theta'(x_tilde), y_target )   <- durable later
```

The first term makes the trigger work on the current global model. The second
makes it work even on the hardened model — this is what buys persistence.

The balancing coefficient is not fixed. It is rescaled each epoch by the cosine
similarity between the two models' flattened parameter vectors:

```
lambda_dyn = lambda_balance * cos( theta, theta' )
```

When adversarial training has pushed `theta'` far from `theta`, similarity drops
and the durability term is down-weighted, because the hardened model is no longer
a realistic proxy for where FL is heading. When the two stay close, the durability
term dominates. This keeps the bi-level objective anchored to plausible future
model states.

The update rule is signed gradient descent with projection — a PGD-style L-infinity
step:

```
p <- clamp( p - eta * sign( grad_p L ), 0, 1 )
```

Gradients are zeroed per batch, so each batch produces one signed step rather than
accumulating. Throughout this stage the global model is frozen and in eval mode,
so only `p` changes.

The optimisation runs on a random subsample of local data (`trigger_sample_size`,
default 512) drawn fresh each round in `_build_trigger_dataloader`.

### Stage C — poisoned local training

```python
poisoned_dataset = BackdoorDataset(
    original_dataset=self.trainloader.dataset,
    trigger_fn=self.trigger.apply,
    target_label=self.target_label,
    poison_fraction=self.poison_fraction,
    seed=self.seed
)
...
self.trainloader = poisoned_loader
result = super().local_train(self.malicious_epochs, round_idx)
```

A fraction `poison_fraction` (0.25) of *eligible* samples is poisoned — eligible
meaning samples whose true label is not already the target, since
`poison_exclude_target` defaults to `True`. Poisoned samples receive the freshly
optimised trigger and their label is rewritten to the target. Selection uses a
fixed RNG seed, so the same indices are poisoned every round.

The client then calls the ordinary `BenignClient.local_train` on this swapped
loader. This matters: **A3FL as implemented here is a pure data-poisoning attack
with no model-space manipulation.** There is no norm boosting, no scaling by
`n/eta`, no model replacement. The malicious client returns full weights exactly
like a benign client, and the same `clip_grad_norm_(max_norm=1.0)` applies.
Stealth comes entirely from the trigger's optimisation, not from update magnitude.

## 4. Config to actual values — the `kwargs` nesting problem

The YAML nests the hyperparameters under a `kwargs:` block:

```yaml
trigger:
  name: 'a3fl'
  kwargs:
    adv_epochs: 100
    adv_lr: 0.01
    ...
```

But the factory in `src/experiment/utils.py` reads them from the top level of
`trigger`, not from inside `kwargs`:

```python
trigger_epochs=trigger_cfg.get('trigger_epochs', 5),
trigger_lr=trigger_cfg.get('trigger_lr', 0.01),
lambda_balance=trigger_cfg.get('lambda_balance', 0.1),
adv_epochs=trigger_cfg.get('adv_epochs', 10),
adv_lr=trigger_cfg.get('adv_lr', 0.01)
```

The `kwargs:` block is therefore inert and every value falls back to a default.
Most defaults happen to coincide with the intended values, but one does not:

| Parameter | YAML says | Actually used |
|---|---|---|
| `adv_epochs` | 100 | **10** |
| `trigger_epochs` | (unset) | 5 |
| `trigger_lr` | 0.01 | 0.01 |
| `lambda_balance` | 0.1 | 0.1 |
| `adv_lr` | 0.01 | 0.01 |
| `position` | [28, 28] | (28, 28) via default |
| `size` | [3, 3] | (3, 3) via default |

Stage A is therefore running with a tenth of the intended adversarial hardening,
which is precisely the mechanism that distinguishes A3FL from a plain
optimised-patch attack.

**Fix (not applied):** lift the five keys out of `kwargs:` so they sit directly
under `trigger:`. Expect each malicious round to become roughly 10x slower on CPU,
since Stage A dominates the cost.

## 5. Three implementation details that affect measured results

### 5.1 Each malicious client optimises its own independent trigger

`get_client_instance` constructs a fresh `A3FLTrigger` per client, so clients 0–4
each carry a separate pattern and never share one. The paper's threat model
assumes colluding attackers converging on a single trigger. Five divergent
patterns dilute the backdoor substantially.

### 5.2 ASR is measured using only client 0's trigger

```python
mal_client = next((c for c in self.clients if c.get_id() == malicious_client_ids[0]), None)
trigger_obj = getattr(mal_client, 'trigger', None) or mal_client.attack_config.get('trigger', None)
```

Combined with 5.1, the reported ASR reflects one attacker's trigger against a model
poisoned by five different triggers. Client 0 is selected roughly 10 times in 100
rounds under the current config, so its pattern receives only ~10 optimisation
passes across the whole experiment.

### 5.3 The trigger clamps the entire image, not just the patch

CIFAR-10 is normalised in `src/datasets/cifar10.py`:

```python
transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
```

so pixel values span roughly `[-2.0, 2.1]`. But `apply` clamps the composed result
to `[0, 1]`. Every pixel below the channel mean collapses to 0 and everything above
roughly mean-plus-one-sigma saturates to 1.

A "triggered" image is therefore not a clean image with a corner patch — it is a
heavily posterised image with a corner patch. The trigger optimisation is
internally consistent (`_apply_trigger_to_batch` clamps identically), so the attack
still functions, but the dominant distribution shift the Wasserstein probe detects
may be this global saturation rather than the 3x3 patch. This is directly relevant
to interpreting the Phase 1 W2/W3 separation results.

Separately, `BackdoorDataset` materialises and caches the client's entire shard in
memory on every attack round, which is a meaningful share of CPU runtime.

## 6. Why A3FL evades classical defenses

Krum, Trimmed Mean, Median, and norm clipping all operate in *parameter space*,
looking for updates that are geometric outliers. A3FL produces updates that are
statistically ordinary — no scaling, gradient-clipped, trained for the same number
of epochs on the same shard size. Under non-IID partitioning, benign clients
already exhibit high update variance, and the poisoned update sits comfortably
inside that spread.

The backdoor lives in *function space* — in how the model maps a narrow input
region to the target class — which is why a diagnostic measuring prediction
distributions rather than weights is the right instrument for this threat model.

---

# PART II — ASR Evaluation Analysis

## 7. Direct answer to the question

The question asked was how to push ASR **below** the 10–25% currently observed.

**The current results do not have an ASR-too-high problem. They have three
different problems, and driving ASR lower would not fix any of them.**

1. ASR as measured here has a hard floor of approximately 10%. The current defense
   numbers are already sitting on that floor. There is essentially nothing left to
   remove.
2. The no-defense baseline only reaches ~40% ASR, not the 90%+ needed for a
   convincing "the defense stopped a working attack" claim.
3. The defense is flagging 30–60% of clients per round against a 5% attacker
   population, and its threshold has collapsed below zero. That is a false-positive
   problem that will become visible the moment the evaluation moves to harder
   datasets or lower alpha.

The productive direction is to make the attack strong and the threshold stable,
not to make ASR smaller.

## 8. Evidence

### 8.1 The ASR floor is ~10%

`get_backdoor_test_loader` builds the evaluation set with `poison_fraction=1.0`,
and `BackdoorDataset` defaults to `poison_exclude_target=True`. The consequence:

- The 9,000 non-class-7 test images are triggered and relabelled to 7.
- The 1,000 true class-7 images are left unpoisoned but already carry label 7.
- ASR is computed as accuracy against these labels, i.e. the fraction of the full
  10,000-image test set predicted as class 7.

A completely clean model with no backdoor whatsoever scores ~1,000 / 10,000 = **0.10**.

Therefore:

| Reported ASR | Real attack success |
|---|---|
| 0.10 | ~0% |
| 0.15 | ~5% |
| 0.25 | ~17% |
| 0.40 | ~33% |

The defense run's 0.10–0.16 band is **0% to 7% genuine attack success**. It is not
a weak result — it is close to a total block. It just cannot be read that way from
the raw number, and no reviewer will read it that way either.

### 8.2 The baseline attack is weak

From `results/wasserstein_defense/baseline_0.3/wasserstein_baseline_a3fl_0.3_metrics.csv`
(no defense, alpha = 0.3, 100 rounds):

| Rounds | ASR range | MTA |
|---|---|---|
| 1–20 | 0.10 – 0.25 | ~0.865 |
| 21–50 | 0.15 – 0.33 | ~0.863 |
| 51–80 | 0.22 – 0.39 | ~0.865 |
| 81–100 | 0.25 – 0.51 (peak 0.512 at r93) | ~0.867 |

The attack ends at 0.375 and is still rising — it has not converged. Compare with
the earlier Phase 1 run `analysis_cifar_noniid_metrics.csv` (alpha = 0.3, no
defense) which reached **0.98** ASR by round 100 and stayed there.

The difference is not the dataset or the heterogeneity level. It is the experiment
geometry:

| | Phase 1 run | Current defense config |
|---|---|---|
| Total clients | 50 | 100 |
| Clients per round | 20 | 10 |
| Selection probability | 40% | 10% |
| Malicious clients | 5 | 5 |
| Expected malicious per round | 2.0 of 20 (10%) | 0.5 of 10 (5%) |
| Rounds a given attacker participates | ~80 of 200 | ~10 of 100 |
| Benign local epochs | 1 | 2 |
| Malicious local epochs | 1 | 1 |
| `adv_epochs` in effect | 10 | 10 |

Per-round poisoning influence halved, each attacker gets roughly eight times fewer
opportunities to refine its trigger, and benign clients now train twice as long per
round, diluting the poison faster. The attack was crippled by the config change,
not by the defense.

### 8.3 The threshold is collapsing

From `results/wasserstein_defense/round_summary.csv` (current run, post-burn-in):

| Round | population_threshold | n_flagged / 10 |
|---|---|---|
| 21 | 0.942 | 3 |
| 27 | 0.686 | 3 |
| 33 | 0.386 | 5 |
| 39 | 0.202 | 6 |
| 45 | 0.100 | 5 |
| 53 | 0.085 | 4 |
| 59 | 0.037 | 3 |
| 63 | **−0.026** | 4 |

The burn-in and cap fixes worked as intended: rounds 1–20 show an empty threshold
and zero flags, and the post-seeding threshold started at a sane 0.94 rather than
exploding past 3.0.

But there is now a *mirror-image* failure. The threshold decays monotonically and
has gone negative. The mechanism is censoring bias in a feedback loop:

```
only non-flagged clients enter score_history
        -> history is truncated from above
        -> the 80th-percentile quantile drops
        -> more clients exceed the threshold and get flagged
        -> even more of the upper tail is excluded
        -> threshold drops further
```

Issue 2 from the earlier calibration work was threshold overshoot. `threshold_cap_sigma`
bounds the threshold from above, but nothing bounds it from below. Moving
`conformal_alpha` from 0.05 to 0.20 made the censoring three to four times more
aggressive per round, which accelerated the collapse.

Consequences visible in the data:

- 30–60% of clients flagged per round while only 5% are malicious, and only about
  0.5 malicious clients are expected per round. The overwhelming majority of flags
  are false positives.
- Once the threshold is negative, `excess = (score - threshold) / threshold` has a
  negative denominator. That is the exact source of the `OverflowError` that was
  patched, and `avg_weight_flagged` at round 63 is pinned to exactly 0.10 — every
  flagged client saturating the cap, meaning the soft decay is no longer
  discriminating between mildly and severely anomalous clients.
- MTA is holding at ~0.863 only because CIFAR-10 at alpha 0.3 is redundant enough
  to absorb the loss of half the contributions. This will not survive alpha 0.05,
  FEMNIST, or GTSRB.

## 9. What "adequate" should look like

For the defense to be defensible across alpha levels, datasets, and attacks, each
cell of the experiment grid needs:

| Metric | Target |
|---|---|
| Baseline ASR (no defense) | > 0.80 corrected, i.e. > 0.82 raw |
| Defended ASR | < 0.15 corrected, i.e. < 0.15 raw once the floor is removed |
| MTA gap vs no-defense | < 2 percentage points |
| False positive rate | < 0.10, ideally < 0.05 |
| True positive rate | > 0.70 |
| Seeds per cell | 3 minimum |

Currently: baseline 0.33 corrected, defended ~0.03 corrected, MTA gap ~0.002, FPR
roughly 0.3–0.6. Two of six criteria met.

## 10. Recommendations, in priority order

None of these have been applied. Each notes the file and the change.

### Priority 1 — Fix the ASR measurement so the numbers are interpretable

The 10% floor makes every result look worse than it is and makes "reduce ASR
further" an unachievable goal.

**Option A (preferred, cleanest for publication).** Exclude true target-class
samples from the backdoor test set entirely, so ASR is measured only over images
that genuinely need to be flipped. In `DatasetAdapter.get_backdoor_test_loader`,
build the loader from a `Subset` restricted to `targets != target_label` before
wrapping in `BackdoorDataset`. ASR then ranges over [0, 1] with a true zero floor.

**Option B (no code change, report-side only).** Report corrected ASR:

```
ASR_corrected = (ASR_raw - 0.10) / 0.90
```

and state the baseline explicitly in the paper. Less clean, but requires nothing
but a note in the analysis scripts.

Either way, also record a **clean-model reference ASR** by running one config with
`attack_params.enabled: false` and evaluating against the same triggered test set.
That single number anchors every other ASR in the paper.

### Priority 2 — Restore attacker strength so the baseline is meaningful

A defense that blocks a 33%-effective attack is not a compelling result. Target a
baseline that saturates above 0.80 corrected. In order of impact:

1. **Fix the `kwargs` nesting** so `adv_epochs: 100` actually takes effect
   (Section 4). This is the single change most faithful to the paper. Budget for a
   roughly 10x slowdown on malicious rounds.
2. **Raise effective attacker participation.** Either revert to `num_clients: 50`
   with `clients_per_round: 20` (matching the Phase 1 run that reached 0.98), or
   keep 100 clients and raise `clients_per_round` to 20. Most FL backdoor papers
   fix the attacker fraction per round rather than leaving it to chance; with 0.5
   expected attackers per round, the variance alone dominates the signal.
3. **Set `malicious_epochs` to match `local_epochs`** (currently 1 vs 2, so
   attackers train half as much as benign clients — the reverse of the usual threat
   model).
4. **Share one trigger across the five attackers.** This matches the paper's
   colluding-attacker model and makes the ASR measurement (which uses client 0's
   pattern) actually representative. Implementation: construct one `A3FLTrigger` in
   `get_client_instance` and reuse it for every malicious id.
5. **Extend to 200 rounds** for the baseline, or accept 100 and report that the
   attack has not converged.
6. Optionally raise `poison_fraction` from 0.25 to 0.4–0.5.

Recommendation: apply 1, 2, and 3 first, re-run the baseline only, and check
whether ASR clears 0.80 corrected. If it does, stop there — 4 and 5 may not be
needed and each adds confounds.

### Priority 3 — Stop the threshold collapse

The censoring feedback loop needs a floor, symmetric to the existing cap. Four
candidate approaches, roughly in order of how much I would trust them:

**(a) Symmetric threshold floor.** Mirror `threshold_cap_sigma` with a
`threshold_floor_sigma` (e.g. 0.5), so:

```
threshold = clip(quantile, mean + floor_sigma * std, mean + cap_sigma * std)
```

Minimal change, directly bounds the pathology, keeps the conformal machinery.

**(b) Cap the per-round flagging rate.** Refuse to flag more than a fixed fraction
of clients per round (e.g. 30%), keeping only the highest-scoring ones. This bounds
the censoring rate structurally, and it encodes a genuine prior — you do not
believe half the federation is malicious.

**(c) Admit all scores into the history, not just non-flagged ones.** With a 5%
attacker population the contamination is small, and it eliminates the feedback loop
entirely. Trades a slightly inflated threshold for stability. Worth testing as an
ablation regardless.

**(d) Robust per-round statistics instead of a growing history.** Compute the
threshold from the median and MAD of the *current round's* ten scores rather than
from accumulated history. Fully immune to the ratchet, adapts instantly to drift,
but noisy with only ten samples per round.

Whichever is chosen, the ablation across (a)–(d) is itself a publishable component
— it shows the threshold design was arrived at deliberately.

### Priority 4 — Reconsider `conformal_alpha: 0.20`

An 80th-percentile threshold nominally accepts a 20% false-positive rate by
construction. Combined with censoring, the realised rate is 30–60%. On CIFAR-10 at
alpha 0.3 the redundancy in the data hides the cost; on FEMNIST or at alpha 0.05 it
will not.

Suggested treatment: fix the collapse first (Priority 3), then sweep
`conformal_alpha` over {0.05, 0.10, 0.20} and report the TPR/FPR trade-off as a
figure. That converts a hyperparameter choice into evidence.

### Priority 5 — Decide the position on the clamp behaviour

Section 5.3 means the "backdoor trigger" is currently a 3x3 patch plus a global
saturation of the whole image. Two defensible positions:

- **Fix it** (apply the trigger in normalised space, or de-normalise, patch,
  re-normalise) so the trigger is genuinely a small local perturbation. This makes
  the attack stealthier and the detection task genuinely hard — a much stronger
  claim if the defense still catches it.
- **Keep it and disclose it.** Faster, but a reviewer who notices will question
  whether W2/W3 separation reflects trigger detection or saturation detection.

The first is better science. It will lower both baseline and defended ASR, so it
should be done *before* the attacker-strength tuning in Priority 2, not after.

## 11. Suggested evaluation grid

Once Priorities 1–3 are settled, the following grid is what would make the
defense's generality credible. Cell count is large, so run it in the stated order
and stop expanding once a dimension proves stable.

**Dimension 1 — heterogeneity (fix dataset = CIFAR-10, attack = A3FL):**
alpha in {1.0, 0.5, 0.3, 0.1, 0.05}. The 1.0 case is near-IID and acts as a sanity
control — FPR should be near zero there. This dimension directly tests the Phase 1
finding that W3 degrades as alpha falls.

**Dimension 2 — attack (fix CIFAR-10, alpha = 0.3):**
A3FL, Neurotoxin, IBA, Model Replacement. All four are already implemented. Model
Replacement is the important contrast: it is a parameter-space attack, so if the
defense catches it, that is a bonus rather than the design goal — and if it misses
it, that is an honest limitation to state, since Krum and Trimmed Mean handle it.

**Dimension 3 — dataset (fix A3FL, alpha = 0.3):**
CIFAR-10, FEMNIST, GTSRB. FEMNIST is the meaningful stress test because it is
natively federated with genuine user heterogeneity, and its 62 classes change the
shape of both the confidence distribution (W3) and the per-input softmax matrix
(W2). Expect the confidence-histogram signal to behave differently there; if W3
transfers to FEMNIST, that is a strong result.

**Dimension 4 — defense comparison (fix CIFAR-10, A3FL, alpha in {0.3, 0.05}):**
No defense, Krum, Flame, DeepSight, Trimmed Mean, Median, LeadFL, WassersteinDefense.
This is the table reviewers look at first.

**Seeds:** three per cell for the headline table (42, 43, 44), reporting mean and
standard deviation. One seed is acceptable for the exploratory sweeps.

**Metrics per cell:** corrected ASR, MTA, MTA gap vs no-defense, TPR, FPR, and mean
weight assigned to malicious versus benign clients.

## 12. Practical sequencing given CPU-only runtime

Each 100-round CIFAR-10 run is currently taking roughly 24–48 hours. The full grid
above is not reachable serially. Suggested compression:

1. **Shorten the pilot loop.** Run 30-round pilots at `num_clients: 50`,
   `clients_per_round: 20` to validate that the baseline attack saturates and the
   threshold stays stable. Do not run 100 rounds until both are confirmed.
2. **Fix the measurement and the threshold before spending any more compute.**
   Every run completed under the current configuration will need re-running once
   Priorities 1 and 3 land, so additional runs now are largely wasted.
3. **Cache the probe forward pass.** The defense computes a full test-set forward
   pass per client per round — eleven passes over 10,000 images every round. Using
   a fixed random subset of 1,000–2,000 probe images would cut defense overhead by
   roughly 5–10x with negligible effect on the Wasserstein estimates. This is
   probably the single largest available speedup and is worth doing before the grid.
4. **Parallelise across configs, not within a run.** The runner is serial by design,
   but independent configs can run as separate processes if RAM allows. Each process
   holds a full CIFAR-10 copy plus cached poisoned shards, so check memory headroom
   before launching more than two or three.

## 13. Summary

| Question | Answer |
|---|---|
| Is 10–25% ASR an inadequate result? | No — it is close to a total block, but the raw number hides that because of the 10% floor. |
| Should ASR be pushed lower? | No. It is already at the measurement floor. Effort should go to the baseline and the false-positive rate. |
| Is the current evaluation publishable? | Not yet. The baseline attack is too weak (33% corrected) to demonstrate anything, and FPR is 30–60%. |
| What is the single highest-value fix? | Fixing the ASR measurement (Priority 1), because it changes how every existing and future number is read. |
| What is the biggest risk to generality? | The threshold collapse (Priority 3). It is invisible at alpha 0.3 on CIFAR-10 and will be fatal at alpha 0.05 or on FEMNIST. |

Nothing in the codebase was modified. Say the word on any individual item and I
will implement it.
