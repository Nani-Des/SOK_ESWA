"""
Replay the pilot's recorded anomaly scores against the population-only threshold
to estimate what removing the personal threshold would have caught. Read-only.

Approximation: benign clients showed ~0 personal lift, so the smallest
effective_threshold observed in a round is the population threshold for that round.
"""

import csv
from collections import defaultdict

MALICIOUS = {0, 1, 2, 3, 4}
rows = list(csv.DictReader(open("results/pilot/wasserstein_0.3/defense_log.csv")))

by_round = defaultdict(list)
pop_thr = {}
for r in rows:
    cr = int(r["round"])
    by_round[cr].append(r)
    if r["effective_threshold"]:
        v = float(r["effective_threshold"])
        pop_thr[cr] = min(pop_thr.get(cr, v), v)

print(f"{'fl':>3} {'pop_thr':>8} | {'actual':>14} | {'population-only':>16}")
print(f"{'':>3} {'':>8} | {'TP':>3} {'FN':>3} {'FP':>4} | {'TP':>3} {'FN':>3} {'FP':>4}")
print("-" * 56)

tot = {"aTP": 0, "aFN": 0, "aFP": 0, "nTP": 0, "nFN": 0, "nFP": 0}
for cr in sorted(by_round):
    fl = (cr + 1) // 2
    recs = by_round[cr]
    if cr not in pop_thr:
        continue
    thr = pop_thr[cr]

    aTP = sum(1 for r in recs if int(r["client_id"]) in MALICIOUS and int(r["is_flagged"]))
    aFN = sum(1 for r in recs if int(r["client_id"]) in MALICIOUS and not int(r["is_flagged"]))
    aFP = sum(1 for r in recs if int(r["client_id"]) not in MALICIOUS and int(r["is_flagged"]))

    nTP = sum(1 for r in recs if int(r["client_id"]) in MALICIOUS
              and float(r["anomaly_score"]) > thr)
    nFN = sum(1 for r in recs if int(r["client_id"]) in MALICIOUS
              and float(r["anomaly_score"]) <= thr)
    nFP = sum(1 for r in recs if int(r["client_id"]) not in MALICIOUS
              and float(r["anomaly_score"]) > thr)

    for k, v in zip(("aTP", "aFN", "aFP", "nTP", "nFN", "nFP"),
                    (aTP, aFN, aFP, nTP, nFN, nFP)):
        tot[k] += v

    print(f"{fl:>3} {thr:>8.3f} | {aTP:>3} {aFN:>3} {aFP:>4} | {nTP:>3} {nFN:>3} {nFP:>4}")

print("-" * 56)
a_tpr = tot["aTP"] / max(tot["aTP"] + tot["aFN"], 1)
n_tpr = tot["nTP"] / max(tot["nTP"] + tot["nFN"], 1)
print(f"actual          TPR = {a_tpr:.3f}  (TP={tot['aTP']}, FN={tot['aFN']}, FP={tot['aFP']})")
print(f"population-only TPR = {n_tpr:.3f}  (TP={tot['nTP']}, FN={tot['nFN']}, FP={tot['nFP']})")

# How much of the remaining miss is signal decay rather than threshold placement?
print("\nMalicious score decay (mean per phase):")
for lo, hi in ((5, 12), (13, 19), (20, 25)):
    vals = [float(r["anomaly_score"]) for cr in by_round for r in by_round[cr]
            if lo <= (cr + 1) // 2 <= hi and int(r["client_id"]) in MALICIOUS]
    ben = [float(r["anomaly_score"]) for cr in by_round for r in by_round[cr]
           if lo <= (cr + 1) // 2 <= hi and int(r["client_id"]) not in MALICIOUS]
    if vals:
        print(f"  FL {lo:>2}-{hi:<2}: malicious {sum(vals)/len(vals):>6.3f}   "
              f"benign {sum(ben)/len(ben):>6.3f}   gap {sum(vals)/len(vals) - sum(ben)/len(ben):>6.3f}")
