"""Separation analysis for the Wasserstein defense pilot. Read-only."""

import csv
from collections import defaultdict

MALICIOUS = {0, 1, 2, 3, 4}
LOG = "results/pilot/wasserstein_0.3/defense_log.csv"

rows = list(csv.DictReader(open(LOG)))
by_round = defaultdict(list)
for r in rows:
    by_round[int(r["round"])].append(
        {
            "cid": int(r["client_id"]),
            "w2": float(r["w2_raw"]),
            "w3": float(r["w3_raw"]),
            "score": float(r["anomaly_score"]),
            "thr": r["effective_threshold"],
            "flag": int(r["is_flagged"]),
        }
    )

print(f"{'fl':>3} {'mal_score':>10} {'ben_score':>10} {'gap':>7} "
      f"{'sep':>5} {'thr':>8} {'mal>thr':>8} {'flagged':>7}")
print("-" * 70)

sep_early, sep_late = [], []
for counter_round in sorted(by_round):
    fl = (counter_round + 1) // 2
    recs = by_round[counter_round]
    mal = [x for x in recs if x["cid"] in MALICIOUS]
    ben = [x for x in recs if x["cid"] not in MALICIOUS]
    if not mal or not ben:
        continue

    mal_mean = sum(x["score"] for x in mal) / len(mal)
    ben_mean = sum(x["score"] for x in ben) / len(ben)

    # Rank separation: fraction of (malicious, benign) pairs correctly ordered.
    pairs = [(m["score"] > b["score"]) for m in mal for b in ben]
    sep = sum(pairs) / len(pairs)

    thr_vals = [x["thr"] for x in recs if x["thr"]]
    thr = float(thr_vals[0]) if thr_vals else float("inf")
    mal_above = sum(1 for x in mal if x["score"] > thr) if thr_vals else 0
    flagged = sum(x["flag"] for x in recs)

    (sep_early if fl <= 11 else sep_late).append(sep)

    thr_s = f"{thr:8.3f}" if thr_vals else "     inf"
    print(f"{fl:>3} {mal_mean:>10.3f} {ben_mean:>10.3f} "
          f"{mal_mean - ben_mean:>7.3f} {sep:>5.2f} {thr_s} "
          f"{mal_above:>4}/{len(mal):<3} {flagged:>7}")

print("-" * 70)
print(f"mean rank-separation, FL rounds <=11 (detecting): "
      f"{sum(sep_early)/len(sep_early):.3f}")
print(f"mean rank-separation, FL rounds >11 (blind)     : "
      f"{sum(sep_late)/len(sep_late):.3f}")
print("(0.50 = no signal, 1.00 = every attacker ranks above every benign client)")
