"""Per-round score separation for defense pilot run 2."""

import csv
from collections import defaultdict

MALICIOUS = {0, 1, 2, 3, 4}
rows = list(csv.DictReader(open("results/pilot/wasserstein_0.3/defense_log.csv")))
by_round = defaultdict(list)
for r in rows:
    by_round[int(r["round"])].append(r)

print("r  mal_mean  ben_mean    gap   sep     thr  nflag  mal>thr")
print("-" * 68)
for rnd in sorted(by_round):
    recs = by_round[rnd]
    mal = [float(x["anomaly_score"]) for x in recs if int(x["client_id"]) in MALICIOUS]
    ben = [float(x["anomaly_score"]) for x in recs if int(x["client_id"]) not in MALICIOUS]
    if not mal or not ben:
        continue
    mm = sum(mal) / len(mal)
    bm = sum(ben) / len(ben)
    sep = sum(m > b for m in mal for b in ben) / (len(mal) * len(ben))
    thrs = [float(x["effective_threshold"]) for x in recs if x["effective_threshold"]]
    thr = thrs[0] if thrs else float("nan")
    nflag = sum(int(x["is_flagged"]) for x in recs)
    above = sum(s > thr for s in mal) if thrs else 0
    print(
        f"{rnd:2d} {mm:8.3f} {bm:8.3f} {mm-bm:7.3f} {sep:5.2f} "
        f"{thr:7.3f} {nflag:6d} {above:2d}/{len(mal)}"
    )
