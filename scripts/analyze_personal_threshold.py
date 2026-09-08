"""Check whether per-client thresholds are granting repeat attackers immunity."""

import csv
from collections import defaultdict

MALICIOUS = {0, 1, 2, 3, 4}
rows = list(csv.DictReader(open("results/pilot/wasserstein_0.3/defense_log.csv")))

pop_thr = {}
for r in rows:
    cr = int(r["round"])
    if r["effective_threshold"]:
        v = float(r["effective_threshold"])
        pop_thr[cr] = min(pop_thr.get(cr, v), v)

print("Malicious client 0 across its appearances:")
print(f"{'fl':>3} {'score':>8} {'eff_thr':>9} {'pop_thr':>9} {'excess':>8} {'flag':>5}")
print("-" * 50)
seen = 0
for r in rows:
    if int(r["client_id"]) != 0:
        continue
    cr = int(r["round"])
    fl = (cr + 1) // 2
    score = float(r["anomaly_score"])
    eff = float(r["effective_threshold"]) if r["effective_threshold"] else float("inf")
    pop = pop_thr.get(cr, float("nan"))
    seen += 1
    eff_s = f"{eff:9.3f}" if eff != float("inf") else "      inf"
    print(f"{fl:>3} {score:>8.3f} {eff_s} {pop:>9.3f} "
          f"{score - eff if eff != float('inf') else float('nan'):>8.3f} "
          f"{r['is_flagged']:>5}   (appearance #{seen})")

print("\nPer-client gap between personal and population threshold (later rounds):")
print(f"{'client':>7} {'malicious':>10} {'appearances':>12} {'mean eff_thr':>13} "
      f"{'mean pop_thr':>13} {'personal lift':>14}")
print("-" * 78)
agg = defaultdict(lambda: {"n": 0, "eff": 0.0, "pop": 0.0})
for r in rows:
    cr = int(r["round"])
    fl = (cr + 1) // 2
    if fl <= 12 or not r["effective_threshold"]:
        continue
    cid = int(r["client_id"])
    a = agg[cid]
    a["n"] += 1
    a["eff"] += float(r["effective_threshold"])
    a["pop"] += pop_thr.get(cr, 0.0)

mal_lift, ben_lift = [], []
for cid in sorted(agg, key=lambda c: (c not in MALICIOUS, c)):
    a = agg[cid]
    if a["n"] < 3:
        continue
    eff, pop = a["eff"] / a["n"], a["pop"] / a["n"]
    lift = eff - pop
    (mal_lift if cid in MALICIOUS else ben_lift).append(lift)
    if cid in MALICIOUS or len(ben_lift) <= 6:
        print(f"{cid:>7} {'YES' if cid in MALICIOUS else 'no':>10} {a['n']:>12} "
              f"{eff:>13.3f} {pop:>13.3f} {lift:>14.3f}")

print("-" * 78)
if mal_lift:
    print(f"mean personal lift, malicious clients: {sum(mal_lift)/len(mal_lift):>7.3f}")
if ben_lift:
    print(f"mean personal lift, benign clients   : {sum(ben_lift)/len(ben_lift):>7.3f}")
