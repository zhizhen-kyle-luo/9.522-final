# analysis of a mode "order" run
# usage: python scripts/order_analyze.py <result.json>
import json, sys, numpy as np

T90 = 2.015  # two-sided 90% Student t quantile for 6 pairs (5 degrees of freedom)

d = json.load(open(sys.argv[1]))
assert d["mode"] == "order"
S, done = d["streams"], d["passes_done"]
T = {r: np.array(v) for r, v in d["raw"].items()}
L = {r: np.array(v, float) for r, v in d["lengths"].items()}
n = T["plain"].shape[1]
base = "plain" if d["tuned"] == "plain" else "threshold"
# passes 1-2, 3-4, ... are the pairs (pass 0 is the warm-up); a pair counts only if both passes finished
pairs = [(p, p + 1) if S[p] != "shuffled" else (p + 1, p) for p in range(1, len(S) - 1, 2) if p + 1 < done]
assert all(S[b] != "shuffled" and S[s] == "shuffled" for b, s in pairs)
print(f"host {d['host']} gpu {d['gpu']} passes_done {done}/{len(S)} complete pairs {len(pairs)} tuned {d['tuned']} best_t {d['best_t']} route {d['route']}")


def gain(rule, comp, p):
    """Percent gain in tokens per second of rule over comp on pass p, from total tokens and total time."""
    return 100 * ((L[rule][p].sum() / T[rule][p].sum()) / (L[comp][p].sum() / T[comp][p].sum()) - 1)


def interval(x):
    x = np.array(x)
    half = T90 * x.std(ddof=1) / len(x) ** 0.5
    return x.mean(), x.mean() - half, x.mean() + half


def show(name, x):
    m, lo, hi = interval(x)
    print(f"{name}: per pair {[round(v, 2) for v in x]}  mean {m:+.2f}  90% t-interval [{lo:+.2f}, {hi:+.2f}]")
    return m, lo, hi


delta = {r: [gain(r, base, b) - gain(r, base, s) for b, s in pairs] for r in ("rule 7", "rule 7 per domain", "router")}
if len(pairs) < 6:
    print("incomplete: fewer than 6 complete pairs")
    sys.exit()
show("order effect of rule 7 (block minus shuffled gain over the tuned setting, points)", delta["rule 7"])
show("order effect of rule 7 per domain", delta["rule 7 per domain"])
show("order effect of router", delta["router"])
removed = [a - b for a, b in zip(delta["rule 7"], delta["rule 7 per domain"])]
half = [0.5 * a - b for a, b in zip(delta["rule 7"], delta["rule 7 per domain"])]
show("removed by per-domain state", removed)
show("half-removal contrast", half)

blk, shf = [b for b, _ in pairs], [s for _, s in pairs]
print("\ngain over the tuned setting, mean over pairs (block / shuffled):")
for r in ("rule 7", "rule 7 per domain", "router"):
    print(f"  {r:18s} {np.mean([gain(r, base, p) for p in blk]):+5.2f} / {np.mean([gain(r, base, p) for p in shf]):+5.2f}")
print("gain over plain, mean over pairs (block / shuffled):")
for r in ("threshold", "rule 7", "rule 7 per domain", "router"):
    print(f"  {r:18s} {np.mean([gain(r, 'plain', p) for p in blk]):+5.2f} / {np.mean([gain(r, 'plain', p) for p in shf]):+5.2f}")
C = d["counts"]["rule 7"]
print("rule 7 skipped rounds % (block / shuffled):", [round(100 * sum(C[p][i].get("skipped", 0) for p in ps for i in range(n)) / max(sum(C[p][i]["rounds"] for p in ps for i in range(n)), 1), 1) for ps in (blk, shf)])
print("identity with plain output %:", {r: round(100 * np.mean([d["hashes"][r][p][i] == d["hashes"]["plain"][p][i] for p in blk + shf for i in range(n)])) for r in T if r != "plain"})
print("plain ms/token by pass:", [round(1000 * T["plain"][p].sum() / L["plain"][p].sum(), 2) for p in range(done)])
print("load at pass start:", [round(x) for x in d["load"]], "of", d["cpus"], "cpus")
