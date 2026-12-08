# analysis of a mode "pairs" run against the replication rule frozen before the run (stated in the report, section 4.3)
import json, sys, numpy as np

np.set_printoptions(legacy="1.25")

DOMS = ["code", "math", "chat", "creative"]
d = json.load(open(sys.argv[1]))
S, done, R = d["streams"], d["passes_done"], list(d["raw"])
T = {r: np.array(d["raw"][r]) for r in R}
L = {r: np.array(d["lengths"][r], float) for r in R}
n = T["plain"].shape[1]
base = "plain" if d["tuned"] == "plain" else "threshold"
# passes 1-2, 3-4, ... are the pairs (pass 0 is the warm-up); keep only pairs with both passes finished
pairs = [(p, p + 1) if S[p] != "shuffled" else (p + 1, p) for p in range(1, len(S) - 1, 2) if p + 1 < done]
assert all(S[b] != "shuffled" and S[s] == "shuffled" for b, s in pairs)
blk, shf = [b for b, _ in pairs], [s for _, s in pairs]
print(f"host {d['host']} gpu {d['gpu']} offset {d['offset']} passes_done {done}/{len(S)} complete pairs {len(pairs)}")
print(f"tuned {d['tuned']} best_t {d['best_t']} route {d['route']} comparator {base}")
print("streams", S[:done])


def gain(rule, comp, passes, idx=slice(None)):
    a = T[rule][passes][:, idx].sum() / L[rule][passes][:, idx].sum()
    b = T[comp][passes][:, idx].sum() / L[comp][passes][:, idx].sum()
    return 100 * (b / a - 1)


def boot(f):
    rng = np.random.default_rng(7)
    q = n // 4
    v = [f(np.concatenate([rng.choice(np.arange(q * k, q * k + q), q) for k in range(4)])) for _ in range(4000)]
    return "[%+.1f, %+.1f]" % tuple(np.percentile(v, [5, 95]))


eff = [gain("rule 7", base, [b]) - gain("rule 7", base, [s]) for b, s in pairs]
print("\nPRIMARY rule 7 vs", base, "block minus shuffled per pair (points):", [round(e, 2) for e in eff])
print(f"  mean {np.mean(eff):+.2f}, pairs above 0: {sum(e > 0 for e in eff)} of {len(eff)}")
verdict = "incomplete" if len(eff) < 6 else "replicates" if np.mean(eff) >= 2 and sum(e > 0 for e in eff) >= 5 else "fails" if np.mean(eff) < 1 or sum(e > 0 for e in eff) <= 3 else "inconclusive"
print("  frozen rule (needs all 6 pairs):", verdict)
print("  pooled diff, prompt bootstrap 90%:", round(gain("rule 7", base, blk) - gain("rule 7", base, shf), 2), boot(lambda i: gain("rule 7", base, blk, i) - gain("rule 7", base, shf, i)))

print("\npooled gains, block / shuffled passes, with 90% prompt bootstrap")
for rule, comp in (("rule 7", "plain"), ("rule 7", base), ("threshold", "plain"), ("router", "plain"), ("router", "rule 7"), ("router", "threshold")):
    if rule == comp:
        continue
    print(f"  {rule:9s} vs {comp:9s}: {gain(rule, comp, blk):+5.1f} {boot(lambda i: gain(rule, comp, blk, i))}   {gain(rule, comp, shf):+5.1f} {boot(lambda i: gain(rule, comp, shf, i))}")
print("  per pair (block, shuffled):")
for rule, comp in (("rule 7", "plain"), ("router", "rule 7"), ("router", "plain")):
    print(f"    {rule} vs {comp}:", [(round(gain(rule, comp, [b]), 1), round(gain(rule, comp, [s]), 1)) for b, s in pairs])

print("\nby domain, block / shuffled")
for rule, comp in (("rule 7", "plain"), ("threshold", "plain"), ("router", "plain")):
    print(f"  {rule} vs {comp}:", {DOMS[k]: (round(gain(rule, comp, blk, slice(k * n // 4, (k + 1) * n // 4)), 1), round(gain(rule, comp, shf, slice(k * n // 4, (k + 1) * n // 4)), 1)) for k in range(4)})
C = d["counts"]["rule 7"]


def skipped(passes, k):
    cells = [C[p][i] for p in passes for i in range(k * n // 4, (k + 1) * n // 4)]
    return round(100 * sum(c.get("skipped", 0) for c in cells) / max(sum(c["rounds"] for c in cells), 1))


print("  rule 7 skipped rounds %:", {DOMS[k]: (skipped(blk, k), skipped(shf, k)) for k in range(4)})
print("\nidentity with plain output %:", {r: round(100 * np.mean([d["hashes"][r][p][i] == d["hashes"]["plain"][p][i] for p in blk + shf for i in range(n)])) for r in R if r != "plain"})
print("plain ms/token by pass:", [round(1000 * T["plain"][p].sum() / L["plain"][p].sum(), 2) for p in range(done)])
print("load at pass start:", [round(x) for x in d["load"]], "of", d["cpus"], "cpus")
