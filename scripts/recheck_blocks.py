# independent recomputation of the blocks runs (not sharing code with followup_analyze.py)
import json, sys, numpy as np
rng = np.random.default_rng(7)
DOMS = ["code", "math", "chat", "creative"]
for f in sys.argv[1:]:
    d = json.load(open(f)); S = d["streams"]; R = list(d["raw"])
    T = {r: np.array(d["raw"][r]) for r in R}; L = {r: np.array(d["lengths"][r], float) for r in R}
    thr = [r for r in R if r.startswith("threshold")][0]
    base = "plain" if d["tuned"] == "plain" else thr
    blk = [p for p in range(1, 7) if S[p].startswith("blocks")]; shf = [p for p in range(1, 7) if S[p] == "shuffled"]
    print(f"\n=== {f.split('/')[-1]} tuned={d['tuned']} comparator={base} blk={blk} shf={shf}")
    def g(rule, comp, passes, idx=slice(None)):
        # ratio of pooled time per token, pooling the given passes
        a = T[rule][passes][:, idx].sum() / L[rule][passes][:, idx].sum(); b = T[comp][passes][:, idx].sum() / L[comp][passes][:, idx].sum()
        return 100 * (b / a - 1)
    for rule in ("rule 7", "cost-aware"):
        if rule not in R: rule = [r for r in R if r.startswith(rule)][0]
        pb, ps = g(rule, base, blk), g(rule, base, shf)
        boot = []
        for _ in range(4000):
            idx = np.concatenate([rng.choice(np.arange(20 * k, 20 * k + 20), 20) for k in range(4)])
            boot.append(g(rule, base, blk, idx) - g(rule, base, shf, idx))
        lo, hi = np.percentile(boot, [5, 95])
        print(f"{rule:12s} vs dev-tuned choice: blocks {pb:+.2f}  shuffled {ps:+.2f}  diff {pb-ps:+.2f} [{lo:+.2f}, {hi:+.2f}]  per pass {[round(g(rule, base, [p]),1) for p in range(1,7)]}")
        # by domain
        print("   by domain blocks/shuffled:", {DOMS[k]: (round(g(rule, base, blk, slice(20*k, 20*k+20)),1), round(g(rule, base, shf, slice(20*k, 20*k+20)),1)) for k in range(4)})
    r7 = [r for r in R if r.startswith("rule 7")][0]; C = d["counts"][r7]
    def skipshare(passes, sel):
        s = sum(C[p][i].get("skipped", 0) for p in passes for i in sel(p)); n = sum(C[p][i].get("rounds", 0) for p in passes for i in sel(p))
        return round(100 * s / max(n, 1))
    print("   rule 7 skipped rounds % by domain, blocks:", {DOMS[k]: skipshare(blk, lambda p, k=k: range(20*k, 20*k+20)) for k in range(4)}, " shuffled:", {DOMS[k]: skipshare(shf, lambda p, k=k: range(20*k, 20*k+20)) for k in range(4)})
    # position within a domain block (order of presentation), block passes only: first 5 prompts vs last 15
    O = d["orders"]
    def pos_sel(p, lo, hi):
        return [i for j, i in enumerate(O[p]) if lo <= j % 20 < hi]
    print("   block passes, rule 7 vs comparator: first 3 prompts after a domain change", round(g(r7, base, blk[:1], pos_sel(blk[0], 0, 3)), 1) if False else [round(np.mean([100*((T[base][p][pos_sel(p,a,b)].sum()/L[base][p][pos_sel(p,a,b)].sum())/(T[r7][p][pos_sel(p,a,b)].sum()/L[r7][p][pos_sel(p,a,b)].sum())-1) for p in blk]),1) for a, b in ((0,3),(3,10),(10,20))], "(positions 0-2, 3-9, 10-19)")
    print("   output same as plain %:", {r: round(100*np.mean([d['hashes'][r][p][i]==d['hashes']['plain'][p][i] for p in range(1,7) for i in range(80)])) for r in R if r!='plain'}, " rule 7 tokens blocks/shuffled:", int(L[r7][blk].sum()), int(L[r7][shf].sum()), "plain:", int(L['plain'][blk].sum()), int(L['plain'][shf].sum()))
    print("   plain sec/token by pass:", [round(1000*T['plain'][p].sum()/L['plain'][p].sum(),2) for p in range(1,7)], "load", [round(x) for x in d["load"]])
