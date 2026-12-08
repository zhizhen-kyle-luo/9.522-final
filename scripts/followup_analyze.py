import json, sys
import numpy as np
from pathlib import Path

DOM = np.repeat(np.arange(4), 20)  # code, math, chat, creative; asserted contiguous in followup.py
rng = np.random.default_rng(0)
IDX = np.concatenate([np.arange(80)[None], np.concatenate([rng.choice(np.flatnonzero(DOM == d), (10000, 20)) for d in range(4)], axis=1)])


def tpt(d, rule, passes):
    t = np.array(d["raw"][rule])[passes].mean(0)
    n = np.array(d["lengths"][rule])[passes].mean(0)
    return t, n


def gain(d, a, b, passes, a_passes=None):
    """throughput of a over b (time per token of b / time per token of a - 1), bootstrap over prompts within domain"""
    ta, na = tpt(d, a, a_passes if a_passes is not None else passes)
    tb, nb = tpt(d, b, passes)
    g = (tb[IDX].sum(1) / nb[IDX].sum(1)) / (ta[IDX].sum(1) / na[IDX].sum(1)) - 1
    return 100 * g[0], 100 * np.percentile(g[1:], 5), 100 * np.percentile(g[1:], 95)


def per_pass(d, a, b, passes):
    return [round(100 * ((np.sum(d["raw"][b][p]) / np.sum(d["lengths"][b][p])) / (np.sum(d["raw"][a][p]) / np.sum(d["lengths"][a][p])) - 1), 1) for p in passes]


def ident(d, a, b, passes):
    return np.mean([d["hashes"][a][p][i] == d["hashes"][b][p][i] for p in passes for i in range(80)])


def fmt(x):
    return f"{x[0]:+.1f}% [{x[1]:+.1f}, {x[2]:+.1f}]"


for path in sys.argv[1:]:
    d = json.load(open(path))
    names = list(d["raw"])
    print(f"\n== {Path(path).name}  gpu={d['gpu']} host={d['host']} load={d.get('load')} cpus={d.get('cpus')}")
    if d["mode"] == "blocks":
        streams = d["streams"]
        blk = [i for i, s in enumerate(streams) if s.startswith("blocks")]
        shf = [i for i, s in enumerate(streams) if s == "shuffled" and i > 0]
        print("streams", streams, "best_t", d.get("best_t"), "tuned", d.get("tuned"))
        base = "plain"
        thr = [n for n in names if n.startswith("threshold")][0]
        for r in names:
            if r == base:
                continue
            print(f"{r:28s} vs plain  blocks {fmt(gain(d, r, base, blk))}  shuffled {fmt(gain(d, r, base, shf))}  per pass {per_pass(d, r, base, range(1, 7))}")
        for r in [n for n in names if n not in (base, thr)]:
            for s, ps in (("blocks", blk), ("shuffled", shf)):
                tr = gain(d, r, thr, ps)
                tp = gain(d, r, base, ps)
                print(f"{r:28s} {s:8s} vs threshold {fmt(tr)}  vs faster-of(thr,plain) {min(tr[0], tp[0]):+.1f}% (point)")
            # block minus shuffled, in points, rule vs threshold-or-plain per pass
            pp_t = per_pass(d, r, thr, range(1, 7))
            pp_p = per_pass(d, r, base, range(1, 7))
            print(f"   per pass vs min(thr,plain): {[min(a, b) for a, b in zip(pp_t, pp_p)]}  (streams {[s[:6] for s in streams[1:]]})")
        continue
    kept = [1, 2]
    base = "plain" if "plain" in names else "stock reset"
    for r in names:
        if r == base:
            continue
        print(f"{r:40s} vs {base}: {fmt(gain(d, r, base, kept))}  per pass {per_pass(d, r, base, [0, 1, 2])}  same output {ident(d, r, base, kept):.0%}")
    if d["mode"] == "hf":
        print(f"{'hook kept':40s} vs threshold and samples carried: {fmt(gain(d, 'hook kept', 'stock, threshold and samples carried', kept))}")
        print(f"{'hook reset':40s} vs plain-free check, hook kept vs hook reset: {fmt(gain(d, 'hook kept', 'hook reset', kept))}")
    if d["mode"] == "skip":
        # prompts where rule 7 at explore 0 never drafted, vs always skip
        for r in names:
            c = d["counts"][r]
            nod = [i for i in range(80) if all(c[p][i].get("drafted", 0) == 0 for p in kept)]
            print(f"   {r}: prompts with no drafting in both kept passes {len(nod)}; skipped share {np.mean([c[p][i].get('skipped', 0) / max(c[p][i].get('rounds', 1), 1) for p in kept for i in range(80)]):.0%}")
