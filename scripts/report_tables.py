# tables for the research report from the wall-clock, follow-up and replay files; prints them
import glob, json, os
import numpy as np

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
DOMS = ["code", "math", "chat", "creative"]
N, Q = 80, 20
out = []
emit = out.append
load = lambda f: json.load(open(f))
stem = lambda f: os.path.basename(f).split("_", 1)[1][:-5]
size = lambda s: float(s.split("-")[1][:-1])


def weights(doms=range(4), n_boot=4000, seed=0):
    """Row 0 is the original sample restricted to `doms`; other rows count how often each prompt is drawn when resampling within domain"""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot + 1, N))
    for k in doms:
        W[0, k * Q:(k + 1) * Q] = 1
        draws = rng.integers(k * Q, (k + 1) * Q, (n_boot, Q))
        np.add.at(W, (np.arange(1, n_boot + 1)[:, None], draws), 1)
    return W


W_ALL = weights()


def gain(d, a, b, passes, W=W_ALL, mask=None):
    """Gain of rule a over rule b, pooling seconds and tokens over the passes and the (weighted, masked) prompts, per weight row"""
    m = np.ones((len(d["raw"][a]), N)) if mask is None else mask
    tot = lambda key, r: W @ (np.array(d[key][r], float)[passes] * m[passes]).sum(0)
    return (tot("raw", b) / tot("lengths", b)) / (tot("raw", a) / tot("lengths", a)) - 1


def ci(v):
    lo, hi = np.percentile(v[1:], [5, 95])
    return f"{100 * v[0]:+6.1f} [{100 * lo:+6.1f},{100 * hi:+6.1f}]"


def offline(d, tuned):
    return "plain" if tuned == "plain" else next(r for r in d["raw"] if r.startswith("threshold"))


# wall-clock files: rule names
REG = sorted(glob.glob("data/test_wallclock/wallclock_*.json"))
EXT = sorted(glob.glob("data/test_wallclock_extra/wallclock_*.json"))
WC = {stem(f): load(f) for f in REG + EXT}
CONF = load("data/confirm/test_wallclock.json")["setups"] | load("data/test_wallclock_extra/confirm.json")["setups"]
TUNED = load("data/confirm/test_wallclock.json")["tuned"] | load("data/test_wallclock_extra/confirm.json")["tuned"]
HFD, HFK, R7, CA = "hf refit", "hf refit, persistent", "cost-aware + skip", "cost-aware"
thr = lambda d: next(r for r in d["raw"] if r.startswith("threshold"))
emit("rule mapping (wall-clock files): plain = 'plain'; HF default (reset) = 'hf refit'; HF kept (persistent) = 'hf refit, persistent';")
emit("  rule 7 (cost-aware + skip, persistent) = 'cost-aware + skip'; cost-aware without skip = 'cost-aware'; tuned threshold = 'threshold <best_t>'")
emit("  confirm json names: skip persistent = rule 7, hf reset = HF default, hf persistent = HF kept, cost-aware persistent = cost-aware,")
emit("  best threshold = tuned threshold, tuned threshold or plain = offline choice")
emit("follow-up files: blocks/pairs 'rule 7', 'threshold' (stateless tuned threshold), 'cost-aware', 'router'; skip 'rule 7 explore=0.02';")
emit("  hf 'stock reset', 'stock, threshold and samples carried' (= samples carried), 'hook reset', 'hook kept'")
emit("kept passes: 1-2 wall-clock/skip/hf, 1-6 blocks, 1-12 pairs; gains in %, differences in points; [5th, 95th] of 4000 within-domain resamples, seed 0")
warn = []


def check(setup, key, mine):
    c = CONF.get(setup, {}).get("comparisons", {}).get(key)
    if c and abs(100 * (mine - c["point"])) > 0.15:
        warn.append(f"WARNING {setup} '{key}': mine {100 * mine:+.2f} vs confirm {100 * c['point']:+.2f}")

# T1
COMPS = [("HF default vs plain", HFD, "plain", "hf reset vs plain"), ("rule 7 vs plain", R7, "plain", "skip persistent vs plain"),
         ("rule 7 vs HF default", R7, HFD, "skip persistent vs hf reset"), ("HF kept vs HF default", HFK, HFD, "hf persistent vs hf reset"),
         ("rule 7 vs cost-aware", R7, CA, "skip persistent vs cost-aware persistent"), ("threshold vs plain", "thr", "plain", "best threshold vs plain"),
         ("threshold vs HF kept", "thr", HFK, None)]
emit("\nT1. wall-clock, all 16 setups (passes 1-2); class = speculation_pays from the confirm json")
emit(f"{'setup':30s} {'size':>5s} {'class':>6s} " + " ".join(f"{c[0]:>23s}" for c in COMPS))
for s, d in WC.items():
    cls = CONF.get(s, {}).get("speculation_pays")
    cells = []
    for _, a, b, key in COMPS:
        a, b = (thr(d) if x == "thr" else x for x in (a, b))
        v = gain(d, a, b, [1, 2])
        cells.append(f"{ci(v):>23s}")
        if key:
            check(s, key, v[0])
    tag = "reg" if f"data/test_wallclock/wallclock_{s}.json" in REG else "extra"
    emit(f"{s + ' (' + tag + ')':30s} {size(s):5.1f} {'n/a' if cls is None else str(cls):>6s} " + " ".join(cells))
for label, passes in (("passes 1-2", [1, 2]), ("passes 0-2", [0, 1, 2])):
    slow = {s: gain(d, HFD, "plain", passes, W_ALL[:1])[0] < 0 for s, d in WC.items()}
    small = [v for s, v in slow.items() if size(s) <= 7]
    big = [v for s, v in slow.items() if size(s) >= 14]
    emit(f"HF default slower than plain ({label}): 1.5B-7B {sum(small)}/{len(small)}, 14B-32B {sum(big)}/{len(big)}")

# T2
emit("\nT2. registered setups by domain pair (passes 1-2), resampling within the pair")
PAIRS = {"code+math": [0, 1], "chat+creative": [2, 3]}
T2 = [("HF default vs plain", HFD, "plain"), ("rule 7 vs plain", R7, "plain"), ("HF kept vs HF default", HFK, HFD),
      ("rule 7 vs cost-aware", R7, CA), ("threshold vs plain", "thr", "plain")]
emit(f"{'setup':28s} {'pair':14s} " + " ".join(f"{c[0]:>23s}" for c in T2))
for f in REG:
    s, d = stem(f), WC[stem(f)]
    for pname, doms in PAIRS.items():
        W = weights(doms)
        emit(f"{s:28s} {pname:14s} " + " ".join(f"{ci(gain(d, thr(d) if a == 'thr' else a, b, [1, 2], W)):>23s}" for _, a, b in T2))

# T3
emit("\nT3. plain ms per token by pass")
emit(f"{'setup':28s} {'pass 0':>7s} {'pass 1':>7s} {'pass 2':>7s}  host")
for s, d in WC.items():
    ms = [1000 * np.sum(d["raw"]["plain"][p]) / np.sum(d["lengths"]["plain"][p]) for p in range(3)]
    emit(f"{s:28s} " + " ".join(f"{m:7.2f}" for m in ms) + f"  {d.get('host', 'not recorded')}")

# T4
emit("\nT4. one-sided 95% lower bound (5th percentile, 10000 resamples) under seeds 0-29")
for s, comp, margin in (("h200_Qwen2.5-14B-Instruct", "offline", -0.03), ("b300_Qwen2.5-1.5B-Instruct", "plain", -0.06)):
    d = WC[s]
    b = offline(d, TUNED[s]) if comp == "offline" else "plain"
    lbs = [np.percentile(gain(d, R7, b, [1, 2], weights(n_boot=10000, seed=k))[1:], 5) for k in range(30)]
    point = gain(d, R7, b, [1, 2], W_ALL[:1])[0]
    check(s, "skip persistent vs tuned threshold or plain" if comp == "offline" else "skip persistent vs plain", point)
    emit(f"{s:28s} rule 7 vs {comp} ({b}): point {100 * point:+.2f}, lower bound min {100 * min(lbs):+.2f} max {100 * max(lbs):+.2f},"
         f" below margin {100 * margin:+.0f}%: {sum(x < margin for x in lbs)}/30")

# T5
emit("\nT5. skip follow-up: 'rule 7 explore=0.02' vs plain")
for s in ("b300_Qwen2.5-1.5B-Instruct", "a100_Qwen2.5-1.5B-Instruct", "b300_Qwen2.5-7B-Instruct"):
    d = load(f"data/followup/skip_{s}.json")
    v = gain(d, "rule 7 explore=0.02", "plain", [1, 2])
    per = [100 * gain(d, "rule 7 explore=0.02", "plain", [p], W_ALL[:1])[0] for p in (1, 2)]
    emit(f"{s:28s} point {100 * v[0]:+.2f}, one-sided 95% lower {100 * np.percentile(v[1:], 5):+.2f}, pass 1 {per[0]:+.2f}, pass 2 {per[1]:+.2f}")

# T6
STREAMS = sorted(glob.glob("data/followup/blocks_*.json")) + ["data/followup/pairs_l40s_Qwen2.5-3B-Instruct.json"]
CONTROL = "data/followup/blocks_l40s_Qwen2.5-14B-Instruct.json"
STREAMS = [f for f in STREAMS if f != CONTROL] + [CONTROL]
name = lambda f: os.path.basename(f)[:-5] + (" (control)" if f == CONTROL else "")


def kept_passes(d):
    last = d.get("passes_done", len(d["streams"]))
    return [p for p in range(1, last) if d["streams"][p] != "shuffled"], [p for p in range(1, last) if d["streams"][p] == "shuffled"]


emit("\nT6. block-pass gain minus shuffled-pass gain (points)")
for f in STREAMS:
    d = load(f)
    blk, shf = kept_passes(d)
    b0 = offline(d, d["tuned"])
    rows = [(r, "plain") for r in d["raw"] if r != "plain"] + [("rule 7", b0)]
    emit(f"{name(f)}  blocks {blk} shuffled {shf} offline choice '{b0}'")
    for a, b in rows:
        emit(f"  {a:10s} vs {b:9s}: block {ci(gain(d, a, b, blk))}  shuffled {ci(gain(d, a, b, shf))}  diff {ci(gain(d, a, b, blk) - gain(d, a, b, shf))}")
d = load(STREAMS[-2])
blk, shf = kept_passes(d)
emit(f"{name(STREAMS[-2])} rule 7 vs plain diff (offline choice '{d['tuned']}'), resampling within the listed domains")
for label, doms in [(x, [k]) for k, x in enumerate(DOMS)] + [("without math", [0, 2, 3])]:
    W = weights(doms)
    emit(f"  {label:13s}: {ci(gain(d, 'rule 7', 'plain', blk, W) - gain(d, 'rule 7', 'plain', shf, W))}")

# T7
emit("\nT7. shuffled kept passes: gain over plain when the previous request had the same / a different domain")
for f in STREAMS:
    d = load(f)
    _, shf = kept_passes(d)
    same, diff = np.zeros((len(d["raw"]["plain"]), N)), np.zeros((len(d["raw"]["plain"]), N))
    for p in shf:
        o = d["orders"][p]
        for prev, cur in zip(o, o[1:]):
            (same if prev // Q == cur // Q else diff)[p, cur] = 1
    emit(f"{name(f)}  cells same {int(same.sum())} different {int(diff.sum())}")
    for a in ("rule 7", "threshold"):
        gs, gd = gain(d, a, "plain", shf, mask=same), gain(d, a, "plain", shf, mask=diff)
        emit(f"  {a:9s} vs plain: same {ci(gs)}  different {ci(gd)}  same minus different {ci(gs - gd)}")

# T8
emit("\nT8. HF follow-up (passes 1-2): samples carried = 'stock, threshold and samples carried'")
SC = "stock, threshold and samples carried"
for f in sorted(glob.glob("data/followup/hf_*.json")):
    d = load(f)
    emit(os.path.basename(f)[:-5])
    for pname, doms in PAIRS.items():
        drafted = {r: sum(d["counts"][r][p][i]["drafted"] for p in (1, 2) for k in doms for i in range(k * Q, (k + 1) * Q)) for r in ("hook kept", "hook reset")}
        emit(f"  {pname:14s} samples carried vs stock reset {ci(gain(d, SC, 'stock reset', [1, 2], weights(doms)))};"
             f" drafted tokens hook kept {drafted['hook kept']} hook reset {drafted['hook reset']} (kept/reset {drafted['hook kept'] / drafted['hook reset']:.3f})")
    if "orders" in d:
        pos = lambda lo, hi: np.array([np.isin(np.arange(N), o[lo:hi]) for o in d["orders"]], float)
        g1, g2 = gain(d, SC, "stock reset", [1, 2], mask=pos(0, 20)), gain(d, SC, "stock reset", [1, 2], mask=pos(N - 20, N))
        emit(f"  first 20 requests {ci(g1)}  last 20 {ci(g2)}  last minus first {ci(g2 - g1)}")
    else:
        emit("  first/last 20: unavailable (no orders)")

# T9
emit("\nT9. replay (data/confirm/test.json), rule 7 = 'skip persistent': range of point estimates over setups (%)")
R = load("data/confirm/test.json")["setups"]
rates = lambda r: {k: v for k, v in r["rates"].items() if k == "plain" or k.startswith("t=")}
T9 = {"(a) best fixed threshold-or-plain in hindsight": lambda r: r["rates"]["skip persistent"] / max(rates(r).values()) - 1,
      "(b) per-domain hindsight best": lambda r: r["comparisons"]["skip persistent vs best threshold or plain per domain"]["point"],
      "(c) UCB": lambda r: r["comparisons"]["skip persistent vs ucb"]["point"]}
emit("(a) is not a stored comparison; it is derived from the stored point rates (no bound); (b) and (c) are stored comparisons")
for label, f in T9.items():
    for grp, flag in (("speculation pays", True), ("plain wins", False)):
        v = [100 * f(r) for r in R.values() if r["speculation_pays"] == flag]
        emit(f"  {label:48s} {grp:17s} n={len(v):2d} min {min(v):+.1f} max {max(v):+.1f}")
pw = [r for r in R.values() if not r["speculation_pays"]]
emit(f"plain-wins setups where UCB beats rule 7 (point of 'skip persistent vs ucb' < 0): {sum(r['comparisons']['skip persistent vs ucb']['point'] < 0 for r in pw)}/{len(pw)}")

emit("\n" + ("\n".join(warn) if warn else "no point estimate differs from the confirm json by more than 0.15 points"))
print("\n".join(out))
