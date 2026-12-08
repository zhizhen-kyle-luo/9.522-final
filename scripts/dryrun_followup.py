"""Dry run of experiments/followup.py: real logs, cost file and tuning, with the models and the timed call stubbed.

usage: PYTHONPATH=src:experiments .venv/bin/python scripts/dryrun_followup.py
"""
import json, sys, random, tempfile
import torch
import followup

class Tok: pass
followup.AutoTokenizer.from_pretrained = staticmethod(lambda name: Tok())
followup.load = lambda *a, **k: object()
followup.align_vocab = lambda *a, **k: None
followup.encode = lambda tok, prompt, device: prompt
calls = []
def run(target, drafter, ids, max_new, device, cap=20, threshold=0.0, rule=None):
    calls.append((cap, type(rule).__name__ if rule is not None else None, getattr(rule, "threshold", None)))
    n = random.randint(5, 20)
    return torch.arange(n), 0.01 * n, dict(rounds=n, drafted=n, skipped=0)
followup.run = run
torch.cuda.get_device_name = lambda *a: "stub gpu"
T = "Qwen/Qwen2.5-3B-Instruct"; N = "Qwen2.5-3B-Instruct"
for mode in ("skip", "hf", "blocks", "pairs", "ctx"):
    calls.clear()
    out = tempfile.mktemp(suffix=".json")
    sys.argv = ["followup.py", "--mode", mode, "--target", T, "--logs", f"data/cluster/logs_test/{N}", "--cost", f"data/followup/cost_l40s_{N}.json",
                "--tune-logs", f"data/cluster/logs/{N}", "--offset", "1" if mode in ("pairs", "ctx") else "0", "--out", out]
    followup.main()
    d = json.load(open(out))
    n_pass = len(next(iter(d["raw"].values())))
    assert d["passes_done"] == n_pass and all(len(v[0]) == 80 for v in d["raw"].values())
    assert all(min(min(row) for row in v) > 0 for v in d["raw"].values()), "a prompt was never timed"
    print(f"OK {mode}: rules {list(d['raw'])}, passes {n_pass}, offset {d['offset']}, tuned {d['tuned']}, best_t {d['best_t']}, route {d['route']}")
    if mode == "pairs":
        s = d["streams"]; print("   streams:", s)
        assert s[0] == "shuffled" and len(s) == 13 and sum(x != "shuffled" for x in s[1:]) == 6
        pairs = [(s[i], s[i + 1]) for i in range(1, 13, 2)]
        assert all((a == "shuffled") != (b == "shuffled") for a, b in pairs), "a pair is not one block and one shuffled pass"
        print("   block first in pairs:", [a != "shuffled" for a, b in pairs])
        # prompts differ from the ones already timed, and every pass covers all 80 once
        even = sorted(__import__("pathlib").Path(f"data/cluster/logs_test/{N}").glob("*.pt"))[::2]
        timed_before = {torch.load(p, weights_only=True)["prompt"] for p in even}
        odd = sorted(__import__("pathlib").Path(f"data/cluster/logs_test/{N}").glob("*.pt"))[1::2]
        mine = [torch.load(p, weights_only=True)["prompt"] for p in odd]
        assert not timed_before & set(mine) and len(set(mine)) == 80
        assert all(sorted(o) == list(range(80)) for o in d["orders"])
        dom = {p: k for k, ps in json.load(open("prompts/test.json")).items() for p in ps}
        labels = [dom[p] for p in mine]
        for o, name in zip(d["orders"], s):
            if name != "shuffled":
                seq = [labels[i] for i in o]; assert [seq[20 * k] for k in range(4)] == name.split()[1:] and all(len(set(seq[20 * k:20 * k + 20])) == 1 for k in range(4))
        # the router called plain (cap 0) or a threshold rule by the prompt's domain
        print("   router call kinds seen:", sorted({c for c in calls}, key=str)[:8])
print("all modes ran")
