"""Exploratory timings after the freeze, outside the frozen source hash.

skip: splits rule 7's loss to plain into skip-path overhead and exploration, by timing it at several exploration rates and a rule that always skips
hf: splits the gain of hf refit kept across requests into the code path, the carried threshold and the carried history
blocks: times rule 7 against the offline choices on a drifting stream (one domain after another) and on shuffled streams in the same job
pairs: repeats blocks on prompts never timed before, as 6 randomised block/shuffled pairs, with a per-domain choice made on development prompts as a further baseline
ctx: pairs plus rule 7 with one learner per domain, to test whether the block-stream gain is a domain-specific estimate
order: ctx with both passes of a pair matched: the same prompt sequence within each domain and the same exploration seeds, with a seed of its own per domain learner
"""

import argparse
import hashlib
import json
import os
import random
import socket
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from transformers.generation.candidate_generator import AssistedCandidateGenerator

from llm_serving_engine.analysis import orders
from llm_serving_engine.cost import fit
from llm_serving_engine.logs import DRAFTER, align_vocab, encode, load
from llm_serving_engine.policies import CostAware, HFRefit
from llm_serving_engine.summary import clean_rows
from llm_serving_engine.replay import StaticThreshold
from llm_serving_engine.wallclock import run, tune


class AlwaysSkip:
    """Every round is a skipped round, so its time against plain is the overhead of the skip path alone."""

    def skip(self):
        return True

    def stop(self, confs):
        return True

    def update(self, log, start, confs, accepted):
        pass


@contextmanager
def stock_state(state):
    """Stock hf refit that starts a call from `state`: the threshold the last call ended with and, if present, its samples.

    Carrying only the threshold is what the saved upstream fix does; carrying the samples too is what HFRefit kept across requests does.
    """
    init, update = AssistedCandidateGenerator.__init__, AssistedCandidateGenerator.update_candidate_strategy

    def patched_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if "probs" in state:
            self.probs, self.matches = state["probs"], state["matches"]

    def patched_update(self, input_ids, scores, num_matches):
        update(self, input_ids, scores, num_matches)
        state["threshold"] = float(self.assistant_generation_config.assistant_confidence_threshold)

    AssistedCandidateGenerator.__init__, AssistedCandidateGenerator.update_candidate_strategy = patched_init, patched_update
    try:
        yield
    finally:
        AssistedCandidateGenerator.__init__, AssistedCandidateGenerator.update_candidate_strategy = init, update


# passes after the warm-up: a block pass visits the 4 domains in the given order, None is a shuffled pass.
# each domain order is used once, and blocks come first, last and first within the 3 pairs, so node drift does not favour one stream type
STREAMS = [None, (0, 1, 2, 3), None, None, (2, 0, 3, 1), (3, 2, 1, 0), None]


def paired_streams(seed):
    """Warm-up, then 6 pairs of one block pass and one shuffled pass, so stream types are compared within a pair.

    Which type comes first is drawn at random, 3 pairs each way; the 6 domain orders put every domain in every position.
    """
    rng = random.Random(seed)
    domain_orders = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2), (3, 2, 1, 0), (1, 0, 3, 2)]
    block_first = [True] * 3 + [False] * 3
    rng.shuffle(domain_orders)
    rng.shuffle(block_first)
    return [None] + [s for d, first in zip(domain_orders, block_first) for s in ((d, None) if first else (None, d))]


def block_order(n, domains, seed):
    """Prompts are stored grouped by domain; visit the domains in the given order, each domain's prompts shuffled."""
    rng = random.Random(seed)
    groups = [list(range(b * n // 4, (b + 1) * n // 4)) for b in domains]
    for g in groups:
        rng.shuffle(g)
    return [i for g in groups for i in g]


def matched_orders(n, plan, seed):
    """Pass orders for a warm-up and block/shuffled pairs where a pair differs only in how the domains are interleaved.

    Each pair draws one sequence per domain. Its block pass visits the domains one after another, its shuffled pass
    interleaves the same 4 sequences uniformly at random, so no learner sees a domain's prompts in a different order.
    """
    rng = random.Random(seed)
    out = [rng.sample(range(n), n)]
    for pair in zip(plan[1::2], plan[2::2]):
        groups = [rng.sample(range(b * n // 4, (b + 1) * n // 4), n // 4) for b in range(4)]
        for domains in pair:
            if domains is None:
                slots = [b for b in range(4) for _ in range(n // 4)]
                rng.shuffle(slots)
                queues = [iter(g) for g in groups]
                out.append([next(queues[b]) for b in slots])
            else:
                out.append([i for b in domains for i in groups[b]])
    return out


def rules(mode, cost, best_t=None, seed=0, route=None, now=None):
    """One pass's rules: name -> function returning the keyword arguments of `run` for the next prompt.

    `route` maps a domain to plain or a threshold, chosen on development prompts; `now` holds the domain of the prompt being timed.
    """
    if mode == "hf":
        carried, history, kept = dict(threshold=0.4), dict(threshold=0.4, probs=[], matches=[]), HFRefit()
        return {
            "stock reset": lambda: dict(threshold=0.4),
            "stock, threshold carried": lambda: dict(threshold=carried["threshold"], state=carried),
            "stock, threshold and samples carried": lambda: dict(threshold=history["threshold"], state=history),
            "hook reset": lambda: dict(rule=HFRefit()),
            "hook kept": lambda: dict(rule=kept),
        }
    c, p_ratio = cost["per_draft"] / cost["per_round"], cost["plain_per_token"] / cost["per_round"]
    if mode == "blocks":
        skip, no_skip = CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02), CostAware(c, full_info=False)
        return {"plain": lambda: dict(cap=0), "threshold": lambda: dict(rule=StaticThreshold(best_t)),
                "rule 7": lambda: dict(rule=skip), "cost-aware": lambda: dict(rule=no_skip)}
    if mode in ("pairs", "ctx", "order"):
        # a new exploration seed per pass, so the 6 pairs are not 6 copies of one random sequence
        skip = CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02, seed=seed)
        static = lambda choice: dict(cap=0) if choice == "plain" else dict(rule=StaticThreshold(choice))
        out = {"plain": lambda: dict(cap=0), "threshold": lambda: dict(rule=StaticThreshold(best_t)),
               "rule 7": lambda: dict(rule=skip), "router": lambda: static(route[now["domain"]])}
        if mode == "ctx":
            per_domain = defaultdict(lambda: CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02, seed=seed))
            out["rule 7 per domain"] = lambda: dict(rule=per_domain[now["domain"]])
        if mode == "order":
            # every domain learner explores on its own random sequence, not on a copy of one
            separate = {d: CostAware(c, full_info=False, plain_ratio=p_ratio, explore=0.02, seed=1000 * (seed + 1) + k) for k, d in enumerate(sorted(route))}
            out["rule 7 per domain"] = lambda: dict(rule=separate[now["domain"]])
        return out
    live = {e: CostAware(c, full_info=False, plain_ratio=p_ratio, explore=e) for e in (0.02, 0.005, 0.0)}
    out = {"plain": lambda: dict(cap=0), "always skip": lambda: dict(rule=AlwaysSkip())}
    out.update({f"rule 7 explore={e}": (lambda r=r: dict(rule=r)) for e, r in live.items()})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["skip", "hf", "blocks", "pairs", "ctx", "order"])
    parser.add_argument("--target", required=True)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--cost", help="this node's cost file, needed for skip and blocks")
    parser.add_argument("--tune-logs", help="development logs for the threshold, needed for blocks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--every", type=int, default=2)
    parser.add_argument("--offset", type=int, default=0, help="1 takes the test prompts the earlier runs did not time")
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()

    logs = [torch.load(p, weights_only=True) for p in sorted(Path(args.logs).glob("*.pt"))][args.offset :: args.every]
    cost = fit(clean_rows(json.load(open(args.cost))["rows"])) if args.mode != "hf" else None
    best_t = tuned = route = None
    now, streams_plan = {}, STREAMS
    if args.mode in ("blocks", "pairs", "ctx", "order"):
        dev = [torch.load(p, weights_only=True) for p in sorted(Path(args.tune_logs).glob("*.pt"))]
        assert len(dev) == 48, f"expected the 48 development logs in {args.tune_logs}, found {len(dev)}"
        _, best_t, tuned = tune(dev, cost, 256)
    if args.mode in ("pairs", "ctx", "order"):
        streams_plan = paired_streams(0)
        dev_domain = {p: d for d, ps in json.load(open("prompts/gate.json")).items() for p in ps}
        route = {}
        for d in sorted(set(dev_domain.values())):
            group = [log for log in dev if dev_domain[log["prompt"]] == d]
            assert len(group) == 12, f"expected 12 development prompts in {d}, found {len(group)}"
            _, t, choice = tune(group, cost, 256)
            route[d] = "plain" if choice == "plain" else t
        print("tuned", tuned, "best_t", best_t, "route", route, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target, drafter = load(args.target, "cuda", torch.bfloat16), load(DRAFTER, "cuda", torch.bfloat16)
    align_vocab(target, drafter, args.target, DRAFTER)

    def timed(ids, state=None, **cfg):
        if state is None:
            return run(target, drafter, ids, 256, "cuda", **cfg)
        with stock_state(state):
            return run(target, drafter, ids, 256, "cuda", **cfg)

    warm = encode(tokenizer, logs[0]["prompt"], "cuda")
    blocked = args.mode in ("blocks", "pairs", "ctx", "order")
    if blocked:
        domain = {p: d for d, ps in json.load(open("prompts/test.json")).items() for p in ps}
        labels = [domain[log["prompt"]] for log in logs]
    now["domain"] = labels[0] if blocked else None
    for make in rules(args.mode, cost, best_t, route=route, now=now).values():
        timed(warm, **make())
    names = list(rules(args.mode, cost, best_t, route=route, now=now))
    n_pass = len(streams_plan) if blocked else args.passes
    seconds = {n: np.zeros((n_pass, len(logs))) for n in names}
    lengths = {n: np.zeros((n_pass, len(logs)), dtype=int) for n in names}
    hashes = {n: [[""] * len(logs) for _ in range(n_pass)] for n in names}
    counts = {n: [[{}] * len(logs) for _ in range(n_pass)] for n in names}
    pass_orders = orders(len(logs), args.passes)
    streams = ["shuffled"] * args.passes
    if blocked:
        assert all(len(set(labels[b * len(logs) // 4 : (b + 1) * len(logs) // 4])) == 1 for b in range(4)) and len(set(labels)) == 4, "prompts are not 4 equal domain groups"
        streams = ["shuffled" if d is None else "blocks " + " ".join(labels[b * len(logs) // 4] for b in d) for d in streams_plan]
        pass_orders = [orders(len(logs), k + 1)[k] if d is None else block_order(len(logs), d, k) for k, d in enumerate(streams_plan)]
        if args.mode == "order":
            assert len(logs) == 80, f"the order experiment uses 80 prompts, found {len(logs)}"
            pass_orders = matched_orders(len(logs), streams_plan, 0)
    # other users' cpu jobs share these nodes, and eager decoding at batch 1 waits on the cpu, so record the host's load per pass
    host_load = []
    for p, order in enumerate(pass_orders):
        host_load.append(os.getloadavg()[0])
        # in mode order both passes of a pair share their seeds: passes 1-2 are pair 1, 3-4 pair 2
        makers = rules(args.mode, cost, best_t, seed=(p + 1) // 2 if args.mode == "order" else p, route=route, now=now)
        for j, i in enumerate(order):
            now["domain"] = labels[i] if blocked else None
            ids = encode(tokenizer, logs[i]["prompt"], "cuda")
            shuffled = list(names)
            random.Random(1000 * p + j).shuffle(shuffled)
            for n in shuffled:
                text, dt, count = timed(ids, **makers[n]())
                seconds[n][p, i], lengths[n][p, i], counts[n][p][i] = dt, len(text), count
                hashes[n][p][i] = hashlib.sha256(text.numpy().tobytes()).hexdigest()[:16]
        print(f"pass {p + 1}", {n: round(lengths[n][p].sum() / seconds[n][p].sum(), 2) for n in names}, flush=True)
        # written after every pass and swapped in whole, so a job preempted at any point keeps its finished passes; later passes are zeros until passes_done reaches them
        with open(args.out + ".tmp", "w") as f:
            json.dump(dict(mode=args.mode, target=args.target, host=socket.gethostname(), gpu=torch.cuda.get_device_name(), orders=pass_orders, load=host_load, cpus=os.cpu_count(), streams=streams, best_t=best_t, tuned=tuned, route=route, offset=args.offset, passes_done=p + 1,
                           cost=cost, raw={n: v.tolist() for n, v in seconds.items()}, lengths={n: v.tolist() for n, v in lengths.items()},
                           hashes=hashes, counts=counts), f, indent=1)
        os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
