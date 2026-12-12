# The Effect of Request Order on Online Draft Length Control in Speculative Decoding

This MIT 9.522 final project asks whether the order in which requests arrive decides if an online rule for the draft length in speculative decoding is faster than a fixed setting tuned once per GPU and model. With Hugging Face Transformers, greedy decoding and batch size 1, we served the same prompts in shuffled order and grouped by domain on 6 pairs of GPU and target model. On 3 of the 6 pairs, the online rule was faster than the tuned setting in grouped order and slower in shuffled order. The paper is in [paper.pdf](paper.pdf).

## Repository structure

- `src/llm_serving_engine/` holds the replay and timing code: acceptance logs (`logs.py`), exact replay of stopping rules (`replay.py`), the rules compared (`policies.py`), the cost model (`cost.py`), timing inside Transformers (`hf_rule.py`, `wallclock.py`) and the comparisons (`analysis.py`, `confirm.py`, `summary.py`, `gate.py`).
- `experiments/followup.py` runs the timings after the main comparison, including the grouped and shuffled passes.
- `scripts/` holds the analysis behind the paper's tables (`report_tables.py`, `pairs_analyze.py`, `followup_analyze.py`), the prompt builder and independent rechecks.
- `prompts/` holds the 48 development prompts (`gate.json`) and the 160 test prompts (`test.json`), 12 and 40 per domain.
- `cluster/` holds the Slurm job scripts used on the GPU cluster.
- `tests/` checks that replay reproduces Transformers assisted generation round by round.
- `docs/research/` holds planning and review notes for the experiments.

Raw logs and timings are not included in the repository.

## Hugging Face Transformers

While studying the default draft length rule of assisted generation, we found a regression in Transformers 5.0.0 that stops the adjusted `assistant_confidence_threshold` from persisting across `generate()` calls and reported it in [huggingface/transformers#51785](https://github.com/huggingface/transformers/issues/51785).
