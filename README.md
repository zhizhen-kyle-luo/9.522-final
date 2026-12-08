# Cost-Aware Draft-Length Control for Speculative Decoding

Speculative decoding speeds up LLM inference by letting a small model draft tokens for a large model to verify. How many tokens to draft is a key setting. Hugging Face Transformers adapts it online from the drafter's confidence. This project studies when also accounting for the cost of drafting helps, comparing Transformers' adaptive rule, tuned fixed thresholds and a cost-aware bandit-style rule across 5 GPU types (A100, H100, H200, L40S, B300) and target models from 1.5B to 32B, with pre-registered hypotheses and paired bootstrap intervals.

Status: ongoing (MIT 9.522 final project, December 2026). Related upstream issue: huggingface/transformers#51785.
