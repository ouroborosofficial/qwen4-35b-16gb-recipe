# KV format comparison — excerpted from the hill-climb experiment series (2026-12-19)

Same-harness, same-session measurement rows from the drafter experiment series (all rows with
the MTP drafter, agentic workload fixture, production sampling). Source: internal experiment log
RESULTS.md round 1. Note: round 2 later reverted the pure-MTP drafter choice as fixture-specific —
that does not affect the KV-format comparison, which is internally controlled within the series.

| config | coding tok/s | agentic tok/s |
|---|---:|---:|
| drafter mtp, kv nvfp4 | 358.1 | 357.6 |
| drafter mtp, kv int8 | 291.9 | 283.7 |

int8 KV measured SLOWER than nvfp4 on this engine/card — the nvfp4 attention kernels are faster,
not just smaller. This is the basis for the recipe's "do not upgrade to int8" guidance.
