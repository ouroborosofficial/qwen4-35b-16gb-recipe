# Provenance notes — figures measured in earlier internal validation rounds

These figures in the README trace to the internal experiment and validation documents
(`D:\qwen-opt\RESULTS.md`, `D:\qwen-opt\QWEN4-16GB-RECIPE.md`, round 1-2 hill-climb and
validation sessions of 2026-12-19), not to the controlled harness logs in this directory.
Excerpted here for traceability.

## Decode-window profile (RESULTS.md round 2, serve --decode-timing --profile)

```
65 windows, avg T 3.00, 2.31 tokens/window, 8.37 ms/window: GPU verify 7.28ms (87%)
host: graph launch 0.011ms, verify host 0.398ms, emit 0.008ms, adapt thread 0.069ms
```

Note the 8.37 ms is per verify WINDOW (~2.31 tokens produced per window on average), not per
token — windows produce multiple tokens because drafting accepts several per verify pass.

## KV bytes per token (internal recipe measurement)

nvfp4 KV: 7.0 KB/token; int8 KV: 11.8 KB/token — measured from the engine's memory accounting
during the config comparison rounds.

## Memory footprint after load (internal recipe, production config)

~15.1 GiB VRAM + ~23 GiB RAM working set, measured on the reference host after load with the
production config (max-context 262144, nvfp4 KV, vision dynamic).

## Hard-coding validation parity (internal validation harness, 73-task corpus)

heretic abliterated pack 57/73, official non-abliterated pack 56/73 — parity evidence in one
harness only, not a general quality ranking. Zero refusals observed in that corpus for the
heretic pack.
