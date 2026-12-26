# Qwen4-35B-A3B at 300-810 tok/s on a single 16 GB GPU

**Download the quant:** [sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt) — 34.4 GB, NVFP4 weights, DFlash2 drafting in-pack, the pack this recipe was measured on. Sibling abliteration variants from the same pipeline — [OpenUncensored](https://huggingface.co/sandpies/Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Basalt) and [Unbound](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt) — are the same architecture in the same format, so every performance number here carries over; only behavior differs. The upstream author's [official non-abliterated conversion](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) measures at parity in the hard-coding harness if you prefer it. Then the config below.

**A production-measured recipe for running Qwen4-35B-A3B with full image and video input on one
16 GB consumer GPU** — upstream [Basalt](https://github.com/jesdga95/basalt), NVIDIA Blackwell,
host RAM as an expert tier. No cloud, no multi-GPU, no quantization beyond what the model ships.

## The numbers

| | measured on the reference host |
|---|---:|
| **decode — conversational** | **370 tok/s** |
| **decode — structured / agentic output** | **810 tok/s** |
| **decode — prose** | 298 tok/s |
| **prefill, warm** | **~19k tok/s** at 16k prompts |
| **context — production** | **262,144 tokens** — decode still 225-268 tok/s at full depth |
| **context — maximum tested** | **~1M** — 979,829 tokens ingested in 78 s, decode 142.9 tok/s e2e (182.6 decode-phase) at depth |
| **concurrency** | **861 tok/s** combined across 8 shallow agents · **460 tok/s** across 4 agents at 64k context each |
| **input modalities** | text + image + video (screen recordings validated) |
| **memory after load** | ~15.1 GiB VRAM + ~23 GiB RAM working set |
| **hardware floor** | 16 GB Blackwell GPU · 32 GB RAM plausibly workable, 48+ recommended · NVMe |

Decode rows are the fixture measurements explained below; every number traces to a raw log in
[`evidence/`](evidence/).

Two measurement methodologies appear throughout, and they answer different questions — both are used
and labeled:

- **`basalt-bench` seeded fixtures** measure decode-phase speed on controlled content distributions.
  They are the right numbers for comparing configurations or hardware. Production fixture results:
  conv 370.1 / struct 809.8 / prose 297.8 tok/s (draft acceptance 60.9 / 93.3 / 50.6%).
- **End-to-end wall-clock** is what a user experiences per request, TTFT and content variance
  included. It is always lower than the fixture number for the same workload.

The standardized community-bench row (fixed int8-KV preset for cross-submitter comparability) is in
[upstream PR #3617](https://github.com/jesdga95/basalt/pull/3617), mirrored in
[`evidence/community-run-rtx5080.json`](evidence/community-run-rtx5080.json). All other raw
measurement logs are in [`evidence/`](evidence/).

Validated 2026-12-20 on: RTX 5080 16 GB (360 W), Ryzen 9 9950X3D,
62 GiB RAM, Windows 11, upstream Basalt v0.10.0-class binary.

## Quickstart

1. **Get upstream Basalt** — release archive or build from source: <https://github.com/jesdga95/basalt>
   (Blackwell GPU, current driver, CUDA runtime per upstream docs; `basalt.exe doctor` checks the machine).
2. **Get the pack** — [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt),
   34.40 GB, SHA-256 `abe9b29fbe07f4d69e0678239bbdd74ed34b48e6bf939c072e7f0351874b5a12`
   (verified against the production copy). The official non-abliterated conversion measures at
   parity in the hard-coding harness (57/73 vs 56/73) if you prefer it.
3. **Copy [`basalt_config.json`](basalt_config.json)** from this repo, fix the model path, serve:

   ```sh
   basalt serve --config basalt_config.json
   ```

4. Wait for load — the engine reported ready in 21 s on the reference host (16 s of weight
   streaming); allow up to a minute for a cold start, then
   `curl http://127.0.0.1:8080/v1/models` — OpenAI- and Anthropic-compatible API.
5. **Video input** needs the FFmpeg *shared* DLLs beside `basalt-vision.exe`
   (avcodec-63, avformat-63, avutil-61, avdevice-63, avfilter-12, swresample-7, swscale-10 —
   from a `ffmpeg-release-full-shared` build; a static ffmpeg does nothing). Restart after installing;
   `/v1/models` must list `video` in `input_modalities`.

## Why it is this fast

Qwen4-35B-A3B activates ~3.5B parameters per token, and the recipe leans into every structural
advantage upstream Basalt already has:

1. **NVFP4 weights end to end** — the card reads half the bytes per parameter of an int8-class quant.
   Decode is weight-read-bound: in the engine's own profile, 87% of each decode verify-window
   (~8.4 ms producing ~2.3 accepted tokens) is pure GPU verification and the entire host pipeline
   is ~0.5 ms of it (evidence/provenance-notes.md), so lighter weights *are* the speed.
2. **Hybrid drafting** — upstream's `dmtp` default: MTP drafts the first token, the in-pack DFlash 2
   section drafts the block behind it. Uniform tool-call-shaped output reaches very high draft
   acceptance (93.3% on the production struct fixture), which is why that workload decodes at ~810.
   The absence of a `drafter` key in the config is deliberate: pure-MTP won an early experiment but
   did not survive production-like sampled fixtures and was reverted.
3. **nvfp4 KV cache** — 7.0 KB/token against int8's 11.8. In a same-harness experiment series an
   int8-KV row measured slower than the nvfp4 row (coding 291.9 vs 358.1, agentic 283.7 vs 357.6
   tok/s, both rows with the MTP drafter — excerpt in `evidence/kv-format-comparison.md`) — the
   nvfp4 kernels are fast, not just small. It is also what makes 262k context
   practical on 16 GB next to vision transients and 8 request slots.
4. **`vision: dynamic`** — the encoder weights wait in RAM between media requests; vision costs no
   persistent VRAM.
5. **RAM and CPU as a tier, not a bottleneck** — experts that do not fit on the card evaluate on the
   host in parallel with GPU compute. This is why the hardware table below lists the CPU and SSD as
   part of the serving system.

## Measured detail: decode shapes, prefill, concurrency, depth

The standardized-bench comparison — production rows vs the fixed int8 preset row:

| measure | production config | standardized bench (int8 preset) |
|---|---:|---:|
| decode, conversational (fixture) | **370.1 tok/s** | 363.3 tok/s |
| decode, structured/JSON (fixture) | **809.8 tok/s** | 846.9 tok/s |
| decode, prose (fixture) | **297.8 tok/s** | 302.0 tok/s |
| prefill, 16k unique prompts | **~18.4-19.0k tok/s warm** (11.6k coldest run) | 13,691 tok/s |
| prefill, 64k | — | 18,332 tok/s |
| concurrency, 8 parallel slots shallow | **861 tok/s aggregate** | — |
| production context | **262,144 tokens** | (bench preset: 66k) |
| modalities | text + image + video | |
| pack | 34.4 GB NVFP4 (heretic abliterated, DFlash2 in-pack) | |
| memory after load | ~15.1 GiB VRAM + ~23 GiB RAM working set | |

Production and bench decode rows overlap within noise — the fixture distributions dominate decode
speed, not the KV format. The bench row's value is cross-hardware comparability, not a ceiling on
what the production config does.

All measurements 2026-12-20 on the reference host; raw logs in `evidence/`. Methodology disclosures
that apply throughout this section: filler content is repetitive technical prose (which inflates
draft acceptance relative to real workloads — treat these as throughput-envelope numbers, not task
quality); per-slot figures are end-to-end wall-clock of the measured request including its TTFT;
generation lengths of 300-400 tokens are short windows and carry scheduling jitter.

**Decode by content shape** (end-to-end wall-clock, single user, fresh logged measurements):

| workload shape | tok/s e2e | notes |
|---|---:|---|
| uniform tool-call-shaped JSON, 3000 tokens | **728 / 788** | near-deterministic content — drafting shines |
| varied-content JSON (city records), 3000 tokens | **361 / 397** | schema predictable, values not |
| cold longform prose, 2000 tokens | **222** (single sample) | TTFT + unpredictable content |

Compare the fixture row (struct 809.8): fixture methodology strips TTFT and controls content, so it
lands above e2e for the same shape. Both are honest; cite fixtures for config comparisons, e2e for
user-facing latency expectations.

**Prefill** — unique cache-defeating 16k prompts, production config: 11,557 tok/s on the coldest
first run, then **18.4-19.0k tok/s warm** across five subsequent runs in two sessions (raw lines in
`evidence/verify-measurements-rtx5080.log`). Ingest at depth: holds ~18-20k tok/s through
527k, decaying gently to ~13.4k as the probe approached 980k — see the depth table.

**Concurrency — cache-warm continuation decode, unique prompt per slot:**

| parallel slots | ~2k ctx/slot | 32k ctx/slot | 64k ctx/slot |
|---:|---:|---:|---:|
| 1 | 321 | 285 | 278 |
| 2 | 467 | 398 | 350 |
| 4 | 629 | 532 | **460** |
| 8 | **861** | 671 | 398 ⚠ |

(aggregates, tok/s; per-slot rates and run detail in `evidence/` — the 32k/64k rungs used a separate
earlier harness run with identical methodology)

The ⚠ row is the honest warning: at 64k×8 the aggregate *drops below the 4-slot number*. 540k
resident tokens of KV occupy memory that would otherwise hold hot experts (the engine's elastic-KV
design trades expert-cache capacity for KV as conversations deepen — see the depth section), and
throughput suffers. The practical shape of the machine: **8 slots fine for shallow work, 4 slots at
deep context** — the sweet spot is depth-dependent, not a single number.

**Single-stream at depth** — one conversation, cache-warm continuation decode:

| context depth | decode tok/s e2e | ingest wall-clock | config |
|---:|---:|---:|---|
| shallow | ~285-321 | — | production |
| 33,801 | 285.5 | 1.8 s | production |
| 67,505 | 277.6 | 3.1 s | production |
| ~258,000 (production cap) | **268 / 249 / 225** (3 consecutive runs) | 12.7 s for 258k tokens | production |
| 526,822 | 221.3 | 29.8 s | ⚠ raised-cap test config |
| **979,829** | **142.9 e2e** (182.6 decode-phase) | **77.7 s** | ⚠ raised-cap test config |

Reading this table honestly:

- Decode at depth holds up well — 225-268 tok/s at the 262k production cap is genuinely close to
  shallow speed. A disclosure belongs here: an earlier measurement attempt at this same depth,
  taken on a server degraded by two wedged extreme-context probes, read 27.6 / 159.6 / 213.5 tok/s —
  visible in `evidence/depth-measurements-rtx5080.log`. The table's numbers come from a fresh
  healthy server; server state matters enormously at depth, which is itself part of the story.
- Ingest rate is roughly linear at ~18-20k tok/s through 527k, decaying gently to ~13.4k tok/s
  as the probe approached 980k — no cliff anywhere in the range. There is no evidence of superlinear
  prefill *compute* cost at all — an earlier version of this document claimed otherwise and was wrong.
- **A near-1M single conversation works.** The 979,829-token row was a clean-boot probe watched
  live in the engine's own progress log: ingest rate decayed gently and linearly (19.7k → 13.4k
  tok/s as depth grew), completing in 77.7 seconds, then decoded at 142.9 tok/s end-to-end with a
  72.1% expert-cache hit rate. The rate decay is the elastic-KV trade in action — KV cells take
  memory from the expert cache as the conversation deepens — but it is gradual, not a wall.
- **What kills you is cumulative depth, not single-stream depth.** An earlier probe at ~870k —
  run on a server already holding the previous 527k test's session KV (the engine retains session
  memory for prefix-cache reuse) — ground for an extended period and was dropped: ~1.4M tokens of
  combined resident KV does not fit. This is the operational lesson: deep context costs are borne
  by whatever else shares the machine, and stale deep sessions should not be left resident.
- The deep rows past 262k used a test-only config with `max-context` raised to 1,048,576 — **not**
  the shipped config. Raising the cap genuinely works for single-stream deep work — but it spends
  the memory the production layout relies on for concurrency and speed, which is why the shipped
  cap stays at 262,144. A probe at exactly 1M tokens was rejected outright (prompt plus generation
  exceeds the architectural position ceiling) — the ceiling claim rests on the ~870k behavior, not
  that rejection.
- The recipe's 262,144 production cap sits comfortably inside the practical envelope.

**Real agentic ingestion** in production loops measures higher than cold prefill — previously
observed up to ~22,000 tok/s effective — because agentic turns reuse most of the prior prompt and
the engine's prefix cache does the rest. That figure is cache-assisted by design and comes from
earlier production observation, not the controlled harness; the cold numbers above are the honest
floor.

## The config, annotated

```json
{
    "version": 2,
    "models": [
        {
            "model": "models/Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2-v07.basalt",
            "alias": "qwen4",
            "kv": "nvfp4",
            "max-context": 262144,
            "vision": "dynamic",
            "ple-io": "direct",
            "max-running": 8,
            "video-max-tokens": 4096
        }
    ],
    "server": { "port": 8080 }
}
```

| key | why |
|---|---|
| `kv: nvfp4` | smaller and measured faster than int8 here — see "Why it is this fast" |
| `max-context: 262144` | a per-conversation cap inside the practical envelope verified above. The 1M architectural ceiling is reachable single-stream (see depth table) but spends the memory concurrency needs — the cap is a throughput choice, not a feasibility wall |
| `vision: dynamic` | vision without persistent VRAM cost |
| `ple-io: direct` | reads the n-gram embedding table from SSD instead of pinning +10.7 GiB in RAM |
| `max-running: 8` | the measured concurrency endpoint — agent parallelism, not multi-tenant serving. Note the depth caveat: at deep context 4 slots outperform 8 |
| `video-max-tokens: 4096` | caps one video's token budget; server rescales frames to fit. For screen recordings pass `fps: 0.5` in the `video_url` part — more pixels per frame, small text survives |
| absent: `drafter`, `spec` | the upstream hybrid default is the measured production choice |

## Minimum hardware — read before you download 34 GB

| resource | reference host | floor | why |
|---|---:|---:|---|
| VRAM | 16 GiB | ~12 GiB (est., untested) | measured 15.1 GiB after load at this config; less means fewer expert slots and KV headroom — degrades gracefully but slower |
| RAM | 62 GiB | **32 GiB plausibly workable, untested** — 48+ recommended | ~23 GiB working set at this config. A 32 GiB host has not been measured; expect the vision transients and OS overhead to make it tight |
| CPU | 9950X3D | modern 8+ cores | host experts ride in parallel with the GPU; a slow CPU caps concurrency more than solo speed |
| storage | NVMe | NVMe | the pack is memory-mapped; the n-gram table reads per-token rows from disk by design |
| host link | PCIe 4.0 x16 | PCIe 3.0 x16 tolerable | 28.9 GB/s measured host-to-device |

This recipe is the more RAM-friendly of the two companion recipes. The Mistral 5 Nano EXL3 recipe
(95B-class, quality-per-memory tier) does **not** fit 32 GB RAM at interactive speed — its pinned
expert pool alone exceeds that.

## What not to copy blindly

| tempting change | why not |
|---|---|
| force pure MTP because an older note says it won | it did not survive production-like sampled fixtures — the hybrid default is the measured production choice |
| switch KV to int8 "for quality" | larger *and slower* in the same-harness comparison; a standardized bench preset's int8 numbers are a comparison artifact, not a recommendation |
| disable or aggressively tune adaptive expert swaps | measured to collapse performance/concurrency behavior in the experiment series |
| lower `video-max-tokens` below 4096 | diminishing returns — remaining cost is fixed vision-side work while quality margin shrinks |
| copy the recipe without the host tier | this is not a pure-VRAM deployment — RAM, CPU, SSD and the host link are part of the measured system |
| raise `max-context` toward 1M | it works single-stream, but spends the memory your concurrent slots and decode speed need — measure your own workload before trading |

## Honest limitations

- Greedy output is **not bit-reproducible run to run**: adaptive expert placement shifts NVFP4
  rounding mid-generation — documented upstream behavior, not a bug. Use repeat distributions for
  quality claims.
- The heretic abliteration measures **parity** in the hard-coding harness (57/73 vs 56/73 official)
  with zero refusals on the validation corpus — narrow evidence, not a universal quality ranking.
  Validate refusal/safety posture for your own use case.
- Numbers are single-user focused workload on the reference host — real measurements, not guaranteed
  minimums for every RTX 5080 system.
- Concurrency was measured through eight running requests. Do not extrapolate beyond that endpoint,
  and mind the depth dependence in the concurrency table.
- The throughput-envelope measurements use repetitive filler content, which inflates draft acceptance
  relative to real workloads; the decode-by-shape table with naturalistic prompts is the closer guide
  to real experience.
- The 18 px screen-text video validation used **synthetic flat-background screen recordings**;
  real-world footage was not tested. Video quality depends on content.
- The community-preset row uses int8 KV and 66k context because the preset is fixed for
  cross-submitter comparability — it is not the production configuration.
- The deep-context picture is one clean-boot probe per depth, not a statistical sweep; the
  cumulative-memory failure mode is strongly evidenced (contaminated vs clean server) but the exact
  eviction/failure boundary between 980k resident and 1.4M combined was not mapped.
- GB vs GiB: the pack is 34.4 GB decimal (~32 GiB); the engine log's "loading 29.3 GiB" is the
  mapped portion. Both are correct in their own units.

## Links

- upstream engine: <https://github.com/jesdga95/basalt>
- community-bench row PR: <https://github.com/jesdga95/basalt/pull/3617>
- pack: <https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt>
- companion recipe (Mistral 5 Nano Heretic EXL3, 95B + vision + 512K on 16 GB, Basalt v0.11+): <https://github.com/ouroborosofficial/basalt/blob/mistral5-v011-exl3-nvfp4/docs/mistral5-exl3-16gb-recipe.md>
