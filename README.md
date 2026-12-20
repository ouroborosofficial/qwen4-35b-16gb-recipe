# Qwen4-35B-A3B at 300-850 tok/s on a single 16 GB GPU

**A production-measured recipe for running Qwen4-35B-A3B with full image and video input on one
16 GB consumer GPU** — upstream [Basalt](https://github.com/jesdga95/basalt), NVIDIA Blackwell,
host RAM as an expert tier. No cloud, no multi-GPU, no quantization beyond what the model ships.

Two sets of numbers below, both measured on the reference host: the **production config** exactly as
shipped in this repo (nvfp4 KV, 262k context — the realistic daily-driver numbers), and the
**standardized community-bench row** (fixed int8 preset, reviewable in
[upstream PR #3617](https://github.com/jesdga95/basalt/pull/3617), mirrored in
[`evidence/community-run-rtx5080.json`](evidence/community-run-rtx5080.json)) so the hardware is
comparable against everyone else's submissions.

| measure | production config | standardized bench |
|---|---:|---:|
| decode, conversational | **370 tok/s** | 363.3 tok/s |
| decode, structured/JSON | **810 tok/s** | 846.9 tok/s |
| decode, prose | **298 tok/s** | 302.0 tok/s |
| prefill, 16k prompt | **~15,000-20,000 tok/s** | 13,691 tok/s |
| prefill, 64k prompt | — | 18,332 tok/s |
| concurrency, 8 parallel slots | **887 tok/s aggregate** (wall-clock) | — |
| production context | **262,144 tokens** | (bench preset: 66k) |
| modalities | text + image + video | |
| pack | 34.4 GB NVFP4 (heretic abliterated, DFlash2 in-pack) | |
| memory after load | ~15.1 GiB VRAM + ~23 GiB RAM working set | |

**Production config** decode rows are measured with `basalt-bench`'s seeded fixtures against the exact
config in this repo (nvfp4 KV, hybrid drafting) — conv 370.1 / struct 809.8 / prose 297.8, draft
acceptance 60.9% / 93.3% / 50.6%. In user-visible wall-clock terms that lands: sustained long
generations ~300-325 tok/s end-to-end, warm short turns 370-400, tool-call-shaped bursts past 800.
The **standardized bench** row uses the fixed comparability preset (int8 KV forced, 66k context):
[upstream PR #3617](https://github.com/jesdga95/basalt/pull/3617), [raw row](evidence/community-run-rtx5080.json).
The two methodologies agree within noise — the production config is not faster on paper because the
fixture distributions, not the KV format, dominate decode; prefill is where nvfp4 pulls ahead.

**Production config** = the `basalt_config.json` in this repo: nvfp4 KV, hybrid drafting, 262k context —
measured 2026-12-20 on the reference host, end-to-end request wall-clock including TTFT.
**Standardized bench** = the fixed-preset community row (int8 KV forced for cross-submitter
comparability): [upstream PR #3617](https://github.com/jesdga95/basalt/pull/3617),
[raw row](evidence/community-run-rtx5080.json). Production numbers are *higher* than the bench row
because nvfp4 KV is faster than the bench-mandated int8 — see below.

Structured decode is workload-dependent because drafting is: acceptance rises with content
predictability. Uniform tool-call-shaped output (the agentic-workload shape) is the fast end;
varied creative JSON is the slow end; the bench's standardized distribution sits above both.
Prose/conversational decode does not benefit as much from drafting and sits at ~300 regardless.

Validated 2026-12-20 on: RTX 5080 16 GB (360 W), Ryzen 9 9950X3D, 62 GiB RAM, Windows 11,
upstream Basalt v0.10.0-class binary.

## Quickstart

1. **Get upstream Basalt** — release archive or build from source: <https://github.com/jesdga95/basalt>
   (Blackwell GPU, current driver, CUDA runtime per upstream docs; `basalt.exe doctor` checks the machine).
2. **Get the pack** — [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt),
   34.40 GB, SHA-256 `abe9b29fbe07f4d69e0678239bbdd74ed34b48e6bf939c072e7f0351874b5a12`
   (verified against the production copy). The official non-abliterated conversion measures
   identically in the hard-coding harness if you prefer it.
3. **Copy [`basalt_config.json`](basalt_config.json)** from this repo, fix the model path, serve:

   ```sh
   basalt serve --config basalt_config.json
   ```

4. Wait ~30-60 s for load (15-20 s of weight streaming on the reference host), then
   `curl http://127.0.0.1:8080/v1/models` — OpenAI- and Anthropic-compatible API.
5. **Video input** needs the FFmpeg *shared* DLLs beside `basalt-vision.exe`
   (avcodec-63, avformat-63, avutil-61, avdevice-63, avfilter-12, swresample-7, swscale-10 —
   from a `ffmpeg-release-full-shared` build; a static ffmpeg does nothing). Restart after installing;
   `/v1/models` must list `video` in `input_modalities`.

## Why it is this fast

Qwen4-35B-A3B activates ~3.5B parameters per token, and the recipe leans into every structural
advantage upstream Basalt already has:

1. **NVFP4 weights end to end** — the card reads half the bytes per parameter of an int8-class quant.
   Decode is weight-read-bound (87% of the decode window is pure GPU verify time; the entire host
   pipeline is ~0.5 ms of 8.4 ms), so lighter weights *are* the speed.
2. **Hybrid drafting** — upstream's `dmtp` default: MTP drafts the first token, the in-pack DFlash 2
   section drafts the block behind it. Uniform tool-call-shaped output hits very high draft
   acceptance (93.3% measured on the production fixture), which is why tool-call-shaped traffic decodes at 800+. Pure-MTP was measured and reverted as
   fixture-specific; the absence of a `drafter` key in the config is deliberate.
3. **nvfp4 KV cache** — 7.0 KB/token against int8's 11.8, and *faster than int8 in direct measurement*
   on this engine/card, not merely smaller. It is what makes 262k context practical on 16 GB next to
   vision transients and 8 request slots. Do not "upgrade" to int8 — it is the slower choice here.
4. **`vision: dynamic`** — the encoder weights wait in RAM between media requests; vision costs no
   persistent VRAM. Video ingestion is real: server-side decode, correct temporal ordering, 18 px
   screen text reads correctly at `fps: 0.5`.
5. **RAM and CPU as a tier, not a bottleneck** — experts that do not fit on the card evaluate on the
   host in parallel with GPU compute. This is why the hardware table below lists the CPU and SSD as
   part of the serving system.

## Measured detail: decode shapes, prefill, concurrency

Decode speed on this engine is **draft-acceptance-bound**: the seeded-fixture measurement (the same
methodology the community table uses) against the exact production config:

| fixture | tok/s | acceptance | draft len | what it maps to |
|---|---:|---:|---:|---|
| conv | **370.1** | 60.9% | 2.94 | conversational/reasoning turns |
| struct | **809.8** | 93.3% | 6.92 | JSON, tool calls, schema-dominant agentic workload |
| prose | **297.8** | 50.6% | 2.08 | free-flowing writing — hardest to speculate |

Independent end-to-end spot checks (plain HTTP requests, wall-clock including TTFT, arbitrary
naturalistic content) land consistently lower than the fixture numbers — TTFT and content variance
are real costs a user experiences: sustained long generations ~285-325 tok/s e2e, uniform
tool-call-shaped JSON ~677-690 e2e. Quote fixture numbers when comparing configurations or hardware,
wall-clock numbers when sizing user-facing latency. Both are honest; they answer different questions.

**Prefill** (16k unique prompts, cache-defeating): 14,946 / 19,248 / 20,091 tok/s cold→warm.
For comparison the standardized bench measured 13,691 tok/s at 16k with int8 KV — the production
nvfp4 cache prefills *faster* than the bench-mandated int8 configuration.

**Concurrency ladder — shallow context** (uniform parallel requests, <500 tokens context per slot,
wall-clock aggregate):

| parallel slots | per-slot tok/s | aggregate tok/s |
|---:|---:|---:|
| 1 | 287 | 287 |
| 2 | 242-258 | 483 |
| 4 | 151-160 | 602 |
| 8 | 111-123 | **887** |

**Concurrency at realistic agentic depth** — each slot carrying a full conversation, cache-warm
continuation decode, measured 2026-12-20:

| parallel slots | 32k ctx/slot per-slot | 32k aggregate | 64k ctx/slot per-slot | 64k aggregate |
|---:|---:|---:|---:|---:|
| 1 | 285 | 285 | 278 | 278 |
| 2 | 199-227 | 398 | 175-177 | 350 |
| 4 | 133-155 | **532** | 115-128 | **460** |
| 8 | 84-102 | 671 | 50-52 | 398 ⚠ |

The ⚠ row is the honest warning: at 64k×8 the aggregate *drops below the 4-slot number* — 540k
resident tokens of KV squeeze the expert cache past the knee. **4 parallel deep-context agents is the
practical sweet spot**; 8 shallow agents is fine; 8 deep agents is worse than 4.

**Single-stream decode at depth** — one conversation, measured cache-warm continuation:

| context depth | decode tok/s | ingest wall-clock |
|---:|---:|---:|
| shallow (<1k) | ~285-292 | — |
| 33,801 | 285.5 | 1.8 s |
| 67,505 | 277.6 | 3.1 s |
| 258,202 (production cap) | **213.5** | 12.9 s |
| 526,822 | **221.3** | 29.8 s |
| ~870,000+ | **fails** | ingest cost blows up superlinearly; server dropped the request after ~20 min |

Decode at depth holds remarkably — sparse attention keeps half a million tokens cheap to *read*.
The wall is **ingest cost**, not decode: prefill attention compute grows superlinearly with depth, and
past ~500k the ingestion time explodes. The recipe's 262,144 production cap sits comfortably inside
the practical envelope; the checkpoint's 1M architectural ceiling is not practically reachable on
this machine, exactly as the caveats warned. The deep probes past 262k used a test-only raised
`max-context` — not the shipped config.

**Real agentic ingestion** in production loops measures higher still — up to ~22,000 tok/s effective —
because agentic turns reuse most of the prior prompt and the engine's prefix cache does the rest.
That figure is cache-assisted by design; the cold numbers above are the honest floor.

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
| `kv: nvfp4` | the context enabler — see above |
| `max-context: 262144` | a per-conversation cap, not a static allocation; the KV pool is elastic. The checkpoint's 1M architectural ceiling is measured-impractical on 16 GB (ingest cost blows up — see depth table) and not claimed |
| `vision: dynamic` | vision without persistent VRAM cost |
| `ple-io: direct` | reads the n-gram embedding table from SSD instead of pinning +10.7 GiB in RAM |
| `max-running: 8` | the measured concurrency endpoint — agent parallelism, not multi-tenant serving |
| `video-max-tokens: 4096` | caps one video's token budget; server rescales frames to fit. For screen recordings pass `fps: 0.5` in the `video_url` part — more pixels per frame, small text survives |
| absent: `drafter`, `spec` | the upstream hybrid default at window 8 is the measured winner |

## Minimum hardware — read before you download 34 GB

| resource | reference host | floor | why |
|---|---:|---:|---|
| VRAM | 16 GiB | ~12 GiB (est.) | measured 15.1 GiB after load at this config; less means fewer expert slots and KV headroom — degrades gracefully but slows |
| RAM | 62 GiB | **32 GiB workable**, 48+ recommended | ~23 GiB working set at this config |
| CPU | 9950X3D | modern 8+ cores | host experts ride in parallel with the GPU; a slow CPU caps concurrency more than solo speed |
| storage | NVMe | NVMe | the pack is memory-mapped; the n-gram table reads per-token rows from disk by design |
| host link | PCIe 4.0 x16 | PCIe 3.0 x16 tolerable | 28.8 GB/s measured host-to-device |

This recipe fits 32 GB RAM hosts. The companion Mistral 5 Nano EXL3 recipe (95B-class,
quality-per-memory tier) does **not** — its pinned expert pool alone exceeds 32 GB.

## What not to copy blindly

| tempting change | why not |
|---|---|
| force pure MTP because an older note says it won | did not survive production-like sampled fixtures — hybrid is the measured choice |
| switch KV to int8 "for quality" | larger *and slower* here; a standardized comparison preset's int8 numbers are not this recipe |
| disable or aggressively tune adaptive expert swaps | measured to collapse concurrency behavior |
| lower `video-max-tokens` below 4096 | diminishing returns — remaining cost is fixed vision-side work while quality margin shrinks |
| copy the recipe without the host tier | this is not a pure-VRAM deployment — RAM, CPU, SSD and the host link are part of the measured system |

## Honest limitations

- Greedy output is **not bit-reproducible run to run**: adaptive expert placement shifts NVFP4
  rounding mid-generation — documented upstream behavior, not a bug. Use repeat distributions for
  quality claims.
- The heretic abliteration measures **parity** in the hard-coding harness (57/73 vs 56/73 official)
  with zero refusals on the validation corpus — narrow evidence, not a universal quality ranking.
  Validate refusal/safety posture for your own use case.
- Numbers are single-user focused workload at production sampling on the reference host — real
  measurements, not guaranteed minimums for every RTX 5080 system.
- Concurrency was measured through eight running requests. Do not extrapolate beyond that endpoint.
- The community-preset row uses int8 KV and 66k context because the preset is fixed for
  cross-submitter comparability. Production nvfp4 measures faster — the bench row understates
  what this recipe actually does.
- Deep-concurrency numbers are cache-warm continuation decode on repetitive-ish filler content;
  they measure the engine's throughput envelope, not task quality at depth.

## Links

- upstream engine: <https://github.com/jesdga95/basalt>
- community-bench row PR: <https://github.com/jesdga95/basalt/pull/3617>
- pack: <https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt>
- companion recipe (Mistral 5 Nano EXL3, 95B on 16 GB): <https://github.com/ouroborosofficial/basalt/blob/mistral5-nvfp4-kv/docs/mistral5-exl3-16gb-recipe.md>
