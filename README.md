> [!IMPORTANT]
> **MOVED -> [`ouroborosofficial/Nest-LLM` (`recipe/qwen4-35b-16gb`)](https://github.com/ouroborosofficial/Nest-LLM/tree/recipe/qwen4-35b-16gb)**
>
> All Ouroboros Blackwell engine changes and 16 GB recipes have been consolidated into **[`ouroborosofficial/Nest-LLM`](https://github.com/ouroborosofficial/Nest-LLM)** (with a clean Hardware Flowchart Hub on `main` and dedicated `recipe/*` branches). This repository remains live so existing links keep working.
---

# Qwen4-35B-A3B at 406–1,622 tok/s on a single 16 GB GPU

**Download the quant:** [sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt) — 34.4 GB, GPTQ-calibrated NVFP4 weights (KLD 0.0467 vs BF16, 93% top-1, PPL ratio 0.999), DFlash2 drafting in-pack, Heretic abliterated (0/5 refusals), the pack this recipe was measured on. Sibling abliteration variants from the same pipeline — [OpenUncensored](https://huggingface.co/sandpies/Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Basalt) and [Unbound](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt) — share the exact architecture and in-pack DFlash2 weights, so every performance number here carries over; only behavior differs. The upstream author's [official non-abliterated conversion](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) measures at parity in the hard-coding harness if you prefer it.

**A production-measured recipe for running Qwen4-35B-A3B with full image and video input on one
16 GB consumer GPU** — upstream [Basalt](https://github.com/jesdga95/basalt) **v0.11.0+**, NVIDIA
Blackwell, host RAM as an expert tier. No cloud, no multi-GPU, no quality compromise.

## The numbers (Basalt v0.11.0+ vs v0.10.0)

| metric | v0.10.0 (2026-12-20) | **v0.11.0+ optimized (2026-12-26)** | gain |
|---|---:|---:|---:|
| **decode — structured / agentic (fixture)** | 810 tok/s *(849 paired)* | **1,622 tok/s** *(1,628 warm, 99.1% acc)* | **+91–100% (2.0×)** |
| **decode — uniform JSON 3K (HTTP e2e)** | 728 / 788 tok/s | **1,403 / 1,659 / 1,659 tok/s** *(1,714 eng)* | **+111% (2.1×)** |
| **decode — conversational (fixture)** | 370 tok/s *(373 paired)* | **406 tok/s** *(412 warm)* | **+9–10%** |
| **decode — prose (fixture / cold HTTP e2e)** | 298 / 222 tok/s | **323 / 316–335 tok/s** | **+8.5% / +42–51%** |
| **prefill, warm 16k unique prompts** | ~18.4–19.0k tok/s | **22.9–24.2k tok/s** engine *(16.2–16.6k HTTP e2e)* | **+21–27%** |
| **startup / engine ready** | 17–21 s | **11–13 s** *(7–9 s weight stream)* | **-35%** |
| **concurrency — 8 shallow agents (2k)** | 861 tok/s | **876 tok/s** aggregate | +1.7% |
| **concurrency — 8 agents @ 32k ctx** | 671 tok/s | **730 tok/s** aggregate *(603 @ 4×32k)* | **+8.7%** |
| **concurrency — 8 agents @ 64k ctx (540K KV)** | 398 tok/s ⚠ *(cliff!)* | **593 tok/s** aggregate *(542 @ 4×64k)* | **+48.8% (cliff gone!)** |
| **context — production (262,144, fresh)** | 225–268 tok/s (med 249) | **260–273 tok/s e2e** *(269–291 eng)* + needle PASS | **+9.2% med** |
| **context — maximum tested (~1M / 980K)** | 77.7 s ingest · 142.9 e2e | **67.5 s ingest (14.8k eng)** · **154.8 e2e** + needle PASS | **-10.3 s / +8.3%** |
| **video 30s 1080p (`fps: 0.5`, 18px text)** | 1.55–2.02 s cold | **1.25 s cold TTFT** *(1.56 s wall)* · **0.09 s warm** (`media-cache`) | **14× warm repeat** |
| **image OCR (`checkframe.png`)** | — | **0.75 s cold TTFT** · **0.05 s warm** (`media-cache`) | **15× warm repeat** |
| **input modalities & abliteration** | text + image + video · 0 ref | **text + image + video** · **0/5 refusals** | verified |
| **memory after load** | ~15.1 GiB VRAM + ~23 GiB RAM | **~15.1 GiB VRAM (~813–847 MiB free) + ~23–29 GiB RAM** | same envelope |
| **hardware floor** | 16 GB Blackwell · 32+ GB RAM | **16 GB Blackwell · 32 GB workable, 48+ rec · NVMe** | unchanged |

Every single number traces to a raw log in [`evidence/`](evidence/) (`v011-bench-sweep-rtx5080.log`,
`v011-live-verify-rtx5080.log`, `v011-deep245-needle-rtx5080.log`, `v011-probe1m-results.log`,
`v011-probe1m-engine-progress.log`).

Two measurement methodologies appear throughout, and both are labeled:

- **`basalt-bench` seeded fixtures (`--seed 42`, `-r 2`)** measure decode-phase speed on controlled
  content distributions — the right numbers for comparing configs or engine versions. Paired on the
  exact same host and seed (`evidence/v011-bench-sweep-rtx5080.log`), `v0.10.0` scored `373 / 849 / 330`
  (`conv / struct / prose`) while `v0.11.0+` with `spec: 32` scored **`406 / 1,622 / 323`**.
- **End-to-end HTTP wall-clock** is what a client experiences per request, TTFT and content variance
  included.

The original `v0.10.0` standardized community-bench row (fixed int8-KV preset for cross-submitter
comparability) is in [upstream PR #3617](https://github.com/jesdga95/basalt/pull/3617), mirrored in
[`evidence/community-run-rtx5080.json`](evidence/community-run-rtx5080.json).

Validated 2026-12-26 on: RTX 5080 16 GB (360 W, PCIe 4.0 x16 via riser, 28.9 GB/s H2D), Ryzen 9
9950X3D, 62 GiB DDR5-6000 (76.0 GB/s), Windows 11, Basalt **v0.11.0+** (upstream `v0.11.0`
`6a6f26df2` + EXL3 port, commit `4a377292bb`).

## Quickstart

1. **Get Basalt v0.11.0+** — release archive or build from source:
   <https://github.com/jesdga95/basalt> (or our fork with Mistral 5 EXL3 support:
   <https://github.com/ouroborosofficial/basalt/tree/mistral5-v011-exl3-nvfp4>). Run
   `basalt.exe doctor` to verify CUDA 13+, Blackwell GPU, Python env, and FFmpeg video support.
2. **Get the pack** — [`sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt),
   34.40 GB, SHA-256 `abe9b29fbe07f4d69e0678239bbdd74ed34b48e6bf939c072e7f0351874b5a12`.
3. **Copy [`basalt_config.json`](basalt_config.json)** from this repo, fix the model path, serve:

   ```sh
   basalt serve --config basalt_config.json
   ```

4. Wait for load — **11–13 s** ready time on the reference host (7–9 s weight streaming), then
   `curl http://127.0.0.1:8080/v1/models` (verify `status.value == "loaded"` and
   `architecture.input_modalities` lists `text`, `image`, `video`).
5. **Video input** needs the FFmpeg *shared* DLLs beside `basalt-vision.exe`
   (`avcodec-63.dll`, `avformat-63.dll`, `avutil-61.dll`, `avdevice-63.dll`, `avfilter-12.dll`,
   `swresample-7.dll`, `swscale-10.dll` from an `ffmpeg-release-full-shared` build; static ffmpeg
   does nothing). Restart after installing; `basalt doctor` reports `video input: FFmpeg 9 ...`.

## What changed in Basalt v0.11.0+ — and the 16 GB `--spec 32` discovery

Upgrading from `v0.10.0` to `v0.11.0+` unlocked **five compounding wins** on this 16 GB card:

1. **The non-obvious 16 GB `--spec 32` unlock (`max-running: 8` + `spec: 32`):**
   Basalt `v0.11.0` added 32-token speculative verification windows for repeating/structured outputs
   (`--spec 32`, exact verifier = **100% lossless**). However, on a 16 GB GPU where experts spill
   to host RAM, running `--spec 32` with default `max-running: 1` silently clamps back down to 8
   rows (`batch windows: 8 rows (32 would leave experts out of VRAM)` → `902 tok/s` struct).
   With **`max-running: 8` (or `4`)**, Basalt sizes continuous-batching windows to 32 rows anyway
   (`batch windows: 32 rows (128 would leave experts out of VRAM)`), so adding `"spec": 32` rides on
   that window for **only 4 GPU expert slots (6.6 MiB VRAM)** — vaulting `struct` from `891` →
   **`1,622 tok/s`** (`draft_len 24.12`, `99.1%` acceptance) and real HTTP uniform JSON from
   `788` → **`1,659 tok/s` e2e (`1,714` decode-phase)**, while also boosting `conv` (`382 → 406`)
   and keeping `prose` flat (`321 → 323`)!
2. **DFlash 2 prompt taps moved to mapped host memory (`~155 MiB` VRAM freed) + `sm_120` decode
   & prefill kernels:**
   Moving DFlash 2 prompt taps off-card gave back expert-cache room and improved elastic-KV behavior
   at high concurrency. Combined with `v0.11.0`'s Blackwell `sm_120` fused kernels (`hc_fp8_mix`,
   `dense_sk`, L2-sliced prefill, NVFP4 verify MMA direct decode), warm 16K prefill jumped to
   **`24.2k tok/s`** engine and the `64K × 8` concurrency cliff disappeared completely (**`398 → 593 tok/s`**,
   `+48.8%`).
3. **`media-cache: true` with `vision: dynamic`:**
   Reuses encoded image/video embeddings across turns without persistent VRAM cost. Cold 30s 1080p
   video (`fps: 0.5`, reading 18px gray screen text accurately) dropped to **1.25 s TTFT**, and
   follow-up turns on the same image/video drop to **0.05 s (image)** / **0.09 s (video)** TTFT.
4. **Why GPTQ-NVFP4 stays canonical over community STQ v3 & GGUF packs:**
   We audited `v0.11.0`'s new `STQ-3.000bpw-16GB` pack (which fits 100% of experts in 16 GB VRAM)
   and native GGUF `UD-IQ4_XS` against upstream's precision suite (`docs/precision/qwen4-35b-a3b.md`):
   - `sandpies` Heretic **GPTQ-NVFP4** (ours): **KLD 0.0467** vs BF16, PPL ratio **0.999**, native
     Blackwell FP4 tensor cores, DFlash2 in-pack, Heretic abliterated.
   - `STQ-3.000bpw-16GB` (11.40 GiB experts): **KLD 0.1117** (+55% worse than stock NVFP4 `0.0721`,
     ~2.4× worse than GPTQ-NVFP4), top-1 drops to `91.95%`, PPL `1.0928`, non-abliterated, software
     STQ dequant instead of native FP4 tensor cores.
   - `STQ-4.000bpw-24GB` (15.15 GiB experts): KLD `0.0628`, still spills on 16 GB (`4.5 + 15.15 GiB > 16 GB`),
     non-abliterated.
   - GGUF `UD-IQ4_XS`: KLD `0.0670`, lacks native Blackwell FP4 decode and in-pack DFlash2.
   **Verdict:** GPTQ-calibrated NVFP4 remains the unbeatable sweet spot on 16 GB Blackwell.
5. **NVFP4 KV still crushes INT8 KV on `v0.11.0+`:**
   In paired `v0.11.0+` `spec: 32, mr8` runs (`evidence/v011-bench-sweep-rtx5080.log`), `kv: nvfp4`
   beat `kv: int8` on `conv` (**406 vs 371**, `+9.4%`), `struct` (**1,622 vs 1,604**), and warm
   16K prefill (**24,168 vs 22,117**, `+9.3%`) while using **41% less KV VRAM** (`7.0 KB/tok` vs `11.8`).

## Measured detail: paired bench sweep, decode shapes, concurrency, depth

### Paired `basalt-bench` lever sweep (`--seed 42`, `-r 2`, `mc 262144`, `ple-io direct`)

| config | ready | pp16K warm (eng) | conv | struct | prose | verdict |
|---|---:|---:|---:|---:|---:|---|
| `v0.10.0` paired ctrl (`nvfp4, mr8, spec 8`) | 17 s | 24,852 | 373 | 849 | 330 | baseline |
| `v0.11.0+` `nvfp4, mr1, spec 8` | 13 s | 23,688 | 407 | 907 | 335 | +9% conv / +7% struct |
| `v0.11.0+` `nvfp4, mr1, spec 32` *(clamped!)* | 12 s | 23,721 | 402 | 902 | 332 | clamped to 8 rows on 16 GB `mr1` |
| `v0.11.0+` `nvfp4, mr8, spec 8` | 12 s | 24,133 | 382 | 891 | 321 | `mr8` default |
| `v0.11.0+` `nvfp4, mr8, spec 16` | 11 s | 24,168 | 405 | 1,283 | 328 | +44% struct |
| **`v0.11.0+` `nvfp4, mr8, spec 32` (DEPLOYED)** | **13 s** | **24,168** | **406** | **1,622** | **323** | **WINNER (+91% struct vs paired v0.10)** |
| `v0.11.0+` `nvfp4, mr4, spec 32` | 11 s | 23,654 | 416 | 1,628 | 331 | also unlocks 32-row windows (4 slots) |
| `v0.11.0+` `int8 KV, mr8, spec 32` | 11 s | 22,117 | 371 | 1,604 | 322 | **REJECT** (-8.6% conv, -8.5% pp, +69% KV) |
| `v0.11.0+` `nvfp4, mr8, spec 32, res 512` | 11 s | 24,238 | 412 | 1,627 | 318 | **REJECT** (noise; keep 700 MiB Windows reserve) |
| `v0.11.0+` `nvfp4, kv-resident 65792, mr8, spec 32` | 11 s | — | 387 | 872 | 311 | **REJECT** (disables GPU-KV 32-row verify: -46%) |

### Decode by content shape (HTTP end-to-end wall-clock, single user, `v0.11.0+` deployed config)

| workload shape | v0.10.0 e2e | **v0.11.0+ e2e (engine tg)** | notes |
|---|---:|---:|---|
| uniform tool-call-shaped JSON, 3,000 tokens | 728 / 788 | **1,403 / 1,659 / 1,659** *(1,514 / 1,714 / 1,701)* | **2.1× faster** — 32-row lossless verification shines |
| varied-content JSON (city records), 3,000 tokens | 361 / 397 | **360 / 413 / 392** *(366 / 417 / 395)* | schema predictable, values unpredictable |
| cold longform prose, 2,000 tokens | 222 | **316 / 335** *(322 / 338)* | **+42–51%** over `v0.10.0` |

### Concurrency — cache-warm continuation decode, unique prompt per slot (`v0.11.0+`)

| parallel slots | ~2k ctx/slot | 32k ctx/slot | 64k ctx/slot |
|---:|---:|---:|---:|
| 1 | **339** *(was 321)* | **356** *(was 285)* | **283** *(was 278)* |
| 2 | **480** *(was 467)* | — | — |
| 4 | 554 *(was 629)* | **603** *(was 532)* | **542** *(was 460)* |
| 8 | **876** *(was 861)* | **730** *(was 671)* | **593** *(was 398 ⚠)* |

*(Aggregates in tok/s; per-slot rates in `evidence/v011-live-verify-rtx5080.log`.)*

The big operational shift in `v0.11.0+`: at `64K × 8` (**540K resident KV tokens** across 8 parallel
agents on one 16 GB GPU), aggregate throughput jumped from **398 → 593 tok/s (+48.8%)** (`74–80 tok/s`
per slot) and now scales cleanly *past* the 4-slot rate (`542 tok/s`).

### Single-stream at depth — clean-boot continuation + needle verification (`v0.11.0+`)

| context depth | decode tok/s e2e (engine) | ingest wall-clock (rate) | needle retrieval | config |
|---|---:|---:|---|---|
| shallow (~2k) | **339** | 0.4 s | — | production |
| 33,802 | **356** | 1.7 s | — | production |
| 67,506 | **283** | 3.2 s | — | production |
| **258,234 (production cap)** | **272 / 260 / 273** *(286 / 269 / 291)* | **12.72 s** (20,303 tok/s e2e) | **PASS** (`CANARY-7391-QUARTZ` @ 50%) | production |
| **979,881 (~1M max tested)** | **154.8** *(164.9 eng, 79.4% hit)* | **67.45 s** (14,527 e2e / 14,827 eng) | **PASS** (`ORBIT-9942-BASALT` @ 50%) | ⚠ raised-cap test (`max-context: 1048576, mr2`) |

Reading the 1M probe honestly:
- Ingest dropped from **77.7 s → 67.45 s** (`-10.3 s`, peaking **22,201 tok/s** at 111K and
  decaying linearly to `15,042 tok/s` at 945K), retrieved the exact 50%-depth passkey from 490K
  tokens back, and decoded at **154.8 tok/s e2e** (`164.9` decode-phase, `79.4%` GPU expert-cache
  hit rate, `0.1 s` TTFT, `15.13 GiB` VRAM / `843 MiB` free).
- As before, cumulative resident KV across multiple giant stale sessions will still pressure VRAM,
  so **262,144** remains the shipped production cap for multi-agent headroom while 1M works cleanly
  for single-stream deep runs.

### Vision & video (`vision: dynamic` + `media-cache: true` + `video-max-tokens: 4096`)

| media probe | cold TTFT / wall | warm repeat (`media-cache`) | verified output |
|---|---:|---:|---|
| `checkframe.png` (2,082 tok) | **0.75 s / 0.82 s** | **0.05 s / 0.10 s** | exact OCR (`00:00:05.000`, `compiling module_alpha.rs ... tick 150`) |
| `screen30.mp4` 30s 1080p `@ fps 0.5` | **1.25 s / 1.56 s** | **0.09 s / 0.32 s** *(3,976/3,977 cached)* | exact `00:00:29.967` + 18px text `compiling module_alpha.rs ...` |
| `screen60.mp4` 60s 1080p `@ fps 0.5` | **1.36 s / 1.72 s** | **0.10 s / 0.42 s** *(4,156/4,160 cached)* | exact `00:00:59.967` + 18px text `compiling module_alpha.rs ...` |
| `screen60.mp4` 60s 1080p `@ fps 2.0` | **1.49 s / 1.73 s** | **0.12 s / 0.36 s** *(4,554/4,558 cached)* | exact `00:00:59.967` + 18px text `compiling module_alpha.rs ...` |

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
            "media-cache": true,
            "ple-io": "direct",
            "max-running": 8,
            "spec": 32,
            "video-max-tokens": 4096
        }
    ],
    "server": { "port": 8080 }
}
```

| key | why |
|---|---|
| `kv: nvfp4` | 41% smaller (`7.0 KB/tok` vs `11.8`) and **+9.4% faster** than `int8` on `v0.11.0+` |
| `max-context: 262144` | production sweet spot for 8-agent headroom; 1M works cleanly single-stream when raised |
| `vision: dynamic` | full image + video with zero standing VRAM cost between media turns |
| `media-cache: true` | **new in v0.11.0+**: caches encoded image/video embeddings in RAM (`0.05–0.09 s` repeat TTFT) |
| `ple-io: direct` | reads the 10.7 GiB n-gram table from NVMe with `v0.11.0`'s bounded row cache instead of locking +10.7 GiB RAM |
| `max-running: 8` | 8 parallel agent slots **and** enables 32-row batch windows on 16 GB cards so `spec: 32` is not clamped to 8 |
| `spec: 32` | **new in v0.11.0+**: lossless 32-token verification on repeating/structured sequences (**1,622 tok/s** fixture, **1,659 tok/s** HTTP e2e) for only 4 expert slots (6.6 MiB VRAM) |
| `video-max-tokens: 4096` | caps one video's token budget; pass `fps: 0.5` for screen recordings so small text stays crisp |
| absent: `drafter` | upstream `dmtp` hybrid default (MTP + DFlash2) remains best on naturalistic/tool-call workloads |

## Minimum hardware — read before you download 34 GB

| resource | reference host | floor | why |
|---|---:|---:|---|
| VRAM | 16 GiB | ~12 GiB (est., untested) | measured 15.1 GiB after load (~813–847 MiB free); fewer expert slots degrades gracefully |
| RAM | 62 GiB | **32 GiB plausibly workable, untested** — 48+ recommended | ~23 GiB idle working set, up to ~28.9 GiB under saturated `8×64K` concurrency |
| CPU | 9950X3D | modern 8+ cores | host experts run in parallel with GPU (15 workers + 1 host on 9950X3D) |
| storage | NVMe | NVMe | pack is memory-mapped; n-gram table streams 4 KiB reads by design |
| host link | PCIe 4.0 x16 | PCIe 3.0 x16 tolerable | 28.9 GB/s measured host-to-device (reference GPU is on a PCIe 4.0 riser) |

This recipe is the RAM-friendly companion to the Mistral 5 Nano EXL3 recipe (95B-class quality tier,
which needs 64 GB RAM).

## What not to copy blindly

| tempting change | why not |
|---|---|
| set `spec: 32` with `max-running: 1` on 16 GB | silently clamps to 8-row windows (`"32 would leave experts out of VRAM"`) → stuck at `902 tok/s` instead of `1,622 tok/s`; use `max-running: 4` or `8` |
| add `kv-resident` to save VRAM | disables GPU-KV 32-row verification — cuts `struct` from `1,622` → `872 tok/s` (`-46%`) |
| switch to `kv: int8` "for quality" | `-8.6%` conv, `-8.5%` warm prefill, and `+69%` larger KV in paired `v0.11.0+` runs |
| switch to `STQ-3.000bpw-16GB` for 100% VRAM fit | KLD jumps to `0.1117` (~2.4× GPTQ-NVFP4's `0.0467`), loses native Blackwell FP4 tensor cores and abliteration |
| force pure `drafter: mtp` | loses `-9.5%` on structured/tool-call output vs upstream `dmtp` hybrid default |
| lower `vram-reserve-mib` below default 700 MiB on Windows | within ±1.5% noise and reduces WDDM/dynamic-vision safety margin |
| disable adaptive expert swaps (`adapt-swaps: 0`) | collapses structured decode by `-49%` |

## Honest limitations

- Greedy output is **not bit-reproducible run to run**: adaptive expert placement shifts NVFP4
  rounding mid-generation — documented upstream behavior, not a bug. Use repeat distributions for
  quality claims.
- The `1,622–1,659 tok/s` `spec: 32` numbers apply to highly repetitive/structured output (tool
  calls, boilerplate JSON, code edits with repeated structure); naturalistic prose and varied JSON
  decode at `316–413 tok/s`.
- Heretic abliteration verified `0/5` refusals on the validation prompts and `57/73 vs 56/73` parity
  in the hard-coding harness; validate safety/refusal behavior for your own use case.
- The 18 px screen-text video check used synthetic flat-background recordings (`screen30.mp4` /
  `screen60.mp4`); real-world cluttered footage varies by content.
- The 1M probe (`979,881` tokens) used a raised-cap test config (`max-context: 1048576`, `mr2`),
  not the shipped 262K multi-agent config.

## Links

- upstream engine: <https://github.com/jesdga95/basalt>
- fork with Mistral 5 EXL3 + `v0.11.0+`: <https://github.com/ouroborosofficial/basalt/tree/mistral5-v011-exl3-nvfp4>
- community-bench row PR (`v0.10.0`): <https://github.com/jesdga95/basalt/pull/3617>
- pack: <https://huggingface.co/sandpies/Qwen4-35B-A3B-Heretic-Calib-NVFP4-Basalt>
- companion recipe (Mistral 5 Nano Heretic EXL3, 95B + vision + 512K on 16 GB, Basalt v0.11+): <https://github.com/ouroborosofficial/basalt/blob/mistral5-v011-exl3-nvfp4/docs/mistral5-exl3-16gb-recipe.md>
