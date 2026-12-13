# Anatomy of a local run

An interactive, first-principles visualization of how **Qwen4-35B-A3B** maps onto local
hardware — where every kind of byte lives (SSD / RAM / VRAM, or unified memory), how it
moves on every token of prefill and decode, and what your hardware choices cost in
tokens per second.

It is grounded in two real inference engines and their measured results:

- **Basalt** — the NVIDIA Blackwell engine (`github.com/jesdga95/basalt`): pack layout,
  memory-placement policy, PLE n-gram I/O modes, and 142 community benchmark runs.
- **Splash** — the Apple Silicon engine (`github.com/incoai/splash`): unified-memory
  budget, ExpertStore streaming, PLE row cache, KV spill policy.

Every architecture number is derived from the official checkpoint config; every pack size
is a measured file size; every speed estimate is checked against measured runs on the same
card. Static site: no build step, no dependencies, no network calls.

## Run it

```bash
python3 -m http.server 8000     # or any static server
# open http://localhost:8000
```

Opening `index.html` straight from disk works too (plain scripts, no modules, no fetch).

### GitHub Pages

Push this directory to a repo and enable Pages on the root (or `docs/`) branch. There is
nothing to build. Config state is encoded in the URL hash, so any view can be shared as a
link.

## What you can change

| Control | What moves |
|---|---|
| Platform | NVIDIA (Basalt: VRAM + RAM + NVMe tiers) ↔ Apple Silicon (Splash: one unified pool) |
| GPU / Mac / RAM / SSD | presets or typed numbers; measured bandwidth beats spec sheets |
| Weight pack | NVFP4 (32.0 GiB), MXFP8 (57.6 GiB), GGUF Q4_K_XL (23.0 + 10.7 GiB), STQ (tunable bits/weight) |
| Context, slots | KV pool and GDN state growth; when KV doesn't fit VRAM it streams from pinned RAM |
| PLE I/O | `--ple-io direct` (rows from NVMe) vs `--ple-io ram` (table locked in host RAM) |
| Drafter | off / MTP / DFlash 2 — speculative verify windows with measured acceptance |
| Workload | conversation / structured / prose — each with its own measured acceptance profile |
| RAM & slots scrubbers | live "what if" curves: experts re-place between tiers, aggregate throughput climbs |

## Files

| File | Role |
|---|---|
| `index.html` | page structure and prose |
| `app.css` | design system (bench-instrument palette; component colors are semantic) |
| `model.js` | **all computation** — pure functions, no DOM, unit-testable in Node |
| `app.js` | rendering, FLIP placement animations, SVG data-flow stage, charts |

`model.js` is the part worth reading: `ARCH`/`DERIVED` (checkpoint geometry), `PACKS`
(measured file bytes), `computePlacement()` (engine placement policy per platform),
`computeTraffic()` (bytes per token / per verify window / per prefill chunk),
`physicsEstimate()` (bytes ÷ bandwidth × efficiency, slowest tier wins), and
`calibrationFactor()` (median of N community runs ÷ physics, shown on every estimate).

Test it:

```bash
node -e "const M=require('./model.js'); console.log(M.estimate({platform:'nvidia',pack:'nvfp4',gpu:'5060ti16',ssd:'gen4',ddr:'6000x2',ramGiB:32,kv:'int8',state:'fp32',context:65536,slots:1,pleIo:'direct',drafter:'dflash2',workload:'conv',stqBpw:3}).decodeTps)"
# → 175  (the measured median for RTX 5060 Ti 16 GB, conversation)
```

## Keeping it honest

- **Calibration is labeled, not hidden.** The byte model under-counts expert-cache reuse
  across windows, so raw physics reads ~20–60% low on this model. For cards with measured
  runs the page multiplies by the measured factor and draws the measured range beside the
  estimate; cards or packs without runs (STQ, GGUF, custom hardware, Apple) show the raw
  physics estimate and say so.
- **Efficiency factors are stated** (VRAM 0.5, PCIe 0.8, SSD 0.85, RAM 0.75, prefill 0.45,
  router locality 0.55, cross-token cache hit 0.75) and live in `model.js → EFF`.
- **Sources are linked** in §7 of the page: checkpoint config, both engines' sources and
  docs, the community benchmark table, and vendor spec pages.

## Updating the numbers

- New measured runs: drop JSON into the same shape as
  `basalt/docs/community/runs/qwen4-35b-a3b/` and refresh `ANCHORS` in `model.js`
  (median / min / max per workload, prefill, acceptance).
- New hardware: add an entry to `GPUS`, `MACS`, `SSDS` or `DDR5` with a `src` string.
- A new model: `ARCH` + `DERIVED` + `PACKS` are the only places geometry lives; the rest
  of the page follows.
