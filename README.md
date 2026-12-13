# Anatomy of a local run

A one-screen animated diagram of how **Qwen4-35B-A3B** maps onto your machine: which bytes
live in VRAM, RAM and NVMe (or one unified pool), how they flow on every token, and what
that costs in tokens per second. Change the hardware, watch the bytes move.

It is grounded in two real inference engines and their measured results:

- **Basalt** — the NVIDIA Blackwell engine (`github.com/jesdga95/basalt`): pack layout,
  memory-placement policy, PLE n-gram I/O modes, and 142 community benchmark runs.
- **Splash** — the Apple Silicon engine (`github.com/incoai/splash`): unified-memory
  budget, ExpertStore streaming, PLE row cache, KV spill policy.

Every architecture number is derived from the official checkpoint config; every pack size
is a measured file size; every speed estimate is checked against measured runs on the same
card. Static site: no build step, no dependencies, no network calls.

## Pages

| Page | What it is |
|---|---|
| `index.html` | **the scene** — one SVG machine (RAM sticks, NVMe stick, GPU card or SoC) with buses, flowing byte-dots, capacity meters, a load → prefill → decode cycle and a tok/s readout. Few words, all picture. |
| `deep.html` | **the workings** — placement tables, per-token byte bills, RAM/slots what-if curves, calibration factors and sources. The scene's numbers come from the same `model.js`. |

## Run it

```bash
python3 -m http.server 8000     # or any static server
# open http://localhost:8000
```

Opening `index.html` straight from disk works too (plain scripts, no modules, no fetch).

### GitHub Pages

Push this directory to a repo and enable Pages on the root. There is nothing to build.
Config state is encoded in the URL hash, so any view can be shared as a link.

## Reading the scene

- **Colors are semantic everywhere**: amber = experts, violet = PLE n-grams, green = KV,
  teal = GDN state, blue = dense weights, cyan = drafters, slate = OS/workspace/pack.
- **Buses carry dots** at a rate bucketed from each link's utilization (redundantly also
  line width and dash speed). The rose bus + tag is the bottleneck link.
- **Meters** under each component fill to its used capacity; segments are the same colors.
- The cycle runs load → prefill → decode; ⟲ replays it. During prefill the KV meter grows.

Controls on the scene: platform (NVIDIA/Apple), GPU or Mac presets, weight pack,
RAM slider, context slider, drafter toggle, PLE→RAM toggle. On Apple the RAM slider
becomes a fixed unified-memory label (capacity follows the Mac preset).

### Test hooks (URL)

| Param | Effect |
|---|---|
| `#p=apple`, `#g=5060ti8`, … | shared hash state (same keys as `deep.html`) |
| `?phase=load\|prefill\|decode` | start at a phase instead of animating into it |
| `?ticks=N` | run the animation loop N steps synchronously (deterministic captures) |
| `?freeze=1` | stop the loop after boot (static capture of a simulated moment) |

## Files

| File | Role |
|---|---|
| `index.html` | the scene: header readout, one `<svg>`, control deck |
| `app.css` | design system (bench-instrument palette; component colors are semantic; reduced-motion + mobile rules) |
| `model.js` | **all computation** — pure functions, no DOM, unit-testable in Node |
| `app.js` | the scene engine: SVG build, bus states, dot particles, phase machine, meters, controls |
| `deep.html` + `deep.css` + `deep.js` | the detailed page (tables, curves, sources) |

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

## Animation notes

- Dots are SVG circles moved along each bus path with `getPointAtLength`; emission rate is
  bucketed (1–4 dots) from utilization, multiplied per phase (load ×5, prefill ×3.2,
  decode ×1), capped at 70 live dots.
- Bus motion is CSS `stroke-dashoffset` at 0.6–0.95 s per dash cycle, slower when the link
  is less utilized — speed is redundantly encoded with dot count and line width.
- `prefers-reduced-motion` drops all motion: static diagram, no dots, phase settles at
  decode. If `requestAnimationFrame` never fires (headless capture, some webviews), an
  interval fallback drives the same step loop.
- Dots are created via `insertAdjacentHTML`, not `createElementNS`: in some engines a
  script-created `<circle>` ends up inert (wrong wrapper, no layout box). The comment in
  `app.js → spawnDot` records this.

## Keeping it honest

- **Calibration is labeled, not hidden.** The byte model under-counts expert-cache reuse
  across windows, so raw physics reads ~20–60% low on this model. For cards with measured
  runs the page multiplies by the measured factor and draws the measured range beside the
  estimate; cards or packs without runs (STQ, GGUF, custom hardware, Apple) show the raw
  physics estimate and say so.
- **Efficiency factors are stated** (VRAM 0.5, PCIe 0.8, SSD 0.85, RAM 0.75, prefill 0.45,
  router locality 0.55, cross-token cache hit 0.75) and live in `model.js → EFF`.
- **Sources are linked** on `deep.html`: checkpoint config, both engines' sources and
  docs, the community benchmark table, and vendor spec pages.

## Updating the numbers

- New measured runs: drop JSON into the same shape as
  `basalt/docs/community/runs/qwen4-35b-a3b/` and refresh `ANCHORS` in `model.js`
  (median / min / max per workload, prefill, acceptance).
- New hardware: add an entry to `GPUS`, `MACS`, `SSDS` or `DDR5` with a `src` string.
- A new model: `ARCH` + `DERIVED` + `PACKS` are the only places geometry lives; the rest
  follows.
