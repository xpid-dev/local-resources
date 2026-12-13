/* ============================================================================
 * app.js — rendering + animation for "Anatomy of a local run".
 * All computation lives in model.js; this file turns it into DOM and motion.
 * ==========================================================================*/
"use strict";
(() => {
const M = window.MODEL;
const { GiB, GB, MiB } = M;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ------------------------------------------------------------------ state */
const DEFAULTS = {
  platform: "nvidia", pack: "nvfp4", gpu: "5060ti16", mac: "m5pro48",
  ssd: "gen4", ddr: "6000x2", ramGiB: 32, ssdGiB: 100,
  kv: "int8", state: "fp32", context: 65536, slots: 1,
  pleIo: "direct", drafter: "dflash2", workload: "conv", stqBpw: 3.0,
};
let cfg = { ...DEFAULTS };
let est = null;                 // latest M.estimate(cfg)
let prevRects = new Map();      // for FLIP placement animation

function machineName() {
  return cfg.platform === "nvidia"
    ? (M.GPUS[cfg.gpu] || M.GPUS.custom).name
    : (M.MACS[cfg.mac] || M.MACS.custom).name;
}
function machineMeta() {
  if (cfg.platform === "nvidia") {
    const g = M.GPUS[cfg.gpu] || M.GPUS.custom;
    const d = M.DDR5[cfg.ddr] || M.DDR5.custom;
    const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
    return `${g.vram} GB VRAM · ${g.bw} GB/s · ${cfg.ramGiB} GiB ${d.name.split(" (")[0]} · ${s.name}`;
  }
  const m = M.MACS[cfg.mac] || M.MACS.custom;
  const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
  return `${m.mem} GB unified · ${m.bw} GB/s · ${s.name}`;
}

/* ------------------------------------------------------------------- hash */
const HASH_KEYS = { platform:"p", pack:"k", gpu:"g", mac:"m", ssd:"s", ddr:"d", ramGiB:"r", ssdGiB:"z",
  kv:"v", state:"st", context:"c", slots:"sl", pleIo:"ple", drafter:"dr", workload:"w", stqBpw:"b" };
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const [k, short] of Object.entries(HASH_KEYS)) {
    if (h.has(short)) {
      const v = h.get(short);
      cfg[k] = (k === "platform" || k === "pack" || k === "gpu" || k === "mac" || k === "ssd" ||
                k === "ddr" || k === "kv" || k === "state" || k === "pleIo" || k === "drafter" || k === "workload")
        ? v : Number(v);
    }
  }
}
let hashTimer = 0;
function writeHash() {
  clearTimeout(hashTimer);
  hashTimer = setTimeout(() => {
    const h = new URLSearchParams();
    for (const [k, short] of Object.entries(HASH_KEYS)) {
      if (cfg[k] !== DEFAULTS[k]) h.set(short, cfg[k]);
    }
    history.replaceState(null, "", h.toString() ? "#" + h.toString() : location.pathname);
  }, 250);
}

/* --------------------------------------------------------------- components */
function componentRows() {
  const pack = M.packSizes(M.PACKS[cfg.pack], cfg.stqBpw);
  const d = M.DERIVED;
  const kvB = d.kvBytesPerToken[cfg.kv];
  const stateB = d.stateBytesPerSlot[cfg.state];
  const actExp = (M.ARCH.topK + M.ARCH.sharedExperts) * d.expertParams * M.ARCH.layers * (pack.expertBytes / d.routedParams);
  return [
    { id: "dense", color: "var(--c-dense)", name: "Dense weights",
      size: M.fmtBytes(pack.denseTotal),
      desc: "Attention, Gated DeltaNet projections, the shared expert, output head and embedding. Read in full on every single token — this is the floor under your decode speed, and it always lives in VRAM (or resident memory)." },
    { id: "experts", color: "var(--c-expert)", name: "Routed experts",
      size: M.fmtBytes(pack.expertBytes),
      desc: `10,240 experts × ${(d.expertParams/1e6).toFixed(1)}M params. Each token routes to the top ${M.ARCH.topK} per layer plus 1 shared. The bulk of the file and the reason RAM size matters: what doesn't fit in VRAM gets pinned in RAM, and what doesn't fit in RAM stays on the SSD.` },
    { id: "ple", color: "var(--c-ple)", name: "PLE n-gram table",
      size: M.fmtBytes(pack.pleBytes),
      desc: `${d.ple.rows.toLocaleString()} rows × ${d.ple.rowDim} values — learned n-gram embeddings ("the engram"), injected at layer 2. Each token reads only ${M.ARCH.ple.rowsPerToken} rows (${M.fmtBytes(M.ARCH.ple.rowsPerToken * d.pleRowBytes[pack.pleFormat])}): enormous on disk, negligible in traffic. It is a storage problem, not a bandwidth problem.` },
    { id: "kv", color: "var(--c-kv)", name: "KV cache",
      size: M.fmtBytes(kvB * cfg.context * cfg.slots),
      desc: `Only the ${M.ARCH.qsaLayers} sparse-attention layers keep a KV cache: ${kvB.toLocaleString()} B/token at ${cfg.kv}. QSA selects at most ${M.ARCH.idxBudget.toLocaleString()} tokens per step, so reads stay small even at 1M context. Grows linearly with context × slots.` },
    { id: "state", color: "var(--c-state)", name: "GDN recurrent state",
      size: M.fmtBytes(stateB * cfg.slots),
      desc: `The ${M.ARCH.gdnLayers} linear-attention layers keep a fixed-size recurrent state instead of a KV cache: ${M.fmtBytes(stateB)} per slot, read and written every token. Constant with context — the price of 1M-token context is near-zero here.` },
    { id: "draft", color: "var(--c-draft)", name: "Drafters",
      size: M.fmtBytes(pack.drafterBytes),
      desc: cfg.platform === "apple"
        ? "The MTP head: proposes the next ~2 tokens so one verified pass emits them all. Costs a little memory and compute (Splash's drafter)."
        : "DFlash 2 block + MTP head: propose the next ~8 tokens so one verified pass emits them all. Costs a little VRAM and compute; roughly doubles decode on this model (measured)." },
    { id: "vision", color: "var(--c-misc)", name: "Vision tower",
      size: M.fmtBytes(pack.visionBytes),
      desc: "0.75B-parameter ViT for images. Loaded on demand; not part of the text decode budget, so it never shows in the per-token bill." },
  ];
}

function packButtons() {
  const packs = [
    ["nvfp4", "NVFP4 · Basalt default", "32.0 GiB pack · 4.5-bit experts + 10.7 GiB engram"],
    ["mxfp8", "MXFP8 · higher fidelity", "57.6 GiB pack · 8-bit experts"],
    ["ggufQ4KXL", "GGUF Q4_K_XL · llama.cpp / Splash", "23.0 GiB main + 10.7 GiB engram"],
    ["stq", "STQ · tunable expert bits", "slider below: 1.5–4.5 bits/weight"],
  ];
  return packs.map(([id, name, sub]) =>
    `<button class="pack-btn" role="radio" data-pack="${id}" aria-checked="${cfg.pack === id}">${name}<span class="pb-size">${sub}</span></button>`).join("");
}

/* ------------------------------------------------------------- stack bar */
function renderStack() {
  const pack = M.packSizes(M.PACKS[cfg.pack], cfg.stqBpw);
  const segs = [
    { id: "dense", label: "Dense", bytes: pack.denseTotal, color: "var(--c-dense)",
      tip: `<b>Dense weights</b> — attention + GDN + shared expert + head + embedding.<span class="tip-formula">Read every token. Always resident.</span>` },
    { id: "experts", label: "Experts", bytes: pack.expertBytes, color: "var(--c-expert)",
      tip: `<b>Routed experts</b> — 10,240 × ${(M.DERIVED.expertParams/1e6).toFixed(1)}M params, top-8+1 shared per token.<span class="tip-formula">${(pack.expertBytes/GB).toFixed(1)} GB = 256 experts × 40 layers × ${M.fmtBytes(pack.expertBytesPerExpert)}</span>` },
    { id: "ple", label: "PLE", bytes: pack.pleBytes, color: "var(--c-ple)",
      tip: `<b>PLE n-gram table</b> — ${M.DERIVED.ple.rows.toLocaleString()} rows × ${M.DERIVED.ple.dim}, ${pack.pleFormat}.<span class="tip-formula">${(pack.pleBytes/GB).toFixed(2)} GB on disk; ${M.fmtBytes(M.ARCH.ple.rowsPerToken * M.DERIVED.pleRowBytes[pack.pleFormat])} read per token</span>` },
    { id: "draft", label: "Draft", bytes: pack.drafterBytes, color: "var(--c-draft)",
      tip: `<b>Drafters</b> — DFlash 2 + MTP head.<span class="tip-formula">Resident; enables ~2× decode.</span>` },
    { id: "mtp", label: "", bytes: pack.mtpBytes, color: "var(--c-draft-dim)",
      tip: `<b>MTP head</b> — the draft model's own layer.<span class="tip-formula">Ships in every pack; used by the MTP drafter.</span>` },
    { id: "vision", label: "", bytes: pack.visionBytes, color: "var(--c-misc)",
      tip: `<b>Vision tower</b> — 0.75B ViT for images.<span class="tip-formula">On demand; not in the text budget.</span>` },
    { id: "ws", label: "", bytes: pack.workspaceBytes, color: "var(--c-misc)",
      tip: `<b>Workspace</b> — compute buffers, arenas, alignment padding.<span class="tip-formula">The residual that makes component sums match the measured file size.</span>` },
  ];
  const total = segs.reduce((a, s) => a + s.bytes, 0);
  const bar = $("#stack-bar");
  bar.innerHTML = segs.map(s => {
    const pct = s.bytes / total * 100;
    const tiny = pct < 4.5;
    return `<div class="stack-seg ${tiny ? "tiny" : ""}" data-id="${s.id}" data-tip="${encodeURIComponent(s.tip)}"
      style="flex-grow:${s.bytes}; background:${s.color}" title="">
      ${tiny ? "" : `<span class="seg-label">${s.label}<span class="seg-pct">${pct.toFixed(pct < 10 ? 1 : 0)}%</span></span>`}
    </div>`;
  }).join("");
  $("#stack-caption").textContent =
    `${cfg.pack === "ggufQ4KXL" ? "GGUF Q4_K_XL" : cfg.pack === "stq" ? `STQ @ ${cfg.stqBpw.toFixed(1)} bpw` : cfg.pack.toUpperCase()} ` +
    `· total on disk ${(total / GiB).toFixed(1)} GiB — the measured ${cfg.pack === "ggufQ4KXL" ? "23.0 GiB main + 10.7 GiB engram" : cfg.pack === "nvfp4" ? "32.0 GiB pack" : cfg.pack === "mxfp8" ? "57.6 GiB pack" : "file"} ` +
    `· active per token ≈ ${M.fmtBytes(pack.densePerToken + (M.ARCH.topK + M.ARCH.sharedExperts) * M.DERIVED.expertParams * M.ARCH.layers * (pack.expertBytes / M.DERIVED.routedParams))} of dense + expert traffic per token`;
  // tooltips
  $$(".stack-seg", bar).forEach(seg => {
    seg.addEventListener("mousemove", e => showTip(e, decodeURIComponent(seg.dataset.tip)));
    seg.addEventListener("mouseleave", hideTip);
  });
}
let tipEl = null;
function showTip(e, html) {
  if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "stack-tip"; document.body.appendChild(tipEl); }
  tipEl.innerHTML = html;
  tipEl.style.display = "block";
  const x = Math.min(e.clientX + 14, innerWidth - 340);
  tipEl.style.left = x + "px";
  tipEl.style.top = (e.clientY + 16) + "px";
}
function hideTip() { if (tipEl) tipEl.style.display = "none"; }

/* ------------------------------------------------------------ layer strip */
function renderLayers() {
  const A = M.ARCH;
  const cells = [];
  for (let l = 0; l < A.layers; l++) {
    const isQsa = l % 4 === 3;
    const ple = l === 1;                       // PLE injects at layer 2 (1-based)
    cells.push(`<div class="lc ${isQsa ? "qsa" : "gdn"}" title="Layer ${l + 1}: ${isQsa ? "Qwen Sparse Attention (QSA) + MoE" : "Gated DeltaNet (GDN) + MoE"}${ple ? " · PLE n-gram injection" : ""}">
      <span class="lc-bar" style="height:${isQsa ? 62 : 46}%"></span>
      ${ple ? '<span class="lc-ple"></span>' : ""}
      <span class="lc-moe"></span>
    </div>`);
  }
  $("#layer-strip").innerHTML = cells.join("");
  $("#layer-legend").innerHTML = `
    <span><span class="dot" style="background:var(--c-state-dim)"></span>GDN · ${A.gdnLayers} layers · fixed state</span>
    <span><span class="dot" style="background:var(--c-kv-dim)"></span>QSA · ${A.qsaLayers} layers · KV cache</span>
    <span><span class="dot" style="background:var(--c-ple)"></span>PLE inject · layer 2</span>
    <span><span class="dot" style="background:var(--c-expert);border-radius:50%"></span>MoE · every layer</span>`;
}

/* --------------------------------------------------------- machine section */
function renderMachine() {
  const grid = $("#machine-grid");
  if (cfg.platform === "nvidia") {
    const g = M.GPUS[cfg.gpu] || M.GPUS.custom;
    const d = M.DDR5[cfg.ddr] || M.DDR5.custom;
    const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
    grid.innerHTML = `
      <div class="mgroup">
        <h3>Graphics card <span class="mg-bw">${g.bw} GB/s · PCIe ${g.pcieGen || 4} ×${g.pcieWidth || 16}</span></h3>
        <div class="preset-chips">
          ${Object.entries(M.GPUS).filter(([k]) => k !== "custom").map(([k, v]) =>
            `<button class="preset-chip" data-gpu="${k}" aria-pressed="${cfg.gpu === k}">${v.name.replace("RTX ", "")}</button>`).join("")}
        </div>
        <div class="field"><label>VRAM (GiB)</label><input type="number" id="in-vram" value="${g.vram}" min="4" max="192" step="1"></div>
        <div class="field"><label>Memory bandwidth (GB/s)</label><input type="number" id="in-bw" value="${g.bw}" min="100" max="4000" step="1"></div>
        <div class="field"><label>PCIe</label><select id="in-pcie">
          ${[3, 4, 5].map(gen => `<option value="${gen}" ${(g.pcieGen || 4) === gen ? "selected" : ""}>Gen${gen}</option>`).join("")}
        </select><span class="unit-hint">lanes: ${g.pcieWidth || 16} · ${(pcieGBs(g.pcieGen || 4, g.pcieWidth || 16)).toFixed(0)} GB/s raw</span></div>
        <div class="field"><label>FP8 tensor (TFLOPS)</label><input type="number" id="in-flops" value="${g.fp8Tflops}" min="10" max="3000" step="0.5"></div>
      </div>
      <div class="mgroup">
        <h3>System memory <span class="mg-bw">${d.bw} GB/s</span></h3>
        <div class="field"><label>Size (GiB)</label><input type="number" id="in-ram" value="${cfg.ramGiB}" min="4" max="512" step="1"></div>
        <div class="field"><label>Preset</label><select id="in-ddr">
          ${Object.entries(M.DDR5).map(([k, v]) => `<option value="${k}" ${cfg.ddr === k ? "selected" : ""}>${v.name}</option>`).join("")}
        </select></div>
        <div class="field"><label>Bandwidth (GB/s, measured beats spec)</label><input type="number" id="in-ram-bw" value="${d.bw}" min="20" max="800" step="1"></div>
      </div>
      <div class="mgroup">
        <h3>NVMe SSD <span class="mg-bw">${s.rbs} GB/s read</span></h3>
        <div class="field"><label>Preset</label><select id="in-ssd">
          ${Object.entries(M.SSDS).filter(([k]) => k !== "apple" && k !== "custom").map(([k, v]) => `<option value="${k}" ${cfg.ssd === k ? "selected" : ""}>${v.name}</option>`).join("")}
        </select></div>
        <div class="field"><label>Capacity (GiB)</label><input type="number" id="in-ssdgib" value="${cfg.ssdGiB}" min="32" max="8000" step="32"></div>
        <div class="field"><label>Seq read (GB/s)</label><input type="number" id="in-ssdbw" value="${s.rbs}" min="1" max="15" step="0.1"></div>
      </div>`;
    $("#machine-note").textContent =
      "Specs: TechPowerUp (GB206/GB203 class), vendor datasheets. PCIe raw = gen × lanes × ~0.99 GB/s per lane per gen step. The estimate uses 80% of raw PCIe, 85% of SSD, 75% of DDR5 — measured engine behavior, not peak sheet numbers.";
    wireMachineNvidia();
  } else {
    const m = M.MACS[cfg.mac] || M.MACS.custom;
    const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
    grid.innerHTML = `
      <div class="mgroup">
        <h3>Apple Silicon <span class="mg-bw">${m.bw} GB/s unified</span></h3>
        <div class="preset-chips">
          ${Object.entries(M.MACS).filter(([k]) => k !== "custom").map(([k, v]) =>
            `<button class="preset-chip" data-mac="${k}" aria-pressed="${cfg.mac === k}">${v.name.replace("Blackwell ", "")}</button>`).join("")}
        </div>
        <div class="field"><label>Unified memory (GB)</label><input type="number" id="in-mem" value="${m.mem}" min="8" max="512" step="1"></div>
        <div class="field"><label>Memory bandwidth (GB/s)</label><input type="number" id="in-mbw" value="${m.bw}" min="50" max="900" step="1"></div>
        <p class="fineprint">There is no VRAM/RAM split on Apple Silicon — one pool, one bandwidth. Splash budgets 90% of it for the model.</p>
      </div>
      <div class="mgroup">
        <h3>Internal SSD <span class="mg-bw">${s.rbs} GB/s read</span></h3>
        <div class="field"><label>Preset</label><select id="in-ssd">
          ${Object.entries(M.SSDS).filter(([k]) => k !== "custom").map(([k, v]) => `<option value="${k}" ${cfg.ssd === k ? "selected" : ""}>${v.name}</option>`).join("")}
        </select></div>
        <div class="field"><label>Seq read (GB/s)</label><input type="number" id="in-ssdbw" value="${s.rbs}" min="1" max="15" step="0.1"></div>
        <p class="fineprint">The ExpertStore streams experts from here on cache miss; the PLE table lives here behind a ≤2M-row cache.</p>
      </div>`;
    $("#machine-note").textContent =
      "Specs: Apple newsroom (M5 Pro 307 GB/s, M5 Max 614 GB/s; M4 family per Apple). DGX Spark GB10: 273 GB/s, 128 GB unified. Splash's measured floors matter more than peak bandwidth — see the method notes.";
    wireMachineApple();
  }
}
function pcieGBs(gen, lanes) {
  const perLane = { 3: 0.985, 4: 1.969, 5: 3.938 }[gen] || 1.969;
  return perLane * lanes;
}
function wireMachineNvidia() {
  const gpuPatch = patch => { Object.assign(cfg, patch); refresh({ machine: true }); };
  $$("[data-gpu]").forEach(b => b.addEventListener("click", () => {
    const g = M.GPUS[b.dataset.gpu];
    gpuPatch({ gpu: b.dataset.gpu, vramOverride: g.vram, bwOverride: g.bw, pcieGen: g.pcieGen, pcieWidth: g.pcieWidth, flopsOverride: g.fp8Tflops });
  }));
  bindNum("in-vram", v => gpuPatch({ vramOverride: v }));
  bindNum("in-bw", v => gpuPatch({ bwOverride: v }));
  bindNum("in-flops", v => gpuPatch({ flopsOverride: v }));
  $("#in-pcie").addEventListener("change", e => gpuPatch({ pcieGen: Number(e.target.value) }));
  bindNum("in-ram", v => gpuPatch({ ramGiB: v }));
  $("#in-ddr").addEventListener("change", e => {
    const d = M.DDR5[e.target.value];
    gpuPatch({ ddr: e.target.value, ramBwOverride: d ? d.bw : cfg.ramBwOverride });
  });
  bindNum("in-ram-bw", v => gpuPatch({ ramBwOverride: v }));
  $("#in-ssd").addEventListener("change", e => gpuPatch({ ssd: e.target.value }));
  bindNum("in-ssdgib", v => gpuPatch({ ssdGiB: v }));
  bindNum("in-ssdbw", v => gpuPatch({ ssdBwOverride: v }));
}
function wireMachineApple() {
  const patch = p => { Object.assign(cfg, p); refresh({ machine: true }); };
  $$("[data-mac]").forEach(b => b.addEventListener("click", () => {
    const m = M.MACS[b.dataset.mac];
    patch({ mac: b.dataset.mac, memOverride: m.mem, bwOverride: m.bw });
  }));
  bindNum("in-mem", v => patch({ memOverride: v }));
  bindNum("in-mbw", v => patch({ bwOverride: v }));
  $("#in-ssd").addEventListener("change", e => patch({ ssd: e.target.value }));
  bindNum("in-ssdbw", v => patch({ ssdBwOverride: v }));
}
function bindNum(id, fn) {
  const el = document.getElementById(id);
  if (el) el.addEventListener("change", () => fn(Number(el.value) || 0));
}

/* ---------------------------------------------------------------- controls */
function renderControls() {
  const ctxOpts = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
  const c = $("#controls");
  c.innerHTML = `
    <div class="ctl">
      <label>Context (tokens) <output>${cfg.context.toLocaleString()}</output></label>
      <input type="range" id="ctl-context" min="0" max="${ctxOpts.length - 1}" step="1"
        value="${Math.max(0, ctxOpts.indexOf(cfg.context))}">
      <span class="ctl-note">QSA keeps reads ≤ ${M.ARCH.idxBudget.toLocaleString()} tokens/step; KV grows ${M.fmtBytes(M.DERIVED.kvBytesPerToken[cfg.kv])}/token.</span>
    </div>
    <div class="ctl">
      <label>Slots (concurrent requests) <output>${cfg.slots}</output></label>
      <input type="range" id="ctl-slots" min="1" max="64" step="1" value="${cfg.slots}">
      <span class="ctl-note">Each slot: +${M.fmtBytes(M.DERIVED.kvBytesPerToken[cfg.kv] * cfg.context)} KV, +${M.fmtBytes(M.DERIVED.stateBytesPerSlot[cfg.state])} state.</span>
    </div>
    <div class="ctl">
      <label>KV precision</label>
      <div class="seg-toggle" data-seg="kv">
        ${["fp16", "int8", "nvfp4"].map(k => `<button data-v="${k}" aria-pressed="${cfg.kv === k}">${k.toUpperCase()}</button>`).join("")}
      </div>
      <span class="ctl-note">${M.fmtBytes(M.DERIVED.kvBytesPerToken.fp16)} / ${M.fmtBytes(M.DERIVED.kvBytesPerToken.int8)} / ${M.fmtBytes(M.DERIVED.kvBytesPerToken.nvfp4)} per token.</span>
    </div>
    <div class="ctl">
      <label>GDN state precision</label>
      <div class="seg-toggle" data-seg="state">
        ${["fp32", "bf16"].map(k => `<button data-v="${k}" aria-pressed="${cfg.state === k}">${k.toUpperCase()}</button>`).join("")}
      </div>
      <span class="ctl-note">Fixed size; read+write every token.</span>
    </div>
    <div class="ctl">
      <label>PLE n-gram table I/O ${cfg.platform === "apple" ? "(Splash: row cache)" : ""}</label>
      ${cfg.platform === "nvidia" ? `
      <div class="seg-toggle" data-seg="pleIo">
        <button data-v="direct" aria-pressed="${cfg.pleIo === "direct"}">SSD direct</button>
        <button data-v="ram" aria-pressed="${cfg.pleIo === "ram"}">RAM-locked</button>
      </div>
      <span class="ctl-note"><code>--ple-io direct</code> reads rows from NVMe on demand; <code>--ple-io ram</code> locks the ${(M.packSizes(M.PACKS[cfg.pack], cfg.stqBpw).pleBytes / GiB).toFixed(1)} GiB table in host RAM.</span>` :
      `<span class="ctl-note">Splash keeps a ≤2M-row cache in front of the SSD-resident table; hit rate follows locality.</span>`}
    </div>
    <div class="ctl">
      <label>Speculative decoding</label>
      <div class="seg-toggle" data-seg="drafter">
        ${(cfg.platform === "apple" ? ["none", "mtp"] : ["none", "mtp", "dflash2"]).map(k => `<button data-v="${k}" aria-pressed="${cfg.drafter === k}">${k === "none" ? "off" : k === "mtp" ? "MTP" : "DFlash 2"}</button>`).join("")}
      </div>
      <span class="ctl-note">${cfg.platform === "apple"
        ? "Splash drafts with the MTP head (≈1.5×); off = 1 token per pass."
        : "DFlash 2 ≈ 2× decode (measured); MTP ≈ 1.5×; off = 1 token per pass."}</span>
    </div>
    <div class="ctl">
      <label>Workload (measured acceptance)</label>
      <div class="seg-toggle" data-seg="workload">
        ${Object.entries(M.WORKLOADS).map(([k, v]) => `<button data-v="${k}" aria-pressed="${cfg.workload === k}" title="${v.desc}">${v.name.split(" ")[0]}</button>`).join("")}
      </div>
      <span class="ctl-note">${M.WORKLOADS[cfg.workload].desc}</span>
    </div>
    ${cfg.pack === "stq" ? `
    <div class="ctl">
      <label>STQ expert precision <output>${cfg.stqBpw.toFixed(1)} bpw</output></label>
      <input type="range" id="ctl-stq" min="1.5" max="4.5" step="0.1" value="${cfg.stqBpw}">
      <span class="ctl-note">Experts: ${(M.packSizes(M.PACKS.stq, cfg.stqBpw).expertBytes / GiB).toFixed(1)} GiB — drag to watch them move between tiers.</span>
    </div>` : ""}`;

  const ctxIdx = $("#ctl-context");
  const ctxVals = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
  ctxIdx.addEventListener("input", () => { cfg.context = ctxVals[Number(ctxIdx.value)]; refresh(); });
  $("#ctl-slots").addEventListener("input", e => { cfg.slots = Number(e.target.value); refresh(); });
  const stq = $("#ctl-stq");
  if (stq) stq.addEventListener("input", () => { cfg.stqBpw = Number(stq.value); refresh(); });
  $$("[data-seg]", c).forEach(seg => {
    seg.addEventListener("click", e => {
      const b = e.target.closest("button[data-v]");
      if (!b) return;
      cfg[seg.dataset.seg] = b.dataset.v;
      refresh();
    });
  });
}

/* ----------------------------------------------------------------- tiers */
function tierMeta() {
  const p = est.placement;
  if (cfg.platform === "nvidia") {
    const g = M.GPUS[cfg.gpu] || M.GPUS.custom;
    const d = M.DDR5[cfg.ddr] || M.DDR5.custom;
    const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
    return {
      vram: { name: "VRAM", meta: `<b>${g.name}</b> · ${g.bw} GB/s · PCIe ${g.pcieGen || 4}×${g.pcieWidth || 16}` },
      ram: { name: "System RAM", meta: `<b>${cfg.ramGiB} GiB</b> · ${(cfg.ramBwOverride || d.bw)} GB/s` },
      ssd: { name: "NVMe SSD", meta: `<b>${cfg.ssdGiB} GiB</b> · ${(cfg.ssdBwOverride || s.rbs)} GB/s read` },
    };
  }
  const m = M.MACS[cfg.mac] || M.MACS.custom;
  const s = M.SSDS[cfg.ssd] || M.SSDS.custom;
  return {
    vram: { name: "Unified memory", meta: `<b>${m.name}</b> · ${m.bw} GB/s · 90% budget = ${((m.mem * 0.9)).toFixed(0)} GB` },
    ram: { name: "—", meta: "no separate tier on Apple Silicon" },
    ssd: { name: "Internal SSD", meta: `<b>ExpertStore + PLE</b> · ${(cfg.ssdBwOverride || s.rbs)} GB/s read` },
  };
}

function renderTiers(opts = {}) {
  const p = est.placement;
  const meta = tierMeta();
  const order = cfg.platform === "apple" ? ["ssd", "vram"] : ["ssd", "ram", "vram"];
  const host = $("#tiers");
  const newRects = new Map();
  host.innerHTML = order.map(tier => {
    const t = p.tiers[tier];
    if (!t) return "";
    const items = t.items.filter(i => i.bytes > 0);
    const used = t.used;
    const cap = t.cap;
    const scale = cap > 0 ? Math.min(1, used / cap) : 0;
    const blocks = items.map((i, idx) => {
      const hPct = cap > 0 ? (i.bytes / cap) * 100 : 0;
      const thin = hPct < 7;
      return `<div class="tblock ${thin ? "thin" : ""}" data-id="${tier}-${i.id}" data-color="${i.color}"
        style="height:${Math.max(hPct, 1.6)}%" title="${i.label}: ${M.fmtBytes(i.bytes)}">
        ${thin ? "" : `<span class="tb-tag">${i.label}</span>`}</div>`;
    }).join("");
    const pctUsed = (used / cap * 100);
    return `<div class="tier" data-tier="${tier}">
      <h3>${meta[tier].name}</h3>
      <div class="tier-meta">${meta[tier].meta}<br>${M.fmtBytes(used)} / ${M.fmtBytes(cap)} (${pctUsed.toFixed(0)}%)</div>
      <div class="tier-bar">${blocks}</div>
      <ul class="tier-items">
        ${items.map(i => {
          const colorVar = { amber: "var(--c-expert)", violet: "var(--c-ple)", "violet-dim": "var(--c-ple-dim)",
            green: "var(--c-kv)", "green-dim": "var(--c-kv-dim)", teal: "var(--c-state)", blue: "var(--c-dense)",
            cyan: "var(--c-draft)", slate: "var(--c-misc)" }[i.color] || "var(--c-misc)";
          return `<li><span><span class="sw" style="background:${colorVar}"></span>${i.label}</span><span class="ti-size">${M.fmtBytes(i.bytes)}</span></li>`;
        }).join("")}
      </ul>
    </div>`;
  }).join("");
  // collect rects for FLIP
  $$(".tblock", host).forEach(b => newRects.set(b.dataset.id, b.getBoundingClientRect()));
  if (opts.animate !== false && !reduceMotion) flipAnimate(newRects, opts.fromSsd);
  prevRects = newRects;
}

function flipAnimate(newRects, fromSsd) {
  const ssdCol = $('[data-tier="ssd"] .tier-bar');
  const ssdRect = ssdCol ? ssdCol.getBoundingClientRect() : null;
  $$(".tblock").forEach((b, i) => {
    const id = b.dataset.id;
    const nr = newRects.get(id);
    if (!nr) return;
    let from = prevRects.get(id);
    if (!from && fromSsd && ssdRect) {
      // new block: fly out of the SSD column
      const sx = ssdRect.width / nr.width, sy = Math.min(1, 24 / nr.height);
      b.animate([
        { transform: `translate(${ssdRect.left - nr.left}px, ${ssdRect.top - nr.top}px) scale(${sx}, ${sy})`, opacity: 0.4 },
        { transform: "none", opacity: 1 },
      ], { duration: 620, delay: 60 + i * 45, easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards" });
      b.classList.add("flying");
      setTimeout(() => b.classList.remove("flying"), 900 + i * 45);
      return;
    }
    if (!from) return;
    const dx = from.left - nr.left, dy = from.top - nr.top;
    const sx = from.width / nr.width, sy = from.height / nr.height;
    if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(sx - 1) < 0.02 && Math.abs(sy - 1) < 0.02) return;
    b.animate([
      { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})` },
      { transform: "none" },
    ], { duration: 550, easing: "cubic-bezier(.2,.7,.2,1)" });
  });
}

/* -------------------------------------------------------------- load log */
function loadLogLines() {
  const p = est.placement;
  const pack = p.pack;
  const packName = cfg.pack === "ggufQ4KXL" ? "Qwen4-35B-A3B.Q4_K_XL.gguf + engram" :
    cfg.pack === "stq" ? `qwen4-35b-a3b.stq-${cfg.stqBpw.toFixed(1)}bpw.basalt` :
    `qwen4-35b-a3b.${cfg.pack}.basalt`;
  const lines = [];
  if (cfg.platform === "nvidia") {
    lines.push(["t", "basalt server · engine starting"]);
    lines.push(["t", `pack: ${packName} (${M.fmtBytes(pack.fileBytes)})`]);
    lines.push(["ok", `dense weights → VRAM (${M.fmtBytes(pack.denseTotal)})`]);
    const s = p.expertSplit;
    lines.push(["ok", `experts: cache ${M.fmtBytes(s.inVram)} in VRAM · ${M.fmtBytes(s.inRam)} pinned in RAM · ${M.fmtBytes(s.onSsd)} on SSD`]);
    lines.push(["t", `PLE n-gram table: ${M.fmtBytes(pack.pleBytes)}, IO mode ${cfg.pleIo} (${cfg.pleIo === "ram" ? "locked in host RAM" : "SSD-resident, rows read on demand"})`]);
    lines.push(["t", `KV pool: ${cfg.kv} · ${cfg.context.toLocaleString()} ctx × ${cfg.slots} slot = ${M.fmtBytes(p.kvBytes)}${p.kvSpill > 0 ? ` (${M.fmtBytes(p.kvSpill)} streamed from pinned RAM)` : ""}`]);
    lines.push(["t", `GDN state: ${cfg.state} · ${M.fmtBytes(p.stateBytes)} (${cfg.slots} slot${cfg.slots > 1 ? "s" : ""})`]);
    if (cfg.drafter !== "none") lines.push(["ok", `drafter: ${cfg.drafter === "dflash2" ? "DFlash 2 + MTP" : "MTP"} (speculative, ${M.fmtBytes(pack.drafterBytes)})`]);
    const warns = p.warnings.filter(w => /SSD|stream/i.test(w));
    warns.slice(0, 2).forEach(w => lines.push(["warn", w]));
    lines.push(["ok", `ready — ${cfg.slots} slot${cfg.slots > 1 ? "s" : ""}, ${cfg.context.toLocaleString()} context · bottleneck: ${est.bottleneck.toUpperCase()}`]);
  } else {
    lines.push(["t", "splash server · Metal engine starting"]);
    lines.push(["t", `model: ${packName} (${M.fmtBytes(pack.fileBytes)})`]);
    lines.push(["ok", `weights resident in unified memory (${M.fmtBytes(pack.denseTotal)} dense + expert store)`]);
    lines.push(["t", `PLE table: ${M.fmtBytes(pack.pleBytes)} on SSD · row cache ≤2M rows`]);
    lines.push(["t", `KV: ${cfg.kv} · ${M.fmtBytes(p.kvBytes)} resident${p.tiers.ssd && p.tiers.ssd.items.some(i => i.id === "kv-spill") ? " + SSD spill" : ""}`]);
    lines.push(["ok", `ready — budget ${M.fmtBytes(p.budget || 0)} of unified memory · bottleneck: ${est.bottleneck.toUpperCase()}`]);
  }
  return lines;
}

function playLoadLog() {
  const log = $("#load-log");
  log.innerHTML = "";
  if (reduceMotion) {
    log.innerHTML = loadLogLines().map(([k, t]) => `<div class="log-line ${k}"><span class="t">${(Math.random() * 3).toFixed(1)}s</span>${t}</div>`).join("");
    return;
  }
  const lines = loadLogLines();
  let i = 0, t = 0;
  const step = () => {
    if (i >= lines.length) return;
    const [k, text] = lines[i];
    t += 0.15 + Math.random() * 0.3;
    const div = document.createElement("div");
    div.className = `log-line ${k}`;
    div.innerHTML = `<span class="t">${t.toFixed(1)}s</span>${text}`;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    i++;
    setTimeout(step, 120 + Math.random() * 200);
  };
  step();
}

/* ------------------------------------------------------------- warnings */
function renderWarnings() {
  const w = est.placement.warnings;
  const host = $("#warnings");
  if (!w.length) { host.innerHTML = ""; return; }
  host.innerHTML = w.map(msg =>
    `<div class="warning ${/spill|stream/i.test(msg) && !/SSD/.test(msg) ? "info" : ""}">
      <span class="w-ico">▲</span><span>${msg}</span></div>`).join("");
}

function renderPolicy() {
  const el = $("#policy-note");
  if (cfg.platform === "nvidia") {
    el.innerHTML = `<b>Placement policy (Basalt).</b> Dense weights and drafters are fixed in VRAM (~4.5 GiB with DFlash 2).
      The expert cache takes what VRAM has left after the KV pool; remaining experts pin into system RAM
      (<code>--ram-reserve-mib</code> keeps 2 GiB for the OS); anything left stays on the SSD and Basalt warns
      <code>N experts on SSD</code>. The PLE table is read from NVMe on demand (<code>--ple-io direct</code>) or locked
      in host RAM (<code>--ple-io ram</code>). KV lives in a VRAM pool; if it doesn't fit, <code>--kv-resident</code>
      streams it from pinned RAM and every QSA read of it crosses PCIe.`;
  } else {
    el.innerHTML = `<b>Placement policy (Splash).</b> One pool: up to 90% of unified memory is the model budget.
      Dense weights stay resident; experts live in an ExpertStore that streams from the internal SSD on cache miss;
      the PLE table sits behind a ≤2M-row cache; KV stays resident up to 64K tokens and spills to SSD beyond.
      There are no PCIe tiers — the only question is how much of the working set fits in the pool, and how fast the
      SSD can feed the misses.`;
  }
}

/* ============================================================== charts */
function chartFrame(svg, { xMin, xMax, yMax, xTicks, yTicks, xLabel, yLabel }) {
  const W = 560, H = 240, L = 46, R = 12, T = 14, B = 34;
  const px = x => L + (x - xMin) / (xMax - xMin) * (W - L - R);
  const py = y => H - B - (y / yMax) * (H - T - B);
  let g = "";
  for (const yt of yTicks) {
    g += `<line class="chart-grid" x1="${L}" y1="${py(yt)}" x2="${W - R}" y2="${py(yt)}"/>
      <text class="chart-axis" x="${L - 6}" y="${py(yt) + 3}" text-anchor="end">${yt >= 1000 ? (yt/1000).toFixed(1)+"K" : yt}</text>`;
  }
  for (const xt of xTicks) {
    g += `<text class="chart-axis" x="${px(xt)}" y="${H - B + 16}" text-anchor="middle">${xt >= 1000 ? (xt/1000).toFixed(0)+"K" : xt}</text>`;
  }
  g += `<text class="chart-axis" x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">${xLabel}</text>
    <text class="chart-axis" x="12" y="${(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 12 ${(T + H - B) / 2})">${yLabel}</text>`;
  svg.innerHTML = g;
  return { px, py, W, H, L, R, T, B };
}

function renderRamChart() {
  const svg = $("#ram-chart");
  const pts = [];
  for (let r = 4; r <= 128; r += 2) {
    const e = M.estimate({ ...cfg, ramGiB: r });
    pts.push([r, e.decodeTps, e.placement.expertSplit.onSsd > 0]);
  }
  const yMax = Math.max(...pts.map(p => p[1])) * 1.12;
  const f = chartFrame(svg, { xMin: 4, xMax: 128, yMax, xTicks: [4, 16, 32, 64, 96, 128], yTicks: niceTicks(yMax, 4), xLabel: "system RAM (GiB)", yLabel: "decode tok/s" });
  const line = pts.map((p, i) => `${i ? "L" : "M"}${f.px(p[0]).toFixed(1)},${f.py(p[1]).toFixed(1)}`).join("");
  const area = line + `L${f.px(128)},${f.py(0)}L${f.px(4)},${f.py(0)}Z`;
  // knee: first RAM where no expert sits on SSD
  const knee = pts.find(p => !p[2]);
  let kneeMark = "";
  if (knee) kneeMark = `<line class="chart-mark" x1="${f.px(knee[0])}" y1="${f.T}" x2="${f.px(knee[0])}" y2="${f.H - f.B}"/>
    <text class="chart-annot" x="${f.px(knee[0]) + 5}" y="${f.T + 10}">experts fit: ${knee[0]} GiB</text>`;
  const cur = M.estimate(cfg);
  const curX = f.px(Math.min(128, Math.max(4, cfg.ramGiB)));
  svg.innerHTML += `
    <path class="chart-area" d="${area}" fill="var(--c-dense)"/>
    <path class="chart-line" d="${line}" stroke="var(--c-dense)"/>
    ${kneeMark}
    <line class="chart-mark" x1="${curX}" y1="${f.T}" x2="${curX}" y2="${f.H - f.B}"/>
    <circle class="chart-dot" cx="${curX}" cy="${f.py(cur.decodeTps)}" r="5" fill="var(--c-alert)"/>
    <text class="chart-annot" x="${curX + 8}" y="${f.py(cur.decodeTps) + 18}">you: ${cur.decodeTps.toFixed(0)} tok/s</text>`;
  $("#ram-scrub").value = cfg.ramGiB;
  $("#ram-scrub-val").textContent = `${cfg.ramGiB} GiB`;
  const note = $("#ram-chart-note");
  if (cfg.platform === "apple") {
    note.textContent = "On Apple Silicon this slider is the whole machine: memory and bandwidth move together, and the ExpertStore absorbs what doesn't fit.";
  } else {
    const s = cur.placement.expertSplit;
    note.textContent = `At ${cfg.ramGiB} GiB: experts split VRAM/RAM/SSD = ${M.fmtBytes(s.inVram)} / ${M.fmtBytes(s.inRam)} / ${M.fmtBytes(s.onSsd)}. ` +
      (s.onSsd > 0 ? "The SSD tail is why small-RAM machines crawl: every miss is an NVMe read." : "Everything fits; extra RAM beyond this buys nothing for this model.");
  }
}
function niceTicks(max, n) {
  const raw = max / n;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s * n >= max) || mag * 10;
  const out = [];
  for (let v = 0; v <= max; v += step) out.push(Math.round(v));
  return out;
}

function renderSlotsChart() {
  const svg = $("#slots-chart");
  const curve = M.aggregateCurve(cfg);
  const pts = curve.pts.slice();
  // extrapolate gently to 64 (labeled)
  const last = pts[pts.length - 1];
  pts.push([64, last[1] * 1.06]);
  const yMax = Math.max(...pts.map(p => p[1])) * 1.15;
  const f = chartFrame(svg, { xMin: 1, xMax: 64, yMax, xTicks: [1, 4, 16, 32, 64], yTicks: niceTicks(yMax, 4), xLabel: "slots (concurrent requests)", yLabel: "aggregate tok/s" });
  // smooth-ish path through points
  const path = pts.map((p, i) => `${i ? "L" : "M"}${f.px(p[0]).toFixed(1)},${f.py(p[1]).toFixed(1)}`).join("");
  const perSlot = pts.map(p => [p[0], p[1] / p[0]]);
  const perPath = perSlot.map((p, i) => `${i ? "L" : "M"}${f.px(p[0]).toFixed(1)},${f.py(p[1]).toFixed(1)}`).join("");
  const curAgg = M.estimate({ ...cfg, slots: cfg.slots });
  const aggAt = interp(pts, cfg.slots);
  const curX = f.px(cfg.slots);
  svg.innerHTML += `
    <path class="chart-area" d="${path}L${f.px(64)},${f.py(0)}L${f.px(1)},${f.py(0)}Z" fill="var(--c-kv)"/>
    <path class="chart-line" d="${path}" stroke="var(--c-kv)"/>
    <path class="chart-line" d="${perPath}" stroke="var(--c-ple)" stroke-dasharray="5 4" opacity=".8"/>
    <line class="chart-mark" x1="${curX}" y1="${f.T}" x2="${curX}" y2="${f.H - f.B}"/>
    <circle class="chart-dot" cx="${curX}" cy="${f.py(aggAt)}" r="5" fill="var(--c-alert)"/>
    <text class="chart-annot" x="${curX + (curX > 420 ? -8 : 8)}" y="${f.py(aggAt) - 10}" text-anchor="${curX > 440 ? "end" : "start"}">${aggAt.toFixed(0)} tok/s aggregate</text>
    <text class="chart-annot" x="${f.px(2)}" y="${f.T + 10}" fill="var(--c-kv)">— aggregate</text>
    <text class="chart-annot" x="${f.px(2)}" y="${f.T + 24}" fill="var(--c-ple)">--- per slot</text>`;
  $("#slots-scrub").value = cfg.slots;
  $("#slots-scrub-val").textContent = `${cfg.slots} slot${cfg.slots > 1 ? "s" : ""}`;
  const kvPerSlot = M.DERIVED.kvBytesPerToken[cfg.kv] * cfg.context;
  $("#slots-chart-note").textContent =
    (curve.measured ? "Measured shape: RTX 5090, NVFP4, DFlash 2 (972 → 2,207 → 4,315 → 5,291 tok/s at 1/4/16/32 slots)." :
     `Extrapolated from the measured 5090 curve × ${(curve.scale).toFixed(2)} bandwidth ratio — treat as indicative.`) +
    ` Each slot adds ${M.fmtBytes(kvPerSlot)} of KV at ${cfg.context.toLocaleString()} context.`;
}
function interp(pts, x) {
  for (let i = 1; i < pts.length; i++) {
    if (x <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
    }
  }
  return pts[pts.length - 1][1];
}

/* ============================================================ traffic table */
function renderTraffic() {
  const t = est.traffic;
  const useWindow = cfg.drafter !== "none";
  const w = t.window, s = t.solo;
  const unit = useWindow ? w : s;
  const toks = useWindow ? w.tokensPerWindow : 1;
  const per = k => unit[k] / toks;                       // per accepted token
  const pack = est.placement.pack;
  const d = M.DERIVED;
  const split = est.placement.expertSplit;
  const frac = {
    vram: split.total ? split.inVram / split.total : 0,
    ram: split.total ? split.inRam / split.total : 0,
    ssd: split.total ? split.onSsd / split.total : 0,
  };
  const kvB = d.kvBytesPerToken[cfg.kv];
  const rows = [
    { k: "Dense weights", sw: "var(--c-dense)", bytes: per("denseVram"), src: "VRAM",
      sub: "all 40 layers, read in full every token" },
    { k: "Active experts", sw: "var(--c-expert)", bytes: per(useWindow ? "expertsWindow" : "expertsActive") ,
      src: `${(frac.vram * 100).toFixed(0)}% VRAM · ${(frac.ram * 100).toFixed(0)}% RAM · ${(frac.ssd * 100).toFixed(0)}% SSD`,
      sub: useWindow ? `top-8+1 × 40 layers; ${w.tokensPerWindow}-token window shares ${M.distinctExperts(w.width * M.ARCH.topK).toFixed(0)} distinct experts/layer × locality` : "top-8+1 × 40 layers, every token" },
    { k: "QSA KV reads", sw: "var(--c-kv)", bytes: per("qsaRead"),
      src: est.placement.kvSpill > 0 ? `VRAM + ${(est.placement.kvSpill / est.placement.kvBytes * 100).toFixed(0)}% via PCIe` : "VRAM",
      sub: `≤${M.ARCH.idxBudget.toLocaleString()}-token budget × ${M.ARCH.qsaLayers} layers × ${kvB.toLocaleString()} B` },
    { k: "GDN state", sw: "var(--c-state)", bytes: per("stateRW"), src: "VRAM",
      sub: `${M.ARCH.gdnLayers} layers × ${M.fmtBytes(d.stateBytesPerSlot[cfg.state])}, read + write` },
    { k: "PLE n-gram rows", sw: "var(--c-ple)", bytes: per("pleRows"),
      src: cfg.pleIo === "ram" && cfg.platform === "nvidia" ? "RAM" : "SSD",
      sub: `${M.ARCH.ple.rowsPerToken} rows × ${M.fmtBytes(d.pleRowBytes[pack.pleFormat])} (16-row lookahead)` },
  ];
  if (useWindow) {
    rows.push({ k: "Drafter (amortized)", sw: "var(--c-draft)", bytes: pack.drafterBytes / toks, src: "VRAM",
      sub: `${cfg.drafter === "dflash2" ? "DFlash 2 block" : "MTP head"} + verify overhead, per accepted token` });
  }
  const totalPer = rows.reduce((a, r) => a + r.bytes, 0);
  const bnTier = est.bottleneck;
  $("#traffic-table").innerHTML = `
    <thead><tr><th>Component</th><th style="text-align:right">Per token</th><th>Where from</th></tr></thead>
    <tbody>
      ${rows.map(r => `<tr class="${r.src.toUpperCase().includes(bnTier.toUpperCase().slice(0,3)) && r.bytes > totalPer * 0.05 ? "bottleneck-row" : ""}">
        <td><span class="sw" style="background:${r.sw}"></span>${r.k}<span class="row-sub">${r.sub}</span></td>
        <td class="num">${M.fmtBytes(r.bytes)}</td>
        <td>${r.src}</td></tr>`).join("")}
      <tr class="total"><td>Total streamed per token</td><td class="num">${M.fmtBytes(totalPer)}</td><td></td></tr>
      ${useWindow ? `<tr><td>Per verified window (${w.width} draft rows → ${w.tokensPerWindow} accepted, ${(w.accept * 100).toFixed(0)}%)</td><td class="num">${M.fmtBytes(unit.total)}</td><td></td></tr>` : ""}
    </tbody>`;
  $("#traffic-mode-label").textContent = useWindow
    ? `· verify window of ${w.tokensPerWindow} (${w.accept.toFixed(1)} accepted, ${cfg.workload})`
    : "· 1 token per pass (speculative decoding off)";
  // tier bars
  const u = est.utilization;
  const bw = est.bw;
  const tiers = [
    ["vram", "VRAM", bw.vram, u.vram, "var(--c-dense)"],
    ["ram", "RAM→GPU", bw.ram, u.ram, "var(--c-state)"],
    ["pcie", "PCIe", bw.pcie, u.pcie, "var(--c-expert)"],
    ["ssd", "SSD", bw.ssd, u.ssd, "var(--c-ple)"],
  ];
  const maxU = Math.max(...tiers.map(t => t[3]), 0.001);
  $("#traffic-total").innerHTML = `<div class="bars">` + tiers.map(([id, name, peak, util, color]) =>
    `<div class="bar-row ${id === bnTier ? "bn" : ""}">
      <span class="bar-k">${name}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${Math.min(100, util / maxU * 100).toFixed(1)}%; background:${color}"></span></span>
      <span class="bar-v">${(est.perSec[id] || 0).toFixed(1)} / ${peak ? peak.toFixed(0) : "–"} GB/s · ${(util * 100).toFixed(0)}%</span>
    </div>`).join("") + `</div>`;
}

/* ------------------------------------------------------------- estimates */
function renderEstimates() {
  const a = est.calib.anchor;
  const wl = cfg.workload;
  const range = a ? (wl === "conv" ? a.conv : wl === "struct" ? a.struct : a.prose) : null;
  const preRange = a ? a.pre16k : null;
  const ttft = cfg.context / Math.max(1, est.prefillTps);
  const cards = [
    { k: "Decode", v: est.decodeTps.toFixed(0), u: "tok/s",
      range: range ? `measured ${range[0]} [${range[1]}–${range[2]}] · n=${a.n}` : null,
      cal: est.calib.reason },
    { k: "Prefill", v: M.fmtTps(est.prefillTps), u: "tok/s",
      range: preRange ? `measured 16K-prompt ${M.fmtTps(preRange[0])} [${M.fmtTps(preRange[1])}–${M.fmtTps(preRange[2])}]` : null,
      cal: `compute-bound: ${M.fmtTps(est.computeTps)} ceiling, expert feed ${est.feedTps === Infinity ? "∞" : M.fmtTps(est.feedTps)} · TTFT ${ttft < 60 ? ttft.toFixed(1) + " s" : (ttft / 60).toFixed(1) + " min"}` },
    { k: "Bytes / token", v: M.fmtBytes(useWindowBytes() / (cfg.drafter !== "none" ? est.tokensPerWindow : 1)), u: "",
      range: null, cal: est.tokensPerWindow > 1 ? `window ${M.fmtBytes(est.traffic.window.total)} ÷ ${est.tokensPerWindow} accepted tokens · ${est.traffic.window.width} draft rows, ${(est.traffic.window.accept * 100).toFixed(0)}% accepted` : "no drafter — 1 token per pass" },
    { k: "Bottleneck", v: tierName(est.bottleneck), u: `${(est.utilization[est.bottleneck] * 100).toFixed(0)}% util`,
      range: null, alert: true,
      cal: bottleneckWhy() },
  ];
  $("#estimate-cards").innerHTML = cards.map(c => `
    <div class="est-card ${c.alert ? "alert" : ""}">
      ${c.range && !c.alert ? '<span class="meas-mark">✓ anchor</span>' : ""}
      <div class="est-k">${c.k}</div>
      <div class="est-v">${c.v} <small>${c.u}</small></div>
      ${c.range ? `<div class="est-range">${c.range}</div>` : ""}
      <div class="est-cal">${c.cal}</div>
    </div>`).join("");
  $("#assumptions").innerHTML = `
    <b>Assumptions.</b> Tier efficiencies: VRAM <code>${M.EFF.vram}</code>, PCIe <code>${M.EFF.pcie}</code>,
    SSD <code>${M.EFF.ssd}</code>, RAM <code>${M.EFF.ram}</code>; router locality <code>${M.EFF.routeLocality}</code>;
    cross-token expert cache hit <code>${M.EFF.cacheHit}</code>. Window sizes and acceptance rates come from the
    measured runs for each workload. The byte model under-counts expert-cache reuse across windows, so physics reads low by roughly 20–60% on this model; ${est.calib.anchor ? "that is exactly what the calibration factor corrects — decode and prefill are scaled to the median of " + est.calib.anchor.n + " community runs on this card (" + cfg.pack.toUpperCase() + ", " + cfg.drafter + "), shown as ×" + est.calib.factor.toFixed(2) + "." : "no measured anchor exists for this configuration, so the raw physics estimate stands — conservative."}`;
}
function useWindowBytes() { return cfg.drafter !== "none" ? est.traffic.window.total : est.traffic.solo.total; }
function tierName(k) { return { vram: "VRAM", ram: "RAM", pcie: "PCIe link", ssd: "SSD" }[k] || k; }
function bottleneckWhy() {
  const u = est.utilization;
  const parts = Object.entries(u).filter(([k]) => k !== "vram" || u[k] >= 0.5).map(([k, v]) => `${tierName(k)} ${(v * 100).toFixed(0)}%`);
  return `Utilization at the current estimate: ${parts.join(" · ")}. The busiest tier sets the token rate.`;
}

/* ---------------------------------------------------------------- lessons */
const LESSONS = [
  { h: "VRAM decides speed, not whether it runs",
    p: `This model runs on 8 GB — with experts and KV streaming from RAM and SSD. But the measured difference between 8 GB and 16 GB is roughly <b>2× the tokens per second</b>: 16 GB holds the dense weights, the hot-expert cache and a 64K KV pool without touching the wire.`,
    try: { gpu: "5060ti8", vramOverride: 8, bwOverride: 268, ramGiB: 32 } },
  { h: "16 GB is the sweet spot for A3B",
    p: `5060 Ti, 5070 Ti and 5080 all land in the <b>175–332 tok/s</b> band with DFlash 2 and 32 GB RAM. A 12 GB card (5070) trades VRAM for bandwidth and measures <i>faster</i> than the 16 GB 5060 Ti — bandwidth beats capacity here once everything fits.`,
    try: { gpu: "5070ti16", ramGiB: 32 } },
  { h: "RAM is the expert tier — ~16 GiB covers everything",
    p: `With the NVFP4 pack, experts are ${(M.packSizes(M.PACKS.nvfp4).expertBytes / GiB).toFixed(1)} GiB. VRAM caches the hot ones; <b>16 GiB of system RAM pins the rest</b>. Beyond that, extra RAM buys nothing for this model. Below ~12 GiB, experts fall to the SSD and decode craters.`,
    try: { ramGiB: 16 } },
  { h: "The engram is a storage problem, not a bandwidth problem",
    p: `The PLE table is <b>${(M.packSizes(M.PACKS.nvfp4).pleBytes / GB).toFixed(1)} GB on disk</b> but each token reads only ${M.ARCH.ple.rowsPerToken} rows — about ${M.fmtBytes(M.ARCH.ple.rowsPerToken * M.DERIVED.pleRowBytes.IQ4_NL)}. <code>--ple-io ram</code> is worth it only when RAM is already spare; otherwise NVMe direct is free speed.`,
    try: { pleIo: "ram", ramGiB: 48 } },
  { h: "Speculative decoding roughly doubles decode",
    p: `Measured on the same hardware: 5060 Ti <b>88 → 175</b>, 5090 <b>241 → 487</b> tok/s with DFlash 2. It costs ~0.6 GiB of VRAM and a little compute; acceptance depends on the workload (code accepts more, prose less).`,
    try: { drafter: "dflash2" } },
  { h: "Prefill is compute-bound, not bandwidth-bound",
    p: `Prefill tok/s scales with <b>tensor TFLOPS</b>, and longer prompts amortize better: the 5090 measures 20.9K tok/s at 16K context but 25.9K at 64K. If you feed long documents, prefill speed — not decode — is your interactive latency.`,
    try: { context: 262144 } },
  { h: "Unified memory changes the question",
    p: `On Apple Silicon there are no tiers — one pool, one bandwidth. Splash budgets 90% of it; the ExpertStore streams experts from the SSD on miss. <b>24 GB is too small, 48 GB is comfortable</b>, and bandwidth (307→614 GB/s from Pro to Max) moves decode almost linearly.`,
    try: { platform: "apple", mac: "m5pro48", ramGiB: 48 } },
  { h: "Slots are nearly free throughput",
    p: `Batched requests share one weight read: measured <b>972 → 2,207 → 5,291 tok/s</b> aggregate at 1/4/32 slots on a 5090. Each slot costs ${M.fmtBytes(M.DERIVED.kvBytesPerToken.int8 * 65536)} of KV at 64K context and 64 MiB of GDN state — cheap, until it isn't.`,
    try: { slots: 4 } },
];
function renderLessons() {
  $("#lessons").innerHTML = LESSONS.map((l, i) => `
    <div class="lesson">
      <h3><span class="ln">${String(i + 1).padStart(2, "0")}</span>${l.h}</h3>
      <p>${l.p}</p>
      ${l.try ? `<div class="lesson-try" data-lesson="${i}">try it →</div>` : ""}
    </div>`).join("");
  $$("[data-lesson]").forEach(el => el.addEventListener("click", () => {
    const l = LESSONS[Number(el.dataset.lesson)];
    Object.assign(cfg, l.try);
    if (l.try.platform === "apple") { delete cfg.vramOverride; delete cfg.bwOverride; }
    refresh({ machine: true, replay: true });
    $("#sec-placement").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
  }));
}

/* ---------------------------------------------------------------- method */
function renderMethod() {
  $("#method-body").innerHTML = `
    <h4>1 · Bytes (exact)</h4>
    <p>Every component size is derived from the official checkpoint config: <code>40 layers = 3×GDN + 1×QSA</code>,
    hidden 2048, 256 experts × ${(M.DERIVED.expertParams / 1e6).toFixed(1)}M params (top-8 + 1 shared), PLE table
    ${M.DERIVED.ple.rows.toLocaleString()} × ${M.DERIVED.ple.dim}, KV ${M.fmtBytes(M.DERIVED.kvBytesPerToken.int8)}/token at int8,
    GDN state ${M.fmtBytes(M.DERIVED.stateBytesPerSlot.fp32)}/slot. Pack sizes are measured file bytes, not estimates —
    the component sums reproduce the downloaded files to within 0.1%.</p>
    <h4>2 · Placement (engine policy)</h4>
    <p>Basalt: fixed ~4.5 GiB VRAM (dense + DFlash 2 + workspace), expert cache in leftover VRAM, RAM expert tier,
    SSD disk tier, PLE direct or RAM-locked, KV pool with <code>--kv-resident</code> streaming.
    Splash: 90% unified-memory budget, ExpertStore streaming, PLE row cache, KV resident to 64K then SSD spill.</p>
    <h4>3 · Time (bytes ÷ bandwidth × efficiency)</h4>
    <p>Per token (or per verified window with a drafter): each tier's bytes divide by its bandwidth × an efficiency
    factor; the slowest tier sets the rate (tiers overlap in flight). Prefill takes <code>min(compute, expert feed)</code>:
    2 × active params per token against FP8 TFLOPS × 0.45, versus the 2048-row chunk's expert bytes over PCIe/SSD.</p>
    <h4>4 · Calibration (measured runs)</h4>
    <p>The byte model under-counts expert-cache reuse across windows: real routers are skewed, hot experts stay in the
    VRAM cache from one window to the next, and batched windows share staged experts. On this model the raw physics reads
    roughly 20–60% low, so for preset cards the estimate is multiplied by <i>median of N community runs ÷ physics at the
    community preset</i> — the factor is shown on every estimate — and the measured range is drawn beside it. Cards or
    packs without runs (STQ, GGUF, custom hardware, Apple) get the raw physics estimate — labeled, conservative.</p>
    <h4>What is approximate</h4>
    <ul>
      <li>Router skew and cache-hit rates are workload averages, not per-prompt.</li>
      <li>Window acceptance (e.g. 2.4 of 8 for conversation) is measured per workload class.</li>
      <li>PCIe/SSD/RAM efficiencies (0.80/0.85/0.75) come from engine behavior, not peak sheets.</li>
      <li>The Apple path reuses the NVIDIA traffic model with unified bandwidth; Splash's own numbers differ by a few percent.</li>
    </ul>
    <p>All of it lives in <code>model.js</code> — pure functions, no DOM, unit-testable. View source.</p>`;
  $("#sources-body").innerHTML = `
    <h4>Architecture <span class="src-tag">spec</span></h4>
    <ul>
      <li><a href="https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json">Qwen/Qwen4-35B-A3B config.json</a> — layer pattern, head/expert geometry, indexer budget, vocab, context.</li>
      <li><a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Model card</a> — 35B total / 3.8B active, Apache-2.0.</li>
    </ul>
    <h4>Engines <span class="src-tag">source</span></h4>
    <ul>
      <li><a href="https://github.com/jesdga95/basalt">Basalt</a> — NVIDIA Blackwell engine. <code>shape.hpp</code>, <code>kernels/ngram.hpp</code>, <code>docs/models/qwen4-35b-a3b.md</code>, <code>docs/model-file/qwen4-35b-a3b.md</code>, <code>docs/running.md</code>.</li>
      <li><a href="https://github.com/incoai/splash">Splash</a> — Apple Silicon engine. <code>docs/server.md</code> (memory plan, ExpertStore, PLE streaming), <code>docs/internals.md</code>.</li>
    </ul>
    <h4>Measured <span class="src-tag">runs</span></h4>
    <ul>
      <li>Basalt community benchmark table — <code>docs/community/runs/qwen4-35b-a3b/</code>, 142 runs, Dec 2026. Medians and ranges shown as anchors.</li>
      <li><a href="https://docs.unsloth.com">Unsloth docs</a> — engram file size (IQ4_NL, 72 B/row) cross-check.</li>
    </ul>
    <h4>Hardware <span class="src-tag">spec</span></h4>
    <ul>
      <li><a href="https://www.techpowerup.com/gpu-specs/">TechPowerUp</a> — RTX 5060 Ti/5070/5080/5090, RTX PRO 6000.</li>
      <li><a href="https://www.apple.com/newsroom/">Apple newsroom</a> — M5 Pro/Max memory bandwidth; M4 family per Apple specs.</li>
    </ul>`;
}

/* ============================================================== refresh */
function refresh(opts = {}) {
  est = M.estimate(cfg);
  writeHash();
  if (opts.machine) renderMachine();
  renderStack();
  renderComponents();
  if (!opts.skipControls) renderControls();
  renderTiers({ animate: opts.tierAnim !== false, fromSsd: opts.replay });
  renderWarnings();
  renderPolicy();
  renderTraffic();
  renderEstimates();
  renderRamChart();
  renderSlotsChart();
  renderStatusbar();
  renderStageReadout();
  updatePackChip();
  if (typeof Stage !== "undefined") Stage.rebuild();
  if (opts.replay) playLoadLog();
}
function renderStageReadout() {
  const w = est.traffic.window, s = est.traffic.solo;
  const unit = cfg.drafter !== "none" ? w : s;
  const toks = cfg.drafter !== "none" ? w.tokensPerWindow : 1;
  const split = est.placement.expertSplit;
  const hit = split.total ? split.inVram / split.total : 0;
  const ttft = cfg.context / Math.max(1, est.prefillTps);
  const cards = [
    ["decode", `~${est.decodeTps.toFixed(0)}`, "tok/s", cfg.drafter === "none" ? "1 token per pass" : `${w.width} draft rows → ~${w.tokensPerWindow} accepted (${(w.accept * 100).toFixed(0)}%)`],
    ["prefill", M.fmtTps(est.prefillTps), "tok/s", `TTFT ${ttft < 60 ? ttft.toFixed(1) + " s" : (ttft / 60).toFixed(1) + " min"} at ${cfg.context.toLocaleString()} ctx`],
    ["bytes / token", M.fmtBytes(unit.total / toks), "", `${cfg.platform === "apple" ? "unified" : "tiered"} memory · ${est.bottleneck} bound`],
    ["expert cache hit", `${(hit * 100).toFixed(0)}`, "% in VRAM", `${M.fmtBytes(split.inRam)} pinned in RAM · ${M.fmtBytes(split.onSsd)} on SSD`],
    ["PLE read / token", M.fmtBytes(unit.pleRows / toks), "", `${M.ARCH.ple.rowsPerToken} rows × ${M.fmtBytes(M.DERIVED.pleRowBytes[est.placement.pack.pleFormat])}`],
    ["KV / token", M.fmtBytes(M.DERIVED.kvBytesPerToken[cfg.kv]), "", `QSA reads ≤${M.ARCH.idxBudget.toLocaleString()} tok/step`],
  ];
  $("#stage-readout").innerHTML = cards.map(([k, v, u, sub], i) => `
    <div class="ro-card ${i === 2 && est.bottleneck !== "vram" ? "alert" : ""}">
      <div class="ro-k">${k}</div>
      <div class="ro-v">${v} <small>${u}</small></div>
      <div class="ro-k" style="margin-top:4px">${sub}</div>
    </div>`).join("");
}
function renderStatusbar() {
  $("#sb-machine").innerHTML = `<span class="sb-k">machine</span> <b>${machineName()}</b>`;
  $("#sb-tps").innerHTML = `<span class="sb-k">decode</span> <b>~${est.decodeTps.toFixed(0)} tok/s</b>`;
  const bn = est.bottleneck;
  $("#sb-bn").innerHTML = `<span class="sb-k">bottleneck</span> <b class="${bn === "vram" ? "ok" : "warn"}">${tierName(bn)} · ${(est.utilization[bn] * 100).toFixed(0)}%</b>`;
}
function renderComponents() {
  $("#component-list").innerHTML = componentRows().map(c => `
    <div class="comp">
      <span class="swatch" style="background:${c.color}"></span>
      <div><h4>${c.name}</h4><p>${c.desc}</p></div>
      <span class="comp-size">${c.size}</span>
    </div>`).join("");
}

/* boot extras */
function renderHeroChips() {
  const chips = [
    `<span class="chip"><span class="dot" style="background:var(--c-dense)"></span><b>35.3B</b> main + <b>20.5B</b> PLE values</span>`,
    `<span class="chip"><span class="dot" style="background:var(--c-expert)"></span><b>3.8B</b> active per token</span>`,
    `<span class="chip"><span class="dot" style="background:var(--c-state)"></span><b>40</b> layers · 3 GDN + 1 QSA</span>`,
    `<span class="chip"><span class="dot" style="background:var(--c-ple)"></span><b>256</b> experts · top-8 + 1 shared</span>`,
    `<span class="chip"><span class="dot" style="background:var(--c-kv)"></span><b>1M</b> context</span>`,
    `<span class="chip" id="chip-pack"></span>`,
  ];
  $("#hero-chips").innerHTML = chips.join("");
}
function updatePackChip() {
  const pack = M.packSizes(M.PACKS[cfg.pack], cfg.stqBpw);
  const el = $("#chip-pack");
  if (el) el.innerHTML = `<span class="dot" style="background:var(--c-misc)"></span>your pack: <b>${cfg.pack === "ggufQ4KXL" ? "GGUF Q4_K_XL" : cfg.pack === "stq" ? "STQ " + cfg.stqBpw.toFixed(1) + " bpw" : cfg.pack.toUpperCase()}</b> · ${(pack.fileBytes / GiB).toFixed(1)} GiB`;
}
function renderPackRow() {
  $("#pack-row").innerHTML = packButtons();
  $$("#pack-row .pack-btn").forEach(b => b.addEventListener("click", () => {
    cfg.pack = b.dataset.pack;
    renderPackRow();
    refresh({ replay: true });
  }));
}

/* ============================================================== stage engine */
const Stage = {
  mode: "decode",
  running: false,
  visible: true,
  raf: 0, lastT: 0,
  particles: [],
  paths: {}, pathLens: {},
  spawnAcc: {},
  cyc: 0,

  rebuild() { this.draw(); },

  draw() {
    const zones = $("#stage-zones"), links = $("#stage-links"), labels = $("#stage-labels");
    const p = est.placement;
    const isApple = cfg.platform === "apple";
    const Z = {
      ssd: { x: 24, y: 108, w: 252, h: 348 },
      ram: { x: 372, y: 108, w: 252, h: 348 },
      vram: { x: 720, y: 68, w: 416, h: 428 },
    };
    if (isApple) { Z.ram.w = 0; Z.ssd.x = 60; Z.vram.x = 480; Z.vram.w = 620; }
    let zHTML = "", lHTML = "", labHTML = "";
    const zone = (key, title, sub) => {
      const z = Z[key];
      if (!z.w) return "";
      const fill = key === "vram" ? "url(#g-vram)" : key === "ram" ? "url(#g-ram)" : "url(#g-ssd)";
      return `<rect class="zone" x="${z.x}" y="${z.y}" width="${z.w}" height="${z.h}" rx="10" fill="${fill}"/>
        <text class="zone-label" x="${z.x + 16}" y="${z.y + 26}">${title}</text>
        <text class="zone-sub" x="${z.x + 16}" y="${z.y + 44}">${sub}</text>`;
    };
    const ssdBw = cfg.ssdBwOverride || (M.SSDS[cfg.ssd] || M.SSDS.custom).rbs;
    zHTML += zone("ssd", isApple ? "Internal SSD" : "NVMe SSD", `${ssdBw} GB/s · pack + PLE live here`);
    if (!isApple) zHTML += zone("ram", "System RAM", `${cfg.ramGiB} GiB · expert tier`);
    const gpuBw = isApple ? (M.MACS[cfg.mac] || M.MACS.custom).bw : (M.GPUS[cfg.gpu] || M.GPUS.custom).bw;
    zHTML += zone("vram", isApple ? "Unified memory · GPU" : "VRAM · GPU", `${gpuBw} GB/s · compute`);

    const link = (id, d, label, lx, ly) => {
      lHTML += `<path id="link-${id}" class="link-path" d="${d}"/>`;
      labHTML += `<text class="link-label" x="${lx}" y="${ly}">${label}</text>`;
    };
    if (isApple) {
      link("store", `M ${Z.ssd.x + Z.ssd.w} 282 C ${Z.ssd.x + Z.ssd.w + 80} 282, ${Z.vram.x - 80} 282, ${Z.vram.x} 282`, "", 0, 0);
      labHTML += `<text class="link-label" x="${(Z.ssd.x + Z.ssd.w + Z.vram.x) / 2}" y="268" text-anchor="middle">ExpertStore stream + PLE rows</text>`;
    } else {
      const g = M.GPUS[cfg.gpu] || M.GPUS.custom;
      const gapA = Z.ssd.x + Z.ssd.w, gapB = Z.ram.x;
      link("staged", `M ${gapA} 300 C ${gapA + 40} 300, ${gapB - 40} 300, ${gapB} 300`, "", 0, 0);
      labHTML += `<text class="link-label" x="${(gapA + gapB) / 2}" y="282" text-anchor="middle">staged</text>
        <text class="link-label" x="${(gapA + gapB) / 2}" y="322" text-anchor="middle">experts+PLE</text>`;
      link("pcie", `M ${Z.ram.x + Z.ram.w} 272 L ${Z.vram.x} 272`, "", 0, 0);
      labHTML += `<text class="link-label" x="${(Z.ram.x + Z.ram.w + Z.vram.x) / 2}" y="258" text-anchor="middle">PCIe ${cfg.pcieGen || g.pcieGen || 4} ×${cfg.pcieWidth || g.pcieWidth || 16}</text>`;
      const midX = (gapA + Z.vram.x) / 2;
      link("direct", `M ${gapA} 420 C ${gapA + 120} 560, ${Z.vram.x - 120} 560, ${Z.vram.x} 420`, "", 0, 0);
      labHTML += `<text class="link-label" x="${midX}" y="590" text-anchor="middle">PLE direct read (Qwen4) — rows skip RAM</text>`;
    }

    // SSD / RAM interiors: horizontal stacked bar + item list
    const colors2 = { amber: "var(--c-expert)", violet: "var(--c-ple)", green: "var(--c-kv)", teal: "var(--c-state)",
      blue: "var(--c-dense)", cyan: "var(--c-draft)", slate: "var(--c-misc)", "violet-dim": "var(--c-ple-dim)", "green-dim": "var(--c-kv-dim)" };
    const zoneBar = (key, tierKey) => {
      const z = Z[key];
      if (!z.w) return "";
      const t = p.tiers[tierKey];
      if (!t) return "";
      const items = t.items.filter(i => i.bytes > 0);
      const bx = z.x + 16, by = z.y + 60, bw = z.w - 32, bh = 20;
      let cx = bx, out = "";
      for (const i of items) {
        const w = Math.max(2, i.bytes / t.cap * bw);
        out += `<rect x="${cx}" y="${by}" width="${w}" height="${bh}" rx="3" fill="${colors2[i.color] || "var(--c-misc)"}" opacity=".8"><title>${i.label}: ${M.fmtBytes(i.bytes)}</title></rect>`;
        cx += w + 2;
      }
      let ty = by + bh + 24;
      for (const i of items.slice(0, 7)) {
        out += `<circle cx="${bx + 4}" cy="${ty - 3}" r="4" fill="${colors2[i.color] || "var(--c-misc)"}"/>
          <text class="zone-sub" x="${bx + 14}" y="${ty}">${i.label.length > 24 ? i.label.slice(0, 23) + "…" : i.label}</text>
          <text class="zone-sub" x="${z.x + z.w - 16}" y="${ty}" text-anchor="end" opacity=".75">${M.fmtBytes(i.bytes)}</text>`;
        ty += 26;
      }
      out += `<text class="zone-sub" x="${bx}" y="${z.y + z.h - 16}" opacity=".7">${M.fmtBytes(t.used)} of ${M.fmtBytes(t.cap)} used</text>`;
      return out;
    };
    zHTML += zoneBar("ssd", "ssd");
    zHTML += zoneBar("ram", "ram");

    // VRAM interior: compute block + resident mini bar + verify-window strip
    const vz = Z.vram;
    const compX = vz.x + 16, compY = vz.y + 58, compW = vz.w - 32, compH = 54;
    labHTML += `
      <rect class="node-box" x="${compX}" y="${compY}" width="${compW}" height="${compH}" rx="6"/>
      <text class="node-title" x="${compX + 12}" y="${compY + 21}">tensor cores · 40-layer pipeline</text>
      <text class="node-sub" x="${compX + 12}" y="${compY + 38}" id="stage-compute-sub">—</text>`;
    const barX = compX, barY = compY + compH + 18, barW = compW, barH = 26;
    const items = (p.tiers.vram ? p.tiers.vram.items : []).filter(i => i.bytes > 0);
    const capV = p.tiers.vram ? p.tiers.vram.cap : 1;
    let bx = barX;
    const colors = { amber: "var(--c-expert)", violet: "var(--c-ple)", green: "var(--c-kv)", teal: "var(--c-state)",
      blue: "var(--c-dense)", cyan: "var(--c-draft)", slate: "var(--c-misc)", "violet-dim": "var(--c-ple-dim)", "green-dim": "var(--c-kv-dim)" };
    items.forEach(i => {
      const w = Math.max(2, i.bytes / capV * barW);
      labHTML += `<rect x="${bx}" y="${barY}" width="${w}" height="${barH}" rx="3" fill="${colors[i.color] || "var(--c-misc)"}" opacity=".85"><title>${i.label}: ${M.fmtBytes(i.bytes)}</title></rect>`;
      bx += w + 2;
    });
    labHTML += `<text class="node-sub" x="${barX}" y="${barY + barH + 16}">resident: ${items.map(i => i.label.split(" ")[0].toLowerCase()).join(" · ")}</text>`;
    const wsY = barY + barH + 40;
    labHTML += `<g id="stage-window">`;
    for (let i = 0; i < 8; i++) {
      labHTML += `<rect class="win-cell" data-i="${i}" x="${compX + i * (compW / 8)}" y="${wsY}" width="26" height="16" rx="3" fill="var(--panel-2)" stroke="var(--line)"/>`;
    }
    labHTML += `<text class="node-sub" id="stage-window-label" x="${compX}" y="${wsY + 30}">verify window</text></g>`;
    // per-token bill: stacked bar of what one token streams
    const unitB = cfg.drafter !== "none" ? est.traffic.window : est.traffic.solo;
    const toksB = cfg.drafter !== "none" ? unitB.tokensPerWindow : 1;
    const bill = [
      ["dense", unitB.denseVram / toksB, "var(--c-dense)"],
      ["experts", (unitB.expertsWindow || unitB.expertsActive) / toksB, "var(--c-expert)"],
      ["qsa", unitB.qsaRead / toksB, "var(--c-kv)"],
      ["state", unitB.stateRW / toksB, "var(--c-state)"],
      ["ple", unitB.pleRows / toksB, "var(--c-ple)"],
    ];
    const billTotal = bill.reduce((s2, b) => s2 + b[1], 0);
    const billY = wsY + 52;
    let bcx = compX;
    labHTML += `<text class="node-sub" x="${compX}" y="${billY - 8}">the bill — one token streams:</text>`;
    for (const [name, bytes, color] of bill) {
      const w = Math.max(2, bytes / billTotal * compW);
      labHTML += `<rect x="${bcx}" y="${billY}" width="${w}" height="18" rx="3" fill="${color}" opacity=".85"><title>${name}: ${M.fmtBytes(bytes)}</title></rect>`;
      bcx += w + 2;
    }
    let lgx = compX, lgy = billY + 34;
    bill.forEach(([name, bytes, color], bi) => {
      if (bi === 3) { lgx = compX; lgy += 18; }
      labHTML += `<circle cx="${lgx + 4}" cy="${lgy - 3}" r="4" fill="${color}"/>
        <text class="node-sub" x="${lgx + 12}" y="${lgy}">${name} ${M.fmtBytes(bytes)}</text>`;
      lgx += 12 + (name.length + M.fmtBytes(bytes).length + 2) * 5.4 + 16;
    });

    zones.innerHTML = zHTML;
    links.innerHTML = lHTML;
    labels.innerHTML = labHTML;

    this.paths = {}; this.pathLens = {};
    ["staged", "pcie", "direct", "store"].forEach(id => {
      const el = document.getElementById("link-" + id);
      if (el) { this.paths[id] = el; this.pathLens[id] = el.getTotalLength(); }
    });
    this.cyc = 0;
    this.setCaption();
  },

  setCaption() {
    if (!est) return;
    const cap = $("#stage-caption");
    if (this.mode === "decode") {
      const w = est.traffic.window;
      cap.textContent = cfg.drafter === "none"
        ? "Decode: one pass per token. Every token streams dense + active experts + state + a QSA slice."
        : `Decode: the drafter proposes ${w.width} rows; one verified pass emits ~${w.tokensPerWindow} (${(w.accept * 100).toFixed(0)}% acceptance, ${cfg.workload}). Particles = bytes; rate ∝ tier utilization.`;
    } else if (this.mode === "prefill") {
      cap.textContent = `Prefill: ${cfg.context.toLocaleString()} prompt tokens in 2048-row chunks. Compute-bound; the expert feed (${M.fmtBytes(est.traffic.prefill.expertBytesPerChunk)}/chunk) races the tensor cores across ${cfg.platform === "apple" ? "the SSD" : "PCIe + SSD"}.`;
    } else {
      cap.textContent = "Load: the pack file splits into components and lands where the engine puts them.";
    }
  },

  spawn(linkId, color, r) {
    if (reduceMotion || !this.paths[linkId]) return;
    if (this.particles.length > 240) return;
    const path = this.paths[linkId];
    const len = this.pathLens[linkId];
    const c = document.createElementNS("http://www.w3.org/0000/svg", "circle");
    c.setAttribute("r", r);
    c.setAttribute("fill", color);
    c.setAttribute("class", "particle");
    c.setAttribute("filter", "url(#glow)");
    $("#stage-particles-g").appendChild(c);
    this.particles.push({ el: c, path, len, t: 0, speed: 140 + Math.random() * 120, jitter: (Math.random() - 0.5) * 6 });
  },

  tick(ts) {
    if (!this.running) return;
    const dt = Math.min(0.05, (ts - this.lastT) / 1000 || 0.016);
    this.lastT = ts;
    if (this.visible && document.visibilityState === "visible" && !reduceMotion) {
      if (this.mode === "decode") this.tickDecode(dt);
      else if (this.mode === "prefill") this.tickPrefill(dt);
      else this.tickLoad(dt);
      this.moveParticles(dt);
    }
    this.raf = requestAnimationFrame(t => this.tick(t));
  },

  rateFor(key, perSec) {
    this.spawnAcc[key] = (this.spawnAcc[key] || 0) + perSec;
  },
  drainSpawns(key, link, color, r) {
    while (this.spawnAcc[key] >= 1) { this.spawnAcc[key] -= 1; this.spawn(link, color, r); }
  },

  tickDecode(dt) {
    const u = est.utilization;
    const emit = (util, mult, color, link, r) => {
      this.rateFor("d" + link + color, util * 26 * mult * dt);
      this.drainSpawns("d" + link + color, link, color, r);
    };
    if (cfg.platform === "apple") {
      emit(Math.max(u.ssd, u.ram), 1.2, "var(--c-expert)", "store", 3);
      emit(u.ssd, 0.7, "var(--c-ple)", "store", 2.2);
    } else {
      emit(u.pcie, 1, "var(--c-expert)", "pcie", 3);
      emit(u.ram, 1, "var(--c-expert)", "staged", 2.6);
      emit(u.ssd, 0.8, "var(--c-ple)", "direct", 2.2);
    }
    // verify window cycle
    this.cyc += dt / 1.9;
    const cells = $$("#stage-window .win-cell");
    const W = est.traffic.window.width;
    const phase = this.cyc % 1;
    const acceptN = cfg.drafter === "none" ? 1 : Math.max(1, Math.round(est.traffic.window.tokensPerWindow));
    cells.forEach((c, i) => {
      if (i >= W) { c.setAttribute("opacity", "0.18"); c.setAttribute("fill", "var(--panel-2)"); return; }
      c.setAttribute("opacity", "1");
      if (phase * (W + 2) <= i) { c.setAttribute("fill", "var(--panel-2)"); return; }
      const decideAt = (i + 1) / (W + 2);
      if (phase < decideAt + 0.12) c.setAttribute("fill", "var(--c-draft)");
      else if (cfg.drafter === "none") c.setAttribute("fill", "var(--c-kv)");
      else if (i < acceptN) c.setAttribute("fill", "var(--c-kv)");
      else c.setAttribute("fill", "rgba(251,113,133,.5)");
    });
    const wl = $("#stage-window-label");
    if (wl) wl.textContent = cfg.drafter === "none"
      ? "1 token per pass"
      : `window ${Math.floor(this.cyc) + 1} · ${acceptN}/${W} accepted · ~${est.decodeTps.toFixed(0)} tok/s`;
    const cs = $("#stage-compute-sub");
    if (cs) cs.textContent = `${est.perSec.vram.toFixed(1)} GB/s from ${cfg.platform === "apple" ? "unified memory" : "VRAM"} · ${(est.utilization.vram * 100).toFixed(0)}% of peak`;
    this.updateLinks();
  },

  tickPrefill(dt) {
    this.cyc += dt / 7;
    const phase = this.cyc % 1;
    const chunks = Math.max(1, Math.ceil(cfg.context / 2048));
    const done = Math.min(chunks, Math.floor(phase * chunks) + 1);
    const u = est.utilization;
    const emit = (util, mult, color, link, r) => {
      this.rateFor("p" + link + color, Math.min(1, util) * 20 * mult * dt);
      this.drainSpawns("p" + link + color, link, color, r);
    };
    if (cfg.platform === "apple") {
      emit(u.ssd + 0.25, 2.2, "var(--c-expert)", "store", 3.4);
      emit(u.ssd + 0.2, 1.6, "var(--c-expert)", "store", 2.8);
      emit(u.ssd + 0.15, 0.8, "var(--c-ple)", "store", 2);
    } else {
      emit(u.pcie + 0.25, 2.2, "var(--c-expert)", "pcie", 3.4);
      emit(u.ssd + 0.2, 1.6, "var(--c-expert)", "staged", 2.8);
      emit(u.ssd + 0.15, 0.8, "var(--c-ple)", "direct", 2);
    }
    const cs = $("#stage-compute-sub");
    if (cs) cs.textContent = `chunk ${done}/${chunks} · ${M.fmtTps(est.prefillTps)} tok/s · compute ceiling ${M.fmtTps(est.computeTps)}`;
    const wl = $("#stage-window-label");
    if (wl) wl.textContent = `prompt ${Math.min(cfg.context, Math.round(phase * cfg.context)).toLocaleString()} / ${cfg.context.toLocaleString()} tokens`;
    this.updateLinks();
  },

  tickLoad(dt) {
    this.cyc += dt / 5;
    const phase = Math.min(1, this.cyc);
    if (phase < 0.5 && Math.random() < dt * 14) {
      this.spawn(cfg.platform === "apple" ? "store" : "staged", "var(--c-misc)", 3.4);
      this.spawn(cfg.platform === "apple" ? "store" : "pcie", "var(--c-dense)", 2.6);
    }
    const cs = $("#stage-compute-sub");
    if (cs) cs.textContent = phase < 1 ? `loading… ${(phase * 100).toFixed(0)}%` : "ready";
    this.updateLinks();
  },

  moveParticles(dt) {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.t += (p.speed * dt) / p.len;
      if (p.t >= 1) { p.el.remove(); this.particles.splice(i, 1); continue; }
      const pt = p.path.getPointAtLength(p.t * p.len);
      p.el.setAttribute("cx", pt.x + p.jitter);
      p.el.setAttribute("cy", pt.y + p.jitter * 0.6);
      p.el.setAttribute("opacity", String(Math.min(1, (1 - p.t) * 4, p.t * 8)));
    }
  },

  updateLinks() {
    const u = est.utilization;
    const set = (id, util) => {
      const el = this.paths[id];
      if (!el) return;
      el.style.stroke = util > 0.66 ? "var(--c-alert)" : util > 0.33 ? "var(--c-expert)" : "var(--line)";
      el.classList.toggle("hot", util > 0.5);
    };
    if (cfg.platform === "apple") set("store", Math.max(u.ssd, u.ram));
    else { set("staged", u.ram); set("pcie", u.pcie); set("direct", u.ssd); }
  },

  setMode(mode) {
    this.mode = mode;
    this.cyc = 0;
    this.particles.forEach(p => p.el.remove());
    this.particles = [];
    $$(".stage-modes button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
    this.setCaption();
    if (!this.running) this.start();
  },

  start() {
    if (this.running) return;
    this.running = true;
    this.lastT = performance.now();
    this.raf = requestAnimationFrame(t => this.tick(t));
  },
};

/* ================================================================== init */
readHash();
renderHeroChips();
renderLayers();
renderLessons();
renderMethod();
renderMachine();
renderPackRow();

/* platform tabs */
$$(".platform-toggle button").forEach(b => b.addEventListener("click", () => {
  if (cfg.platform === b.dataset.platform) return;
  cfg.platform = b.dataset.platform;
  $$(".platform-toggle button").forEach(x => x.setAttribute("aria-selected", String(x === b)));
  if (cfg.platform === "apple") {
    for (const k of ["vramOverride", "bwOverride", "pcieGen", "pcieWidth", "flopsOverride", "ramBwOverride", "ssdBwOverride"]) delete cfg[k];
    if (cfg.ssd !== "apple" && cfg.ssd !== "custom") cfg.ssd = "apple";
    if (cfg.drafter === "dflash2") cfg.drafter = "mtp";
  } else if (cfg.ssd === "apple") {
    cfg.ssd = "gen4";
  }
  renderMachine();
  refresh({ replay: true });
}));

/* scrubbers: skip control re-render so the drag isn't interrupted */
$("#ram-scrub").addEventListener("input", e => {
  cfg.ramGiB = Number(e.target.value);
  $("#ram-scrub-val").textContent = `${cfg.ramGiB} GiB`;
  refresh({ skipControls: true, tierAnim: false });
});
$("#slots-scrub").addEventListener("input", e => {
  cfg.slots = Number(e.target.value);
  $("#slots-scrub-val").textContent = `${cfg.slots} slot${cfg.slots > 1 ? "s" : ""}`;
  refresh({ skipControls: true, tierAnim: false });
});

/* stage wiring */
$$(".stage-modes button").forEach(b => b.addEventListener("click", () => Stage.setMode(b.dataset.mode)));
$("#stage-drafter").addEventListener("change", e => {
  cfg.drafter = e.target.checked ? "dflash2" : "none";
  refresh();
});
$("#stage-particles").addEventListener("change", e => {
  const g = $("#stage-particles-g");
  if (g) g.style.display = e.target.checked ? "" : "none";
});
$("#stage-replay").addEventListener("click", () => { Stage.setMode("load"); playLoadLog(); });

/* pause the stage when offscreen */
new IntersectionObserver(entries => { Stage.visible = entries[0].isIntersecting; }, { threshold: 0.05 }).observe($("#sec-stage"));

/* first paint + first load-log playback when §3 is seen */
$("#stage-drafter").checked = cfg.drafter === "dflash2";
$$(".platform-toggle button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.platform === cfg.platform)));
refresh({});

/* test hooks: ?mode=prefill|load, ?platform=apple */
const q = new URLSearchParams(location.search);
if (q.get("platform") === "apple") {
  cfg.platform = "apple";
  for (const k of ["vramOverride", "bwOverride", "pcieGen", "pcieWidth", "flopsOverride", "ramBwOverride", "ssdBwOverride"]) delete cfg[k];
  cfg.ssd = "apple";
  if (cfg.drafter === "dflash2") cfg.drafter = "mtp";
  $$(".platform-toggle button").forEach(x => x.setAttribute("aria-selected", String(x.dataset.platform === "apple")));
  renderMachine();
  refresh({});
}
Stage.setMode(q.get("mode") || "decode");
Stage.start();

const io = new IntersectionObserver(entries => {
  if (entries[0].isIntersecting) { playLoadLog(); io.disconnect(); }
}, { threshold: 0.25 });
io.observe($("#sec-placement"));

})();
