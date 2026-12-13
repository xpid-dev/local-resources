/* ============================================================================
 * app.js — one animated machine diagram.
 *
 * The scene is drawn once per platform; every config change only re-fills the
 * meters, re-labels the buses and re-buckets the flow rate. Bytes are dots
 * riding the bus paths: rate maps to a discrete bucket (0-4 dots per bus),
 * which also sets the dash-flow speed — the two animation contracts from the
 * diagram-craft writeups (dashoffset period = dasharray period; dots split
 * per hop, never through a component).
 *
 * All numbers come from model.js (measured packs, engine placement policies,
 * calibration to community runs). This file draws.
 * ==========================================================================*/
"use strict";
(() => {
const M = window.MODEL;
const { GiB } = M;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const DEFAULTS = {
  platform: "nvidia", pack: "nvfp4", gpu: "5060ti16", mac: "m5pro48",
  ssd: "gen4", ddr: "6000x2", ramGiB: 32, ssdGiB: 100,
  kv: "int8", state: "fp32", context: 65536, slots: 1,
  pleIo: "direct", drafter: "dflash2", workload: "conv", stqBpw: 3.0,
};
let cfg = { ...DEFAULTS };
let est = null;

/* hash state (shared with deep.html) */
const HK = { platform:"p", pack:"k", gpu:"g", mac:"m", ssd:"s", ddr:"d", ramGiB:"r", ssdGiB:"z",
  kv:"v", state:"st", context:"c", slots:"sl", pleIo:"ple", drafter:"dr", workload:"w", stqBpw:"b" };
(function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  for (const [k, s] of Object.entries(HK)) if (h.has(s)) {
    const v = h.get(s);
    cfg[k] = typeof DEFAULTS[k] === "number" ? Number(v) : v;
  }
})();
let ht = 0;
function writeHash() {
  clearTimeout(ht);
  ht = setTimeout(() => {
    const h = new URLSearchParams();
    for (const [k, s] of Object.entries(HK)) if (cfg[k] !== DEFAULTS[k]) h.set(s, cfg[k]);
    history.replaceState(null, "", h.toString() ? "#" + h : location.pathname + location.search);
  }, 250);
}

const SEG_COLOR = { amber: "expert", violet: "ple", "violet-dim": "ple", green: "kv", "green-dim": "kv",
  teal: "state", blue: "dense", cyan: "draft", slate: "misc" };
const DOT_CLASS = { expert: "dot-expert", ple: "dot-ple", dense: "dot-dense", misc: "dot-misc", kv: "dot-kv", state: "dot-state", draft: "dot-draft" };

/* ============================================================== scene build */
const Scene = { svg: null, buses: {}, meters: {}, built: false, platform: null };

function buildScene() {
  Scene.svg = $("#machine");
  const apple = cfg.platform === "apple";
  Scene.platform = cfg.platform;
  let s = "";

  if (!apple) {
    /* ---- RAM: horizontal DIMM group ---- */
    s += `<text class="comp-name" x="90" y="232">RAM</text>
      <text class="comp-sub" id="ram-sub" x="90" y="250"></text>
      <rect class="dim" x="90" y="260" width="340" height="60" rx="4"/>`;
    for (let i = 0; i < 8; i++)
      s += `<rect class="dim-chip" x="${102 + i * 41}" y="270" width="30" height="40" rx="2"/>`;
    s += `<rect class="meter-bg" x="90" y="336" width="340" height="16" rx="3"/><g id="meter-ram"></g>
      <text class="meter-txt" id="ram-meter-txt" x="90" y="368"></text>
      <path id="bus-nvme-ram" class="bus" d="M 260 484 L 260 320"/>
      <text class="bus-label" id="lbl-nvme-ram" x="272" y="410">staging</text>`;

    /* ---- NVMe: M.2 stick ---- */
    s += `<text class="comp-name" x="90" y="470">NVMe SSD</text>
      <rect class="m2" x="90" y="484" width="340" height="52" rx="4"/>`;
    for (let i = 0; i < 4; i++)
      s += `<rect class="dim-chip" x="${104 + i * 62}" y="494" width="46" height="32" rx="2"/>`;
    s += `<rect class="meter-bg" x="90" y="548" width="340" height="14" rx="3"/><g id="meter-ssd"></g>
      <text class="meter-txt" id="ssd-meter-txt" x="90" y="578"></text>`;

    /* ---- GPU card ---- */
    s += `<rect class="pcb" x="770" y="130" width="450" height="430" rx="10"/>
      <text class="comp-name" x="790" y="166" id="gpu-name"></text>
      <text class="comp-sub" x="790" y="184" id="gpu-sub"></text>`;
    for (let i = 0; i < 4; i++) {
      s += `<rect class="vchip" x="${800 + i * 100}" y="200" width="80" height="26" rx="3"/>
        <rect class="vchip" x="${800 + i * 100}" y="404" width="80" height="26" rx="3"/>`;
    }
    s += `<rect class="die-glow die-pulse" id="die-glow" x="920" y="240" width="170" height="150" rx="8"/>
      <rect class="die" x="935" y="252" width="140" height="126" rx="4"/>
      <text class="comp-sub" x="958" y="320" id="die-txt">GPU</text>
      <rect class="meter-bg" x="790" y="470" width="410" height="16" rx="3"/><g id="meter-vram"></g>
      <text class="meter-txt" id="vram-meter-txt" x="790" y="502"></text>`;
    for (let i = 0; i < 22; i++)
      s += `<rect class="finger" x="${792 + i * 19}" y="560" width="11" height="14" rx="1"/>`;

    /* ---- buses ---- */
    s += `<path id="bus-ram-gpu" class="bus" d="M 430 290 L 770 290"/>
      <text class="bus-label" id="lbl-ram-gpu" x="600" y="270" text-anchor="middle"></text>
      <text class="bus-sub" id="lbl-ram-gpu-sub" x="600" y="310" text-anchor="middle"></text>
      <path id="bus-nvme-gpu" class="bus" d="M 430 516 C 560 612, 660 594, 770 504"/>
      <text class="bus-label" x="596" y="610" text-anchor="middle">PLE rows direct</text>
      <text class="bn-tag" id="bn-tag" x="0" y="0" opacity="0">bottleneck</text>`;
  } else {
    /* ---- Apple: one SoC package ---- */
    s += `<text class="comp-name" x="90" y="222">SoC · unified memory</text>
      <text class="comp-sub" id="soc-sub" x="90" y="240"></text>
      <rect class="pcb" x="90" y="252" width="440" height="230" rx="10"/>`;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++)
      s += `<rect class="dim-chip" x="${110 + c * 52}" y="${272 + r * 40}" width="42" height="30" rx="2"/>`;
    s += `<rect class="die-glow die-pulse" id="die-glow" x="330" y="272" width="150" height="140" rx="8"/>
      <rect class="die" x="345" y="284" width="120" height="116" rx="4"/>
      <text class="comp-sub" x="368" y="348">GPU</text>
      <rect class="meter-bg" x="110" y="436" width="400" height="16" rx="3"/><g id="meter-mem"></g>
      <text class="meter-txt" id="mem-meter-txt" x="110" y="468"></text>
      <text class="comp-sub" x="560" y="300" id="soc-note">one pool · one bandwidth</text>`;

    s += `<text class="comp-name" x="90" y="508">Internal SSD</text>
      <rect class="m2" x="90" y="520" width="340" height="52" rx="4"/>`;
    for (let i = 0; i < 4; i++)
      s += `<rect class="dim-chip" x="${104 + i * 62}" y="530" width="46" height="32" rx="2"/>`;
    s += `<rect class="meter-bg" x="90" y="584" width="340" height="14" rx="3"/><g id="meter-ssd"></g>
      <text class="meter-txt" id="ssd-meter-txt" x="90" y="614"></text>
      <path id="bus-nvme-mem" class="bus" d="M 260 556 L 260 482"/>
      <text class="bus-label" x="445" y="550">ExpertStore + PLE rows</text>
      <text class="comp-sub" x="560" y="360">No PCIe link: experts never cross a bus.</text>
      <text class="comp-sub" x="560" y="382">ExpertStore pages from the same pool.</text>
      <text class="comp-sub" x="560" y="404">Under pressure, KV spills to the SSD.</text>
      <text class="bn-tag" id="bn-tag" x="0" y="0" opacity="0">bottleneck</text>`;
  }

  Dots.list.forEach(d => d.el.remove());
  Dots.list = [];
  Scene.svg.innerHTML = s;
  Scene.buses = {};
  for (const id of ["bus-ram-gpu", "bus-nvme-ram", "bus-nvme-gpu", "bus-nvme-mem"]) {
    const el = document.getElementById(id);
    if (el) Scene.buses[id] = { el, len: el.getTotalLength() };
  }
  Scene.meters = {};
  for (const id of ["meter-vram", "meter-ram", "meter-mem", "meter-ssd"]) {
    const g = document.getElementById(id);
    if (g) Scene.meters[id.replace("meter-", "")] = { g, segs: new Map() };
  }
  Scene.built = true;
  Scene.platform = cfg.platform;
}

/* ============================================================== scene update */
function meterGeom(id) {
  const g = Scene.meters[id];
  const rect = g.g.previousElementSibling;           // meter-bg rect
  return { x: +rect.getAttribute("x"), w: +rect.getAttribute("width") };
}

function updateMeters(mode) {
  // mode: undefined = full; "zero" = empty (load start); number = KV fill fraction
  const zero = mode === "zero";
  const kvFrac = typeof mode === "number" ? mode : 1;
  const p = est.placement;
  const tiers = { vram: p.tiers.vram, ram: p.tiers.ram, mem: p.tiers.vram, ssd: p.tiers.ssd };
  const map = cfg.platform === "apple" ? { mem: "unified", ssd: "ssd" } : { vram: "vram", ram: "ram", ssd: "ssd" };
  for (const [key, tierKey] of Object.entries(map)) {
    const m = Scene.meters[key];
    const t = tierKey ? p.tiers[tierKey] : null;
    if (!m || !t) continue;
    const { x, w } = meterGeom(key);
    const seen = new Set();
    let cx = x + 2;
    const usable = w - 4;
    for (const item of t.items) {
      if (item.bytes <= 0) continue;
      seen.add(item.id);
      let frac = zero ? 0 : item.bytes / t.cap;
      if (item.id === "kv") frac *= kvFrac;
      const wid = zero ? 2 : Math.max(frac * usable, item.bytes > 0 ? 2 : 0);
      let el = m.segs.get(item.id);
      if (!el) {
        el = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        el.setAttribute("class", "seg");
        el.setAttribute("y", meterY(key));
        el.setAttribute("height", meterH(key));
        el.setAttribute("rx", "2");
        m.g.appendChild(el);
        m.segs.set(item.id, el);
      }
      el.setAttribute("data-c", SEG_COLOR[item.color] || "misc");
      const title = `${item.label}: ${M.fmtBytes(item.bytes)}`;
      if (el.getAttribute("data-title") !== title) {
        el.setAttribute("data-title", title);
        let ti = el.querySelector("title");
        if (!ti) { ti = document.createElementNS("http://www.w3.org/0000/svg", "title"); el.appendChild(ti); }
        ti.textContent = title;
      }
      el.setAttribute("x", cx);
      el.setAttribute("width", wid);
      cx += wid + 2;
    }
    for (const [id, el] of m.segs) if (!seen.has(id)) { el.remove(); m.segs.delete(id); }
  }
  // meter captions
  const setTxt = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
  if (cfg.platform === "apple") {
    setTxt("mem-meter-txt", `${M.fmtBytes(p.tiers.unified.used)} / ${M.fmtBytes(p.tiers.unified.cap)} unified`);
    setTxt("soc-sub", `${(M.MACS[cfg.mac] || M.MACS.custom).name} · ${(cfg.bwOverride || (M.MACS[cfg.mac] || M.MACS.custom).bw)} GB/s`);
  } else {
    setTxt("vram-meter-txt", `${M.fmtBytes(p.tiers.vram.used)} / ${M.fmtBytes(p.tiers.vram.cap)} VRAM`);
    setTxt("ram-meter-txt", `${M.fmtBytes(p.tiers.ram.used)} / ${M.fmtBytes(p.tiers.ram.cap)} RAM`);
    setTxt("ram-sub", `${cfg.ramGiB} GiB · ${(cfg.ramBwOverride || (M.DDR5[cfg.ddr] || M.DDR5.custom).bw)} GB/s`);
  }
  setTxt("ssd-meter-txt", `${M.fmtBytes(p.tiers.ssd.used)} / ${M.fmtBytes(p.tiers.ssd.cap)} on disk`);
  const gn = document.getElementById("gpu-name");
  if (gn) {
    if (cfg.platform === "apple") { gn.textContent = ""; }
    else {
      const g = M.GPUS[cfg.gpu] || M.GPUS.custom;
      gn.textContent = g.name;
      setTxt("gpu-sub", `${g.bw} GB/s · PCIe ${cfg.pcieGen || g.pcieGen || 4} ×${cfg.pcieWidth || g.pcieWidth || 16}`);
    }
  }
  const lg = document.getElementById("lbl-ram-gpu");
  if (lg) {
    lg.textContent = `PCIe ${cfg.pcieGen || (M.GPUS[cfg.gpu] || {}).pcieGen || 4} ×${cfg.pcieWidth || (M.GPUS[cfg.gpu] || {}).pcieWidth || 16}`;
    const gen = cfg.pcieGen || (M.GPUS[cfg.gpu] || {}).pcieGen || 4;
    setTxt("lbl-ram-gpu-sub", `${{ 5: 63, 4: 31, 3: 15 }[gen] || 31} GB/s raw · experts stream here`);
  }
}
function meterY(key) { return { vram: 470, mem: 436, ram: 336, ssd: 548 }[key]; }
function meterH(key) { return key === "ssd" ? 14 : 16; }

function updateBusStates() {
  const u = est.utilization;
  const bn = est.bottleneck;
  const set = (id, util, live) => {
    const b = Scene.buses[id];
    if (!b) return;
    b.el.classList.toggle("live", live === true && util > 0.02);
    b.el.classList.toggle("hot", util > 0.33 && util <= 0.66);
    b.el.classList.toggle("bn", bn === id2tier(id) && util > 0.02);
    b.el.style.setProperty("--dash-dur", (0.95 - Math.min(4, util * 4) * 0.16) + "s");
    b.el.style.strokeWidth = String(2.5 + Math.min(4, util * 4) * 0.7);
  };
  const id2tier = id => ({ "bus-ram-gpu": "pcie", "bus-nvme-ram": "ram", "bus-nvme-gpu": "ssd", "bus-nvme-mem": "ssd" }[id]);
  if (cfg.platform === "apple") {
    set("bus-nvme-mem", Math.max(u.ssd, 0.001), true);
  } else {
    set("bus-ram-gpu", u.pcie, true);
    set("bus-nvme-ram", u.ram + u.ssd * 0.5, true);
    set("bus-nvme-gpu", Math.max(u.ssd, cfg.pleIo === "direct" ? 0.06 : 0), cfg.pleIo === "direct" || u.ssd > 0.02);
  }
  const tag = document.getElementById("bn-tag");
  if (tag) {
    const pos = { "bus-ram-gpu": [600, 330], "bus-nvme-ram": [272, 430], "bus-nvme-gpu": [596, 630], "bus-nvme-mem": [455, 546] };
    const bnBus = Object.keys(pos).find(id => id2tier(id) === bn);
    if (bnBus && pos[bnBus] && bn !== "vram") {
      tag.setAttribute("x", pos[bnBus][0]); tag.setAttribute("y", pos[bnBus][1]);
      tag.setAttribute("text-anchor", "middle");
      tag.setAttribute("opacity", "1");
    } else tag.setAttribute("opacity", "0");
  }
  const die = document.getElementById("die-glow");
  if (die) die.style.setProperty("--pulse-dur", Math.max(0.28, 1000 / Math.max(20, est.decodeTps) * 2.2) + "s");
}

/* ================================================================= dots engine */
const Dots = { list: [], acc: {}, running: false, last: 0 };

function spawnDot(busId, color) {
  const b = Scene.buses[busId];
  if (!b || Dots.list.length > 70 || reduceMotion) return;
  // innerHTML-built: this engine builds createElementNS("circle") nodes inert
  // (probe: wrong wrapper interface, no layout box) while innerHTML circles work.
  const r = (2.6 + Math.random() * 1.6).toFixed(2);
  Scene.svg.insertAdjacentHTML("beforeend",
    `<circle class="dot ${DOT_CLASS[color] || "dot-misc"}" r="${r}" cx="0" cy="0" opacity="0"></circle>`);
  const c = Scene.svg.lastElementChild;
  Dots.list.push({ el: c, b, t: 0, dur: 1.7 - Math.random() * 0.5, jit: (Math.random() - 0.5) * 5 });
}

function dotsTick(dt, phase) {
  const u = est.utilization;
  const mult = phase === "load" ? 5 : phase === "prefill" ? 3.2 : 1;
  const emit = (busId, rate, colors) => {
    Dots.acc[busId] = (Dots.acc[busId] || 0) + rate * mult * dt;
    while (Dots.acc[busId] >= 1) {
      Dots.acc[busId] -= 1;
      spawnDot(busId, colors[(Math.random() * colors.length) | 0]);
    }
  };
  const bucket = v => Math.min(4, Math.round(v * 4));
  if (cfg.platform === "apple") {
    emit("bus-nvme-mem", 1 + bucket(u.ssd) * 2.2, ["expert", "ple"]);
  } else {
    emit("bus-ram-gpu", 0.8 + bucket(u.pcie) * 2.4, ["expert"]);
    emit("bus-nvme-ram", 0.6 + bucket(u.ram) * 1.6 + bucket(u.ssd) * 1.2, ["expert", "ple", "misc"]);
    emit("bus-nvme-gpu", 0.4 + bucket(u.ssd) * 2.0, ["ple"]);
  }
  for (let i = Dots.list.length - 1; i >= 0; i--) {
    const d = Dots.list[i];
    d.t += dt / d.dur;
    if (d.t >= 1) { d.el.remove(); Dots.list.splice(i, 1); continue; }
    const pt = d.b.el.getPointAtLength(d.t * d.b.len);
    d.el.setAttribute("cx", pt.x + d.jit);
    d.el.setAttribute("cy", pt.y + d.jit * 0.5);
    d.el.setAttribute("opacity", String(Math.min(1, d.t * 9, (1 - d.t) * 6)));
  }
}

/* ================================================================ phases */
const Phase = { name: "load", t: 0, timers: [] };
function setPhase(name) {
  Phase.name = name;
  Phase.t = 0;
  $("#phase-word").textContent = name;
  $$(".ph-dot").forEach(d => d.classList.toggle("on", d.dataset.ph === name));
}
function phaseTick(dt) {
  Phase.t += dt;
  if (Phase.name === "load" && Phase.t > 2.6) setPhase("prefill");
  else if (Phase.name === "prefill" && Phase.t > 3.4) { setPhase("decode"); updateMeters(); }
}

/* ================================================================= refresh */
function refresh(opts = {}) {
  est = M.estimate(cfg);
  writeHash();
  if (!Scene.built || Scene.platform !== cfg.platform) buildScene();
  updateMeters(opts.loadFill ? "zero" : undefined);
  updateBusStates();
  $("#tps-num").textContent = est.decodeTps >= 100 ? est.decodeTps.toFixed(0) : est.decodeTps.toFixed(1);
  renderCtrlValues();
}

/* ================================================================= controls */
function renderCtrls() {
  const nvidia = cfg.platform === "nvidia";
  const presets = nvidia
    ? [["5060ti16", "5060 Ti 16"], ["5070", "5070 12"], ["5090", "5090 32"], ["pro6000", "PRO 6000 96"], ["5060ti8", "8 GB card"]]
    : [["m5pro48", "M5 Pro 48"], ["m5max128", "M5 Max 128"], ["m4pro48", "M4 Pro 48"], ["gb10", "GB10 128"]];
  const packs = [["nvfp4", "NVFP4"], ["mxfp8", "MXFP8"], ["ggufQ4KXL", "GGUF"], ["stq", "STQ"]];
  $("#ctrls").innerHTML = `
    <button class="chip" data-platform="nvidia" aria-pressed="${nvidia}">NVIDIA</button>
    <button class="chip" data-platform="apple" aria-pressed="${!nvidia}">Apple</button>
    <span class="sep"></span>
    ${presets.map(([k, n]) => `<button class="chip" data-pre="${k}" aria-pressed="${(nvidia ? cfg.gpu : cfg.mac) === k}">${n}</button>`).join("")}
    <span class="sep"></span>
    ${packs.map(([k, n]) => `<button class="chip" data-pack="${k}" aria-pressed="${cfg.pack === k}">${n}</button>`).join("")}
    <span class="sep"></span>
    ${nvidia
      ? `<label class="slid">RAM <input type="range" id="c-ram" min="4" max="96" step="1" value="${cfg.ramGiB}"><output id="c-ram-v">${cfg.ramGiB} GiB</output></label>`
      : `<span class="slid-note">unified ${(M.MACS[cfg.mac] || M.MACS.custom).mem} GiB</span>`}
    <label class="slid">ctx <input type="range" id="c-ctx" min="0" max="8" step="1" value="${CTX_IDX(cfg.context)}"><output id="c-ctx-v">${ctxLabel()}</output></label>
    <span class="sep"></span>
    <button class="chip tog" id="c-drafter" aria-pressed="${cfg.drafter !== "none"}">${nvidia ? "DFlash 2" : "MTP"}</button>
    <button class="chip tog" id="c-ple" aria-pressed="${cfg.pleIo === "ram"}">PLE→RAM</button>`;
  wireCtrls();
}
const CTX = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
const CTX_IDX = c => Math.max(0, CTX.indexOf(c));
const ctxLabel = () => cfg.context >= 1048576 ? "1M" : cfg.context >= 1024 ? cfg.context / 1024 + "K" : cfg.context;
function renderCtrlValues() {
  const r = $("#c-ram-v"), c = $("#c-ctx-v");
  if (r) r.textContent = cfg.ramGiB + " GiB";
  if (c) c.textContent = ctxLabel();
  const rs = $("#c-ram"), cs = $("#c-ctx");
  if (rs && +rs.value !== cfg.ramGiB) rs.value = cfg.ramGiB;
  if (cs && +cs.value !== CTX_IDX(cfg.context)) cs.value = CTX_IDX(cfg.context);
}
function wireCtrls() {
  $$("#ctrls [data-platform]").forEach(b => b.addEventListener("click", () => {
    if (cfg.platform === b.dataset.platform) return;
    cfg.platform = b.dataset.platform;
    if (cfg.platform === "apple") { cfg.ssd = "apple"; if (cfg.drafter === "dflash2") cfg.drafter = "mtp"; }
    else { cfg.ssd = "gen4"; if (cfg.drafter === "none") cfg.drafter = "dflash2"; }
    renderCtrls(); replay();
  }));
  $$("#ctrls [data-pre]").forEach(b => b.addEventListener("click", () => {
    if (cfg.platform === "nvidia") { cfg.gpu = b.dataset.pre; for (const k of ["vramOverride","bwOverride","pcieGen","pcieWidth","flopsOverride"]) delete cfg[k]; }
    else { cfg.mac = b.dataset.pre; for (const k of ["memOverride","bwOverride"]) delete cfg[k]; }
    renderCtrls(); refresh();
  }));
  $$("#ctrls [data-pack]").forEach(b => b.addEventListener("click", () => { cfg.pack = b.dataset.pack; renderCtrls(); replay(); }));
  const ramSl = $("#c-ram");
  if (ramSl) ramSl.addEventListener("input", e => { cfg.ramGiB = Number(e.target.value); refresh(); });
  $("#c-ctx").addEventListener("input", e => { cfg.context = CTX[Number(e.target.value)]; refresh(); });
  $("#c-drafter").addEventListener("click", () => {
    cfg.drafter = cfg.drafter === "none" ? (cfg.platform === "apple" ? "mtp" : "dflash2") : "none";
    renderCtrls(); refresh();
  });
  $("#c-ple").addEventListener("click", () => { cfg.pleIo = cfg.pleIo === "ram" ? "direct" : "ram"; renderCtrls(); refresh(); });
}
function replay() {
  setPhase("load");
  refresh({ loadFill: true });
  // fills grow in as the load dots stream
  setTimeout(() => refresh(), 60);
  setTimeout(() => refresh(), 900);
}

/* ============================================================ legend / key */
const LEGEND = [
  ["expert", "Experts",
    "The mixture-of-experts banks. Each layer holds 256 small feed-forward networks; per token a router fires the top 8 plus one shared expert, so only ~3.8B of 35B parameters run per token — the A3B. The whole bank is 32 GiB at NVFP4, but a token needs just a slice, so the engine caches hot experts in VRAM and streams the rest from RAM or SSD. That stream is the amber dots on the PCIe bus."],
  ["ple", "PLE n-grams",
    "PLE — per-layer n-gram embeddings. At layer 2 the model hashes the last three tokens into row indices and fetches 16 rows of 128 dims from a 160-million-row table (10.7 GiB as IQ4_NL). These are random reads, not streaming, so the table sits on NVMe and is read per token — or pinned whole in host RAM with PLE→RAM. The pale violet sliver in RAM is the read-ahead cache of rows just fetched."],
  ["dense", "Dense weights",
    "The layers every token runs: attention, norms, head and embedding. Only 2.4 GiB, but always needed — it lives in VRAM (or unified memory) and never streams."],
  ["kv", "KV cache",
    "Key/value cache: the per-token history the attention layers re-read. Grows linearly with context — 11 KiB per token at int8. When it no longer fits in VRAM it streams from pinned RAM, and the page warns you."],
  ["state", "GDN state",
    "Gated DeltaNet state: the recurrent memory of the linear-attention layers. Fixed size per slot — 64 MiB at fp32 — no matter how long the context gets. That is why a million-token context does not blow up the KV pool."],
  ["draft", "Drafters",
    "Speculative drafters (DFlash 2, MTP): small models that guess the next tokens; the main model verifies a whole window in one pass. They occupy a sliver of VRAM and buy tokens per second when the guess rate is high."],
  ["misc", "Plumbing",
    "The unglamorous bytes: OS reserve and CUDA graphs/arenas in RAM and VRAM — and on disk, the pack file itself. Not model semantics, but they must fit."],
];
let legendSel = "expert";
function showExplain(k) {
  const card = $("#explain");
  if (!k) {
    card.hidden = true;
    delete document.body.dataset.hl;
  } else {
    legendSel = k;
    const item = LEGEND.find(([key]) => key === k);
    card.hidden = false;
    $("#explain-h").textContent = item[1];
    $("#explain-sw").className = "sw sw-" + item[0];
    $("#explain-p").textContent = item[2];
    document.body.dataset.hl = item[0];
  }
  $$("#legend .lg").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.lg === legendSel)));
}
function renderLegend() {
  $("#legend").innerHTML = LEGEND.map(([k, label]) =>
    `<button class="lg" data-lg="${k}" aria-pressed="${k === legendSel}"><span class="sw sw-${k}"></span>${label}</button>`).join("");
  $$("#legend .lg").forEach(b => b.addEventListener("click", () => {
    const closing = !$("#explain").hidden && b.dataset.lg === legendSel;
    showExplain(closing ? null : b.dataset-lg);
  }));
  $("#explain-x").addEventListener("click", () => showExplain(null));
}

/* ==================================================================== boot */
$("#replay").addEventListener("click", replay);
const qPhase = new URLSearchParams(location.search).get("phase");
renderCtrls();
renderLegend();
if (window.innerWidth > 720) showExplain("expert");
if (qPhase) { setPhase(qPhase); refresh(); }
else {
  setPhase("load");
  refresh({ loadFill: true });
  setTimeout(() => refresh(), 80);
  setTimeout(() => refresh(), 1200);
}

let last = performance.now();
let rafSeen = 0;
function step(ts) {
  const dt = Math.max(0, Math.min(0.05, (ts - last) / 1000 || 0.016));
  last = ts;
  if (document.visibilityState === "visible" && !reduceMotion) {
    phaseTick(dt);
    if (Phase.name === "prefill") updateMeters(Math.min(1, Phase.t / 3.4));
    dotsTick(dt, Phase.name);
  }
}
let rafTicks = 0;
function frame(ts) {
  rafSeen = ts;
  rafTicks++;
  step(ts);
  requestAnimationFrame(frame);
}
const qFreeze = new URLSearchParams(location.search).get("freeze");
if (!reduceMotion && !qFreeze) {
  requestAnimationFrame(frame);
  // Fallback driver for environments that starve requestAnimationFrame
  // (headless capture, some embedded webviews): tick from a timer instead.
  setInterval(() => { if (rafTicks === 0 || performance.now() - rafSeen > 250) step(performance.now()); }, 80);
} else { updateMeters(); setPhase("decode"); }

// Test hook: ?ticks=N runs the animation loop N steps synchronously (captures).
const qTicks = Number(new URLSearchParams(location.search).get("ticks") || 0);
if (qTicks > 0) {
  let ts = performance.now();
  for (let i = 0; i < qTicks; i++) { ts += 80; step(ts); }
  last = performance.now(); /* re-anchor so later real steps keep positive dt */
}

window.addEventListener("hashchange", () => { location.reload(); });
})();
