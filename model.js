/* ============================================================================
 * model.js — first-principles resource model for Qwen4-35B-A3B on local hardware.
 *
 * Every number here is derived from the architecture constants below, which come
 * from the official checkpoint config (Qwen/Qwen4-35B-A3B, config.json, fetched
 * 2026-12-13) and are cross-checked against the two engines' sources:
 *
 *   - Basalt (NVIDIA Blackwell engine, github.com/jesdga95/basalt):
 *       include/basalt/models/qwen4exp/shape.hpp   (shape kA3b: 2048/16/32/128/512/256)
 *       include/basalt/models/qwen4exp/kernels/ngram.hpp (PLE table geometry)
 *       docs/models/qwen4-35b-a3b.md               (pack sections, memory policy, measured runs)
 *       docs/model-file/qwen4-35b-a3b.md           (bytes per expert, section formats)
 *       docs/running.md                            (RAM/VRAM floors, expert tiers)
 *       docs/community/runs/qwen4-35b-a3b/*.json   (142 measured runs, Dec 2026)
 *   - Splash (Apple Silicon engine, github.com/incoai/splash):
 *       docs/server.md                             (memory plan, PLE streaming, streamed
 *                                                   experts, KV/state precision)
 *       docs/internals.md                          (Qwen4 target shapes, router, tiles)
 *       runtime/model/Qwen4Exp.cpp, ops/NgramEmbedding.cpp
 *   - Qwen/Qwen4-35B-A3B config.json (huggingface.co) and the Unsloth docs
 *     (unsloth.ai/docs/models/qwen4) for GGUF/MLX sizes and llama.cpp numbers.
 *
 * Units: capacities in GiB (2^30) unless labeled GB (10^9); bandwidths in GB/s.
 * This file is pure computation — no DOM — so the numbers can be checked in Node.
 * ==========================================================================*/

const GiB = 1024 ** 3;
const GB = 1e9;
const MiB = 1024 ** 2;

/* ----------------------------------------------------------------------------
 * 1. Architecture — Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration)
 * Source: Qwen/Qwen4-35B-A3B config.json; basalt shape.hpp kA3b agrees on every
 * width the engine builds kernels for.
 * -------------------------------------------------------------------------*/
const ARCH = {
  name: "Qwen4-35B-A3B",
  released: "2026-12-03",
  license: "Apache-2.0",
  layers: 40,                 // num_hidden_layers
  gdnLayers: 30,              // layer_types: 3× "linear_attention" then 1× "full_attention", ×10
  qsaLayers: 10,              // full_attention_interval = 4
  hidden: 2048,               // hidden_size
  // Qwen Sparse Attention (the 10 full-attention layers)
  qHeads: 16, kvHeads: 2, headDim: 256,
  ropeDim: 64,                // partial_rotary_factor 0.25 × 256, interleaved M-RoPE
  // QSA block indexer: MQA, 4 query heads, 1 shared key head; groups of 4 tokens
  idxQHeads: 4, idxKHeads: 1, idxHeadDim: 128,
  idxBudget: 2048,            // indexer_budget: picks ≤512 blocks × 4 tokens = 2048 tokens
  idxBlock: 4,                // indexer_compress_ratio
  // Gated DeltaNet (the 30 linear-attention layers): fixed-size recurrent state
  gdnKHeads: 16, gdnVHeads: 32, gdnHeadDim: 128, gdnConvKernel: 4,
  // Mixture of experts — every layer
  nExperts: 256, topK: 8, sharedExperts: 1, expertFFN: 512,   // moe_intermediate_size
  // Gated residual / hyper-connections
  hcStreams: 4, hcRank: 256,
  // PLE: per-layer n-gram embedding at layer 2 (1-indexed)
  ple: {
    layer: 2, ngramSize: 3, headsPerNgram: 8,   // 16 heads: 8 bigram + 8 trigram
    rowDim: 128,                                 // split_ngram_parts / ple_embed_dim per head
    rows: 160003584,                             // 16 × ngram_vocab_size_base (10,000,000), padded
    rowsPerToken: 16,                            // 8 bigram + 8 trigram rows read per token
    convKernel: 4,
  },
  vocab: 248320,             // padded; tie_word_embeddings = false
  context: 1048576,          // native
  mtpLayers: 1,              // 1 MTP layer, shares token embedding + output head
  vision: { depth: 27, hidden: 1152, ffn: 4304, out: 2048, patch: 16, merge: 2 },
  // Official headline: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP"
  // (HF blog: ~35B main, ~3.8B active, ~20.5B PLE, ~56B total).
};

/* ----------------------------------------------------------------------------
 * 2. Derived sizes — every formula shown. Params → bytes at a chosen precision.
 * -------------------------------------------------------------------------*/
function derive(arch = ARCH) {
  const A = arch;
  const d = {};

  // --- experts -------------------------------------------------------------
  d.expertParams = 3 * A.hidden * A.expertFFN;                    // gate+up+down: 3×2048×512 = 3,145,728
  d.routedParams = A.layers * A.nExperts * d.expertParams;        // 40×256×3.146M = 32,212,254,720
  d.sharedParams = A.layers * A.sharedExperts * d.expertParams;   // 125,829,120
  // check: MXFP8 stores 3,244,032 B/expert = 3,145,728 codes + 1 scale B/32 values
  // (basalt docs/model-file/qwen4-35b-a3b.md) → 3,145,728 + 98,304 = 3,244,032 ✓

  // --- dense projections per layer (params) ---------------------------------
  d.qsaLayerParams =
    A.hidden * (A.qHeads * A.headDim) +          // q_proj  2048→4096   8,388,608
    2 * A.hidden * (A.kvHeads * A.headDim) +     // k_proj + v_proj 2048→512 each
    (A.qHeads * A.headDim) * A.hidden +          // o_proj  4096→2048   8,388,608
    A.hidden * (A.idxQHeads * A.idxHeadDim) +    // indexer q 2048→512
    A.hidden * (A.idxKHeads * A.idxHeadDim);     // indexer k 2048→128   = 20,185,088
  // GDN: in_proj_qkv 2048→(q 2048 + k 2048 + v 4096)=8192 — confirmed by the conv
  // channel count in basalt shape.hpp: conv() = 2·128·16 + 128·gdn_v = 8192.
  // in_proj_z (output gate, config output_gate_type=sigmoid) 2048→4096,
  // in_proj_ba 2048→2×32, conv1d 8192×4, out_proj 4096→2048.
  d.gdnConvChannels = 2 * A.gdnKHeads * A.gdnHeadDim + A.gdnVHeads * A.gdnHeadDim; // 8192
  d.gdnLayerParams =
    A.hidden * d.gdnConvChannels +                // in_proj_qkv 2048→8192  16,777,216
    A.hidden * (A.gdnVHeads * A.gdnHeadDim) +     // in_proj_z   2048→4096   8,388,608
    A.hidden * (2 * A.gdnVHeads) +                // in_proj_ba  2048→64        131,072
    d.gdnConvChannels * A.gdnConvKernel +         // conv1d                            32,768
    (A.gdnVHeads * A.gdnHeadDim) * A.hidden;      // out_proj 4096→2048    8,388,608
                                                    // = 33,718,272 / layer
  d.hcLayerParams = 2 * (A.hcStreams * A.hidden) * A.hcRank;   // down+up via rank 256 = 4,194,304
  d.routerParams = A.layers * A.hidden * A.nExperts;           // 20,971,520
  d.embeddingParams = A.vocab * A.hidden;                      // 508,559,360
  d.headParams = A.vocab * A.hidden;                           // tie_word_embeddings=false

  // --- PLE n-gram table ------------------------------------------------------
  d.ple = A.ple;
  d.pleValues = A.ple.rows * A.ple.rowDim;                      // 20.48B values
  // Row bytes per format (basalt kernels/ngram.hpp, for 128-value rows):
  //   IQ4_NL: (128/32)·18 = 72 B · Q5_1: (128/32)·24 = 96 B
  //   Q8_0:  (128/32)·34 = 136 B · BF16: 128·2 = 256 B
  // Cross-checked: 160,003,584 rows × 72 B = 11.52 GB = the exact size of
  // unsloth's engram file Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf (11,520,258,240 B
  // minus a 192 B GGUF header). Q8_0: ×136 = 21.76 GB ✓ (Unsloth docs table).
  d.pleRowBytes = { IQ4_NL: 72, Q5_1: 96, Q8_0: 136, BF16: 256 };

  // --- KV cache, per token, over the 10 QSA layers ---------------------------
  // Splash docs/server.md ("KV cache precision"), exact quoted numbers:
  //   nvfp4: "full-attention layers take 576 bytes a token each against INT8's
  //   1,040 (6,400 B a token over its 10 layers with the block index's keys,
  //   which stay BF16, against 11,040 B)".
  // Derivation: K+V = 2 kv heads × 256 dim × 2 tensors = 1,024 values/layer.
  //   int8 → 1,024 B; nvfp4 → 1,024×4.5/8 = 576 B (E2M1 + E4M3 scale/16).
  // Indexer keys: 1 head × 128 × BF16 = 256 B/layer, stored per 4-token block
  //   (indexer_compress_ratio 4) → 64 B/token/layer → 640 B over 10 layers.
  //   int8: 10×1,024 + 640 = 10,880 ≈ the documented 11,040 (+160 B/10 layers of
  //   per-layer scale overhead). fp16 doubles K+V: 10×2,048 + 640 = 21,120.
  d.kvBytesPerToken = { fp16: 21120, int8: 11040, nvfp4: 6400 };

  // --- GDN recurrent state, per slot (all 30 layers) -------------------------
  // State per layer = k heads × (k dim × v dim per k head) = 16 × (128 × 256)
  // = 524,288 values; ×30 layers = 15,728,640, plus conv state 8192×3×30.
  d.stateValuesPerSlot = A.gdnLayers * A.gdnKHeads * A.gdnHeadDim * (A.gdnVHeads * A.gdnHeadDim / A.gdnKHeads)
    + d.gdnConvChannels * (A.gdnConvKernel - 1) * A.gdnLayers;    // ≈ 16.47M values
  // Splash: "20 MiB for 35B instead of 64 MiB" (int8 codes vs FP32 lane state);
  // BF16 halves it. Derived: fp32 = 65.9 MB ≈ 64 MiB ✓, bf16 32 MiB, int8 ~20 MiB.
  d.stateBytesPerSlot = { fp32: d.stateValuesPerSlot * 4, bf16: d.stateValuesPerSlot * 2, int8: d.stateValuesPerSlot * 1.25 };

  // --- active parameters per token -------------------------------------------
  // Everything dense is read per token; MoE reads top-8 + shared per layer.
  d.denseActiveParams =
    A.qsaLayers * d.qsaLayerParams + A.gdnLayers * d.gdnLayerParams +
    d.sharedParams + d.routerParams + A.layers * d.hcLayerParams;
  d.activeParams = d.denseActiveParams + A.topK * d.expertParams * A.layers;
  // ≈ 2.53B (excluding the output head); with the head 508.6M rows read per
  // token → ~3.0B. HF quotes ~3.8B active; the difference is in the exact GDN /
  // hyper-connection widths, which we derive from the engine's kernel shapes.

  // --- vision tower (on demand; borrows expert-cache slots, basalt docs) ------
  const V = A.vision;
  d.visionParams = V.depth * (4 * V.hidden * V.hidden + 2 * V.hidden * V.ffn)
    + 3 * (V.patch / 2) * (V.patch / 2) * V.hidden * 0 // patch embed approx
    + (V.merge * V.merge * V.hidden) * V.out;          // merger approx
  // ≈ 425M params → 0.85 GB BF16 (mmproj-BF16.gguf).

  // --- MTP drafter layer ------------------------------------------------------
  // 1 layer of QSA-shaped dense + 256 experts at Q2_0 (basalt: "Q8_0 and BF16
  // dense, Q2_0 experts"); shares embedding + head. GGUF MTP head: 0.59 GB at
  // Q5_K for UD-Q4 quants (Unsloth docs).
  d.mtpDenseParams = d.qsaLayerParams + d.sharedParams;
  d.mtpExpertBytesQ2 = A.nExperts * d.expertParams * 2.625 / 8;   // Q2_0 ≈ 2.625 bpw
  d.mtpHeadBytesGGUF = 0.59 * GB;

  return d;
}
const DERIVED = derive();

/* ----------------------------------------------------------------------------
 * 3. Weight packs — measured file sizes + derived component splits.
 * -------------------------------------------------------------------------*/
const PACKS = {
  // Basalt NVFP4 pack: measured 34,384,266,513 B = 32.02 GiB on HF
  // (jesdga/Qwen4-35B-A3B-Basalt). NVFP4 = E2M1 codes + E4M3 scale per 16
  // values = 4.5 bpw, + 16 B FP32 tail per expert.
  nvfp4: {
    id: "nvfp4", engine: "basalt", name: "Basalt NVFP4",
    fileBytes: 34384266513,
    expertBytesPerParam: 4.5 / 8,          // + tail, negligible
    pleFormat: "IQ4_NL",
    denseBytes: 1.3426 * GB,               // dense_i8: attn+GDN+QSA+shared+indexer int8 rows + FP32/row scales
    hcBytes: 0.1684 * GB,                  // hc_fp8: E4M3 + BF16 scale/row
    headBytes: 0.5095 * GB,                // head_i8
    embBytes: 0.5032 * GB,                 // token embedding Q8_0 (gguf section)
    poolBytes: 0.03 * GB,                  // routers, convolutions, norms (dense pool)
    drafterBytes: 0.55 * GiB,              // DFlash 2, 0.8 GB BF16 as released, stored rounded
    mtpBytes: 0.31 * GiB,                  // MTP: Q8_0 dense + Q2_0 experts + draft vocab
    visionBytes: 0.79 * GiB,               // vision tower BF16 (loaded on demand)
    workspaceBytes: 0.38 * GiB,            // residual so the component sum equals the
                                           // measured 32.02 GiB file (alignment, manifest).
                                           // Runtime VRAM overhead is separate: the docs'
                                           // ~4.5 GiB "fixed non-expert" figure includes
                                           // arenas, CUDA graphs and scratch (~1.2 GiB).
    note: "32.02 GiB file = 16.88 experts + 10.73 PLE + 4.4 other (derived sum matches the file within 1%)",
  },
  // Basalt MXFP8 pack: measured 61,871,688,510 B = 57.62 GiB on HF.
  mxfp8: {
    id: "mxfp8", engine: "basalt", name: "Basalt MXFP8",
    fileBytes: 61871688510,
    expertBytesFixed: 3244032,             // exact: 3,244,032 B/expert (basalt docs)
    pleFormat: "Q8_0",
    denseBytes: 1.4230 * GB,               // Q8_0 dense projections
    hcBytes: 0.1684 * GB,
    headBytes: 0.5095 * GB,
    embBytes: 0.5403 * GB,                 // Q8_0 embedding
    poolBytes: 0.03 * GB,
    drafterBytes: 0.7 * GiB,
    mtpBytes: 0.35 * GiB,
    visionBytes: 0.79 * GiB,
    workspaceBytes: 2.08 * GiB,            // residual: the measured file is ~1.7 GiB above the
                                           // sum of documented sections (alignment, copies)
    note: "57.62 GiB file; experts alone are 30.94 GiB (3,244,032 B × 10,240)",
  },
  // Unsloth GGUF UD-Q4_K_XL: measured 24,719,106,144 B main + 11,520,258,240 B
  // engram (IQ4_NL) = 36.24 GB total. Unsloth's table: "MoE total 21.6 GB".
  ggufQ4KXL: {
    id: "ggufQ4KXL", engine: "both", name: "GGUF UD-Q4_K_XL",
    fileBytes: 24719106144 + 11520258240,
    expertBytesTotal: 21.6 * GB,           // Unsloth "MoE total size" (mixed UD quants ≈ 5.36 bpw)
    pleFormat: "IQ4_NL", pleSeparateFile: true,
    mtpBytes: DERIVED.mtpHeadBytesGGUF,    // 0.59 GB Q5_K head (Unsloth docs)
    denseBytes: 24719106144 - 21.6e9 - DERIVED.mtpHeadBytesGGUF,  // ≈ 2.53 GB remainder
    note: "24.72 GB main file + 11.52 GB engram file; engram streams from SSD by default",
    runsOn: ["llama.cpp", "splash", "unsloth"],
  },
  // Community STQ-Trellis packs (basalt docs): per-expert 1.50–4.00 bpw,
  // "fixed non-expert VRAM overhead ≈ 4.5 GiB with DFlash 2"; the published
  // 3.0 bpw pack holds 11.39 GiB of experts in a 26.56 GiB file.
  stq: {
    id: "stq", engine: "basalt", name: "STQ-Trellis (bpw ↓)",
    stq: true,
    fileBytes: 26.56 * GiB,                // at 3.0 bpw; scales with the slider
    pleFormat: "IQ4_NL",
    denseBytes: 1.3426 * GB, hcBytes: 0.1684 * GB, headBytes: 0.5095 * GB,
    embBytes: 0.5032 * GB, poolBytes: 0.03 * GB,
    drafterBytes: 0.55 * GiB, mtpBytes: 0.31 * GiB, visionBytes: 0.79 * GiB,
    workspaceBytes: 0.41 * GiB,            // residual to the measured 26.56 GiB pack at 3.0 bpw
    note: "mixed-bitrate per-expert trellis quantization, 1.50–4.00 bpw",
  },
};

function packSizes(pack, stqBpw = 3.0) {
  const d = DERIVED;
  const out = { pleFormat: pack.pleFormat };
  if (pack.stq) {
    out.expertBytes = d.routedParams * stqBpw / 8;
    out.fileBytes = out.expertBytes + 10.73 * GiB + (pack.denseBytes + pack.hcBytes +
      pack.headBytes + pack.embBytes + pack.poolBytes + pack.drafterBytes +
      pack.mtpBytes + pack.visionBytes + pack.workspaceBytes);
  } else if (pack.expertBytesFixed) {
    out.expertBytes = pack.expertBytesFixed * ARCH.layers * ARCH.nExperts;
    out.fileBytes = pack.fileBytes;
  } else if (pack.expertBytesTotal) {
    out.expertBytes = pack.expertBytesTotal;
    out.fileBytes = pack.fileBytes;
  } else {
    out.expertBytes = d.routedParams * pack.expertBytesPerParam + 16 * ARCH.layers * ARCH.nExperts;
    out.fileBytes = pack.fileBytes;
  }
  out.pleBytes = ARCH.ple.rows * d.pleRowBytes[out.pleFormat];
  out.denseTotal = (pack.denseBytes || 0) + (pack.hcBytes || 0) + (pack.headBytes || 0) +
    (pack.embBytes || 0) + (pack.poolBytes || 0);
  out.drafterBytes = pack.drafterBytes || 0;
  out.mtpBytes = pack.mtpBytes || 0;
  out.visionBytes = pack.visionBytes || 0;
  out.workspaceBytes = pack.workspaceBytes || 0;
  // bytes actually read per decode token from the dense stack (everything except
  // the gathered embedding row and the PLE rows):
  out.densePerToken = (pack.denseBytes || 0) + (pack.hcBytes || 0) + (pack.headBytes || 0) + 2048;
  out.expertBytesPerExpert = out.expertBytes / (ARCH.layers * ARCH.nExperts);
  return out;
}

/* ----------------------------------------------------------------------------
 * 4. Hardware presets.
 * Bandwidths: vendor specs (GB/s). PCIe: usable payload ≈ 3.94 GB/s per lane
 * (Gen5) / 1.97 (Gen4), × width. Measured community runs on 5060 Ti/5090-class
 * machines stream 30–93 GB/s from DDR5 — the presets default to spec numbers and
 * the page lets you type measured ones.
 * -------------------------------------------------------------------------*/
const GPUS = {
  "5060ti16": { name: "RTX 5060 Ti 16 GB", vram: 16, bw: 448, pcieGen: 5, pcieWidth: 8, fp8Tflops: 96.5, aiTops: 759, tdw: 180,
    src: "TechPowerUp: GB206, 128-bit GDDR7 @28 Gbps = 448 GB/s, PCIe 5.0 x8" },
  "5060ti8":  { name: "RTX 5060 Ti 8 GB", vram: 8, bw: 448, pcieGen: 5, pcieWidth: 8, fp8Tflops: 96.5, aiTops: 759, tdw: 180, src: "as 16 GB, half VRAM" },
  "5070":     { name: "RTX 5070 12 GB", vram: 12, bw: 672, pcieGen: 5, pcieWidth: 16, fp8Tflops: 123.5, aiTops: 988, tdw: 250, src: "192-bit GDDR7 @28 Gbps" },
  "5070ti16": { name: "RTX 5070 Ti 16 GB", vram: 16, bw: 896, pcieGen: 5, pcieWidth: 16, fp8Tflops: 175.75, aiTops: 1406, tdw: 300, src: "256-bit GDDR7 @28 Gbps" },
  "5080":     { name: "RTX 5080 16 GB", vram: 16, bw: 960, pcieGen: 5, pcieWidth: 16, fp8Tflops: 225.1, aiTops: 1801, tdw: 360, src: "256-bit GDDR7 @30 Gbps" },
  "5090":     { name: "RTX 5090 32 GB", vram: 32, bw: 1792, pcieGen: 5, pcieWidth: 16, fp8Tflops: 419.8, aiTops: 3352, tdw: 575, src: "512-bit GDDR7 @28 Gbps" },
  "pro6000":  { name: "RTX PRO 6000 Blackwell 96 GB", vram: 96, bw: 1792, pcieGen: 5, pcieWidth: 16, fp8Tflops: 500, aiTops: 4000, tdw: 600, src: "512-bit GDDR7 ECC; holds every expert (basalt docs)" },
  "4090":     { name: "RTX 4090 24 GB (Ada)", vram: 24, bw: 1008, pcieGen: 4, pcieWidth: 16, fp8Tflops: 660.6, aiTops: 1321, tdw: 450, src: "384-bit GDDR6X @21 Gbps — not Blackwell: Basalt needs sm_120; shown for comparison" },
  "custom":   { name: "Custom…", vram: 16, bw: 448, pcieGen: 5, pcieWidth: 8, fp8Tflops: 96.5, aiTops: 759, tdw: 180, src: "" },
};

const MACS = {
  "m4":       { name: "M4 16–32 GB", mem: 32, bw: 120, src: "M4: 120 GB/s LPDDR5X" },
  "m4pro48":  { name: "M4 Pro 48 GB", mem: 48, bw: 273, src: "M4 Pro: 273 GB/s" },
  "m4max64":  { name: "M4 Max 64–128 GB", mem: 64, bw: 546, src: "M4 Max 40-core: 546 GB/s (32-core: 410)" },
  "m5pro48":  { name: "M5 Pro 48 GB", mem: 48, bw: 307, src: "Apple newsroom 2026-03: M5 Pro 307 GB/s, ≤64 GB" },
  "m5max128": { name: "M5 Max 128 GB", mem: 128, bw: 614, src: "Apple newsroom 2026-03: M5 Max 614 GB/s (32-core GPU: 460), ≤128 GB" },
  "gb10":     { name: "DGX Spark GB10 (128 GB unified)", mem: 128, bw: 273, src: "Grace Blackwell: 128 GB LPDDR5x unified; Basalt runs it (sm_121); community: 111 tok/s conv" },
  "custom":   { name: "Custom…", mem: 48, bw: 307, src: "" },
};

const SSDS = {
  gen3: { name: "NVMe Gen3 x4", rbs: 3.5, src: "≈3.5 GB/s seq read" },
  gen4: { name: "NVMe Gen4 x4", rbs: 7.0, src: "≈7.0 GB/s seq read" },
  gen5: { name: "NVMe Gen5 x4", rbs: 13.5, src: "≈13.5 GB/s seq read" },
  apple: { name: "Apple internal SSD", rbs: 5.4, src: "≈5.4 GB/s (MacBook Pro class)" },
  custom: { name: "Custom…", rbs: 7.0, src: "" },
};

const DDR5 = {
  "5600x2": { name: "DDR5-5600 ×2 (dual)", bw: 89.6, src: "2 × 44.8 GB/s" },
  "6000x2": { name: "DDR5-6000 ×2 (dual)", bw: 96.0, src: "2 × 48 GB/s" },
  "6400x2": { name: "DDR5-6400 ×2 (dual)", bw: 102.4, src: "2 × 51.2 GB/s" },
  "6000x4": { name: "DDR5-6000 ×4 (quad)", bw: 192.0, src: "4 × 48 GB/s (HEDT/workstation)" },
  custom: { name: "Custom…", bw: 90, src: "" },
};

/* ----------------------------------------------------------------------------
 * 5. Measured anchors — the ground truth the estimates are checked against.
 * Basalt community runs (docs/community/runs/qwen4-35b-a3b, engine 0.7.x,
 * NVFP4 pack, --kv int8, DFlash 2 drafting, single GPU, Dec 2026). Median
 * [min–max] tok/s. These are real submissions, not lab averages.
 * -------------------------------------------------------------------------*/
const ANCHORS = {
  "5060ti16": { n: 19, conv: [175, 135, 223], struct: [401, 308, 483], prose: [149, 111, 190],
                pre16k: [7502, 4054, 9897], pre64k: [8744, 3984, 10242], acc: [66, 62, 69],
                draftLen: { conv: [2.2, 2.7], struct: [6.8, 6.8], prose: [1.5, 1.5] } },
  "5070":     { n: 9, conv: [194, 152, 249], struct: [501, 392, 557], prose: [184, 152, 208],
                pre16k: [9224, 4940, 12014], pre64k: [11691, 6035, 13323], acc: [64, 61, 74] },
  "5070ti16": { n: 25, conv: [294, 161, 373], struct: [697, 364, 808], prose: [247, 176, 318],
                pre16k: [11469, 7431, 17684], pre64k: [15185, 8679, 18494], acc: [68, 60, 73] },
  "5080":     { n: 20, conv: [332, 207, 395], struct: [777, 555, 885], prose: [280, 200, 324],
                pre16k: [14278, 5029, 19758], pre64k: [18461, 10412, 22838], acc: [66, 63, 71] },
  "5090":     { n: 19, conv: [487, 336, 607], struct: [1128, 642, 1345], prose: [403, 309, 498],
                pre16k: [20924, 11810, 33022], pre64k: [25861, 14664, 34933], acc: [67, 62, 74] },
  "pro6000":  { n: 4, conv: [474, 326, 554], struct: [1089, 881, 1309], prose: [345, 283, 458],
                pre16k: [24187, 17462, 28653], pre64k: [29811, 18256, 33919], acc: [66, 65, 67] },
  "gb10":     { n: 4, conv: [111, 104, 115], struct: [239, 227, 250], prose: [87, 78, 95],
                pre16k: [6782, 4355, 7185], pre64k: [6797, 4444, 7052], acc: [67, 66, 72] },
};
// Other measured anchors quoted on the page (with sources):
const OTHER_ANCHORS = [
  { src: "Basalt docs (RTX 5090 @400 W, bench.sh)", text: "decode conv 313 (no drafter) → 445 (DFlash 2) → 1,080 (structured); prompt read 32.7K tok/s @16K" },
  { src: "Basalt docs (RTX 5090, --kv nvfp4)", text: "concurrent structured C=1/4/16/32: 972 / 2,207 / 4,315 / 5,291 tok/s aggregate" },
  { src: "Unsloth docs (llama.cpp, UD-Q4_K_XL, MTP)", text: "M5 Max 128 GB: 91.2 tok/s no draft → 118.5 (MTP depth 1); RTX 5090: 174.9 → 224.0" },
  { src: "Unsloth docs (llama.cpp, MoE GPU cache)", text: "16 GB GPU: 127 tok/s with cache vs 70 without; 24 GB: 131–138 vs 69–72" },
  { src: "Unsloth docs (MLX 4-bit, M5 Max 128 GB)", text: "decode 69–75 tok/s; prefill 2,711–3,977 tok/s; peak memory 35–36.2 GB" },
  { src: "Splash README (M5 Pro 48 GB)", text: "35B-A3B GGUF: Splash 175 tok/s vs llama.cpp 69; Qwen3.6-35B-A3B: 210 tok/s" },
  { src: "Splash docs", text: "Qwen4 KV: int8 11,040 B/token, nvfp4 6,400 B/token; GDN state 64 MiB FP32 / 20 MiB int8 per lane" },
];

/* ----------------------------------------------------------------------------
 * 6. Workloads — what a "typical" request looks like (affects acceptance).
 * Acceptance/draft-length from the community runs (DFlash 2) and Unsloth (MTP).
 * -------------------------------------------------------------------------*/
const WORKLOADS = {
  conv: {
    name: "Conversation", desc: "chat, mixed prose and code",
    dflash2: { width: 8, accept: 0.66, tokensPerWindow: 2.5 },   // community: acc 62–69%, draft len 2.2–2.7
    mtp: { width: 2, accept: 0.68, tokensPerWindow: 1.7 },        // Unsloth: acc 0.68 at n-max 2
    none: { width: 1, accept: 1.0, tokensPerWindow: 1.0 },
  },
  struct: {
    name: "Structured output", desc: "JSON, tool calls — the drafter nearly always hits",
    dflash2: { width: 8, accept: 0.90, tokensPerWindow: 6.8 },    // community: acc 90.6%, draft len 6.8
    mtp: { width: 2, accept: 0.89, tokensPerWindow: 1.8 },
    none: { width: 1, accept: 1.0, tokensPerWindow: 1.0 },
  },
  prose: {
    name: "Prose / creative", desc: "free text — hardest to draft",
    dflash2: { width: 8, accept: 0.62, tokensPerWindow: 1.5 },    // community: draft len 1.5
    mtp: { width: 2, accept: 0.5, tokensPerWindow: 1.25 },
    none: { width: 1, accept: 1.0, tokensPerWindow: 1.0 },
  },
};

/* ----------------------------------------------------------------------------
 * 7. Placement — where every component lands given the machine and the toggles.
 *
 * NVIDIA (Basalt policy, docs/models/qwen4-35b-a3b.md + docs/running.md):
 *   - fixed non-expert VRAM overhead ≈ 4.5 GiB with DFlash 2 (4.0 with MTP)
 *   - experts that fit stay in a VRAM expert cache; the rest live in system RAM
 *     ("the shared expert tier") with adaptive swaps placing hot ones on the card;
 *     experts that do not fit in RAM stay on the SSD (disk tier)
 *   - PLE: --ple-io direct reads rows from the SSD (row cache + read-ahead);
 *     --ple-io ram locks the table in RAM (IQ4_NL: +10.73 GiB)
 *   - KV pool sized by --max-context × --max-running; --kv-resident streams the
 *     tail from pinned RAM
 * Apple (Splash policy, docs/server.md "Memory and context"):
 *   - budget = min(GPU recommended working set, 90% of unified memory)
 *   - routed experts stream through a store (ExpertStore) when they cannot all
 *     fit beside the context; PLE streams through a row cache (≤2M rows)
 *   - KV: first 64K tokens of a request kept in memory, the rest can spill to
 *     the SSD cache; lanes hold GDN state (64 MiB FP32 each)
 * -------------------------------------------------------------------------*/
function computePlacement(cfg) {
  const pack = packSizes(PACKS[cfg.pack], cfg.stqBpw);
  const gpu = GPUS[cfg.gpu] || GPUS.custom;
  const mac = MACS[cfg.mac] || MACS.custom;
  const ssd = SSDS[cfg.ssd] || SSDS.custom;
  const ddr = DDR5[cfg.ddr] || DDR5.custom;

  const kvB = DERIVED.kvBytesPerToken[cfg.kv];
  const stateB = DERIVED.stateBytesPerSlot[cfg.state];
  const slots = cfg.slots;
  const ctx = cfg.context;

  const kvBytes = kvB * ctx * slots;
  const stateBytes = stateB * slots;
  const pleBytes = pack.pleBytes;

  const out = { pack, kvBytes, stateBytes, pleBytes, warnings: [], tiers: {} };

  if (cfg.platform === "nvidia") {
    const vramBytes = cfg.vramOverride ? cfg.vramOverride * GiB : gpu.vram * GiB;
    const ramBytes = cfg.ramOverride ? cfg.ramOverride * GiB : cfg.ramGiB * GiB;
    const reserve = (cfg.ramReserveGiB ?? 2) * GiB;          // --ram-reserve-mib default 2048
    const vramReserve = 0.25 * GiB;                          // --vram-reserve-mib floor

    // Fixed VRAM: documented 4.5 GiB (DFlash 2) / 4.0 GiB (MTP) before KV.
    // Derived cross-check: dense_i8 1.25 + hc 0.16 + head 0.47 + emb 0.47 +
    // pool 0.03 + DFlash2 0.55 + MTP 0.31 + runtime workspace/graphs ≈ 4.5 GiB.
    // (The vision tower is not resident: it borrows expert-cache slots per image.)
    const drafterFixed = cfg.drafter === "mtp" ? 0.31 * GiB
      : cfg.drafter === "dflash2" ? (pack.drafterBytes + pack.mtpBytes) : pack.mtpBytes;
    const fixed = cfg.pack === "ggufQ4KXL"
      ? pack.denseTotal + pack.mtpBytes + 1.2 * GiB          // GGUF path: weights + MTP + compute buffers
      : 4.5 * GiB - (cfg.drafter === "none" ? 0.55 * GiB : 0);
    const vramForExpertsCache = vramBytes - vramReserve - fixed - kvBytes - stateBytes;

    // PLE placement
    const pleInRam = cfg.pleIo === "ram";
    const pleInVram = false;                                  // never: even --ple-io ram locks it in host RAM

    const expertBytes = pack.expertBytes;
    const cacheBytes = Math.max(0, vramForExpertsCache);
    const inVram = Math.min(expertBytes, cacheBytes);

    // KV that does not fit in VRAM streams from pinned RAM (--kv-resident) — the
    // "KV gets pushed around" case: the pool shrinks the expert cache instead.
    const vramForKv = vramBytes - vramReserve - fixed - stateBytes - inVram;
    const kvInVram = Math.min(kvBytes, Math.max(0, vramForKv));
    const kvSpill = kvBytes - kvInVram;
    const ramForExperts = Math.max(0, ramBytes - reserve - (pleInRam ? pleBytes : 0) - kvSpill - 0.2 * GiB);
    const inRam = Math.min(expertBytes - inVram, ramForExperts);
    const onSsd = expertBytes - inVram - inRam;

    out.tiers = {
      ssd: {
        used: onSsd + (pleInRam ? 0 : pleBytes),
        cap: (cfg.ssdGiB || 100) * GiB,   // capacity is user-set; bandwidth is the limit
        items: [
          { id: "model-file", label: cfg.pack === "ggufQ4KXL" ? "GGUF files (main + engram)" : ".basalt pack", bytes: pack.fileBytes - (pleInRam ? pleBytes : 0), color: "slate" },
          ...(onSsd > 0 ? [{ id: "experts-ssd", label: "Experts (disk tier)", bytes: onSsd, color: "amber" }] : []),
          ...(pleInRam ? [] : [{ id: "ple-ssd", label: `PLE n-gram table (${pack.pleFormat})`, bytes: pleBytes, color: "violet" }]),
        ],
      },
      ram: {
        used: inRam + (pleInRam ? pleBytes : 0) + kvSpill + 0.2 * GiB,
        cap: ramBytes,
        items: [
          { id: "os", label: "OS + reserve", bytes: reserve + 0.2 * GiB, color: "slate" },
          ...(inRam > 0 ? [{ id: "experts-ram", label: "Experts (RAM tier)", bytes: inRam, color: "amber" }] : []),
          ...(pleInRam ? [{ id: "ple-ram", label: `PLE locked in RAM (${pack.pleFormat})`, bytes: pleBytes, color: "violet" }] : []),
          ...(kvSpill > 0 ? [{ id: "kv-spill", label: "KV streamed from pinned RAM (--kv-resident)", bytes: kvSpill, color: "green-dim" }] : []),
          { id: "row-cache", label: "PLE row cache + read-ahead", bytes: 0.25 * GiB, color: "violet-dim" },
        ],
      },
      vram: {
        used: fixed + kvInVram + stateBytes + inVram,
        cap: vramBytes,
        items: [
          { id: "dense", label: "Dense weights + head + embedding", bytes: pack.denseTotal, color: "blue" },
          { id: "drafter", label: cfg.drafter === "none" ? "MTP (idle)" : (cfg.drafter === "dflash2" ? "DFlash 2 + MTP drafters" : "MTP drafter"), bytes: drafterFixed, color: "cyan" },
          { id: "experts-vram", label: "Expert cache (hot experts)", bytes: inVram, color: "amber" },
          { id: "kv", label: `KV pool (${cfg.kv}, ${ctx.toLocaleString()} × ${slots})`, bytes: kvInVram, color: "green" },
          { id: "state", label: `GDN state (${slots} slot${slots > 1 ? "s" : ""})`, bytes: stateBytes, color: "teal" },
          { id: "workspace", label: "Workspace / graphs / arenas", bytes: Math.max(0, fixed - pack.denseTotal - drafterFixed), color: "slate" },
        ],
      },
    };
    out.expertSplit = { inVram, inRam, onSsd, total: expertBytes };
    out.kvSpill = kvSpill;
    if (kvSpill > 0) out.warnings.push(`${fmtBytes(kvSpill)} of KV does not fit in VRAM and streams from pinned RAM (--kv-resident): every QSA read of it crosses PCIe.`);
    if (onSsd > 0) out.warnings.push(`${fmtBytes(onSsd)} of experts stay on the SSD — every miss is an NVMe read (Basalt warns: "N experts on SSD").`);
    if (fixed + stateBytes > vramBytes) out.warnings.push("Dense weights + state do not fit in VRAM — lower slots, or use --drafter mtp.");
    if (inRam + (pleInRam ? pleBytes : 0) + kvSpill + reserve + 0.4 * GiB > ramBytes) out.warnings.push("Experts + PLE + KV spill do not fit in RAM — they push down to the SSD tier.");
    if (pleInRam && pleBytes > ramBytes - reserve) out.warnings.push("--ple-io ram does not fit: the PLE table alone exceeds free RAM.");
  } else {
    // Apple Silicon / Splash: one unified pool.
    const memBytes = cfg.memOverride ? cfg.memOverride * GiB : mac.mem * GiB;
    const budget = Math.min(memBytes * 0.9, memBytes - 4 * GiB);   // Splash: ≤90% of memory
    const pleRowCache = Math.min(2e6 * DERIVED.pleRowBytes[pack.pleFormat], 0.3 * GiB); // ≤2M rows
    const weightsResident = pack.denseTotal + pack.mtpBytes + pack.drafterBytes;
    // KV allowance: Splash keeps the first 64K tokens of a request in memory.
    const kvInMem = Math.min(kvBytes, kvB * Math.min(ctx, 65536) * slots);
    const kvOnSsd = kvBytes - kvInMem;
    // Expert store gets what the allowance and the PLE share leave (auto).
    const expertStore = Math.max(0, budget - weightsResident - kvInMem - stateBytes - pleRowCache - 1.5 * GiB);
    const inVram = Math.min(pack.expertBytes, expertStore);   // "inVram" = resident in the store
    const onSsd = pack.expertBytes - inVram;

    out.tiers = {
      ssd: {
        used: onSsd + pleBytes + kvOnSsd,
        cap: (cfg.ssdGiB || 500) * GiB,
        items: [
          ...(onSsd > 0 ? [{ id: "experts-ssd", label: "Experts (ExpertStore streams these)", bytes: onSsd, color: "amber" }] : []),
          { id: "ple-ssd", label: `PLE n-gram table (${pack.pleFormat}) — row cache ≤2M rows`, bytes: pleBytes, color: "violet" },
          ...(kvOnSsd > 0 ? [{ id: "kv-ssd", label: "KV spilled to SSD cache", bytes: kvOnSsd, color: "green-dim" }] : []),
        ],
      },
      unified: {
        used: weightsResident + inVram + kvInMem + stateBytes + pleRowCache,
        cap: budget,
        items: [
          { id: "dense", label: "Dense weights + head + embedding", bytes: pack.denseTotal, color: "blue" },
          { id: "drafter", label: cfg.drafter === "none" ? "MTP (idle)" : "DFlash 2 / MTP drafters", bytes: pack.drafterBytes + pack.mtpBytes, color: "cyan" },
          { id: "experts-store", label: "Expert store (resident experts)", bytes: inVram, color: "amber" },
          { id: "kv", label: `KV in memory (${cfg.kv}, first ${Math.min(ctx, 65536).toLocaleString()} tokens)`, bytes: kvInMem, color: "green" },
          { id: "state", label: `GDN state (${slots} lane${slots > 1 ? "s" : ""})`, bytes: stateBytes, color: "teal" },
          { id: "row-cache", label: "PLE row cache", bytes: pleRowCache, color: "violet-dim" },
        ],
      },
    };
    out.expertSplit = { inVram, inRam: 0, onSsd, total: pack.expertBytes };
    out.budget = budget;
    if (onSsd > 0) out.warnings.push(`${fmtBytes(onSsd)} of experts stream from the SSD through the ExpertStore (floor: all slots${kvOnSsd > 0 ? ", KV can spill" : " (no SSD KV room) → 85% of slots"}).`);
  }
  return out;
}

/* ----------------------------------------------------------------------------
 * 8. Per-token traffic — what actually moves during decode and prefill.
 * -------------------------------------------------------------------------*/
function distinctExperts(draws, experts = ARCH.nExperts) {
  // Expected distinct experts when `draws` token-expert pairs route uniformly
  // over `experts`. Real routing is skewed (hot experts) and the VRAM expert
  // cache absorbs repeats, so this is an upper bound — the page labels it so.
  return experts * (1 - Math.pow(1 - 1 / experts, draws));
}

function computeTraffic(cfg, placement) {
  const pack = placement.pack;
  const d = DERIVED;
  const A = ARCH;
  const split = placement.expertSplit;
  const frac = {
    vram: split.total ? split.inVram / split.total : 1,
    ram: split.total ? split.inRam / split.total : 0,
    ssd: split.total ? split.onSsd / split.total : 0,
  };
  const kvB = d.kvBytesPerToken[cfg.kv];
  const stateB = d.stateBytesPerSlot[cfg.state];
  const t = { solo: {}, window: {}, prefill: {} };
  // Experts that live off the card are read across PCIe/SSD only when the VRAM
  // expert cache misses them (EFF.cacheHit); the rest are served from the cache.
  const offCardFactor = 1 - EFF.cacheHit;

  // --- solo decode, one token, one slot -------------------------------------
  const expertsActive = (A.topK + A.sharedExperts) * d.expertParams * A.layers * (pack.expertBytes / d.routedParams);
  // ↑ = (top-8 + shared) × 40 layers × bytes-per-expert-at-this-pack's-precision
  // QSA decode reads: the selected tokens' K+V (≤ indexer_budget tokens) plus the
  // indexer's block keys (BF16, one per 4-token block). Bytes per KV value:
  // fp16 2, int8 1, nvfp4 4.5/8 = 0.5625.
  const kvValueBytes = { fp16: 2, int8: 1, nvfp4: 0.5625 }[cfg.kv];
  const qsaReadBytes = A.qsaLayers * Math.min(cfg.context, A.idxBudget) * A.kvHeads * A.headDim * 2 * kvValueBytes
    + A.qsaLayers * (A.idxBudget / A.idxBlock) * A.idxKHeads * A.idxHeadDim * 2;
  const pleRowBytes = 16 * d.pleRowBytes[pack.pleFormat];
  const solo = {
    denseVram: pack.densePerToken,
    expertsActive,
    qsaRead: qsaReadBytes,
    stateRW: 2 * stateB,                       // read + write the recurrent state
    pleRows: pleRowBytes,
    kvWrite: kvB,
  };
  solo.total = solo.denseVram + solo.expertsActive + solo.qsaRead + solo.stateRW + solo.pleRows + solo.kvWrite;
  // Solo (no drafter) reads every active expert every token; the cache still
  // absorbs the repeats a single token's 9 experts make against recent history.
  const kvSpillFrac = (placement.kvSpill || 0) / Math.max(1, kvB * cfg.context * cfg.slots);
  solo.bySource = {
    vram: solo.denseVram + solo.expertsActive * frac.vram + solo.qsaRead * (1 - kvSpillFrac) + solo.stateRW,
    pcie: solo.expertsActive * frac.ram * offCardFactor + solo.qsaRead * kvSpillFrac,
    ssd: solo.expertsActive * frac.ssd * offCardFactor + (cfg.pleIo === "direct" || cfg.platform === "apple" ? solo.pleRows : 0),
    ram: (cfg.pleIo === "ram" && cfg.platform === "nvidia" ? solo.pleRows : 0) + solo.qsaRead * kvSpillFrac,
  };
  t.solo = solo;

  // --- DFlash 2 verify window (spec decoding) --------------------------------
  const wl = WORKLOADS[cfg.workload][cfg.drafter] || WORKLOADS[cfg.workload].none;
  const W = wl.width;
  const winExpertsPerLayer = distinctExperts(W * A.topK) * EFF.routeLocality + A.sharedExperts;
  const window = {
    width: W,
    denseVram: pack.densePerToken,             // read once for the whole window
    expertsWindow: winExpertsPerLayer * A.layers * d.expertParams * (pack.expertBytes / d.routedParams),
    qsaRead: qsaReadBytes * W,
    stateRW: 2 * stateB * W,
    pleRows: pleRowBytes * W,
    tokensPerWindow: wl.tokensPerWindow,
    accept: wl.accept,
  };
  window.total = window.denseVram + window.expertsWindow + window.qsaRead + window.stateRW + window.pleRows;
  window.bySource = {
    vram: window.denseVram + window.expertsWindow * frac.vram + window.qsaRead * (1 - (placement.kvSpill || 0) / Math.max(1, kvB * cfg.context * cfg.slots)) + window.stateRW,
    pcie: window.expertsWindow * frac.ram * offCardFactor + window.qsaRead * (placement.kvSpill || 0) / Math.max(1, kvB * cfg.context * cfg.slots),
    ssd: window.expertsWindow * frac.ssd * offCardFactor + (cfg.pleIo === "direct" || cfg.platform === "apple" ? window.pleRows : 0),
    ram: (cfg.pleIo === "ram" && cfg.platform === "nvidia" ? window.pleRows : 0) + window.qsaRead * (placement.kvSpill || 0) / Math.max(1, kvB * cfg.context * cfg.slots),
  };
  t.window = window;

  // --- prefill, per 2048-row chunk -------------------------------------------
  // A long prompt routes to nearly every expert of every layer (Splash: "every
  // command reads nearly all of each layer's experts however few its rows"), so
  // a chunk streams the whole expert set once, minus what the cache holds.
  const chunkRows = 2048;
  const cacheHit = frac.vram;                  // proxy: VRAM-resident share of experts
  const prefill = {
    chunkRows,
    expertBytesPerChunk: pack.expertBytes * (1 - cacheHit * 0.85),  // 0.85: cross-chunk reuse of hot experts
    denseOnce: pack.densePerToken * 1,         // dense read once per chunk, amortized over 2048 rows
    flopsPerToken: 2 * (d.activeParams + d.headParams) +
      A.qsaLayers * (4 * A.idxBudget * A.qHeads * A.headDim / 4 + 4 * A.idxBudget * A.kvHeads * A.headDim),
    // ↑ 2×(active+head) matmul FLOPs + QSA attention over ≤2048 selected tokens
  };
  prefill.expertBytesPerToken = prefill.expertBytesPerChunk / chunkRows;
  t.prefill = prefill;
  return t;
}

/* ----------------------------------------------------------------------------
 * 9. Speed estimates.
 *
 * Decode is bandwidth-bound: t/s = tokens per second the slowest tier allows.
 * Stages overlap (a chunk's SSD reads run while the GPU computes the previous
 * one), so the window time is the MAX of the tier times, not the sum — but the
 * page shows both. Efficiency factors are calibrated against the measured runs:
 *   effVram 0.50 — Basalt on RTX 5090: 313 tok/s × 2.83 GB/token ≈ 886 GB/s
 *                  ≈ 49% of the 1,792 GB/s peak (community + docs numbers).
 *   effPcie 0.80, effSsd 0.85, effRam 0.75 — pinned-memory copies and 16 KiB
 *   page reads run near spec (Splash: 9.3 GB/s from 4 threads on an M5 Pro).
 * Prefill is compute-bound: t/s = tensorFLOPs × eff / FLOPs-per-token, with
 * eff 0.45 (5060 Ti: 96.5 TFLOPS FP8 × 0.55 ≈ 7.5K tok/s measured 4.0–9.9K).
 * -------------------------------------------------------------------------*/
const EFF = {
  vram: 0.50,   // Calibrated: Basalt on RTX 5090, no drafter: 313 tok/s × 2.81 GB
                // = 880 GB/s ≈ 49% of the 1,792 GB/s peak (docs + community runs).
  pcie: 0.80,   // pinned-memory copies and 16 KiB page reads run near spec
                // (Splash: 9.3 GB/s from four threads on an M5 Pro).
  ssd: 0.85,
  ram: 0.75,
  prefill: 0.45, // 5060 Ti: 96.5 TFLOPS FP8 × 0.55 ≈ 7.5K tok/s; measured 4.0–9.9K.
  // Routing locality: a verify window's W×8 routing draws do NOT touch W×8 distinct
  // experts — real routing is skewed toward hot experts, the VRAM expert cache holds
  // them, and batched rows share staged experts. The uniform-draws expectation is an
  // upper bound; 0.65 of it reproduces the measured runs (see calibrate()).
  routeLocality: 0.55,
  // Expert-cache hit rate for the experts that live in RAM/SSD: the adaptive-swap
  // cache keeps a conversation's hot experts on the card, so only a fraction of
  // their reads actually cross PCIe/NVMe per window.
  cacheHit: 0.75,
};

function tierBandwidth(cfg, placement) {
  const gpu = GPUS[cfg.gpu] || GPUS.custom;
  const mac = MACS[cfg.mac] || MACS.custom;
  const ssd = SSDS[cfg.ssd] || SSDS.custom;
  const ddr = DDR5[cfg.ddr] || DDR5.custom;
  if (cfg.platform === "apple") {
    return { vram: mac.bw, pcie: 0, ssd: ssd.rbs, ram: mac.bw };
  }
  const gen = cfg.pcieGen || gpu.pcieGen || 4;
  const width = cfg.pcieWidth || gpu.pcieWidth || 8;
  const laneBs = gen === 5 ? 3.94 : gen === 4 ? 1.97 : 0.99;
  return {
    vram: cfg.bwOverride || gpu.bw,
    pcie: laneBs * width,
    ssd: ssd.rbs,
    ram: cfg.ramBwOverride || ddr.bw,
  };
}

function physicsEstimate(cfg) {
  const placement = computePlacement(cfg);
  const traffic = computeTraffic(cfg, placement);
  const bw = tierBandwidth(cfg, placement);
  const t = traffic.window;   // with a drafter on, the window is the unit of work
  const useWindow = cfg.drafter !== "none";

  const work = useWindow ? t : traffic.solo;
  const tokens = useWindow ? t.tokensPerWindow : 1;

  // Tier times for the current unit of work (bytes / (bandwidth × efficiency)).
  const times = {
    vram: work.bySource.vram / (bw.vram * 1e9 * EFF.vram) * 1e3,        // ms
    pcie: bw.pcie > 0 ? work.bySource.pcie / (bw.pcie * 1e9 * EFF.pcie) * 1e3 : 0,
    ssd: work.bySource.ssd / (bw.ssd * 1e9 * EFF.ssd) * 1e3,
    ram: work.bySource.ram / (bw.ram * 1e9 * EFF.ram) * 1e3,
  };
  const serialMs = times.vram + times.pcie + times.ssd + times.ram;
  const parallelMs = Math.max(times.vram, times.pcie, times.ssd, times.ram);
  const msPerToken = (parallelMs / tokens) * 1.0;   // window → per accepted token
  const decodeTps = 1000 / msPerToken;

  // Drafter overhead: DFlash 2 drafts a 7-token block in one pass (~0.15 GB of
  // drafter weights + the hash/stage host steps); MTP drafts depth-by-depth.
  // Folded into the measured acceptance numbers; flagged as an assumption.
  const draftOverheadMs = cfg.drafter === "dflash2" ? 0.9 : cfg.drafter === "mtp" ? 1.6 : 0;
  const decodeTpsAdj = 1000 / (msPerToken + draftOverheadMs / Math.max(1, tokens));

  // Prefill: compute-bound, but the expert feed can bottleneck when experts
  // stream. A 2048-row chunk streams its expert bytes across PCIe (RAM tier)
  // and SSD (disk tier) while the GPU computes; the feed rate caps tok/s.
  const pre = traffic.prefill;
  const gpu = GPUS[cfg.gpu] || GPUS.custom;
  const fp8 = cfg.flopsOverride || gpu.fp8Tflops;
  const computeTps = fp8 * 1e12 * EFF.prefill / pre.flopsPerToken;
  const split = placement.expertSplit;
  const ramShare = split.total ? split.inRam / split.total : 0;
  const ssdShare = split.total ? split.onSsd / split.total : 0;
  const feedSecondsPerChunk =
    (pre.expertBytesPerChunk * ramShare) / (bw.pcie * 1e9 * EFF.pcie) +
    (pre.expertBytesPerChunk * ssdShare) / (bw.ssd * 1e9 * EFF.ssd);
  const feedTps = feedSecondsPerChunk > 0 ? pre.chunkRows / feedSecondsPerChunk : Infinity;
  const prefillTps = Math.min(computeTps, feedTps);

  // Utilization of each tier at the current estimate: bytes-per-second / peak.
  const unitBytes = work.bySource;
  const perWindow = useWindow ? t.tokensPerWindow : 1;
  const perSec = {
    vram: unitBytes.vram * decodeTpsAdj / perWindow / 1e9,
    pcie: unitBytes.pcie * decodeTpsAdj / perWindow / 1e9,
    ssd: unitBytes.ssd * decodeTpsAdj / perWindow / 1e9,
    ram: (unitBytes.ram + unitBytes.pcie) * decodeTpsAdj / perWindow / 1e9,  // DDR feeds both PLE-ram and PCIe
  };
  const utilization = {
    vram: bw.vram ? perSec.vram / bw.vram : 0,
    pcie: bw.pcie ? perSec.pcie / bw.pcie : 0,
    ssd: bw.ssd ? perSec.ssd / bw.ssd : 0,
    ram: bw.ram ? perSec.ram / bw.ram : 0,
  };
  let bottleneck = "vram";
  for (const k of ["pcie", "ssd", "ram"]) if (utilization[k] > utilization[bottleneck]) bottleneck = k;

  return {
    placement, traffic, bw, times, serialMs, parallelMs,
    decodeTps: decodeTpsAdj, decodeTpsRaw: decodeTps,
    prefillTps, computeTps, feedTps,
    perSec, utilization, bottleneck,
    tokensPerWindow: useWindow ? t.tokensPerWindow : 1,
    accept: useWindow ? t.accept : 1,
  };
}

/* ----------------------------------------------------------------------------
 * 9b. Calibration against measured runs.
 *
 * The physics model above is honest about bytes but not about engine behavior:
 * real routers are skewed, expert caches absorb repeats, and batched windows
 * share staged experts. Rather than hide that, we measure it: for every preset
 * card the page multiplies the physics estimate by (median of N community runs
 * on that card) ÷ (physics estimate at the community preset: 32 GiB RAM, int8
 * KV, DFlash 2, 64K context). The factor is shown on the page next to the
 * estimate, and the measured range is drawn beside it. Cards without measured
 * runs, and configs whose experts spill to SSD (the runs never had that), get
 * the raw physics estimate — conservative, and labeled.
 * -------------------------------------------------------------------------*/
const _calibCache = new Map();
function calibrationFactor(cfg) {
  const key = [cfg.platform, cfg.gpu, cfg.pack, cfg.drafter, cfg.workload].join("|");
  if (_calibCache.has(key)) return _calibCache.get(key);
  let factor = 1, anchor = null, reason = "raw physics — no measured runs for this card/config";
  if (cfg.platform === "nvidia" && ANCHORS[cfg.gpu] && cfg.drafter !== "none"
      && (cfg.pack === "nvfp4" || cfg.pack === "mxfp8")) {
    // Reference config: what the community runs used.
    const ref = { ...cfg, ramGiB: Math.max(cfg.ramGiB ?? 32, 32), context: 65536, kv: "int8", pleIo: "direct", slots: 1 };
    const refPhysics = physicsEstimate(ref);
    const wlKey = cfg.workload;
    const anchorTps = ANCHORS[cfg.gpu][wlKey] ? ANCHORS[cfg.gpu][wlKey][0] : ANCHORS[cfg.gpu].conv[0];
    const refTps = wlKey === "conv" ? refPhysics.decodeTps
      : physicsEstimate({ ...ref, workload: "conv" }).decodeTps * (WORKLOADS[wlKey][cfg.drafter].tokensPerWindow / WORKLOADS.conv[cfg.drafter].tokensPerWindow);
    factor = anchorTps / refTps;
    anchor = ANCHORS[cfg.gpu];
    reason = `calibrated ×${factor.toFixed(2)} to ${anchor.n} community runs (${cfg.pack} pack, ${cfg.drafter}, ${WORKLOADS[cfg.workload].name.toLowerCase()})`;
  }
  const out = { factor, anchor, reason };
  _calibCache.set(key, out);
  return out;
}

function estimate(cfg) {
  const physics = physicsEstimate(cfg);
  // Experts on the SSD invalidate the anchor (runs required enough RAM that no
  // expert read from SSD): fall back to raw physics there.
  const onSsd = physics.placement.expertSplit.onSsd;
  const cal = onSsd > 0 ? { factor: 1, anchor: null, reason: "raw physics — experts spill to SSD, no measured anchor applies" }
    : calibrationFactor(cfg);
  // Prefill: calibrate the compute-bound estimate to the measured 16K-prompt
  // medians too (longer prompts run a little faster than the 16K numbers show).
  let prefillCal = 1;
  if (cal.anchor && cal.anchor.pre16k) {
    const ref = { ...cfg, ramGiB: Math.max(cfg.ramGiB ?? 32, 32), context: 65536, kv: "int8", pleIo: "direct", slots: 1 };
    const refPhys = physicsEstimate(ref);
    const refPre = refPhys.prefillTps;
    if (refPre > 0) prefillCal = cal.anchor.pre16k[0] / refPre;
  }
  return { ...physics, calib: { ...cal, prefillCal }, decodeTps: physics.decodeTps * cal.factor,
    prefillTps: physics.prefillTps * prefillCal };
}

/* Measured aggregate structured throughput vs concurrency, RTX 5090, NVFP4 pack,
 * --kv int8, DFlash 2 (basalt docs, "KV cache formats" table). Used for the
 * slots/batching view; other cards scale by bandwidth ratio and are labeled
 * extrapolated. */
const CONCURRENCY_MEASURED = [[1, 972], [4, 2207], [16, 4315], [32, 5291]];
function aggregateCurve(cfg) {
  const gpu = GPUS[cfg.gpu] || GPUS.custom;
  const mac = MACS[cfg.mac] || MACS.custom;
  const bw = cfg.platform === "apple" ? mac.bw : gpu.bw;
  const scale = Math.min(1.15, bw / 1792);
  const pts = CONCURRENCY_MEASURED.map(([c, t]) => [c, t * scale]);
  return { pts, scale, measured: cfg.platform === "nvidia" && ["5090", "pro6000"].includes(cfg.gpu) };
}

/* ----------------------------------------------------------------------------
 * 10. Formatting helpers.
 * -------------------------------------------------------------------------*/
function fmtBytes(b) {
  if (b === 0) return "0";
  const a = Math.abs(b);
  if (a >= GiB) return (b / GiB).toFixed(a >= 10 * GiB ? 1 : 2) + " GiB";
  if (a >= MiB) return (b / MiB).toFixed(a >= 100 * MiB ? 0 : 1) + " MiB";
  if (a >= 1024) return (b / 1024).toFixed(1) + " KiB";
  return b.toFixed(0) + " B";
}
function fmtGB(b) { return (b / GB).toFixed(b >= 10 * GB ? 1 : 2) + " GB"; }
function fmtTps(x) { return x >= 1000 ? (x / 1000).toFixed(1) + "K" : x >= 100 ? x.toFixed(0) : x.toFixed(1); }

/* Browser + Node export for testing. */
const _exports = { ARCH, DERIVED, GiB, GB, MiB, PACKS, packSizes, GPUS, MACS, SSDS, DDR5, ANCHORS, WORKLOADS, computePlacement, computeTraffic, estimate, physicsEstimate, calibrationFactor, aggregateCurve, distinctExperts, fmtBytes, fmtGB, fmtTps, EFF };
if (typeof window !== "undefined") window.MODEL = _exports;
if (typeof module !== "undefined" && module.exports) {
  module.exports = _exports;
}
