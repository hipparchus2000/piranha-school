# Model/host simulation — sampling, FP4 quality, tokenizer, KV

Slice 23 Dec 2026. Stdlib Python only, no board, no Gowin, nothing
here is a hardware measurement. This replaces the RTL placeholder
TOKEN **in simulation only**; board TOKEN replies are still labelled
placeholder in `../host/piranha_host.py`.

| file | contents |
|---|---|
| `sampling.py` | greedy/temperature/top-k/top-p reference, SplitMix64 seeded RNG, SET_PARAMS x256 wire mapping, padding-row masking |
| `fp4_quality.py` | FP4 E2M1 g32 + FP8 E4M3 scales vs Q8 g32 vs FP16: MSE/cosine/SNR + perplexity proxy; synthetic and real-row modes |
| `gguf.py` | minimal GGUF metadata/tensor reader + F32/F16/Q5_0/Q8_0/Q4_K/Q6_K dequant, for locally-present reference weights/vocab (nothing vendored) |
| `tokenizer_sim.py` | byte-BPE (Qwen2 pre-tokenisation, merge-rank BPE, specials, ChatML) from explicit vocab or a local GGUF; byte-level fallback behind the same contract |
| `kv_cache.py` | full KV simulation: GQA shapes, per-layer/token/prefill append, reject/sliding overflow, evict/truncate/reset-scrub, attention read |
| `simulate.py` | simulated session PROMPT→KV→logits→sampled TOKEN; caller-logits seam plus labelled synthetic logits/KV |
| `../host/simulated_token_path.py` | host wiring: validated SET_PARAMS, tokenize→PROMPT→DECODE→TOKEN frames (board payload layout, sampled token + logprob) |

Tests: `test_sampling.py`, `test_tokenizer_kv.py`,
`test_fp4_simulate.py` (directed, boundary, seeded-random), plus
`../host/test_simulated_token_path.py`. Real-data tests run when
`PIRANHA_QWEN_GGUF` points at a local Qwen2.5 GGUF and skip cleanly
otherwise; the vocab/weights are never committed (licence undecided).

## Sampling reference (the spec a device sampler must match)

Order: mask ids ≥151,665 → temperature → top-k → top-p (smallest
prefix reaching top_p, top token always kept) → renormalise → one
uniform draw. Ties to lowest id everywhere. RNG is SplitMix64
(state += 0x9E3779B97F4A7C15, standard finaliser; float = top 53
bits/2^53), one word per non-greedy draw, greedy consumes none — so
host, simulation and future RTL reproduce identical sequences from
(seed, logits). `logprob` is under the final truncated distribution;
`logprob_full` under the untruncated temperature softmax.
SET_PARAMS wire: temp/top-p x256 (0 = greedy, top_p 1..256);
**the wire has no top-k or seed field yet** — those are host-side
until the protocol grows them.

## Tokenizer — real Qwen2.5 vocab verified from local GGUF

Source: `qwen2.5-0.5b-instruct-q4_k_m.gguf` already on this machine
(491,400,032 B, sha256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`),
`tokenizer.ggml.*` metadata only. Loaded: 151,643 byte-BPE tokens +
22 specials = **151,665 producible ids**, 271 `[PAD…]` rows
(token_type 5) recognised and rejected on decode, never emitted —
exactly `qwen25.py`'s bound. Verified ids: `Hello world` →
[9707, 1879], `The` → [785], digits one per token, ChatML
`<|im_start|>user\nHi<|im_end|>` → [151644, 872, 198, 13048, 151645]
with `parse_specials=True` (default off: literal special text in
untrusted input cannot forge framing). Round-trip exact on the test
corpus (contractions, whitespace runs, CJK, emoji, code). Without
vocab data, `ByteTokenizer` (id = UTF-8 byte) keeps the same
encode/decode contract; its ids are **not** Qwen ids.

## FP4 quality — measured against real sampled rows, labelled

Reference honesty first: the local file's weights are Q4_K_M-mix
quantised (mostly Q5_0, attn_v/output Q8_0, ffn_down Q6_K/Q4_K), so
these are **requantisation errors vs Q4_K_M-dequantised weights, not
vs the original FP16 checkpoint, and no model-perplexity claim
follows**. Dequantisation is validated independently: tied
`token_embd` (Q5_0) vs `output` (Q8_0) rows agree at cosine
0.9986–0.9991, and Q8 g32 exactly reproduces Q8_0 reference rows.
Sampling: 16 seeded rows × 22 tensors (embedding + attn q/k/v/o +
ffn gate/up/down at layers 0/12/23) = 505,856 weights, seed 20261223.
Reproduce: `python3 fp4_quality.py --gguf <path>`.

| format | B/w | rel Frobenius | cosine | SNR dB | RMSE | max err |
|---|---:|---:|---:|---:|---:|---:|
| fp4_g32 | 0.5312 | 10.67% | 0.994304 | 19.4 | 2.115e-03 | 1.249e-01 |
| q8_g32 | 1.0625 | 0.51% | 0.999988 | 45.9 | 1.009e-04 | 3.418e-03 |
| fp16 | 2.0000 | 0.016% | 1.000000 | 75.9 | 3.161e-06 | 1.221e-04 |

Per-tensor FP4 relative error spans 10.1% (blk.0 attn_k) to 13.0%
(blk.23 ffn_down); the max error is one outlier weight in blk.0
attn_q. Perplexity **proxy** (sampled embedding rows as toy lm_head,
64 seeded Gaussian activations std 1.0; logit-perturbation KL, NOT
model perplexity): FP4 mean KL 1.21e-03 nats, ppl-ratio proxy
1.0012, argmax agreement 90.6%; Q8 KL 2.86e-06; FP16 KL 9.96e-10.
KL scales ~activation_std², so the stated std is part of the result.

Synthetic cross-check (`python3 fp4_quality.py`, 64×896 rows,
std 0.02, labelled synthetic): Gaussian FP4 rel error 10.54%,
Laplace 10.66%, outlier-contaminated 10.73%, uniform 11.26% — real
rows sit inside the synthetic band, i.e. per-group Qwen weights are
close to Gaussian for this format. What this does **not** settle:
end-to-end perplexity vs the FP16 checkpoint or vs Q4_K_M as a
running model; that needs a forward pass on real weights (the
caller-logits seam in `simulate.py` is where it plugs in) and a
corpus. FP4's ~10.7% weight error at 0.53 B/w vs Q8's ~0.5% at
1.06 B/w is the measured trade the bandwidth model must price.

## KV cache simulation

Per layer K/V `[kv_heads][positions][head_dim]`: 0.5B 24×2×64
(kv_dim 128, GQA group 7), 1.5B 28×2×128 (group 6); stored once per
KV head, never expanded per query head. Append per layer (lockstep
enforced), per token, or prefill; absolute position ids survive
sliding eviction (RoPE phases unchanged), evicted count tracked,
reject policy raises before mutating, reset scrubs values.
`shapes()` cross-checks device bytes against `qwen25.kv_bytes`
(FP8+scales: 6,240 B/position 0.5B). Float64 host values so
attention reads compare exactly against `vectors.py` references.

## Simulated TOKEN path

`SimulatedSession`: PROMPT validates ids (padding rejected) and
prefills KV; each DECODE step takes logits from the caller seam or
the labelled synthetic source (context-hashed pseudo-logits —
meaningless text, plumbing only), samples with the reference above,
appends the token to KV, and returns a `TokenEvent` (flags
stop/final, epoch, logprobs, source label). Host side
(`../host/simulated_token_path.py`) round-trips events through the
real frame codec in the board 12-byte TOKEN payload layout and
parses them as `token`, distinct from the board's
`token_placeholder`. Remaining gaps to a real model: forward pass
behind the logits seam, FP8 KV value quantisation in the cache,
top-k/seed wire fields, and everything FPGA.
