#!/usr/bin/env python3
"""Exact Qwen2.5-0.5B / 1.5B shapes and layer-slice accounting.

Stdlib only. Shape basis: the published Qwen/Qwen2.5-0.5B-Instruct and
Qwen/Qwen2.5-1.5B-Instruct ``config.json`` values, cross-checked against
the shapes recorded in this repo (``docs/original/PIPELINE-JOB.md``:
hidden/layers, query/KV heads, head dim, FFN intermediate, tied vocab
151,936, 494M / 1,544M params). Parameter totals computed here from the
tensor shapes reproduce those published rounded totals exactly
(494,032,768 and 1,543,714,304); the tests pin both.

Architecture facts that matter to the hardware and are easy to get wrong:

* ``tie_word_embeddings`` is true for both sizes: one
  ``vocab_rows x hidden`` matrix is stored once and used as both the
  input embedding (row lookup, no MACs) and the lm_head (a full GEMV
  every decode token). Decode therefore streams essentially every
  stored weight byte per token.
* Qwen2 attention has biases on q/k/v projections only (no o bias, no
  MLP biases). RMSNorm weights are per-layer input/post-attention plus
  one final norm. These small tensors are counted exactly; the storage
  model keeps them at FP16 while matrices go FP4.
* ``vocab_size`` (151,936 embedding rows) is NOT the tokenizer length.
  The byte-BPE vocabulary is 151,643 tokens and there are 22 special
  tokens, so the tokenizer can produce ids in ``[0, 151665)``. The
  remaining 271 embedding rows are padding: never produced by the
  tokenizer, and a sampler that argmaxes over all 151,936 logits could
  in principle emit one. The host protocol must reject ids >= 151,665
  on input and mask rows >= 151,665 on output (see
  :func:`validate_token_id` and :func:`argmax_masked`).
* ``max_position_embeddings`` is 32,768 and ``rope_theta`` is 1e6;
  ``rms_norm_eps`` is 1e-6; hidden activation is SiLU (SwiGLU MLP).

Nothing here is a measurement. Byte counts are exact given the stated
quantisation format; cycle/time figures live in ``performance.py`` and
are labelled estimates there.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Tokenizer / special-token constants (both model sizes share them).
BASE_VOCAB = 151_643          # byte-BPE tokens before special tokens
SPECIAL_TOKENS = 22           # added special tokens
TOKENIZER_LEN = BASE_VOCAB + SPECIAL_TOKENS   # 151,665 producible ids
VOCAB_ROWS = 151_936          # embedding / lm_head rows (padded)
SPARE_ROWS = VOCAB_ROWS - TOKENIZER_LEN       # 271 padding rows
BOS_TOKEN_ID = 151_643        # <|endoftext|>
IM_START_TOKEN_ID = 151_644   # <|im_start|>
IM_END_TOKEN_ID = 151_645     # <|im_end|> (instruct EOS)
EOS_TOKEN_ID = IM_END_TOKEN_ID


def _check_int(name, value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < lo or value > hi:
        raise ValueError(f"{name}={value} outside [{lo}, {hi}]")
    return value


def _check_num(name, value, lo, hi, *, lo_inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if value < lo or (value == lo and not lo_inclusive) or value > hi:
        raise ValueError(f"{name}={value} outside allowed range ({lo}, {hi}]")
    return float(value)


@dataclass(frozen=True)
class QwenConfig:
    """Published Qwen2.5 shape. Matrix convention: rows=out, cols=in."""

    name: str
    hidden: int
    intermediate: int
    layers: int
    q_heads: int
    kv_heads: int
    vocab_rows: int = VOCAB_ROWS
    tokenizer_len: int = TOKENIZER_LEN
    max_positions: int = 32_768
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tied_embeddings: bool = True

    def __post_init__(self):
        _check_int("hidden", self.hidden, 1, 1 << 20)
        _check_int("intermediate", self.intermediate, 1, 1 << 20)
        _check_int("layers", self.layers, 1, 10_000)
        _check_int("q_heads", self.q_heads, 1, 100_000)
        _check_int("kv_heads", self.kv_heads, 1, 100_000)
        _check_int("vocab_rows", self.vocab_rows, 1, 10_000_000)
        _check_int("tokenizer_len", self.tokenizer_len, 1, self.vocab_rows)
        _check_int("max_positions", self.max_positions, 1, 10_000_000)
        _check_num("rope_theta", self.rope_theta, 0.0, 1e12,
                   lo_inclusive=False)
        _check_num("rms_norm_eps", self.rms_norm_eps, 0.0, 1.0,
                   lo_inclusive=False)
        if self.hidden % self.q_heads:
            raise ValueError("hidden must divide evenly over q_heads")
        if self.q_heads % self.kv_heads:
            raise ValueError("q_heads must be a multiple of kv_heads (GQA)")
        if not self.tied_embeddings:
            # Both target checkpoints are tied; an untied variant would
            # double the embedding storage and is a different design
            # point, so refuse rather than silently mis-account.
            raise ValueError("this model accounts tied embeddings only")

    @property
    def head_dim(self) -> int:
        return self.hidden // self.q_heads

    @property
    def kv_dim(self) -> int:
        """Width of K (and of V) per layer: kv_heads * head_dim."""
        return self.kv_heads * self.head_dim

    @property
    def gqa_group(self) -> int:
        """Query heads sharing one KV head."""
        return self.q_heads // self.kv_heads

    @property
    def spare_rows(self) -> int:
        return self.vocab_rows - self.tokenizer_len


QWEN25_0_5B = QwenConfig(
    name="Qwen2.5-0.5B-Instruct", hidden=896, intermediate=4864,
    layers=24, q_heads=14, kv_heads=2)
QWEN25_1_5B = QwenConfig(
    name="Qwen2.5-1.5B-Instruct", hidden=1536, intermediate=8960,
    layers=28, q_heads=12, kv_heads=2)
MODELS = (QWEN25_0_5B, QWEN25_1_5B)


@dataclass(frozen=True)
class TensorSpec:
    """One stored tensor. kind: 'matrix' (FP4-quantised), 'bias'/'norm'
    (kept FP16 in the storage model). cols==1 for vectors."""

    name: str
    rows: int
    cols: int
    kind: str

    def __post_init__(self):
        _check_int("rows", self.rows, 1, 10_000_000)
        _check_int("cols", self.cols, 1, 10_000_000)
        if self.kind not in ("matrix", "bias", "norm"):
            raise ValueError(f"unknown tensor kind {self.kind!r}")

    @property
    def params(self) -> int:
        return self.rows * self.cols

    @property
    def macs_per_token(self) -> int:
        """GEMV MACs for one token; vectors cost adds, not MACs."""
        return self.params if self.kind == "matrix" else 0


def layer_tensors(cfg: QwenConfig) -> tuple[TensorSpec, ...]:
    """Tensors of one decoder layer, in execution order."""
    h, f, kv = cfg.hidden, cfg.intermediate, cfg.kv_dim
    return (
        TensorSpec("input_layernorm", h, 1, "norm"),
        TensorSpec("q_proj", h, h, "matrix"),
        TensorSpec("q_bias", h, 1, "bias"),
        TensorSpec("k_proj", kv, h, "matrix"),
        TensorSpec("k_bias", kv, 1, "bias"),
        TensorSpec("v_proj", kv, h, "matrix"),
        TensorSpec("v_bias", kv, 1, "bias"),
        TensorSpec("o_proj", h, h, "matrix"),
        TensorSpec("post_attention_layernorm", h, 1, "norm"),
        TensorSpec("gate_proj", f, h, "matrix"),
        TensorSpec("up_proj", f, h, "matrix"),
        TensorSpec("down_proj", h, f, "matrix"),
    )


def embedding_tensor(cfg: QwenConfig) -> TensorSpec:
    """The tied embedding/lm_head matrix, stored once."""
    return TensorSpec("embed_tokens(=lm_head)", cfg.vocab_rows,
                      cfg.hidden, "matrix")


def final_norm_tensor(cfg: QwenConfig) -> TensorSpec:
    return TensorSpec("final_norm", cfg.hidden, 1, "norm")


def param_counts(cfg: QwenConfig) -> dict:
    """Exact parameter accounting from shapes."""
    layer = layer_tensors(cfg)
    per_layer = sum(t.params for t in layer)
    per_layer_matrix = sum(t.params for t in layer if t.kind == "matrix")
    emb = embedding_tensor(cfg).params
    total = emb + per_layer * cfg.layers + cfg.hidden
    return {
        "embedding": emb,
        "per_layer": per_layer,
        "per_layer_matrix": per_layer_matrix,
        "per_layer_small": per_layer - per_layer_matrix,
        "all_layers": per_layer * cfg.layers,
        "final_norm": cfg.hidden,
        "total": total,
        "non_embedding": total - emb,
    }


# ---------------------------------------------------------------- storage

@dataclass(frozen=True)
class QuantSpec:
    """Weight storage format. Default is the repo decision
    (docs/original/PIPELINE-JOB.md): FP4 E2M1, one scale per group of
    32 weights along the input (column) dimension of each row, FP8
    (1-byte) scale. That is 0.5 + 1/32 = 0.53125 bytes/weight before
    row-padding, matching the ~0.53 B/weight used in the datacentre
    token-cost model. Norms/biases stay FP16 (2 bytes)."""

    weight_bits: int = 4
    group_size: int = 32
    scale_bytes: int = 1
    small_tensor_bytes: int = 2   # FP16 norms/biases

    def __post_init__(self):
        _check_int("weight_bits", self.weight_bits, 1, 32)
        _check_int("group_size", self.group_size, 1, 1 << 20)
        _check_int("scale_bytes", self.scale_bytes, 0, 8)
        _check_int("small_tensor_bytes", self.small_tensor_bytes, 1, 8)
        if self.weight_bits not in (4, 8, 16):
            raise ValueError("weight_bits must be 4, 8 or 16 in this model")

    @property
    def bytes_per_weight_ideal(self) -> float:
        """Ignoring row padding: packed weights + amortised scales."""
        return self.weight_bits / 8.0 + self.scale_bytes / self.group_size


FP4_G32 = QuantSpec()
FP4_G16 = QuantSpec(group_size=16)
FP4_G64 = QuantSpec(group_size=64)
FP8_WEIGHTS = QuantSpec(weight_bits=8, scale_bytes=0)


def tensor_bytes(t: TensorSpec, q: QuantSpec = FP4_G32) -> dict:
    """Exact stored bytes for one tensor under format ``q``.

    Matrices pack per row: ceil(cols * bits / 8) weight bytes and
    ceil(cols / group_size) scales per row. For both Qwen shapes every
    column count (896/1536/4864/8960) is a multiple of 32, so there is
    no padding waste at group 32; the ceil terms keep the accounting
    honest for other group sizes."""
    if t.kind != "matrix":
        return {"weight_bytes": t.params * q.small_tensor_bytes,
                "scale_bytes": 0,
                "total": t.params * q.small_tensor_bytes}
    per_row_w = -(-t.cols * q.weight_bits // 8)
    per_row_s = -(-t.cols // q.group_size) * q.scale_bytes
    return {"weight_bytes": per_row_w * t.rows,
            "scale_bytes": per_row_s * t.rows,
            "total": (per_row_w + per_row_s) * t.rows}


def storage_bytes(cfg: QwenConfig, q: QuantSpec = FP4_G32,
                  truncate_spare_rows: bool = False) -> dict:
    """Whole-model stored bytes, broken down.

    ``truncate_spare_rows`` drops the 271 padding embedding rows from
    storage (they are never read for a valid token id and must be
    masked at sampling anyway); default keeps checkpoint fidelity."""
    emb = embedding_tensor(cfg)
    if truncate_spare_rows:
        emb = TensorSpec(emb.name, cfg.tokenizer_len, cfg.hidden, "matrix")
    layer = [tensor_bytes(t, q) for t in layer_tensors(cfg)]
    per_layer = {k: sum(d[k] for d in layer)
                 for k in ("weight_bytes", "scale_bytes", "total")}
    emb_b = tensor_bytes(emb, q)
    final_b = tensor_bytes(final_norm_tensor(cfg), q)
    total = emb_b["total"] + per_layer["total"] * cfg.layers + final_b["total"]
    params = param_counts(cfg)["total"]
    return {
        "embedding": emb_b,
        "per_layer": per_layer,
        "all_layers_total": per_layer["total"] * cfg.layers,
        "final_norm": final_b,
        "total": total,
        "params": params,
        "effective_bytes_per_param": total / params,
        "spare_row_bytes": tensor_bytes(
            TensorSpec("spare", cfg.spare_rows, cfg.hidden, "matrix"),
            q)["total"],
    }


# ------------------------------------------------------- per-token work

def matrix_macs_per_token(cfg: QwenConfig,
                          lm_head_rows: int | None = None) -> dict:
    """GEMV/GEMM MACs per token, excluding attention score/value MACs.

    ``lm_head_rows`` defaults to all vocab rows (hardware may compute
    the padded rows for alignment); pass ``cfg.tokenizer_len`` for the
    useful-rows figure. The difference is 271/151936 = 0.18%."""
    rows = cfg.vocab_rows if lm_head_rows is None else _check_int(
        "lm_head_rows", lm_head_rows, 1, cfg.vocab_rows)
    per_layer = {t.name: t.macs_per_token for t in layer_tensors(cfg)
                 if t.kind == "matrix"}
    layer_total = sum(per_layer.values())
    return {
        "per_layer_ops": per_layer,
        "per_layer": layer_total,
        "all_layers": layer_total * cfg.layers,
        "lm_head": rows * cfg.hidden,
        "total": layer_total * cfg.layers + rows * cfg.hidden,
    }


def attention_macs_decode(cfg: QwenConfig, context: int) -> int:
    """QK^T + attn*V MACs for one decode token attending to ``context``
    positions (including itself). Per layer: q_heads*context*head_dim
    for scores and the same again for the value mix, i.e.
    2*hidden*context; GQA shrinks KV bytes, not score MACs."""
    _check_int("context", context, 1, cfg.max_positions)
    return 2 * cfg.layers * cfg.hidden * context


def attention_macs_prefill(cfg: QwenConfig, prompt: int,
                           prior_context: int = 0) -> int:
    """Causal attention MACs for a prefill chunk of ``prompt`` tokens
    after ``prior_context`` cached positions. Attended pairs are
    prompt*prior_context + prompt*(prompt+1)/2."""
    _check_int("prompt", prompt, 1, cfg.max_positions)
    _check_int("prior_context", prior_context, 0, cfg.max_positions)
    if prompt + prior_context > cfg.max_positions:
        raise ValueError("prompt + prior_context exceeds max_positions")
    pairs = prompt * prior_context + prompt * (prompt + 1) // 2
    return 2 * cfg.layers * cfg.hidden * pairs


def non_mac_ops_decode(cfg: QwenConfig, context: int) -> dict:
    """Elementwise/reduction element counts per decode token. These are
    op counts, not cycles: how many cycles they take depends on the
    vector/reduction width, which performance.py states as an
    assumption."""
    _check_int("context", context, 1, cfg.max_positions)
    h, f, kv = cfg.hidden, cfg.intermediate, cfg.kv_dim
    per_layer = {
        "rmsnorm_elements": 2 * h,          # input + post-attention
        "rope_pairs": (h + kv) // 2,        # q and k rotations
        "softmax_elements": cfg.q_heads * context,
        "silu_mul_elements": f,             # SiLU(gate) * up
        "residual_adds": 2 * h,
        "bias_adds": h + 2 * kv,            # q, k, v biases
    }
    total = {k: v * cfg.layers for k, v in per_layer.items()}
    total["final_rmsnorm_elements"] = h
    total["total_elements"] = sum(total.values())
    return {"per_layer": per_layer, "all_layers": total}


# ---------------------------------------------------------------- KV cache

def kv_bytes_per_position(cfg: QwenConfig, elem_bytes: int = 1,
                          scale_bytes_per_head: int = 1) -> int:
    """KV bytes for one position, all layers.

    Data: 2 (K and V) * kv_dim * elem_bytes per layer. With FP8 KV and
    per-head scales (repo decision) each head of K and V carries one
    scale byte per position: 2 * kv_heads * scale_bytes_per_head.
    Pass ``scale_bytes_per_head=0`` for the data-only figure that the
    older repo tables used (~25 MB / ~59 MB at 4k FP8)."""
    _check_int("elem_bytes", elem_bytes, 1, 8)
    _check_int("scale_bytes_per_head", scale_bytes_per_head, 0, 8)
    per_layer = (2 * cfg.kv_dim * elem_bytes
                 + 2 * cfg.kv_heads * scale_bytes_per_head)
    return per_layer * cfg.layers


def kv_bytes(cfg: QwenConfig, context: int, elem_bytes: int = 1,
             scale_bytes_per_head: int = 1) -> int:
    _check_int("context", context, 0, cfg.max_positions)
    return kv_bytes_per_position(cfg, elem_bytes,
                                 scale_bytes_per_head) * context


def max_context_for_kv_budget(cfg: QwenConfig, budget_bytes: int,
                              elem_bytes: int = 1,
                              scale_bytes_per_head: int = 1) -> int:
    """Largest context whose KV cache fits ``budget_bytes`` (capped at
    the model's max_positions)."""
    _check_int("budget_bytes", budget_bytes, 0, 1 << 62)
    per = kv_bytes_per_position(cfg, elem_bytes, scale_bytes_per_head)
    return min(cfg.max_positions, budget_bytes // per)


# ------------------------------------------------- tokenizer / host protocol

def validate_token_id(token_id, cfg: QwenConfig = QWEN25_0_5B) -> int:
    """Host-protocol bound for one token id (PROMPT/DECODE stop tokens
    in, TOKEN out). Valid ids are exactly ``[0, tokenizer_len)``; ids
    in the padding rows ``[tokenizer_len, vocab_rows)`` name embedding
    rows the tokenizer never produces and are rejected distinctly."""
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise TypeError(
            f"token id must be an int, got {type(token_id).__name__}")
    if token_id < 0:
        raise ValueError(f"token id {token_id} is negative")
    if token_id >= cfg.vocab_rows:
        raise ValueError(
            f"token id {token_id} >= vocab_rows {cfg.vocab_rows}")
    if token_id >= cfg.tokenizer_len:
        raise ValueError(
            f"token id {token_id} is in the {cfg.spare_rows} padding "
            f"embedding rows [{cfg.tokenizer_len}, {cfg.vocab_rows}); "
            "the tokenizer never produces it")
    return token_id


def validate_prompt(token_ids, cfg: QwenConfig = QWEN25_0_5B,
                    max_context: int | None = None) -> tuple[int, ...]:
    """Validate a PROMPT payload: non-empty, every id in bounds, and
    the prompt fits the session context (default max_positions)."""
    ids = tuple(token_ids)
    if not ids:
        raise ValueError("prompt must contain at least one token")
    limit = cfg.max_positions if max_context is None else _check_int(
        "max_context", max_context, 1, cfg.max_positions)
    if len(ids) > limit:
        raise ValueError(
            f"prompt of {len(ids)} tokens exceeds context limit {limit}")
    for t in ids:
        validate_token_id(t, cfg)
    return ids


def validate_session(prompt_len: int, max_new_tokens: int,
                     cfg: QwenConfig = QWEN25_0_5B,
                     max_context: int | None = None) -> int:
    """Prompt + generated tokens must fit the context; returns the
    total positions the KV cache must hold."""
    _check_int("prompt_len", prompt_len, 1, cfg.max_positions)
    _check_int("max_new_tokens", max_new_tokens, 0, cfg.max_positions)
    limit = cfg.max_positions if max_context is None else _check_int(
        "max_context", max_context, 1, cfg.max_positions)
    total = prompt_len + max_new_tokens
    if total > limit:
        raise ValueError(
            f"prompt {prompt_len} + decode {max_new_tokens} = {total} "
            f"exceeds context limit {limit}")
    return total


def argmax_masked(logits, cfg: QwenConfig = QWEN25_0_5B) -> int:
    """Greedy sampling bound: argmax over producible ids only.

    ``logits`` may be the full vocab_rows vector (padding rows are
    masked out, however large) or already truncated to tokenizer_len.
    Ties resolve to the lowest id, deterministically."""
    vals = list(logits)
    if len(vals) not in (cfg.tokenizer_len, cfg.vocab_rows):
        raise ValueError(
            f"logits length {len(vals)} is neither tokenizer_len "
            f"{cfg.tokenizer_len} nor vocab_rows {cfg.vocab_rows}")
    best_id, best = 0, None
    for i in range(cfg.tokenizer_len):
        v = vals[i]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"logit {i} is not a number")
        if math.isnan(v):
            raise ValueError(f"logit {i} is NaN")
        if best is None or v > best:
            best_id, best = i, v
    return best_id


def prompt_frame_bytes(n_tokens: int, id_bytes: int = 4,
                       header_bytes: int = 16) -> int:
    """Proposal-level PROMPT frame size (HOST-INTERFACE.md does not yet
    fix field widths): header + n token ids. Ids need 18 bits
    (151,665 < 2^18); uint32 is the simple host choice, packed 18-bit
    would be id_bytes=2.25-equivalent and is not modelled here."""
    _check_int("n_tokens", n_tokens, 0, 10_000_000)
    _check_int("id_bytes", id_bytes, 1, 8)
    _check_int("header_bytes", header_bytes, 0, 4096)
    if (1 << (8 * id_bytes)) <= TOKENIZER_LEN:
        raise ValueError(
            f"id_bytes={id_bytes} cannot represent ids up to "
            f"{TOKENIZER_LEN - 1}")
    return header_bytes + n_tokens * id_bytes


def shape_table_markdown() -> str:
    lines = [
        "| | " + " | ".join(m.name for m in MODELS) + " |",
        "|---|---:|---:|",
    ]
    rows = [
        ("hidden / intermediate", lambda c: f"{c.hidden} / {c.intermediate}"),
        ("layers", lambda c: str(c.layers)),
        ("q heads / kv heads / head_dim",
         lambda c: f"{c.q_heads} / {c.kv_heads} / {c.head_dim}"),
        ("kv_dim (K width per layer)", lambda c: str(c.kv_dim)),
        ("vocab rows / tokenizer ids / spare",
         lambda c: f"{c.vocab_rows:,} / {c.tokenizer_len:,} / {c.spare_rows}"),
        ("max positions / rope_theta / rms_eps",
         lambda c: f"{c.max_positions:,} / {c.rope_theta:g} / {c.rms_norm_eps:g}"),
        ("embedding params", lambda c: f"{param_counts(c)['embedding']:,}"),
        ("params per layer", lambda c: f"{param_counts(c)['per_layer']:,}"),
        ("total params (exact)", lambda c: f"{param_counts(c)['total']:,}"),
        ("FP4 g32 stored bytes",
         lambda c: f"{storage_bytes(c)['total']:,}"),
        ("effective bytes/param",
         lambda c: f"{storage_bytes(c)['effective_bytes_per_param']:.4f}"),
        ("KV bytes/position FP8+scales",
         lambda c: f"{kv_bytes_per_position(c):,}"),
        ("KV bytes at 4096 FP8+scales",
         lambda c: f"{kv_bytes(c, 4096):,}"),
        ("matrix MACs/token incl lm_head",
         lambda c: f"{matrix_macs_per_token(c)['total']:,}"),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(c) for c in MODELS) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(shape_table_markdown(), end="")
