"""
Monkey-patch torch.nn.functional.scaled_dot_product_attention to use the
Triton fused flash attention kernel on Intel XPU.

Usage:
    from ringX_attn.sdpa_patch import patch, unpatch
    patch()   # before loading any model
    # ... load & run model as usual ...
    unpatch() # optional restore

Works with any HF model using attn_implementation="sdpa" and with vLLM.
Falls back to the original SDPA when the fused kernel can't handle the call
(wrong dtype, decode step, unsupported head_dim, etc.).

Compatible with torch.compile and activation checkpointing via
torch.library.custom_op (no graph breaks, proper FakeTensor handling).
"""

import torch
import torch.nn.functional as F

from .fused_attention import (
    _attention as _attention_fn,
    attention_backward as _attention_backward,
)

_SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16})
_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256})
_SEQ_MULTIPLE = 128

_original_sdpa = F.scaled_dot_product_attention
_patched = False


# ---------------------------------------------------------------------------
# Custom op: opaque to dynamo, with FakeTensor support and autograd
# ---------------------------------------------------------------------------

@torch.library.custom_op("triton_flash_attn::fused_attn", mutates_args=())
def _fused_attn_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    o, M = _attention_fn.apply(q, k, v, causal, sm_scale)
    return o, M


@_fused_attn_op.register_fake
def _fused_attn_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    o = torch.empty_like(q)
    M = torch.empty(
        (q.shape[0], q.shape[1], q.shape[2]),
        device=q.device,
        dtype=torch.float32,
    )
    return o, M


@torch.library.custom_op("triton_flash_attn::fused_attn_bwd", mutates_args=())
def _fused_attn_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    M: torch.Tensor,
    grad_o: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dq, dk, dv = _attention_backward(q, k, v, o, M, grad_o, causal, sm_scale)
    return dq, dk, dv


@_fused_attn_bwd_op.register_fake
def _fused_attn_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    M: torch.Tensor,
    grad_o: torch.Tensor,
    causal: bool,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return q.new_empty(q.shape), k.new_empty(k.shape), v.new_empty(v.shape)


def _fused_attn_backward(ctx, grad_o, grad_M):
    q, k, v, o, M = ctx.saved_tensors
    causal = ctx.causal
    sm_scale = ctx.sm_scale
    dq, dk, dv = _fused_attn_bwd_op(q, k, v, o, M, grad_o, causal, sm_scale)
    return dq, dk, dv, None, None


def _fused_attn_setup_context(ctx, inputs, output):
    q, k, v, causal, sm_scale = inputs
    o, M = output
    ctx.save_for_backward(q, k, v, o, M)
    ctx.causal = causal
    ctx.sm_scale = sm_scale


_fused_attn_op.register_autograd(
    _fused_attn_backward,
    setup_context=_fused_attn_setup_context,
)


# ---------------------------------------------------------------------------
# SDPA replacement
# ---------------------------------------------------------------------------

def _is_eligible(query, key, value, attn_mask, is_causal):
    if query.device.type != "xpu":
        return False
    if query.dtype not in _SUPPORTED_DTYPES:
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        return False
    head_dim = query.shape[-1]
    if head_dim not in _SUPPORTED_HEAD_DIMS:
        return False
    h_q = query.shape[1]
    h_kv = key.shape[1]
    if h_q % h_kv != 0:
        return False
    seq_q = query.shape[2]
    seq_k = key.shape[2]
    if seq_q != seq_k:
        return False
    if attn_mask is not None and not is_causal:
        return False
    needs_padding = seq_q % _SEQ_MULTIPLE != 0
    if needs_padding and not is_causal:
        return False
    return True


def _pad_to_multiple(t, multiple, dim):
    size = t.shape[dim]
    remainder = size % multiple
    if remainder == 0:
        return t, size
    pad_size = multiple - remainder
    pad_spec = [0] * (2 * (t.ndim - dim - 1)) + [0, pad_size]
    return F.pad(t, pad_spec), size


def _triton_sdpa(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, scale=None, enable_gqa=False):
    if not _is_eligible(query, key, value, attn_mask, is_causal):
        return _original_sdpa(query, key, value, attn_mask=attn_mask,
                              dropout_p=dropout_p, is_causal=is_causal,
                              scale=scale, enable_gqa=enable_gqa)

    query, orig_seq = _pad_to_multiple(query, _SEQ_MULTIPLE, dim=2)
    key, _ = _pad_to_multiple(key, _SEQ_MULTIPLE, dim=2)
    value, _ = _pad_to_multiple(value, _SEQ_MULTIPLE, dim=2)

    sm_scale = scale if scale is not None else query.shape[-1] ** (-0.5)

    out, _lse = _fused_attn_op(query, key, value, is_causal, sm_scale)

    if out.shape[2] != orig_seq:
        out = out[:, :, :orig_seq, :]

    return out


def patch():
    global _patched
    if _patched:
        return
    F.scaled_dot_product_attention = _triton_sdpa
    _patched = True
    print("[ringX_attn.sdpa_patch] SDPA patched with Triton fused kernel",
          flush=True)


def unpatch():
    global _patched
    if not _patched:
        return
    F.scaled_dot_product_attention = _original_sdpa
    _patched = False
