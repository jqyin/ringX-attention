"""
Fused Attention — reusable component for ringX-attention
=========================================================

Derived from bench_fused_attention.py (which itself is based on the Triton
implementation of Flash Attention v2 from Tri Dao:
https://tridao.me/publications/flash2/flash2.pdf).

This is the lean, production-ready component for use within the ringX-attention
repo. All benchmarking, plotting, and test scaffolding has been removed.

Usage:
    from ringX_attn.fused_attention import attention, HAS_FLASH
    o, M = attention(q, k, v, causal, sm_scale)
    # o: attention output, shape (batch, heads, seqlen, head_dim)
    # M: log-sum-exp (LSE), shape (batch, heads, seqlen) — needed by ring attention

Key difference from original bench_fused_attention.py:
  - _attention.forward() returns (o, M) instead of just o
    so that LSE is available to the ring attention algorithm.

Hardware fallback priority:
  1. FlashAttention (if available, HAS_FLASH=True)
  2. This Triton kernel (confirmed working on Aurora / Intel GPU Max 1550)

Tensor layout: (batch, heads, seqlen, head_dim)
  NOTE: ringX_attn uses (batch, seqlen, heads, head_dim) — transpose at call site.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# ---------------------------------------------------------------------------
# FlashAttention availability check
# ---------------------------------------------------------------------------
try:
    from flash_attn.flash_attn_interface import (
        flash_attn_qkvpacked_func as flash_attn_func,
    )
    HAS_FLASH = True
except BaseException:
    HAS_FLASH = False

# ---------------------------------------------------------------------------
# Hardware detection helpers  — must be kept for correct XPU fallthrough
# ---------------------------------------------------------------------------

def is_hip():
    return triton.runtime.driver.active.get_current_target().backend == "hip"


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_host_descriptor():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def is_blackwell():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 10


def is_hopper():
    return is_cuda() and torch.cuda.get_device_capability()[0] == 9


SUPPORTED_DTYPES = frozenset({torch.float16, torch.bfloat16})
SUPPORTED_HEAD_DIMS = frozenset({16, 32, 64, 128, 256})
REQUIRED_SEQUENCE_MULTIPLE = 128
EXPECTED_LSE_DTYPE = torch.float32
ACTIVE_TRITON_BACKEND = triton.runtime.driver.active.get_current_target().backend
ACTIVE_TORCH_DEVICE_TYPE = DEVICE.type


def _supported_dtype_names() -> str:
    return ", ".join(sorted(str(dtype).replace("torch.", "") for dtype in SUPPORTED_DTYPES))


def _device_error(q: torch.Tensor, *others: torch.Tensor) -> Optional[str]:
    for tensor in others:
        if q.device != tensor.device:
            return "fused backend requires all attention tensors to be on the same device."
    if q.device.type != ACTIVE_TORCH_DEVICE_TYPE:
        return (
            "fused backend requires tensors on the active Triton device type "
            f"'{ACTIVE_TORCH_DEVICE_TYPE}' (current Triton backend: {ACTIVE_TRITON_BACKEND})."
        )
    return None


def _qkv_support_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    dropout_p: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes=None,
) -> Optional[str]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        return "fused backend expects q, k, and v to be 4D tensors with shape (batch, seqlen, heads, head_dim)."
    device_error = _device_error(q, k, v)
    if device_error is not None:
        return device_error
    if q.dtype != k.dtype or q.dtype != v.dtype:
        return "fused backend requires q, k, and v to share the same dtype."
    if q.dtype not in SUPPORTED_DTYPES:
        return f"fused backend currently supports {_supported_dtype_names()} tensors only."
    if dropout_p != 0:
        return "fused backend currently supports dropout_p=0 only."
    if alibi_slopes is not None:
        return "fused backend does not support alibi_slopes."
    if window_size != (-1, -1):
        return "fused backend does not support local window attention."
    if q.shape[:3] != k.shape[:3] or q.shape[:3] != v.shape[:3]:
        return "fused backend requires q, k, and v to share the same batch, sequence, and head dimensions."
    if q.shape[-1] != k.shape[-1] or q.shape[-1] != v.shape[-1]:
        return "fused backend requires q, k, and v to share the same head dimension."
    if q.shape[-1] not in SUPPORTED_HEAD_DIMS:
        return f"fused backend requires head_dim in {sorted(SUPPORTED_HEAD_DIMS)}."
    if q.shape[1] % REQUIRED_SEQUENCE_MULTIPLE != 0:
        return (
            "fused backend currently requires sequence length to be a multiple of "
            f"{REQUIRED_SEQUENCE_MULTIPLE}."
        )
    return None


def forward_support_error(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes=None,
) -> Optional[str]:
    """Validate a ringX backend forward attention call before dispatching Triton.

    This integration hook expects tensors in ringX's local-attention layout
    ``(batch, seqlen, heads, head_dim)``. The actual Triton kernel entry point
    still consumes ``(batch, heads, seqlen, head_dim)`` after the caller
    permutes the tensors.
    """
    return _qkv_support_error(
        q,
        k,
        v,
        dropout_p=dropout_p,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
    )


def backward_support_error(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dropout_p: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    alibi_slopes=None,
) -> Optional[str]:
    """Validate a ringX backend backward attention call before Triton dispatch."""
    qkv_error = _qkv_support_error(
        q,
        k,
        v,
        dropout_p=dropout_p,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
    )
    if qkv_error is not None:
        return qkv_error
    if dout.ndim != 4 or out.ndim != 4:
        return "fused backend expects dout and out to be 4D tensors with shape (batch, seqlen, heads, head_dim)."
    device_error = _device_error(q, dout, out, softmax_lse)
    if device_error is not None:
        return device_error
    if dout.shape != q.shape:
        return "fused backend requires dout to have the same shape as q."
    if out.shape != q.shape:
        return "fused backend requires out to have the same shape as q."
    if dout.dtype != q.dtype or out.dtype != q.dtype:
        return "fused backend requires dout and out to share q's dtype."
    expected_lse_shape = (q.shape[0], q.shape[2], q.shape[1])
    if softmax_lse.ndim != 3 or softmax_lse.shape != expected_lse_shape:
        return (
            "fused backend requires softmax_lse to have shape "
            f"{expected_lse_shape}."
        )
    if softmax_lse.dtype != EXPECTED_LSE_DTYPE:
        return (
            "fused backend requires softmax_lse to use dtype "
            f"{EXPECTED_LSE_DTYPE}."
        )
    return None


def support_error(*args, **kwargs) -> Optional[str]:
    """Backward-compatible alias for the fused forward support contract."""
    return forward_support_error(*args, **kwargs)


def supports_attention_call(*args, **kwargs) -> bool:
    return forward_support_error(*args, **kwargs) is None


def supports_backward_call(*args, **kwargs) -> bool:
    return backward_support_error(*args, **kwargs) is None


@dataclass(frozen=True)
class FusedAttentionAPI:
    """Public API bundle for the Triton fused backend.

    Keeping the contract behind a single exported object lets callers depend on
    one stable surface instead of probing individual functions and constants.
    """

    supported_dtypes: frozenset = SUPPORTED_DTYPES
    supported_head_dims: frozenset = SUPPORTED_HEAD_DIMS
    required_sequence_multiple: int = REQUIRED_SEQUENCE_MULTIPLE
    expected_lse_dtype: torch.dtype = EXPECTED_LSE_DTYPE
    active_triton_backend: str = ACTIVE_TRITON_BACKEND
    active_torch_device_type: str = ACTIVE_TORCH_DEVICE_TYPE

    def forward_support_error(self, *args, **kwargs) -> Optional[str]:
        return forward_support_error(*args, **kwargs)

    def backward_support_error(self, *args, **kwargs) -> Optional[str]:
        return backward_support_error(*args, **kwargs)

    def supports_attention_call(self, *args, **kwargs) -> bool:
        return supports_attention_call(*args, **kwargs)

    def supports_backward_call(self, *args, **kwargs) -> bool:
        return supports_backward_call(*args, **kwargs)

    def forward(self, *args, **kwargs):
        return attention(*args, **kwargs)

    def backward(self, *args, **kwargs):
        return attention_backward(*args, **kwargs)


FUSED_BACKEND_API = FusedAttentionAPI()


def get_backend_api() -> FusedAttentionAPI:
    return FUSED_BACKEND_API


# ---------------------------------------------------------------------------
# Triton kernel — forward inner loop
# ---------------------------------------------------------------------------

@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q,
                    desc_k, desc_v,
                    offset_y, dtype: tl.constexpr, start_m, qk_scale,
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr,
                    N_CTX: tl.constexpr, warp_specialize: tl.constexpr, IS_HOPPER: tl.constexpr):
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
    else:
        lo, hi = 0, N_CTX
    offsetk_y = offset_y + lo
    if dtype == tl.float8e5:
        offsetv_y = offset_y * HEAD_DIM + lo
    else:
        offsetv_y = offset_y + lo
    for start_n in tl.range(lo, hi, BLOCK_N, warp_specialize=warp_specialize):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = desc_k.load([offsetk_y, 0]).T
        qk = tl.dot(q, k)
        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        alpha = tl.math.exp2(m_i - m_ij)
        l_ij = tl.sum(p, 1)
        if not IS_HOPPER and warp_specialize and BLOCK_M == 128 and HEAD_DIM == 128:
            BM: tl.constexpr = acc.shape[0]
            BN: tl.constexpr = acc.shape[1]
            acc0, acc1 = acc.reshape([BM, 2, BN // 2]).permute(0, 2, 1).split()
            acc0 = acc0 * alpha[:, None]
            acc1 = acc1 * alpha[:, None]
            acc = tl.join(acc0, acc1).permute(0, 2, 1).reshape([BM, BN])
        else:
            acc = acc * alpha[:, None]
        if dtype == tl.float8e5:
            v = desc_v.load([0, offsetv_y]).T
        else:
            v = desc_v.load([offsetv_y, 0])
        p = p.to(dtype)
        acc = tl.dot(p, v, acc)
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        offsetk_y += BLOCK_N
        offsetv_y += BLOCK_N
    return acc, l_i, m_i


# ---------------------------------------------------------------------------
# Triton autotuning configs (Config A) — required for kernel tile selection
# ---------------------------------------------------------------------------

def _host_descriptor_pre_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    HEAD_DIM = nargs["HEAD_DIM"]
    if not isinstance(nargs["desc_q"], TensorDescriptor):
        return
    nargs["desc_q"].block_shape = [BLOCK_M, HEAD_DIM]
    if nargs["FP8_OUTPUT"]:
        nargs["desc_v"].block_shape = [HEAD_DIM, BLOCK_N]
    else:
        nargs["desc_v"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_k"].block_shape = [BLOCK_N, HEAD_DIM]
    nargs["desc_o"].block_shape = [BLOCK_M, HEAD_DIM]


if is_hip():
    NUM_STAGES_OPTIONS = [1]
elif supports_host_descriptor():
    NUM_STAGES_OPTIONS = [2, 3, 4]
else:
    NUM_STAGES_OPTIONS = [2, 3, 4]

configs = [
    triton.Config({'BLOCK_M': BM, 'BLOCK_N': BN}, num_stages=s, num_warps=w,
                  pre_hook=_host_descriptor_pre_hook)
    for BM in [64, 128]
    for BN in [32, 64, 128]
    for s in NUM_STAGES_OPTIONS
    for w in [4, 8]
]


def keep(conf):
    BLOCK_M = conf.kwargs["BLOCK_M"]
    BLOCK_N = conf.kwargs["BLOCK_N"]
    return not (is_cuda() and torch.cuda.get_device_capability()[0] == 9
                and BLOCK_M * BLOCK_N < 128 * 128 and conf.num_warps == 8)


def prune_invalid_configs(configs, named_args, **kwargs):
    N_CTX = kwargs["N_CTX"]
    STAGE = kwargs["STAGE"]
    return [
        conf for conf in configs if conf.kwargs.get("BLOCK_M", 0) <= N_CTX and (
            conf.kwargs.get("BLOCK_M", 0) >= conf.kwargs.get("BLOCK_N", 0) or STAGE == 1)
    ]


# ---------------------------------------------------------------------------
# Triton kernel — forward outer
# ---------------------------------------------------------------------------

@triton.jit
def _maybe_make_tensor_desc(desc_or_ptr, shape, strides, block_shape):
    if isinstance(desc_or_ptr, tl.tensor_descriptor):
        return desc_or_ptr
    else:
        return tl.make_tensor_descriptor(desc_or_ptr, shape, strides, block_shape)


@triton.autotune(configs=list(filter(keep, configs)),
                 key=["N_CTX", "HEAD_DIM", "FP8_OUTPUT", "USE_BF16", "warp_specialize"],
                 prune_configs_by={'early_config_prune': prune_invalid_configs})
@triton.jit
def _attn_fwd(sm_scale, M,
              Z, H, H_KV, desc_q, desc_k, desc_v, desc_o, N_CTX,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              FP8_OUTPUT: tl.constexpr,
              USE_BF16: tl.constexpr,
              STAGE: tl.constexpr,
              warp_specialize: tl.constexpr,
              IS_HOPPER: tl.constexpr,
              ):
    dtype = tl.float8e5 if FP8_OUTPUT else (tl.bfloat16 if USE_BF16 else tl.float16)
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    y_dim = Z * H * N_CTX
    y_dim_kv = Z * H_KV * N_CTX
    desc_q = _maybe_make_tensor_desc(desc_q, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_M, HEAD_DIM])
    if FP8_OUTPUT:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[HEAD_DIM, y_dim_kv], strides=[N_CTX, 1],
                                         block_shape=[HEAD_DIM, BLOCK_N])
    else:
        desc_v = _maybe_make_tensor_desc(desc_v, shape=[y_dim_kv, HEAD_DIM], strides=[HEAD_DIM, 1],
                                         block_shape=[BLOCK_N, HEAD_DIM])
    desc_k = _maybe_make_tensor_desc(desc_k, shape=[y_dim_kv, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_N, HEAD_DIM])
    desc_o = _maybe_make_tensor_desc(desc_o, shape=[y_dim, HEAD_DIM], strides=[HEAD_DIM, 1],
                                     block_shape=[BLOCK_M, HEAD_DIM])

    offset_y = off_z * (N_CTX * H) + off_h * N_CTX
    off_h_kv = off_h // (H // H_KV)
    offset_kv_y = off_z * (N_CTX * H_KV) + off_h_kv * N_CTX
    qo_offset_y = offset_y + start_m * BLOCK_M
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale
    qk_scale *= 1.44269504  # 1/log(2)
    q = desc_q.load([qo_offset_y, 0])
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q,
                                        desc_k, desc_v,
                                        offset_kv_y, dtype, start_m, qk_scale,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        4 - STAGE, offs_m, offs_n, N_CTX,
                                        warp_specialize, IS_HOPPER)
    if STAGE & 2:
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q,
                                        desc_k, desc_v,
                                        offset_kv_y, dtype, start_m, qk_scale,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        2, offs_m, offs_n, N_CTX,
                                        warp_specialize, IS_HOPPER)
    # epilogue — store M (LSE) for backward and for ring attention
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * N_CTX + offs_m
    tl.store(m_ptrs, m_i)
    desc_o.store([qo_offset_y, 0], acc.to(dtype))


# ---------------------------------------------------------------------------
# Triton kernel — backward
# ---------------------------------------------------------------------------

@triton.jit
def _attn_bwd_preprocess(O, DO,
                         Delta,
                         Z, H, N_CTX,
                         BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    off_n = tl.arange(0, HEAD_DIM)
    o = tl.load(O + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :])
    do = tl.load(DO + off_hz * HEAD_DIM * N_CTX + off_m[:, None] * HEAD_DIM + off_n[None, :]).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_hz * N_CTX + off_m, delta)


@triton.jit
def _attn_bwd_dkdv(dk, dv,
                   Q, k, v, sm_scale,
                   DO,
                   M, D,
                   stride_tok, stride_d,
                   H, N_CTX, BLOCK_M1: tl.constexpr,
                   BLOCK_N1: tl.constexpr,
                   HEAD_DIM: tl.constexpr,
                   MATMUL_BF16: tl.constexpr,
                   start_n, start_m, num_steps,
                   MASK: tl.constexpr):
    offs_m = start_m + tl.arange(0, BLOCK_M1)
    offs_n = start_n + tl.arange(0, BLOCK_N1)
    offs_k = tl.arange(0, HEAD_DIM)
    qT_ptrs = Q + offs_m[None, :] * stride_tok + offs_k[:, None] * stride_d
    do_ptrs = DO + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.static_assert(BLOCK_N1 % BLOCK_M1 == 0)
    matmul_dtype = tl.bfloat16 if MATMUL_BF16 else tl.float16
    curr_m = start_m
    step_m = BLOCK_M1
    for blk_idx in range(num_steps):
        qT = tl.load(qT_ptrs)
        offs_m = curr_m + tl.arange(0, BLOCK_M1)
        m = tl.load(M + offs_m)
        qkT = tl.dot(k, qT)
        pT = tl.math.exp2(qkT - m[None, :])
        if MASK:
            mask = (offs_m[None, :] >= offs_n[:, None])
            pT = tl.where(mask, pT, 0.0)
        do = tl.load(do_ptrs)
        ppT = pT
        ppT = ppT.to(matmul_dtype)
        dv += tl.dot(ppT, do)
        Di = tl.load(D + offs_m)
        dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
        dsT = pT * (dpT - Di[None, :])
        dsT = dsT.to(matmul_dtype)
        dk += tl.dot(dsT, tl.trans(qT))
        curr_m += step_m
        qT_ptrs += step_m * stride_tok
        do_ptrs += step_m * stride_tok
    return dk, dv


@triton.jit
def _attn_bwd_dq(dq, q, K, V,
                 do, m, D,
                 stride_tok, stride_d,
                 H, N_CTX,
                 BLOCK_M2: tl.constexpr,
                 BLOCK_N2: tl.constexpr,
                 HEAD_DIM: tl.constexpr,
                 MATMUL_BF16: tl.constexpr,
                 start_m, start_n, num_steps,
                 MASK: tl.constexpr):
    offs_m = start_m + tl.arange(0, BLOCK_M2)
    offs_n = start_n + tl.arange(0, BLOCK_N2)
    offs_k = tl.arange(0, HEAD_DIM)
    kT_ptrs = K + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    vT_ptrs = V + offs_n[None, :] * stride_tok + offs_k[:, None] * stride_d
    Di = tl.load(D + offs_m)
    tl.static_assert(BLOCK_M2 % BLOCK_N2 == 0)
    matmul_dtype = tl.bfloat16 if MATMUL_BF16 else tl.float16
    curr_n = start_n
    step_n = BLOCK_N2
    for blk_idx in range(num_steps):
        kT = tl.load(kT_ptrs)
        vT = tl.load(vT_ptrs)
        qk = tl.dot(q, kT)
        p = tl.math.exp2(qk - m)
        if MASK:
            offs_n = curr_n + tl.arange(0, BLOCK_N2)
            mask = (offs_m[:, None] >= offs_n[None, :])
            p = tl.where(mask, p, 0.0)
        dp = tl.dot(do, vT).to(tl.float32)
        ds = p * (dp - Di[:, None])
        ds = ds.to(matmul_dtype)
        dq += tl.dot(ds, tl.trans(kT))
        curr_n += step_n
        kT_ptrs += step_n * stride_tok
        vT_ptrs += step_n * stride_tok
    return dq


@triton.jit
def _attn_bwd_dk_dv_kernel(Q, K, V, sm_scale,
                           DO, DK, DV,
                           M, D,
                           stride_q_z, stride_q_h, stride_tok, stride_d,
                           stride_kv_z, stride_kv_h,
                           H_Q, H_KV, N_CTX,
                           BLOCK_M1: tl.constexpr,
                           BLOCK_N1: tl.constexpr,
                           BLK_SLICE_FACTOR: tl.constexpr,
                           HEAD_DIM: tl.constexpr,
                           MATMUL_BF16: tl.constexpr,
                           CAUSAL: tl.constexpr,
                           NUM_GROUPS: tl.constexpr):
    pid = tl.program_id(0)
    bhid_kv = tl.program_id(2)
    off_h_kv = bhid_kv % H_KV
    off_z = bhid_kv // H_KV

    adj_kv = (stride_kv_h * off_h_kv + stride_kv_z * off_z).to(tl.int64)

    offs_k = tl.arange(0, HEAD_DIM)
    start_n = pid * BLOCK_N1
    offs_n = start_n + tl.arange(0, BLOCK_N1)

    dv = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N1, HEAD_DIM], dtype=tl.float32)

    k = tl.load(K + adj_kv + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)
    v = tl.load(V + adj_kv + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d)

    MASK_BLOCK_M1: tl.constexpr = BLOCK_M1 // BLK_SLICE_FACTOR

    for g in range(NUM_GROUPS):
        off_h_q = off_h_kv * NUM_GROUPS + g
        adj_q = (stride_q_h * off_h_q + stride_q_z * off_z).to(tl.int64)
        off_chz_q = ((off_z * H_Q + off_h_q) * N_CTX).to(tl.int64)

        start_m = 0
        if CAUSAL:
            start_m = start_n
            num_steps = BLOCK_N1 // MASK_BLOCK_M1
            dk, dv = _attn_bwd_dkdv(dk, dv,
                                     Q + adj_q, k, v, sm_scale,
                                     DO + adj_q,
                                     M + off_chz_q, D + off_chz_q,
                                     stride_tok, stride_d,
                                     H_Q, N_CTX,
                                     MASK_BLOCK_M1, BLOCK_N1, HEAD_DIM,
                                     MATMUL_BF16,
                                     start_n, start_m, num_steps,
                                     MASK=True)
            start_m += num_steps * MASK_BLOCK_M1

        num_steps = (N_CTX - start_m) // BLOCK_M1
        dk, dv = _attn_bwd_dkdv(dk, dv,
                                 Q + adj_q, k, v, sm_scale,
                                 DO + adj_q,
                                 M + off_chz_q, D + off_chz_q,
                                 stride_tok, stride_d,
                                 H_Q, N_CTX,
                                 BLOCK_M1, BLOCK_N1, HEAD_DIM,
                                 MATMUL_BF16,
                                 start_n, start_m, num_steps,
                                 MASK=False)

    dv_ptrs = DV + adj_kv + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dv_ptrs, dv)

    dk *= sm_scale
    dk_ptrs = DK + adj_kv + offs_n[:, None] * stride_tok + offs_k[None, :] * stride_d
    tl.store(dk_ptrs, dk)


@triton.jit
def _attn_bwd_dq_kernel(Q, K, V,
                        DO, DQ,
                        M, D,
                        stride_q_z, stride_q_h, stride_tok, stride_d,
                        stride_kv_z, stride_kv_h,
                        H_Q, H_KV, N_CTX,
                        BLOCK_M2: tl.constexpr,
                        BLOCK_N2: tl.constexpr,
                        BLK_SLICE_FACTOR: tl.constexpr,
                        HEAD_DIM: tl.constexpr,
                        MATMUL_BF16: tl.constexpr,
                        CAUSAL: tl.constexpr):
    LN2: tl.constexpr = 0.6931471824645996

    pid = tl.program_id(0)
    bhid_q = tl.program_id(2)
    off_h_q = bhid_q % H_Q
    off_z = bhid_q // H_Q

    off_h_kv = off_h_q // (H_Q // H_KV)

    adj_q = (stride_q_h * off_h_q + stride_q_z * off_z).to(tl.int64)
    adj_kv = (stride_kv_h * off_h_kv + stride_kv_z * off_z).to(tl.int64)
    off_chz_q = (bhid_q * N_CTX).to(tl.int64)

    offs_k = tl.arange(0, HEAD_DIM)
    start_m = pid * BLOCK_M2
    MASK_BLOCK_N2: tl.constexpr = BLOCK_N2 // BLK_SLICE_FACTOR
    offs_m = start_m + tl.arange(0, BLOCK_M2)

    q = tl.load(Q + adj_q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)
    dq = tl.zeros([BLOCK_M2, HEAD_DIM], dtype=tl.float32)
    do = tl.load(DO + adj_q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d)

    m = tl.load(M + off_chz_q + offs_m)
    m = m[:, None]

    start_n = 0
    num_steps = N_CTX // BLOCK_N2

    if CAUSAL:
        end_n = start_m + BLOCK_M2
        num_steps = BLOCK_M2 // MASK_BLOCK_N2
        dq = _attn_bwd_dq(dq, q, K + adj_kv, V + adj_kv,
                          do, m, D + off_chz_q,
                          stride_tok, stride_d,
                          H_Q, N_CTX,
                          BLOCK_M2, MASK_BLOCK_N2, HEAD_DIM,
                          MATMUL_BF16,
                          start_m, end_n - num_steps * MASK_BLOCK_N2, num_steps,
                          MASK=True)
        end_n -= num_steps * MASK_BLOCK_N2
        num_steps = end_n // BLOCK_N2
        start_n = end_n - num_steps * BLOCK_N2

    dq = _attn_bwd_dq(dq, q, K + adj_kv, V + adj_kv,
                      do, m, D + off_chz_q,
                      stride_tok, stride_d,
                      H_Q, N_CTX,
                      BLOCK_M2, BLOCK_N2, HEAD_DIM,
                      MATMUL_BF16,
                      start_m, start_n, num_steps,
                      MASK=False)
    dq_ptrs = DQ + adj_q + offs_m[:, None] * stride_tok + offs_k[None, :] * stride_d
    dq *= LN2
    tl.store(dq_ptrs, dq)


# ---------------------------------------------------------------------------
# Python autograd wrapper
# KEY CHANGE: forward() now returns (o, M) so LSE is available to callers
# (e.g. ring attention algorithms that need it for the reduce step)
# ---------------------------------------------------------------------------

class _attention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale, warp_specialize=True):
        HEAD_DIM_Q, HEAD_DIM_K = q.shape[-1], k.shape[-1]
        HEAD_DIM_V = v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
        assert HEAD_DIM_K in SUPPORTED_HEAD_DIMS
        H_Q = q.shape[1]
        H_KV = k.shape[1]
        assert H_Q % H_KV == 0
        o = torch.empty_like(q)
        stage = 3 if causal else 1
        extra_kern_args = {}
        if is_hip():
            waves_per_eu = 3 if HEAD_DIM_K <= 64 else 2
            extra_kern_args = {"waves_per_eu": waves_per_eu, "allow_flush_denorm": True}

        # M holds the LSE values — shape (batch, heads_q, seqlen)
        M = torch.empty((q.shape[0], H_Q, q.shape[2]), device=q.device, dtype=torch.float32)

        if supports_host_descriptor() and not (is_hopper() and warp_specialize):
            y_dim = q.shape[0] * H_Q * q.shape[2]
            y_dim_kv = q.shape[0] * H_KV * q.shape[2]
            dummy_block = [1, 1]
            desc_q = TensorDescriptor(q, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            if q.dtype == torch.float8_e5m2:
                desc_v = TensorDescriptor(v, shape=[HEAD_DIM_K, y_dim_kv], strides=[q.shape[2], 1],
                                          block_shape=dummy_block)
            else:
                desc_v = TensorDescriptor(v, shape=[y_dim_kv, HEAD_DIM_K], strides=[HEAD_DIM_K, 1],
                                          block_shape=dummy_block)
            desc_k = TensorDescriptor(k, shape=[y_dim_kv, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
            desc_o = TensorDescriptor(o, shape=[y_dim, HEAD_DIM_K], strides=[HEAD_DIM_K, 1], block_shape=dummy_block)
        else:
            desc_q = q
            desc_v = v
            desc_k = k
            desc_o = o

        def alloc_fn(size: int, align: int, _):
            return torch.empty(size, dtype=torch.int8, device=q.device)

        triton.set_allocator(alloc_fn)

        def grid(META):
            return (triton.cdiv(q.shape[2], META["BLOCK_M"]), q.shape[0] * H_Q, 1)

        ctx.grid = grid
        if is_blackwell() and warp_specialize:
            if HEAD_DIM_K == 128 and q.dtype == torch.float16:
                extra_kern_args["maxnreg"] = 168
            else:
                extra_kern_args["maxnreg"] = 80
        _attn_fwd[grid](
            sm_scale, M,
            q.shape[0], H_Q, H_KV,
            desc_q, desc_k, desc_v, desc_o,
            N_CTX=q.shape[2],
            HEAD_DIM=HEAD_DIM_K,
            FP8_OUTPUT=q.dtype == torch.float8_e5m2,
            USE_BF16=q.dtype == torch.bfloat16,
            STAGE=stage,
            warp_specialize=warp_specialize,
            IS_HOPPER=is_hopper(),
            **extra_kern_args)

        ctx.save_for_backward(q, k, v, o, M)
        ctx.sm_scale = sm_scale
        ctx.HEAD_DIM = HEAD_DIM_K
        ctx.causal = causal

        # KEY CHANGE: return (o, M) so callers can access LSE
        return o, M

    @staticmethod
    def backward(ctx, do, dM=None):
        q, k, v, o, M = ctx.saved_tensors
        do = do.contiguous()
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        o = o.contiguous()
        assert do.is_contiguous()
        assert q.stride(2) == k.stride(2) and q.stride(3) == k.stride(3)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        BATCH = q.shape[0]
        H_Q = q.shape[1]
        H_KV = k.shape[1]
        N_CTX = q.shape[2]
        NUM_GROUPS = H_Q // H_KV
        PRE_BLOCK = 128
        NUM_WARPS, NUM_STAGES = 4, 5
        BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2 = 32, 128, 128, 32
        BLK_SLICE_FACTOR = 2
        RCP_LN2 = 1.4426950408889634
        arg_k = k
        arg_k = arg_k * (ctx.sm_scale * RCP_LN2)
        assert N_CTX % PRE_BLOCK == 0
        pre_grid = (N_CTX // PRE_BLOCK, BATCH * H_Q)
        delta = torch.empty_like(M)
        _attn_bwd_preprocess[pre_grid](
            o, do,
            delta,
            BATCH, H_Q, N_CTX,
            BLOCK_M=PRE_BLOCK, HEAD_DIM=ctx.HEAD_DIM
        )
        grid_dkdv = (N_CTX // BLOCK_N1, 1, BATCH * H_KV)
        _attn_bwd_dk_dv_kernel[grid_dkdv](
            q, arg_k, v, ctx.sm_scale,
            do, dk, dv,
            M, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1),
            H_Q, H_KV, N_CTX,
            BLOCK_M1=BLOCK_M1, BLOCK_N1=BLOCK_N1,
            BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,
            HEAD_DIM=ctx.HEAD_DIM,
            MATMUL_BF16=q.dtype == torch.bfloat16,
            CAUSAL=ctx.causal,
            NUM_GROUPS=NUM_GROUPS,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        grid_dq = (N_CTX // BLOCK_M2, 1, BATCH * H_Q)
        _attn_bwd_dq_kernel[grid_dq](
            q, arg_k, v,
            do, dq,
            M, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1),
            H_Q, H_KV, N_CTX,
            BLOCK_M2=BLOCK_M2, BLOCK_N2=BLOCK_N2,
            BLK_SLICE_FACTOR=BLK_SLICE_FACTOR,
            HEAD_DIM=ctx.HEAD_DIM,
            MATMUL_BF16=q.dtype == torch.bfloat16,
            CAUSAL=ctx.causal,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
        return dq, dk, dv, None, None, None


def attention_backward(q, k, v, o, M, do, causal, sm_scale):
    """Run the fused attention backward kernel using explicit saved tensors.

    This keeps callers from depending on the private ``_attention`` autograd
    context layout directly.
    """
    class _Ctx:
        pass

    ctx = _Ctx()
    ctx.saved_tensors = (q, k, v, o, M)
    ctx.sm_scale = sm_scale
    ctx.HEAD_DIM = q.shape[-1]
    ctx.causal = causal
    grads = _attention.backward(ctx, do, None)
    dq, dk, dv = grads[:3]
    return dq, dk, dv


attention = _attention.apply

__all__ = [
    "ACTIVE_TORCH_DEVICE_TYPE",
    "ACTIVE_TRITON_BACKEND",
    "EXPECTED_LSE_DTYPE",
    "FUSED_BACKEND_API",
    "FusedAttentionAPI",
    "HAS_FLASH",
    "REQUIRED_SEQUENCE_MULTIPLE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HEAD_DIMS",
    "attention",
    "attention_backward",
    "backward_support_error",
    "forward_support_error",
    "get_backend_api",
    "support_error",
    "supports_attention_call",
    "supports_backward_call",
]


# ---------------------------------------------------------------------------
# Benchmark — reproduces bench_fused_attention.py output for verification
# Run via run_bench_fused_attention_2.sh
# ---------------------------------------------------------------------------
