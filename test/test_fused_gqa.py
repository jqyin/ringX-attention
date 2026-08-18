"""
Correctness tests for the Triton fused attention kernel with GQA
(Grouped Query Attention).

Tests both forward and backward against a reference implementation that
expands KV heads via repeat_interleave and uses PyTorch SDPA.

Requires a GPU (XPU or CUDA).
"""

import torch
import torch.nn.functional as F

from ringX_attn.fused_attention import attention


def _get_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return None


def _reference_fwd_bwd(q, k, v, causal, sm_scale):
    B, H_Q, S, D = q.shape
    H_KV = k.shape[1]
    G = H_Q // H_KV

    q_ref = q.detach().clone().requires_grad_(True)
    k_exp = k.detach().repeat_interleave(G, dim=1).requires_grad_(True)
    v_exp = v.detach().repeat_interleave(G, dim=1).requires_grad_(True)

    out = F.scaled_dot_product_attention(
        q_ref, k_exp, v_exp, is_causal=causal, scale=sm_scale
    )
    out.sum().backward()

    dk_ref = k_exp.grad.view(B, H_KV, G, S, D).sum(dim=2)
    dv_ref = v_exp.grad.view(B, H_KV, G, S, D).sum(dim=2)
    return out.detach(), q_ref.grad, dk_ref, dv_ref


def _run_fused_fwd_bwd(q, k, v, causal, sm_scale):
    q = q.detach().clone().requires_grad_(True)
    k = k.detach().clone().requires_grad_(True)
    v = v.detach().clone().requires_grad_(True)

    o, M = attention(q, k, v, causal, sm_scale)
    o.sum().backward()
    return o.detach(), q.grad, k.grad, v.grad


def _assert_close(name, fused, ref, atol, rtol):
    max_err = (fused.float() - ref.float()).abs().max().item()
    ok = torch.allclose(fused.float(), ref.float(), atol=atol, rtol=rtol)
    assert ok, f"{name}: max_err={max_err:.6f} exceeds atol={atol}"


def _test_gqa_config(B, H_Q, H_KV, S, D, causal, dtype, device):
    torch.manual_seed(42)
    sm_scale = D ** -0.5

    q = torch.randn(B, H_Q, S, D, device=device, dtype=dtype)
    k = torch.randn(B, H_KV, S, D, device=device, dtype=dtype)
    v = torch.randn(B, H_KV, S, D, device=device, dtype=dtype)

    o_fused, dq_fused, dk_fused, dv_fused = _run_fused_fwd_bwd(
        q, k, v, causal, sm_scale
    )
    o_ref, dq_ref, dk_ref, dv_ref = _reference_fwd_bwd(
        q, k, v, causal, sm_scale
    )

    atol = 1e-1 if dtype == torch.float16 else 5e-2
    rtol = 1e-1
    tag = (f"B={B} H_Q={H_Q} H_KV={H_KV} S={S} D={D} "
           f"G={H_Q // H_KV} causal={causal} {dtype}")

    _assert_close(f"output ({tag})", o_fused, o_ref, atol, rtol)
    _assert_close(f"dq ({tag})", dq_fused, dq_ref, atol, rtol)
    _assert_close(f"dk ({tag})", dk_fused, dk_ref, atol, rtol)
    _assert_close(f"dv ({tag})", dv_fused, dv_ref, atol, rtol)


# ---- MHA (G=1) regression tests ----

def test_mha_causal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 4, 4, 128, 64, True, torch.bfloat16, dev)


def test_mha_noncausal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 4, 4, 128, 64, False, torch.bfloat16, dev)


def test_mha_causal_fp16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 4, 4, 128, 64, True, torch.float16, dev)


# ---- GQA G=2 ----

def test_gqa_g2_causal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 4, 2, 128, 64, True, torch.bfloat16, dev)


def test_gqa_g2_noncausal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 4, 2, 128, 64, False, torch.bfloat16, dev)


def test_gqa_g2_causal_fp16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(2, 8, 4, 256, 64, True, torch.float16, dev)


# ---- GQA G=4 ----

def test_gqa_g4_causal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 8, 2, 128, 64, True, torch.bfloat16, dev)


def test_gqa_g4_noncausal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 8, 2, 128, 64, False, torch.bfloat16, dev)


def test_gqa_g4_causal_d128():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(2, 16, 4, 256, 128, True, torch.bfloat16, dev)


# ---- GQA G=8 ----

def test_gqa_g8_causal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 16, 2, 128, 64, True, torch.bfloat16, dev)


def test_gqa_g8_noncausal_bf16():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(2, 16, 2, 256, 64, False, torch.bfloat16, dev)


# ---- Qwen3-0.6B-like: H_Q=16, H_KV=8 (G=2) ----

def test_gqa_qwen3_like_causal():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(1, 16, 8, 128, 64, True, torch.bfloat16, dev)


def test_gqa_qwen3_like_batch2():
    dev = _get_device()
    if dev is None:
        return
    _test_gqa_config(2, 16, 8, 256, 64, True, torch.bfloat16, dev)


if __name__ == "__main__":
    dev = _get_device()
    if dev is None:
        print("No GPU available, skipping tests.")
        raise SystemExit(0)
    print(f"Testing on {dev}")

    tests = [
        ("MHA causal bf16", test_mha_causal_bf16),
        ("MHA non-causal bf16", test_mha_noncausal_bf16),
        ("MHA causal fp16", test_mha_causal_fp16),
        ("GQA G=2 causal bf16", test_gqa_g2_causal_bf16),
        ("GQA G=2 non-causal bf16", test_gqa_g2_noncausal_bf16),
        ("GQA G=2 causal fp16", test_gqa_g2_causal_fp16),
        ("GQA G=4 causal bf16", test_gqa_g4_causal_bf16),
        ("GQA G=4 non-causal bf16", test_gqa_g4_noncausal_bf16),
        ("GQA G=4 causal D=128", test_gqa_g4_causal_d128),
        ("GQA G=8 causal bf16", test_gqa_g8_causal_bf16),
        ("GQA G=8 non-causal bf16", test_gqa_g8_noncausal_bf16),
        ("GQA Qwen3-like causal", test_gqa_qwen3_like_causal),
        ("GQA Qwen3-like batch=2", test_gqa_qwen3_like_batch2),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[ok] {name}", flush=True)
            passed += 1
        except Exception as e:
            print(f"[FAIL] {name}: {e}", flush=True)
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {passed + failed}")
    if failed:
        raise SystemExit(1)
