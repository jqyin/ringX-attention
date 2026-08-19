# Triton Flash Attention for Intel XPU

Fused flash attention kernel (forward + backward) targeting Intel GPU Max (PVC),
with native GQA support. Monkey-patches `F.scaled_dot_product_attention` so any
code using PyTorch SDPA (HuggingFace, torchtitan, vLLM) picks it up transparently.

Compatible with `torch.compile` and activation checkpointing via
`torch.library.custom_op` (no graph breaks, proper FakeTensor handling).

## Kernel overview

**Forward** (`_attn_fwd`): Tiled online softmax. For GQA, each program computes
one query head and maps it to the corresponding KV head via `kv_head = q_head // G`.

**Backward** — two separate kernels to avoid atomics:

- `_attn_bwd_dk_dv`: Grid over `BATCH * H_KV`. Each program loads one KV block
  and loops over the `G` query heads in the group, accumulating dk/dv in registers.
- `_attn_bwd_dq`: Grid over `BATCH * H_Q`. Each program computes dq for one
  query head using the mapped KV head.

Supports causal/non-causal, bf16/fp16, head_dim in {64, 128, 256},
seq_len multiple of 128 (auto-padded by the patch wrapper).

## torch.compile integration

The fused kernel is registered as a `torch.library.custom_op` with:

- **Forward op** (`triton_flash_attn::fused_attn`): `register_fake` provides
  output shapes/strides for FakeTensor tracing.
- **Backward op** (`triton_flash_attn::fused_attn_bwd`): also a custom_op with
  its own `register_fake`, so inductor never traces into the Triton kernels.
- **Autograd**: `register_autograd` on the forward op calls the backward custom_op.

This allows the fused kernel to work inside activation-checkpointed
higher-order operators without graph breaks.

## SDPA patch

`triton_flash_attn_xpu.py` replaces `torch.nn.functional.scaled_dot_product_attention`
with a wrapper that checks eligibility (XPU device, supported dtype/head_dim,
seq_q == seq_k) and falls back to the original SDPA otherwise.

Enabled by setting `FLASH_ATTN_OVERRIDES_SDPA=1`.

## Usage

### GQA correctness tests (forward + backward)

```bash
PYTHONPATH=ringX-attention-alcf:$PYTHONPATH python ringX-attention-alcf/test/test_fused_gqa.py
```

### Inference (HuggingFace generate)

```bash
FLASH_ATTN_OVERRIDES_SDPA=1 python generate_hf.py
```

### Inference (vLLM)

```bash
FLASH_ATTN_OVERRIDES_SDPA=1 python generate_vllm.py
```

### Training (torchtitan, single tile)

```bash
FLASH_ATTN_OVERRIDES_SDPA=1 \
PYTHONPATH=/path/to/torchtitan:$PYTHONPATH \
NGPU=1 LOCAL_RANK=0 \
python3 train_torchtitan_xpu.py \
  --module ezpz.agpt --config ezpz_agpt_2b \
  --training.steps 5
```

### Training (torchtitan, all 12 tiles with FSDP)

```bash
FLASH_ATTN_OVERRIDES_SDPA=1 \
PYTHONPATH=/path/to/torchtitan:$PYTHONPATH \
ezpz launch python3 train_torchtitan_xpu.py \
  --module ezpz.agpt --config ezpz_agpt_2b \
  --training.steps 5
```

## Verified configurations

| Config | Tiles | torch.compile | seq_len | Peak memory/tile | TPS/tile |
|--------|------:|:-------------:|--------:|-----------------:|---------:|
| 2B GQA (16h/4kv, d=128) | 1 | yes | 8192 | 50.7 GiB (79%) | ~1,350 |
| 2B GQA (16h/4kv, d=128) | 12 (FSDP) | yes | 8192 | 25.0 GiB (39%) | ~1,300 |
