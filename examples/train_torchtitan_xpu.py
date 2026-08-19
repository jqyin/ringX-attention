"""
Wrapper to run torchtitan (ezpz) training with the Triton fused flash
attention kernel on Intel XPU.

Applies the SDPA monkey-patch before torchtitan initializes the model,
so all F.scaled_dot_product_attention calls go through the fused kernel
(with automatic fallback for unsupported shapes/dtypes).

Usage (single-tile smoke test):
    FLASH_ATTN_OVERRIDES_SDPA=1 \
    NGPU=1 LOCAL_RANK=0 \
    python3 train_torchtitan_xpu.py \
        --module ezpz.agpt --config ezpz_agpt_2b \
        --training.steps 3

Usage (all 12 tiles, FSDP via ezpz launcher):
    FLASH_ATTN_OVERRIDES_SDPA=1 \
    ezpz launch python3 train_torchtitan_xpu.py \
        --module ezpz.agpt --config ezpz_agpt_2b \
        --training.steps 3
"""

import os

if os.environ.get("FLASH_ATTN_OVERRIDES_SDPA", "").lower() in ("1", "true", "yes"):
    from ringX_attn.sdpa_patch import patch
    patch()

import runpy
runpy.run_module("torchtitan.experiments.ezpz.train", run_name="__main__")
