"""
Text generation using vLLM on Intel XPU, with optional Triton fused flash
attention SDPA patch.

Usage:
    MODEL_PATH=/path/to/model FLASH_ATTN_OVERRIDES_SDPA=1 python3 generate_vllm.py
    MODEL_PATH=/path/to/model FLASH_ATTN_OVERRIDES_SDPA=1 python3 generate_vllm.py --raw
    MODEL_PATH=/path/to/model FLASH_ATTN_OVERRIDES_SDPA=1 python3 generate_vllm.py --interactive
"""

import argparse
import os
import random
import sys

if os.environ.get("FLASH_ATTN_OVERRIDES_SDPA", "").lower() in ("1", "true", "yes"):
    from ringX_attn.sdpa_patch import patch
    patch()

from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true",
                        help="Pass prompts as raw text (no chat template).")
    parser.add_argument("--interactive", action="store_true",
                        help="Enter interactive prompt after running test prompts.")
    parser.add_argument("--max-model-len", type=int, default=2048,
                        help="Maximum sequence length for vLLM (default: 2048).")
    parser.add_argument("--gpu-mem", type=float, default=0.5,
                        help="GPU memory utilization fraction (default: 0.5).")
    args = parser.parse_args()

    MODEL_PATH = os.getenv("MODEL_PATH")
    if not MODEL_PATH:
        print("Error: MODEL_PATH environment variable is not set.")
        print("Usage: MODEL_PATH=/path/to/model python3 generate_vllm.py")
        sys.exit(1)

    llm = LLM(
        model=MODEL_PATH,
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
    )

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=128,
        seed=random.randint(0, 2**31 - 1),
    )

    mode = "raw text" if args.raw else "chat template"
    print(f"Mode: {mode}")

    prompts = [
        "Who are you?",
        "The capital of France is",
        "What is the capital of France?",
        "What is the capital of France? What is the capital of Spain?",
        "Why is the sky blue?",
    ]

    for i, prompt in enumerate(prompts):
        if args.raw:
            outputs = llm.generate([prompt], sampling_params)
        else:
            messages = [[{"role": "user", "content": prompt}]]
            outputs = llm.chat(messages, sampling_params)

        text = outputs[0].outputs[0].text.strip()
        print(f"\n--- Prompt {i} --------------")
        print(f"Prompt: {prompt!r}, Generated text: {text!r}")
        print(f"\n-----------------------------")

    if not args.interactive:
        return

    print("\n\nInteractive mode (Ctrl-C to exit)")
    try:
        while True:
            user_input = input("\n> ")
            if not user_input.strip():
                continue
            if args.raw:
                outputs = llm.generate([user_input], sampling_params)
            else:
                messages = [[{"role": "user", "content": user_input}]]
                outputs = llm.chat(messages, sampling_params)
            print(outputs[0].outputs[0].text.strip())
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
