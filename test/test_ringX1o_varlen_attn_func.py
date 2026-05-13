import torch
import torch.distributed as dist
from flash_attn import flash_attn_func
from ringX1o_varlen_attn import ringX1o_varlen_attn_func


def log(name, t, rank0_only=False):
    rank = dist.get_rank()
    if rank0_only and rank != 0:
        return
    x = t.detach().float()
    print(
        f"[rank {rank}] {name}: shape={tuple(t.shape)} "
        f"mean={x.mean().item(): .4e}  max_abs={x.abs().max().item(): .4e}"
    )


if __name__ == "__main__":
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dtype = torch.bfloat16
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Intentionally non-uniform per-rank seqlen; small to keep the reference
    # flash_attn_func on the full sequence affordable on every rank.
    sizes = [512, 768, 1024, 640]
    sq_list = [sizes[i % len(sizes)] for i in range(world_size)]
    skv_list = sq_list  # Q and KV share the same partition

    total_seq = sum(sq_list)
    batch_size = 1
    num_heads = 5
    head_dim = 128
    assert head_dim % 8 == 0

    # Rank 0 generates the full sequence; broadcast so all ranks agree.
    full_q = torch.randn(batch_size, total_seq, num_heads, head_dim, device=device, dtype=dtype)
    full_k = torch.randn(batch_size, total_seq, num_heads, head_dim, device=device, dtype=dtype)
    full_v = torch.randn(batch_size, total_seq, num_heads, head_dim, device=device, dtype=dtype)
    dout_full = torch.randn(batch_size, total_seq, num_heads, head_dim, device=device, dtype=dtype)
    for t in (full_q, full_k, full_v, dout_full):
        dist.broadcast(t, src=0)

    offset = sum(sq_list[:rank])
    sq = sq_list[rank]
    local_q = full_q[:, offset:offset + sq].detach().clone().requires_grad_(True)
    local_k = full_k[:, offset:offset + sq].detach().clone().requires_grad_(True)
    local_v = full_v[:, offset:offset + sq].detach().clone().requires_grad_(True)
    local_dout = dout_full[:, offset:offset + sq].detach().clone()

    # Reference: every rank runs flash_attn_func on the full sequence (matches the
    # pattern of the existing uniform tests).
    ref_q = full_q.detach().clone().requires_grad_(True)
    ref_k = full_k.detach().clone().requires_grad_(True)
    ref_v = full_v.detach().clone().requires_grad_(True)

    dist.barrier()
    if rank == 0:
        print("#" * 30)
        print(f"# forward: sq_list={sq_list}")
        print("#" * 30)

    ref_out, ref_lse, _ = flash_attn_func(
        ref_q, ref_k, ref_v,
        dropout_p=0,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=True,
    )
    local_ref_out = ref_out[:, offset:offset + sq]
    local_ref_lse = ref_lse[:, :, offset:offset + sq]

    ring_out, ring_lse, _ = ringX1o_varlen_attn_func(
        local_q, local_k, local_v,
        dropout_p=0,
        causal=False,
        window_size=(-1, -1),
        alibi_slopes=None,
        deterministic=False,
        return_attn_probs=True,
        group=dist.group.WORLD,
    )

    log("ref_out (slice)", local_ref_out, rank0_only=True)
    log("ring_out", ring_out, rank0_only=True)
    log("out diff", local_ref_out - ring_out)
    log("lse diff", local_ref_lse - ring_lse)

    dist.barrier()
    if rank == 0:
        print("#" * 30)
        print("# backward:")
        print("#" * 30)

    ref_out.backward(dout_full)
    ref_dq = ref_q.grad[:, offset:offset + sq]
    ref_dk = ref_k.grad[:, offset:offset + sq]
    ref_dv = ref_v.grad[:, offset:offset + sq]

    ring_out.backward(local_dout)

    log("dq diff", ref_dq - local_q.grad)
    log("dk diff", ref_dk - local_k.grad)
    log("dv diff", ref_dv - local_v.grad)

    dist.destroy_process_group()
