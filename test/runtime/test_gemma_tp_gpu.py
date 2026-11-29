"""Diffusion-Gemma's tensor-parallel pieces on the GPU, each against its one-rank form:

- the CUTLASS MoE with expert parallelism (layers/moe/fp4_b12x.py): the ranks' outputs, each from its slice of the
  experts with the router's global ids (ep_size / ep_rank), sum to the one-rank output (BF16 and NVFP4 W4A4);
- the vocabulary-parallel sampler (decoders/diffusion_gemma_fused.py): the one-read pass on each slice of the
  vocabulary, merged, gives the whole vocabulary's argmax, sample and renoise token exactly, and its normaliser,
  entropy and top-k probabilities to float32 rounding;
- with two or more GPUs, the tensor-parallel all-reduce (--tp-allreduce flashinfer / symm against NCCL), eagerly and
  in a CUDA graph, through ``tensor_model_parallel_all_reduce``.

The ranks are simulated on one GPU where no communication is needed (the MoE, the sampler's merge)."""

import os
import tempfile

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _sm():
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


@cuda
@pytest.mark.parametrize("mode", ["bf16", "w4a4"])
@pytest.mark.parametrize("ep", [2, 4])
def test_cutlass_moe_expert_parallel_sums_to_one_rank(mode, ep):
    if mode == "w4a4" and _sm() not in (10, 12):
        pytest.skip("NVFP4 CUTLASS MoE needs SM100 / SM120")
    from fluxserve.backend.layers.moe import fp4_b12x

    torch.manual_seed(0)
    dev = torch.device("cuda")
    E, H, inter, K, T = 128, 2816, 704, 8, 300
    w13 = (torch.randn(E, 2 * inter, H, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(E, H, inter, device=dev) * 0.02).to(torch.bfloat16)
    x = torch.randn(T, H, device=dev).to(torch.bfloat16)
    ids = torch.rand(T, E, device=dev).argsort(dim=1)[:, :K].to(torch.int32)
    tw = torch.rand(T, K, device=dev).softmax(-1)
    fp4_b12x.set_moe_fp4(None if mode == "bf16" else "w4a4", 1024, backend="cutlass",
                         bf16_backend="cutlass" if mode == "bf16" else "triton")
    cls = fp4_b12x.CutlassBf16Experts if mode == "bf16" else fp4_b12x.CutlassFp4Experts
    full = cls(w13=w13, w2=w2, intermediate=inter, top_k=K, activation="gelu_tanh")
    ref = full.run(x, tw, ids).float()
    local = E // ep
    total = torch.zeros_like(ref)
    for r in range(ep):
        part = cls(w13=w13[r * local:(r + 1) * local], w2=w2[r * local:(r + 1) * local], intermediate=inter, top_k=K,
                   activation="gelu_tanh")
        part.set_expert_parallel(ep, r)
        assert part.num_global_experts == E
        total += part.run(x, tw, ids).float()
    rel = ((total - ref).norm() / ref.norm()).item()
    # the same products, summed in another order (and, W4A4, the activations quantized per call alike)
    assert rel < (1e-2 if mode == "bf16" else 2e-2), rel


@cuda
@pytest.mark.parametrize("topk", [0, 64])
@pytest.mark.parametrize("world", [2, 4])
def test_vocab_parallel_sampler_matches_whole_vocabulary(topk, world):
    from fluxserve.backend.execution.decoders.diffusion_gemma_fused import (
        gemma_sample_pass1,
        merge_vocab_partials,
        vocab_partial_record,
    )

    torch.manual_seed(0)
    dev = torch.device("cuda")
    rows, L, V = 3, 256, 262144
    logits = (torch.randn(rows, L, V, device=dev) * 8).to(torch.bfloat16)
    logits[0, :8, 1234] = 60.0                   # confident positions (softcapped to ~30)
    temp = torch.tensor([1.0, 0.7, 0.3], device=dev)
    seeds = torch.tensor([11, 22, 33], device=dev, dtype=torch.int64)
    ctr = torch.tensor([5, 6, 7], device=dev, dtype=torch.int32)
    cap = 30.0
    full = gemma_sample_pass1(logits, temp, seeds, ctr, softcap=cap, write_probs=topk == 0, topk=topk)
    arg, samp, noise, big, norm, ent, probs, pscale, tk_ids, tk_p = full
    vl = V // world
    records, prob_parts = [], []
    for r in range(world):
        part = gemma_sample_pass1(logits[..., r * vl:(r + 1) * vl], temp, seeds, ctr, softcap=cap,
                                  write_probs=topk == 0, topk=topk, vocab_offset=r * vl, vocab_global=V, partial=True)
        p_arg, p_samp, p_noise, p_big, p_norm, p_tbig, p_probs, _, p_ids, p_val, p_gtop = part
        assert torch.equal(p_noise, noise)            # the renoise token is the whole vocabulary's on every rank
        records.append(vocab_partial_record(p_arg, p_samp, p_big, p_norm, p_tbig, p_gtop, p_ids, p_val))
        prob_parts.append(p_probs)
    ref_cap = (cap / temp)[:, None].expand(rows, L)
    m_arg, m_samp, m_big, m_norm, m_ent, m_ids, m_p, m_pscale = merge_vocab_partials(torch.stack(records), topk,
                                                                                    ref_cap)
    assert torch.equal(m_arg, arg)
    assert torch.equal(m_samp, samp)
    assert torch.equal(m_big, big)
    torch.testing.assert_close(m_norm, norm, rtol=1e-4, atol=0)
    torch.testing.assert_close(m_ent, ent, rtol=1e-3, atol=1e-4)
    if topk:
        # the k most likely tokens. The kernel's top-k is approximate: each lane keeps its two largest, so a lane
        # holding three of the k drops one. A rank of a vocabulary-parallel run keeps two a lane of its slice, so the
        # merge sees more candidates and is at least as close to the exact top-k as the whole vocabulary's pass
        # (job 52135044: whole 95.6% of the positions exact, merged 98.8% at 2 ranks, 99.6% at 4); compared by the
        # chosen tokens' values, so that tied tokens count as the same
        x = (cap * torch.tanh(logits.float() / cap)) / temp[:, None, None]
        exact = x.topk(topk, dim=-1).values

        def exact_share(ids):
            got = x.gather(-1, ids.long()).sort(-1, descending=True).values
            return (got == exact).all(-1).float().mean().item()

        merged, whole_pass = exact_share(m_ids), exact_share(tk_ids)
        assert merged >= whole_pass and merged > 0.98, (merged, whole_pass)
        # the merged probabilities are the softmax's at the merged tokens (their sum is not the one-GPU pass's: the
        # merge holds more of the true top-k)
        p_ref = torch.softmax(x, dim=-1).gather(-1, m_ids.long())
        torch.testing.assert_close(m_p, p_ref, rtol=2e-3, atol=1e-6)
    else:
        whole = torch.cat(prob_parts, dim=-1).float() * m_pscale[..., None]
        torch.testing.assert_close(whole, probs.float() * pscale[..., None], rtol=2e-2, atol=1e-6)


def _ar_worker(rank, world, init, backend, out):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    torch.cuda.set_device(rank)
    import torch.distributed as dist

    from fluxserve.backend import distributed as d

    dist.init_process_group("nccl", init_method=init, rank=rank, world_size=world,
                            device_id=torch.device("cuda", rank))
    d.initialize_model_parallel(world, world)
    d.init_tp_all_reduce(backend, 64 * 2**20, torch.bfloat16, 2816)
    errs = []
    for tokens in (256, 2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(rank + tokens)
        x = torch.randn(2, tokens, 2816, generator=g, device="cuda").to(torch.bfloat16)
        ref = x.float().clone()
        dist.all_reduce(ref)
        got = d.tensor_model_parallel_all_reduce(x.clone())
        errs.append(((got.float() - ref).abs().max() / ref.abs().max()).item())
        # in a CUDA graph: replay with new values in the captured input
        static = x.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            d.tensor_model_parallel_all_reduce(static)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=s):
                out_g = d.tensor_model_parallel_all_reduce(static)
        torch.cuda.current_stream().wait_stream(s)
        static.copy_(x * 2)
        graph.replay()
        torch.cuda.synchronize()
        errs.append(((out_g.float() - 2 * ref).abs().max() / (2 * ref).abs().max()).item())
    if rank == 0:
        with open(out, "w") as f:
            f.write(",".join(f"{e:.3g}" for e in errs))
    dist.barrier()
    dist.destroy_process_group()


@cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("backend", ["flashinfer", "symm"])
def test_tp_all_reduce_matches_nccl(backend):
    import torch.multiprocessing as mp

    world = min(4, torch.cuda.device_count())
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "errs")
        mp.spawn(_ar_worker, args=(world, f"file://{d}/store", backend, out), nprocs=world)
        errs = [float(e) for e in open(out).read().split(",")]
    # BF16 sums of four values in another order: within a few BF16 ulps of the largest
    assert max(errs) < 2e-2, errs
