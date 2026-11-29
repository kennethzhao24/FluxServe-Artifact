"""A stand-in for the flash-attn-dllm fork's forward on SM100 (``flash_attn.cute.interface._flash_attn_fwd``) for the
CPU tests of Diffusion-Gemma's FA4 paths. It keeps the interface's contract (keyword arguments; an output buffer in
which a row whose seqused_q is 0 stays as it is) and its call convention (a compile cache of kernels by their
compile-time flags, each called with the fork's argument list: the head_dim-256 kernel's 18 arguments, MLA's 20), so
that ``fa4_sm100.fa4_sm100_forward``'s recording and replay run as they do on the GPU. The kernels compute the paged
varlen attention in fp32 over the TMA pages they are given: a row's queries are the last of its keys, causal keeps keys
up to a query's position, a window (left, right) keeps keys in [position - left, position + right] (a side None:
unbounded), and MLA scores q . k + qv . v."""

import torch


def paged_attention(q, k, v, out, *, cu_q, seq_q, seq_k, table, scale, causal, left, right, tma, qv=None):
    """Rows whose query length (seq_q, else cu_q's) and key length are positive, into ``out``; the others as they are."""
    flat_k, flat_v = k.reshape(-1, *k.shape[2:]), v.reshape(-1, *v.shape[2:])
    heads, kv_heads = q.shape[1], k.shape[2]
    for b in range(len(cu_q) - 1):
        q0 = int(cu_q[b])
        q_len = int(seq_q[b]) if seq_q is not None else int(cu_q[b + 1]) - q0
        kv_len = int(seq_k[b])
        if q_len == 0 or kv_len == 0:
            continue
        slots = torch.tensor([int(table[b, j // tma]) * tma + j % tma for j in range(kv_len)])
        kk, vv = flat_k[slots].float(), flat_v[slots].float()
        q_pos, k_pos = torch.arange(q_len) + (kv_len - q_len), torch.arange(kv_len)
        mask = torch.ones(q_len, kv_len, dtype=torch.bool)
        if causal:
            mask &= k_pos[None] <= q_pos[:, None]
        if left is not None:
            mask &= k_pos[None] >= q_pos[:, None] - left
        if right is not None:
            mask &= k_pos[None] <= q_pos[:, None] + right
        for h in range(heads):
            g = h // (heads // kv_heads)
            s = q[q0:q0 + q_len, h].float() @ kk[:, g].T
            if qv is not None:
                s = s + qv[q0:q0 + q_len, h].float() @ vv[:, g].T
            p = torch.softmax((s * scale).masked_fill(~mask, float("-inf")), dim=-1)
            out[q0:q0 + q_len, h] = (p @ vv[:, g]).to(out.dtype)


class FakeFlashAttnFwd:
    """``_flash_attn_fwd`` for TMA pages of ``tma`` tokens. ``interface_calls``: one per call that went through it
    (with the lengths it was given); ``kernel_calls``: one per kernel call, through it or replayed."""

    def __init__(self, tma: int):
        self.tma = int(tma)
        self.compile_cache = {}
        self.interface_calls = []
        self.kernel_calls = []

    def __call__(self, q, k, v, *, qv=None, cu_seqlens_q, seqused_q=None, seqused_k, max_seqlen_q, max_seqlen_k,
                 page_table, softmax_scale, causal, window_size_left=None, window_size_right=None, num_splits=1,
                 out=None):
        assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        assert qv is None or qv.dtype == q.dtype
        assert k.shape[1] == v.shape[1] == self.tma, "the SM100 kernels read TMA pages"
        assert page_table.shape[1] * self.tma >= max_seqlen_k
        self.interface_calls.append({"causal": causal, "max_seqlen_q": max_seqlen_q, "max_seqlen_k": max_seqlen_k,
                                     "num_splits": num_splits, "mla": qv is not None})
        if out is None:                           # E4M3 inputs give BF16
            out = torch.zeros(*q.shape[:-1], v.shape[-1], dtype=torch.bfloat16)
        if q.dtype == torch.float8_e4m3fn:        # the interface hands the kernel E4M3 tensors as bytes
            q, k, v = (t.view(torch.uint8) for t in (q, k, v))
        key = (qv is not None, causal, window_size_left is not None, window_size_right is not None,
               seqused_q is None, num_splits)
        if key not in self.compile_cache:
            self.compile_cache[key] = self._compile(qv is not None, causal)
        if qv is None:      # the head_dim-256 kernel's argument list
            args = [q, k, v, out, None, float(softmax_scale), cu_seqlens_q, None, seqused_q, seqused_k, page_table,
                    window_size_left, window_size_right, None, None, None, object(), int(max_seqlen_q)]
        else:               # the MLA 2CTA kernel's
            args = [q, qv, k, v, out, None, float(softmax_scale), None, None, cu_seqlens_q, None, seqused_q,
                    seqused_k, None, page_table, None, window_size_left, window_size_right, None, None]
        self.compile_cache[key](*args)
        return out, None, None, None, None

    def _compile(self, mla: bool, causal: bool):
        def kernel(*args):
            if mla:
                (q, qv, k, v, out, _, scale, _, _, cu_q, _, seq_q, seq_k, _, table, _, left, right, _, _) = args
            else:
                q, k, v, out, _, scale, cu_q, _, seq_q, seq_k, table, left, right = args[:13]
                qv = None
            q, k, v = (t.view(torch.float8_e4m3fn) if t.dtype == torch.uint8 else t for t in (q, k, v))
            self.kernel_calls.append({
                "causal": causal, "window_size": (left, right), "scale": scale, "pages": k.shape[0],
                "seqused_q": None if seq_q is None else seq_q.tolist(), "seqused_k": seq_k.tolist(),
                "page_table": table.tolist(), "k": k.data_ptr()})
            paged_attention(q, k, v, out, cu_q=cu_q, seq_q=seq_q, seq_k=seq_k, table=table, scale=scale,
                            causal=causal, left=left, right=right, tma=self.tma, qv=qv)
        return kernel
