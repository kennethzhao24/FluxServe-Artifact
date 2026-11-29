"""CPU test: the FlashInfer dLLM block-extend wrapper hands its softmax scale to FlashInfer.

Diffusion-Gemma attends with scale 1.0 and LLaDA with head_dim ** -0.5; FlashInfer's own default is the latter, so
a scale that only the adapter kept would leave any other model on the wrong scale.
"""

import torch

import fluxserve.backend.layers.attention.utils as utils


class _FakeUpstream:
    def __init__(self, workspace, *, kv_layout, dllm_block_size, backend):
        self.plans, self.runs = [], []

    def plan(self, **kwargs):
        self.plans.append(kwargs)

    def run(self, q, k, v, sm_scale=None):
        self.runs.append(sm_scale)
        return q


def test_scale_reaches_plan_and_run(monkeypatch):
    monkeypatch.setattr(utils, "_require_flashinfer_dllm", lambda: _FakeUpstream)
    wrapper = utils.BatchBlockExtendRaggedOffsetWrapper(torch.empty(8, dtype=torch.uint8), dllm_block_size=64)
    args = dict(qo_indptr=torch.tensor([0, 64]), kv_indptr=torch.tensor([0, 128]), num_qo_heads=2, num_kv_heads=1,
                head_dim=64, q_data_type=torch.bfloat16, q_offsets=torch.tensor([64]), plan_key=("k",))
    q = torch.zeros(64, 2, 64)
    wrapper.plan(sm_scale=1.0, **args)
    wrapper.run(q, q, q)
    assert wrapper.wrapper.plans[0]["sm_scale"] == 1.0 and wrapper.wrapper.runs == [1.0]
    wrapper.plan(sm_scale=0.5, **args)          # the same plan key: no new plan, the run takes the new scale
    wrapper.run(q, q, q)
    assert len(wrapper.wrapper.plans) == 1 and wrapper.wrapper.runs == [1.0, 0.5]
    wrapper.plan(**args)                        # no scale: head_dim ** -0.5
    wrapper.run(q, q, q)
    assert wrapper.wrapper.runs[-1] == 64 ** -0.5
