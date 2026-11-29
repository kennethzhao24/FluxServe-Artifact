"""fluxserve bench: --burstiness shapes the gaps between requests (it was accepted, written into the results and
ignored), and max_output_tokens is the largest output (it held their sum, now total_output_tokens)."""

import asyncio

import numpy as np
import pytest

from fluxserve.cli import bench


def _gaps(monkeypatch, burstiness, n=4000, rate=10.0):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(bench.asyncio, "sleep", sleep)
    np.random.seed(0)

    async def run():
        return [r async for r in bench.iter_requests(list(range(n)), rate, burstiness)]

    assert len(asyncio.run(run())) == n
    return np.array(waits)


def test_burstiness_shapes_the_gaps_at_the_same_rate(monkeypatch):
    poisson, bursty = _gaps(monkeypatch, 1.0), _gaps(monkeypatch, 0.25)
    assert poisson.mean() == pytest.approx(0.1, rel=0.08) and bursty.mean() == pytest.approx(0.1, rel=0.15)
    # coefficient of variation: 1 for exponential gaps, 1 / sqrt(shape) = 2 for shape 0.25
    assert poisson.std() / poisson.mean() == pytest.approx(1.0, rel=0.1)
    assert bursty.std() / bursty.mean() == pytest.approx(2.0, rel=0.15)


def test_output_token_totals():
    outputs = [bench.RequestOutput(success=True, output_tokens=n, client_latency=1.0) for n in (3, 9, 5)]
    result = bench.summarize(outputs, duration_s=10.0, percentiles=[50.0])
    assert result["max_output_tokens"] == 9 and result["total_output_tokens"] == 17
