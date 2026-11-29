"""A session order (Continuum, Autellix's PLAS, the session SRPT) prices an agent's next round by the service of
its earlier rounds. Their finish is a deferred policy update, applied during the next plan's wait on the device; a round
that arrived before it was priced without its predecessor's service. The engine now applies the deferred updates before
it submits new requests whenever the policy orders by session, and only then."""

import asyncio
from types import SimpleNamespace

import test_engine_loops as tel
from fluxserve.backend.engine.executor import ForwardStepResult


class _SessionScheduler(tel._PlanScheduler):
    defer_policy = True

    def __init__(self, session):
        super().__init__()
        self.policy = SimpleNamespace(session=session)
        self.log = []

    def drain_deferred(self):
        self.log.append("drain")

    def submit(self, states):
        self.log.append("submit")
        super().submit(states)


def test_a_session_order_applies_the_deferred_finishes_before_it_prices_a_new_round():
    for session, first in (("plas", ["drain", "submit"]), (None, ["submit"])):
        executor = tel._PlanExecutor(steps={"s/r1": [ForwardStepResult(rid="s/r1", token_ids=[5], finished=True,
                                                                        finish_reason="stop")]})
        scheduler = _SessionScheduler(session)
        engine = tel._engine(executor, scheduler)
        asyncio.run(tel._run(engine, ("s/r1", [1])))
        assert scheduler.log[:len(first)] == first, session
