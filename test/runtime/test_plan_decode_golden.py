"""The LLaDA decode step's results, pinned to what it gave before the commit of a block could run next to the next
block's first step (``data/plan_decode_golden.json``).

``test_plan_decode_fa4.py`` and ``test_plan_decode_editing.py`` compare plans with the block-synchronous loop of the
same code, so a change that moved both alike would pass them. Here every configuration of both harnesses (the
threshold decoder plain, fused and with the masked head; the editing decoders eager and in the stand-in graphs; plans
of 0 to 5 forwards; all rows or two a plan) must give the recorded tokens, finish reasons, block statistics and, per
request, the inputs the model saw (a digest) and their number. Regenerate the file only for an intended change of
these results: ``python test_plan_decode_golden.py`` from this directory."""

import hashlib
import json
import os

import pytest

import test_plan_decode_editing as editing
import test_plan_decode_fa4 as threshold

GOLDEN = os.path.join(os.path.dirname(__file__), "data", "plan_decode_golden.json")


def _configs():
    for plan_forwards in (0, 1, 2, 5):
        for rows_per_plan, num_slots in ((None, None), (2, 3)):
            yield ("threshold", plan_forwards, rows_per_plan, num_slots, "plain")
            yield ("threshold", plan_forwards, rows_per_plan, num_slots, "fused")
            if plan_forwards:
                yield ("threshold", plan_forwards, rows_per_plan, num_slots, "head_masked")
            for kind in ("joint", "levenshtein"):
                for graphs in (False, True):
                    yield (kind, plan_forwards, rows_per_plan, num_slots, "graphs" if graphs else "eager")


def _key(config) -> str:
    return "/".join(str(part) for part in config)


def _run(config):
    kind, plan_forwards, rows_per_plan, num_slots, variant = config
    if kind == "threshold":
        out, runner = threshold._serve(plan_forwards, 2, rows_per_plan, num_slots, fused=variant != "plain",
                                       head_masked=variant == "head_masked")
    else:
        out, runner = editing._serve(kind, plan_forwards, rows_per_plan, num_slots, graphs=variant == "graphs")
    digest = {}
    for rid in sorted(out):
        seen = runner.model.seen.get(rid, [])
        digest[rid] = {
            "tokens": list(out[rid]["tokens"]),
            "reason": out[rid]["reason"],
            "steps": [int(steps) for steps, _ in out[rid]["blocks"]],
            "features": [{k: round(float(v), 4) for k, v in sorted(feats.items())} for _, feats in out[rid]["blocks"]],
            "forwards": len(seen),
            "seen": hashlib.sha1(repr(seen).encode()).hexdigest(),
        }
    return digest


def record() -> dict:
    return {_key(config): _run(config) for config in _configs()}


def _golden():
    with open(GOLDEN) as f:
        return json.load(f)


@pytest.mark.parametrize("config", list(_configs()), ids=_key)
def test_the_decode_step_gives_the_recorded_results(config):
    want = _golden()[_key(config)]
    got = _run(config)
    assert sorted(got) == sorted(want)
    for rid in want:
        for field in ("tokens", "reason", "steps", "forwards", "seen"):
            assert got[rid][field] == want[rid][field], (rid, field)
        assert len(got[rid]["features"]) == len(want[rid]["features"]), rid
        for feats, ref in zip(got[rid]["features"], want[rid]["features"]):
            assert feats == pytest.approx(ref, rel=1e-3, abs=2e-4), rid


if __name__ == "__main__":
    os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
    with open(GOLDEN, "w") as f:
        json.dump(record(), f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print("wrote", GOLDEN)
