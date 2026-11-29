"""FLUX_PREFILL_PROFILE: cProfile around the eager prefill forwards SKIP + 1 .. SKIP + COUNT, written once."""

from fluxserve.backend.metrics import prefill_profile as pp


def test_the_window_is_profiled_and_written_once(tmp_path, monkeypatch):
    prefix = str(tmp_path / "prefill")
    profile = pp._PrefillProfile(prefix, skip=2, count=3)
    calls = []

    def work():
        calls.append(sum(range(1000)))

    for _ in range(8):
        with profile:
            work()
    assert profile.done and (tmp_path / "prefill.prof").exists()
    text = (tmp_path / "prefill.txt").read_text()
    assert "3 eager prefill forwards (after 2)" in text and "work" in text
    monkeypatch.setattr(pp, "_PROFILE", None)
    monkeypatch.delenv("FLUX_PREFILL_PROFILE", raising=False)
    with pp.prefill_profile():                       # off: a no-op
        work()
    assert isinstance(pp._PROFILE, pp._Off)
