"""V2：快取命中與失效、中斷時不留 .done。"""
import pytest

from ttsizer.utils.cache import StageCache, atomic_output, stage_key

CHAIN = ["a", "b", "c"]


def run_chain(paths, params, calls, fail_at=None):
    """三階段假管線：每階段的快取鍵串上游的鍵。"""
    cache = StageCache(paths)
    upstream = "fingerprint-1"
    for stage in CHAIN:
        key = stage_key(stage, params[stage], upstream)
        out = paths.cache_dir / stage / "v001.txt"

        def work(stage=stage, out=out):
            with atomic_output(out) as tmp:
                tmp.write_text(stage, encoding="utf-8")
                if stage == fail_at:
                    raise KeyboardInterrupt("模擬中斷")
            calls.append(stage)

        cache.run(stage, "v001", key, [out], work)
        upstream = cache.done_key(stage, "v001")


def test_second_run_does_nothing(paths):
    params = {s: {"x": 1} for s in CHAIN}
    calls = []
    run_chain(paths, params, calls)
    assert calls == CHAIN
    calls.clear()
    run_chain(paths, params, calls)
    assert calls == []


def test_param_change_reruns_stage_and_downstream_only(paths):
    params = {s: {"x": 1} for s in CHAIN}
    run_chain(paths, params, [])
    params["b"] = {"x": 2}
    calls = []
    run_chain(paths, params, calls)
    assert calls == ["b", "c"]


def test_interrupt_leaves_no_done_or_partial(paths):
    params = {s: {"x": 1} for s in CHAIN}
    run_chain(paths, params, [])
    params["b"] = {"x": 2}
    with pytest.raises(KeyboardInterrupt):
        run_chain(paths, params, [], fail_at="b")
    assert not paths.state("b", "v001").exists()
    assert not (paths.cache_dir / "b" / "v001.tmp.txt").exists()
    calls = []
    run_chain(paths, params, calls)
    assert calls == ["b", "c"]


def test_missing_output_is_cache_miss(paths):
    params = {s: {"x": 1} for s in CHAIN}
    run_chain(paths, params, [])
    (paths.cache_dir / "c" / "v001.txt").unlink()
    calls = []
    run_chain(paths, params, calls)
    assert calls == ["c"]


def test_model_id_changes_with_weights(paths):
    cache = StageCache(paths)
    w = paths.models_dir / "m" / "w.bin"
    w.parent.mkdir()
    w.write_bytes(b"1")
    a = cache.model_id(w.parent)
    assert cache.model_id(w.parent) == a
    w.write_bytes(b"22")
    assert cache.model_id(w.parent) != a
