"""V5：§1.5 分類規則的邊界值與優先順序（singing > screaming > neutral > rejected）。"""
import copy

import pytest

from ttsizer.core.export_classify import DEFAULT_RULES, classify, merge_rules

RULES = merge_rules(None)
BASE_RMS = -20.0


def rec(**kw):
    """預設是一筆 T1；kw 用「區段.欄位」覆寫。"""
    r = {
        "speaker": {"cos_sim": 0.80},
        "audio_events": {"speech": 0.95, "singing": 0.0, "music": 0.0, "screaming": 0.0, "shout": 0.0, "laughter": 0.0},
        "emotion": {"top_label": "neutral", "scores": {"neutral": 0.90, "happy": 0.05, "angry": 0.0, "fearful": 0.0, "surprised": 0.0}},
        "acoustic": {"clipping_ratio": 0.0, "rms_db": -20.0},
        "asr": {"text": "今日はいい天気ですね", "cps": 5.0, "text_len": 10, "max_repeat": 1},
    }
    for path, value in kw.items():
        sec, _, key = path.partition("__")
        if key:
            r[sec][key] = value
        else:
            r[sec] = value
    return r


def cat(r, baseline=BASE_RMS):
    c, t, _ = classify(r, RULES, baseline)
    return f"{c}/{t}" if t else c


def emo(top, **scores):
    s = {"neutral": 0.0, "happy": 0.0, "angry": 0.0, "fearful": 0.0, "surprised": 0.0}
    s.update(scores)
    return {"top_label": top, "scores": s}


def test_base_is_t1():
    assert cat(rec()) == "neutral/T1"


@pytest.mark.parametrize("below, above", [(0.4999, 0.50)])
def test_spk_min(below, above):
    assert cat(rec(speaker={"cos_sim": below})) == "rejected"
    # 0.50 進入範圍：唱歌片段可以成立
    assert cat(rec(speaker={"cos_sim": above}, audio_events__singing=0.9)) == "singing"


@pytest.mark.parametrize("field, thr", [("singing", 0.25), ("music", 0.35)])
def test_singing_thresholds(field, thr):
    assert cat(rec(**{f"audio_events__{field}": thr})) == "singing"
    assert cat(rec(**{f"audio_events__{field}": thr - 0.0001})) != "singing"


@pytest.mark.parametrize("field, thr", [("screaming", 0.20), ("shout", 0.25)])
def test_screaming_ced(field, thr):
    assert cat(rec(**{f"audio_events__{field}": thr})) == "screaming"
    assert cat(rec(**{f"audio_events__{field}": thr - 0.0001})) != "screaming"


def test_screaming_clipping():
    assert cat(rec(acoustic={"clipping_ratio": 0.005, "rms_db": -20.0})) == "screaming"
    assert cat(rec(acoustic={"clipping_ratio": 0.0049, "rms_db": -20.0})) != "screaming"


@pytest.mark.parametrize("label", ["angry", "fearful", "surprised"])
def test_screaming_emotion_needs_prob_and_loudness(label):
    loud = {"clipping_ratio": 0.0, "rms_db": BASE_RMS + 6.0}
    quiet = {"clipping_ratio": 0.0, "rms_db": BASE_RMS + 5.99}
    assert cat(rec(emotion=emo(label, **{label: 0.70}), acoustic=loud)) == "screaming"
    assert cat(rec(emotion=emo(label, **{label: 0.6999}), acoustic=loud)) != "screaming"
    assert cat(rec(emotion=emo(label, **{label: 0.90}), acoustic=quiet)) != "screaming"
    assert cat(rec(emotion=emo(label, **{label: 0.90}), acoustic=loud), baseline=None) != "screaming"


def test_priority_singing_over_screaming():
    assert cat(rec(audio_events__singing=0.5, audio_events__screaming=0.9)) == "singing"


def test_priority_screaming_over_neutral():
    assert cat(rec(audio_events__shout=0.5)) == "screaming"


def test_neutral_gate_speech():
    assert cat(rec(audio_events__speech=0.5999)) == "rejected"
    assert cat(rec(audio_events__speech=0.60)) == "neutral/T1"


def test_neutral_gate_spk():
    assert cat(rec(speaker={"cos_sim": 0.6499})) == "rejected"
    assert cat(rec(speaker={"cos_sim": 0.65})) == "neutral/T3"


@pytest.mark.parametrize("asr, reason", [
    (None, "asr_missing"),
    ({"text": " ", "cps": 0.0, "text_len": 0, "max_repeat": 0}, "asr_empty"),
    ({"text": "あ" * 50, "cps": 20.01, "text_len": 50, "max_repeat": 1}, "asr_garbled"),
    ({"text": "ははははははははははは", "cps": 5.0, "text_len": 11, "max_repeat": 10}, "asr_garbled"),
])
def test_asr_problems_rejected(asr, reason):
    assert classify(rec(asr=asr), RULES, BASE_RMS) == ("rejected", None, reason)


def test_asr_garbled_boundaries_not_rejected():
    assert cat(rec(asr={"text": "x", "cps": 20.0, "text_len": 1, "max_repeat": 9})) == "neutral/T3"


# --- T1 邊界：每項落在 T1 外 → 降為 T2（其他條件都還符合 T2） ---
@pytest.mark.parametrize("override, expected", [
    ({"speaker": {"cos_sim": 0.75}}, "neutral/T1"),
    ({"speaker": {"cos_sim": 0.7499}}, "neutral/T2"),
    ({"emotion": emo("neutral", neutral=0.70)}, "neutral/T1"),
    ({"emotion": emo("neutral", neutral=0.6999)}, "neutral/T2"),
    ({"audio_events__laughter": 0.0999}, "neutral/T1"),
    ({"audio_events__laughter": 0.10}, "neutral/T2"),
    ({"audio_events__singing": 0.0499}, "neutral/T1"),
    ({"audio_events__singing": 0.05}, "neutral/T2"),
    ({"audio_events__screaming": 0.0499}, "neutral/T1"),
    ({"audio_events__screaming": 0.05}, "neutral/T2"),
    ({"acoustic": {"clipping_ratio": 0.0001, "rms_db": -20.0}}, "neutral/T2"),
    ({"asr": {"text": "x", "cps": 2.5, "text_len": 5, "max_repeat": 1}}, "neutral/T1"),
    ({"asr": {"text": "x", "cps": 2.4999, "text_len": 5, "max_repeat": 1}}, "neutral/T2"),
    ({"asr": {"text": "x", "cps": 9.0, "text_len": 5, "max_repeat": 1}}, "neutral/T1"),
    ({"asr": {"text": "x", "cps": 9.0001, "text_len": 5, "max_repeat": 1}}, "neutral/T2"),
    ({"asr": {"text": "x", "cps": 5.0, "text_len": 5, "max_repeat": 3}}, "neutral/T1"),
    ({"asr": {"text": "x", "cps": 5.0, "text_len": 5, "max_repeat": 4}}, "neutral/T2"),
])
def test_t1_boundaries(override, expected):
    assert cat(rec(**override)) == expected


# --- T2 邊界：從一筆 T2 出發，每項落在 T2 外 → 降為 T3 ---
def t2(**kw):
    base = {"speaker": {"cos_sim": 0.72}, "emotion": emo("neutral", neutral=0.40, happy=0.30)}
    base.update(kw)
    return rec(**base)


@pytest.mark.parametrize("override, expected", [
    ({}, "neutral/T2"),
    ({"speaker": {"cos_sim": 0.70}}, "neutral/T2"),
    ({"speaker": {"cos_sim": 0.6999}}, "neutral/T3"),
    ({"emotion": emo("neutral", neutral=0.40, happy=0.25)}, "neutral/T2"),
    ({"emotion": emo("neutral", neutral=0.40, happy=0.2499)}, "neutral/T3"),
    ({"audio_events__laughter": 0.2499}, "neutral/T2"),
    ({"audio_events__laughter": 0.25}, "neutral/T3"),
    ({"audio_events__singing": 0.0999}, "neutral/T2"),
    ({"audio_events__singing": 0.10}, "neutral/T3"),
    ({"audio_events__screaming": 0.0999}, "neutral/T2"),
    ({"audio_events__screaming": 0.10}, "neutral/T3"),
    ({"acoustic": {"clipping_ratio": 0.00099, "rms_db": -20.0}}, "neutral/T2"),
    ({"acoustic": {"clipping_ratio": 0.001, "rms_db": -20.0}}, "neutral/T3"),
    ({"asr": {"text": "x", "cps": 2.0, "text_len": 5, "max_repeat": 1}}, "neutral/T2"),
    ({"asr": {"text": "x", "cps": 1.9999, "text_len": 5, "max_repeat": 1}}, "neutral/T3"),
    ({"asr": {"text": "x", "cps": 10.0, "text_len": 5, "max_repeat": 1}}, "neutral/T2"),
    ({"asr": {"text": "x", "cps": 10.0001, "text_len": 5, "max_repeat": 1}}, "neutral/T3"),
])
def test_t2_boundaries(override, expected):
    assert cat(t2(**override)) == expected


def test_merge_rules_overrides_nested_only():
    r = merge_rules({"T1": {"spk_min": 0.8}, "rules_version": "r2"})
    assert r["T1"]["spk_min"] == 0.8 and r["T1"]["emo_neutral"] == DEFAULT_RULES["T1"]["emo_neutral"]
    assert r["rules_version"] == "r2"
    assert DEFAULT_RULES["T1"]["spk_min"] == 0.75  # 不改到預設值
    assert copy.deepcopy(r) == r
