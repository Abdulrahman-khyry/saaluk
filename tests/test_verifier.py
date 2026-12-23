"""Unit tests for the independent prosodic verifier (no torch / network needed)."""

from __future__ import annotations

import pytest

from arabic_poetry.verifier import ArudVerifier, EvalArudVerifier, VerifyResult


@pytest.fixture(scope="module")
def verifier() -> ArudVerifier:
    return ArudVerifier()


def test_alias_and_result_type(verifier):
    assert ArudVerifier is EvalArudVerifier
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        target_meter="tawil",
    )
    assert isinstance(res, VerifyResult)


def test_imru_al_qays_opening_tawil(verifier):
    """امرؤ القيس: قفا نبك من ذكرى حبيب ومنزلِ / بسقط اللوى بين الدخول فحوملِ"""
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        target_meter="tawil",
    )
    assert res.valid is True
    assert res.detected_meter == "tawil"
    assert res.detected_meter_ar == "الطويل"
    assert res.min_edit_distance == 0
    assert res.sadr_tafail == ["فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُنْ", "مَفَاعِلُنْ"]
    assert res.ajuz_tafail == ["فَعُولُنْ", "مَفَاعِيلُنْ", "فَعُولُ", "مَفَاعِلُنْ"]
    assert res.rawi == "ل"
    assert res.rawi_haraka == "kasra"


def test_wrong_meter_is_rejected(verifier):
    """The same tawil verse must fail when basit is requested (detected meter is still tawil)."""
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        target_meter="basit",
    )
    assert res.valid is False
    assert res.detected_meter == "tawil"


def test_kamil_verse(verifier):
    """وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ / مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"""
    res = verifier.evaluate_bayt(
        "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
        "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
        target_meter="kamil",
    )
    assert res.valid is True
    assert res.detected_meter == "kamil"
    assert res.rawi == "م"
    assert res.rawi_haraka == "kasra"


def test_kamil_sadr_lattice(verifier):
    """Sadr sanity check used by the branched generator."""
    syl = verifier.syllabify_arabic_line("إِنَّ الْمُرَبَّعِ فِي السَّمَا")
    assert verifier.closest_meter_distance("".join(syl), "kamil") == 0


def test_unvocalized_text_is_rejected(verifier):
    res = verifier.evaluate_bayt("هذا بيت شعر جديد", "ليس له وزن ولا قافية", target_meter="tawil")
    assert res.valid is False
    assert res.detected_meter is None
    assert res.min_edit_distance > 0


def test_auto_detect_without_target(verifier):
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
    )
    assert res.valid is True
    assert res.detected_meter == "tawil"


def test_qafiya_analysis(verifier):
    assert verifier.analyze_qafiya("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ") == ("ل", "kasra", None)
    assert verifier.analyze_qafiya("الْكِتَابُ") == ("ب", "damma", "alif")
    assert verifier.analyze_qafiya("دَمِي") == ("م", "kasra", None)


def test_phrase_attached_analyses(verifier):
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        target_meter="tawil",
    )
    assert res.sadr_weights == "LHHLHHHLHHLHLH"
    assert res.ajuz_weights == "LHHLHHHLHLLHLH"


def test_grammar_covers_16_meters(verifier):
    expected = {
        "tawil", "madid", "basit", "wafir", "kamil", "hazaj", "rajaz", "ramal",
        "sari", "munsarih", "khafif", "mudari", "muqtadab", "mujtath", "mutaqarib", "mutadarak",
    }
    assert expected.issubset(set(verifier._grammar.keys()))
