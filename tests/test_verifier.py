"""Unit tests for the independent Khalil prosodic verifier (no torch / network needed)."""

from __future__ import annotations

import pytest

from arabic_poetry.verifier import ArudVerifier, EvalArudVerifier, PoemVerifyResult, VerifyResult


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
    assert res.variant == "tam"
    assert res.arud_tafila == "مَفَاعِلُنْ"
    assert res.darb_tafila == "مَفَاعِلُنْ"
    assert res.darb_class == "maqbud"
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
    assert verifier.is_valid_sadr("إِنَّ الْمُرَبَّعِ فِي السَّمَا", "kamil") is True


def test_sadr_valid_with_multiple_ishba_readings(verifier):
    """Regression: sadrs containing pronoun ـهُ/ـهِ produce 2 readings and must still validate."""
    sadr = "وَيَسْقِيكَ مِنْ عَذْبِ الْفُرَاتِ بِهِ النَّدَى"
    # Even simpler guaranteed Tawil sadr with pronoun بِهِ (preceded by short vowel):
    sadr_tawil = "فَإِنَّ بِهِ عِزًّا يَدُومُ عَلَى الْمَدَى"
    readings = verifier.syllabify_arabic_line(sadr_tawil)
    assert len(readings) == 2
    assert verifier.is_valid_sadr(sadr_tawil, "tawil") is True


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
    assert verifier.analyze_qafiya("الْحَيَاةَ") == ("ة", "fatha", "alif")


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


# =============================================================================
# Regression tests for the 3 Tawil prosody bugs & Khalil classical rules
# =============================================================================

def test_tawil_rejects_non_maqbud_arud_outside_tasri(verifier):
    """Bug #2: Tawil arud is mandatorily maqbud (مَفَاعِلُنْ) outside tasri'."""
    res = verifier.evaluate_bayt(
        "أَلَيْسَ عَلَى الْفَتْحِ الصَّرِيخِ إِذَا مَا",
        "شَرَحْتُ إِلَيْهِ وَالْفُتُوحُ رَمَاكُلُ",
        target_meter="tawil",
    )
    assert res.valid is False
    assert res.min_edit_distance > 0
    assert "invalid_arud_or_variant_mismatch" in res.notes
    assert verifier.is_valid_sadr("أَلَيْسَ عَلَى الْفَتْحِ الصَّرِيخِ إِذَا مَا", "tawil", allow_tasri=False) is False


def test_tawil_allows_genuine_tasri_in_opening_bayt(verifier):
    """Positive control: امرؤ القيس (أَلَا عِمْ صَبَاحًا أَيُّهَا الطَّلَلُ الْبَالِي) uses sahih tasri'."""
    res = verifier.evaluate_bayt(
        "أَلَا عِمْ صَبَاحًا أَيُّهَا الطَّلَلُ الْبَالِي",
        "وَهَلْ يَعِمَنْ مَنْ كَانَ فِي الْعُصُرِ الْخَالِي",
        target_meter="tawil",
    )
    assert res.valid is True
    assert res.is_tasri is True
    assert res.arud_tafila == "مَفَاعِيلُنْ"
    assert res.darb_tafila == "مَفَاعِيلُنْ"
    assert res.darb_class == "sahih"


@pytest.mark.parametrize(
    "broken_ajuz",
    [
        "وَعِنْدَ اللَّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",   # shadda + fatha
        "وَعِنْدَ اللََّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",  # fatha + shadda (reversed Unicode order)
        "وَعِنْدَ اللّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",   # shadda only
        "وَعِنْدَ اللهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",    # unvocalized lam
        "وَعِنْدَ اللّٰهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",   # dagger alif
    ],
)
def test_allah_orthography_and_no_illegal_ha_ishba(verifier, broken_ajuz):
    """Bug #3: اللَّهِ must always carry its spoken long alif and never take pronoun-hā' ishba'."""
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        broken_ajuz,
        target_meter="tawil",
    )
    assert res.valid is False
    assert res.ajuz_weights == "LHHHLHHLHLLHHH"


def test_classical_orthography_and_pronoun_ha_rule(verifier):
    """Verify unwritten alifs, stacked-prefix wasl, silent alif-fariqa, and Khalil hā' ishba'."""
    # Unwritten alif with clitics
    assert verifier.syllabify_arabic_line("وَاللَّهِ", False) == ["HHL"]
    assert verifier.syllabify_arabic_line("بِاللَّهِ", False) == ["HHL"]
    assert verifier.syllabify_arabic_line("لِلَّهِ", False) == ["HHL"]
    assert verifier.syllabify_arabic_line("اللَّهُمَّ", False) == ["HHHL"]
    assert verifier.syllabify_arabic_line("وَهَذَا", True) == ["LHH"]
    assert verifier.syllabify_arabic_line("كَذَلِكَ", False) == ["LHLL"]
    assert verifier.syllabify_arabic_line("وَلَكِنَّهُ", False) == ["LHHLL"]

    # Stacked-prefix hamzat wasl (وَبِالْ / فَبِالْ)
    assert verifier.syllabify_arabic_line("وَبِالْحُكْمَا", True) == ["LHHH"]
    assert verifier.syllabify_arabic_line("وَبِالسَّيْفِ", False) == ["LHHL"]

    # Silent alif-fariqa after ـَوْا and ـُوا
    assert verifier.syllabify_arabic_line("رَأَوْا", False) == ["LH"]
    assert verifier.syllabify_arabic_line("كَتَبُوا", False) == ["LLH"]

    # Pronoun hā' ishba': allowed after short vowel (بِهِ), forbidden after sukun/madd (عَلَيْهِ/فِيهِ/اللَّهِ)
    assert len(verifier.syllabify_arabic_line("بِهِ قَلْبِي")) == 2
    assert len(verifier.syllabify_arabic_line("عَلَيْهِ قَلْبِي")) == 1
    assert len(verifier.syllabify_arabic_line("فِيهِ قَلْبِي")) == 1
    assert len(verifier.syllabify_arabic_line("اللَّهِ قَلْبِي")) == 1


def test_poem_level_darb_consistency(verifier):
    """Bug #1: Mixing Tawil darb مَفَاعِلُنْ with مَفَاعِيلُنْ in one poem must be rejected."""
    b_maqbud = (
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى يَغْدُو الْفَتَى يَتَوَقَّمَا",
    )
    b_sahih = (
        "فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا",
        "بِقَوْلٍ يُرِي الْأَعْدَاءَ عَدْلًا وَبِالْحُكْمَا",
    )
    res = verifier.evaluate_poem([b_maqbud, b_sahih], target_meter="tawil")
    assert isinstance(res, PoemVerifyResult)
    assert res.valid is False
    assert res.valid_bayts == 2  # both individually valid Tawil
    assert res.darb_consistent is False
    assert any("darb mismatch" in e for e in res.errors)

    # Consistent Mu'allaqa opening (both maqbud مَفَاعِلُنْ) must pass!
    ok_poem = verifier.evaluate_poem(
        [
            ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
            ("فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا", "لِمَا نَسَجَتْهَا مِنْ جَنُوبٍ وَشَمْأَلِ"),
        ],
        target_meter="tawil",
    )
    assert ok_poem.valid is True
    assert ok_poem.darb_consistent is True
    assert ok_poem.darb_class == "maqbud"


def test_rejects_tam_majzu_mismatch_within_single_bayt(verifier):
    """A bayt must never mix a majzu sadr (3 feet) with a tam ajuz (4 feet)."""
    res = verifier.evaluate_bayt(
        "مُسْتَفْعِلُنْ فَاعِلُنْ مُسْتَفْعِلُنْ",  # 3 feet (majzu basit)
        "فِي حَدِّهِ الْحَدُّ بَيْنَ الْجِدِّ وَاللَّعِبِ",  # 4 feet (tam basit)
        target_meter="basit",
    )
    assert res.valid is False


@pytest.mark.parametrize(
    ("meter", "sadr", "ajuz"),
    [
        ("tawil", "سَتُبْدِي لَكَ الْأَيَّامُ مَا كُنْتَ جَاهِلًا", "وَيَأْتِيكَ بِالْأَخْبَارِ مَنْ لَمْ تُزَوِّدِ"),
        ("tawil", "عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ", "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ"),
        ("tawil", "سَلِي إِنْ جَهِلْتِ النَّاسَ عَنَّا وَعَنْهُمُ", "فَلَيْسَ سَوَاءً عَالِمٌ وَجَهُولُ"),
        ("basit", "السَّيْفُ أَصْدَقُ أَنْبَاءً مِنَ الْكُتُبِ", "فِي حَدِّهِ الْحَدُّ بَيْنَ الْجِدِّ وَاللَّعِبِ"),
        ("basit", "الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي", "وَالسَّيْفُ وَالرُّمْحُ وَالْقِرْطَاسُ وَالْقَلَمُ"),
        ("basit", "بَانَتْ سُعَادُ فَقَلْبِي الْيَوْمَ مَتْبُولُ", "مُتَيَّمٌ إِثْرَهَا لَمْ يُفْدَ مَكْبُولُ"),
        ("kamil", "إِنَّ الَّذِي سَمَكَ السَّمَاءَ بَنَى لَنَا", "بَيْتًا دَعَائِمُهُ أَعَزُّ وَأَطْوَلُ"),
        ("wafir", "أَلَا هُبِّي بِصَحْنِكِ فَاصْبَحِينَا", "وَلَا تُبْقِي خُمُورَ الْأَنْدَرِينَا"),
        ("khafif", "صُنْتُ نَفْسِي عَمَّا يُدَنِّسُ نَفْسِي", "وَتَرَفَّعْتُ عَنْ جَدَا كُلِّ جِبْسِ"),
        ("mutaqarib", "إِذَا الشَّعْبُ يَوْمًا أَرَادَ الْحَيَاةَ", "فَلَا بُدَّ أَنْ يَسْتَجِيبَ الْقَدَرْ"),
        ("mutaqarib", "وَيَأْوِي إِلَى نِسْوَةٍ بَائِسَاتٍ", "وَشُعْثٍ مَرَاضِيعَ مِثْلِ السَّعَالْ"),
        ("ramal", "جَادَكَ الْغَيْثُ إِذَا الْغَيْثُ هَمَى", "يَا زَمَانَ الْوَصْلِ بِالْأَنْدَلُسِ"),
        ("sari", "يَا أَيُّهَا الزَّارِي عَلَى عُمَرٍ", "قَدْ قُلْتَ فِيهِ غَيْرَ مَا تَعْلَمُ"),
        ("sari", "أَزْمَانَ سَلْمَى لَا يَرَى مِثْلَهَاـ", "ـالرَّاؤُونَ فِي شَامٍ وَلَا فِي عِرَاقْ"),
        ("rajaz", "قَالَ مُحَمَّدٌ هُوَ ابْنُ مَالِكِ", "أَحْمَدُ رَبِّي اللَّهَ خَيْرَ مَالِكِ"),
    ],
)
def test_classical_masterpieces(verifier, meter, sadr, ajuz):
    res = verifier.evaluate_bayt(sadr, ajuz, target_meter=meter)
    assert res.valid is True, (meter, res)
    assert res.detected_meter == meter
    assert res.prosody_score == 100
    assert res.khalil_circle is not None
    assert res.sadr_arud_writing and res.ajuz_arud_writing
    assert len(res.sadr_zihafat) == len(res.sadr_tafail)
    assert len(res.ajuz_zihafat) == len(res.ajuz_tafail)


def test_khalil_scholarly_diagnostics_and_qafiya_anatomy(verifier):
    """Test Arud writing, Khalil symbols, zihaf labels, qafiya name/ta'sis, and break diagnosis."""
    # Imru al-Qays Mu'allaqa: دائرة المختلف، قافية مطلقة متداركة، تفعيلة مقبوضة
    res = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        target_meter="tawil",
    )
    assert res.khalil_circle == "دائرة المختلف"
    assert res.sadr_zihafat == ["سالمة", "سالمة", "سالمة", "قبض"]
    assert res.ajuz_zihafat == ["سالمة", "سالمة", "قبض", "قبض"]
    assert "حَبِيبِنْ" in res.sadr_arud_writing
    assert res.qafiya_info["type"] == "مطلقة (متحركة)"
    assert "المتدارك" in str(res.qafiya_info["name"])
    assert res.qafiya_info["tasis"] is False

    # Ta'sis detection: نَوَاهِلٌ / مَنَازِلِ / قَائِمِ (alif separated from rawi by 1 consonant)
    q_tasis = verifier.analyze_qafiya_full("مَنَازِلِ", "LHLH")
    assert q_tasis["tasis"] is True
    assert q_tasis["dakhil"] == "ز"

    # Pinpoint break diagnosis on Bug #3 (وَعِنْدَ اللَّهِ ...)
    broken = verifier.evaluate_bayt(
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "وَعِنْدَ اللَّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",
        target_meter="tawil",
    )
    assert broken.valid is False
    assert broken.prosody_score < 100
    assert any("العجز" in d and "#2" in d for d in broken.diagnosis), broken.diagnosis

    # Low vocalization warning on unvocalized Arabic
    unvoc = verifier.evaluate_bayt("هذا بيت شعر جديد", "ليس له وزن ولا قافية", target_meter="tawil")
    assert unvoc.vocalization_ratio < 0.2
    assert "low_vocalization" in unvoc.notes
    assert any("نسبة التشكيل" in d for d in unvoc.diagnosis)


def test_audit_3491_five_khalil_hardening_fixes(verifier):
    """Regression tests for the 5 subtle Khalil gaps uncovered in the 3,491-verse audit."""
    # 1. Khafif: طيّ مُسْتَفْعِ لُنْ (HLLH) is forbidden because تَفْعِ is a watad mafruq
    r_khafif = verifier.evaluate_bayt(
        "عِنْدَ مَا أَنْزَلْتُهُ فِيكَ دَخِيلُ",
        "وَتَرَكْتُ الزَّمَانَ فِيكَ انْتِمَاعًا",
        target_meter="khafif",
    )
    assert r_khafif.valid is False

    # 2. Qafiya: pronoun ه/ها after a SUKUN consonant -> ه itself is the rawi!
    assert verifier.analyze_qafiya("بِالْمَعَالِي فَانْتَفَتْهُ")[0] == "ه"
    assert verifier.analyze_qafiya("فَلَمْ تَعُقْهَا")[0] == "ه"
    assert verifier.analyze_qafiya("لَمْ أُبَدِّدْهُ")[0] == "ه"
    assert verifier.analyze_qafiya("غَدًا مُرْهْ")[0] == "ه"
    # Positive control: ه after a voweled letter is still wasl
    assert verifier.analyze_qafiya("عِرْضُهُ")[0] == "ض"
    assert verifier.analyze_qafiya("شَوَاهِدُهَا")[0] == "د"

    # 3. Corrupted diacritics + bare الرَّحْمَنْ expansion
    r_alif_v = verifier.evaluate_bayt(
        "مَا أَبْرَدَتْ أَمْثَالُهَا لَا تَعْتَلِي",
        "وَلَا تَعِيبُ الرُّكْنَ وَالسَّفْلَاَلُ",
        target_meter="rajaz",
    )
    assert r_alif_v.valid is False and "corrupted_diacritics" in r_alif_v.notes

    r_suk_alif = verifier.evaluate_bayt(
        "هُمُ الْفَتَيَاتُ بِالْأَحَايِينِ بَعْدَكُمْ",
        "إِذَا سَاءَكُمْ رَبُّ الْعَلَاءِ مُحَرَّقْا",
        target_meter="tawil",
    )
    assert r_suk_alif.valid is False and "corrupted_diacritics" in r_suk_alif.notes

    r_rahman = verifier.evaluate_bayt(
        "وَقَدْ نَابَ أَبِي الرَّحْمَنْ",
        "وَقَدْ وَلَّى عَلَى قَيْعَهْ",
        target_meter="hazaj",
    )
    assert r_rahman.valid is False

    # 4. Dangling definite article (الْ / وَالْ) at end of non-tadwir sadr
    r_al = verifier.evaluate_bayt(
        "يَعْقِدُ الصَّالِحَاتِ وَاللَّوْمَ وَالْ",
        "تَنْقُلُ النَّاسُ بِالْمَطَالِحِ وَاللَّسْ",
        target_meter="khafif",
    )
    assert r_al.valid is False and "dangling_sadr_article" in r_al.notes

    # 5. Heavy licenses blocked by default (Kamil HH arud, Hazaj qabd, opening thalm) + Kaff (فاعلاتُ) allowed in Ramal/Khafif
    r_kamil_hh = verifier.evaluate_bayt(
        "وَأَخُو الْقَبُولِ لِأَوَّلِ الْعَصْرِ",
        "حَتَّى تُقَالَ الدَّهْرُ وَالطَّرْسُ",
        target_meter="kamil",
    )
    assert r_kamil_hh.valid is False

    r_hazaj_qabd = verifier.evaluate_bayt(
        "أَقُولُ مِنْكَ مَا اسْتَرْشِدْ",
        "وَمِنْ لَيْلَى وَمَا اسْتَعْدِدْ",
        target_meter="hazaj",
    )
    assert r_hazaj_qabd.valid is False

    r_ramal_kaff = verifier.evaluate_bayt(
        "وَاسْتَقَامُوا وَاسْتَقَامُوا وَابْتَغَى",
        "جَرَحًا فَالْقَوْمُ كُلُّهُمْ أَمَامُ",
        target_meter="ramal",
    )
    assert r_ramal_kaff.valid is True


