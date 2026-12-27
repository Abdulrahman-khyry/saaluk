"""Tests for Classical Arabic Nahw, Diacritics & Surface Fluency Auditor (zero torch)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
APP_DIR = REPO_ROOT / "app"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from arabic_poetry.fluency import ArabicFluencyAuditor, FluencyResult, PoemFluencyResult


@pytest.fixture(scope="module")
def auditor() -> ArabicFluencyAuditor:
    return ArabicFluencyAuditor()


# ---------------------------------------------------------------------------
# 1. Mirror parity between src/arabic_poetry/fluency.py and app/core/fluency.py
# ---------------------------------------------------------------------------

def test_src_and_app_fluency_are_identical() -> None:
    src_text = (SRC_DIR / "arabic_poetry" / "fluency.py").read_text(encoding="utf-8")
    app_text = (APP_DIR / "core" / "fluency.py").read_text(encoding="utf-8")
    assert src_text == app_text


# ---------------------------------------------------------------------------
# 2. Zero false positives on classical Arabic masterpieces & tricky Nahw cases
# ---------------------------------------------------------------------------

CLASSICAL_MASTERPIECES = [
    ("Imru al-Qays 1 (Tawil)", "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
    ("Imru al-Qays 2 (defective jussive لَمْ يَعْفُ)", "فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا", "لِمَا نَسَجَتْهَا مِنْ جَنُوبٍ وَشَمْأَلِ"),
    ("Imru al-Qays 3 (alif-itlaq)", "أَلَا عِمْ صَبَاحًا أَيُّهَا الطَّلَلُ الْبَالِي", "وَهَلْ يَعِمَنْ مَنْ كَانَ فِي الْعُصُرِ الْخَالِي"),
    ("Antara (Kamil)", "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ", "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"),
    ("Abu Tammam (Basit)", "السَّيْفُ أَصْدَقُ أَنْبَاءً مِنَ الْكُتُبِ", "فِي حَدِّهِ الْحَدُّ بَيْنَ الْجِدِّ وَاللَّعِبِ"),
    ("Al-Mutanabbi (Basit)", "الْخَيْلُ وَاللَّيْلُ وَالْبَيْدَاءُ تَعْرِفُنِي", "وَالسَّيْفُ وَالرُّمْحُ وَالْقِرْطَاسُ وَالْقَلَمُ"),
    ("Al-Mutanabbi (Kamil)", "عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ", "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ"),
    ("Al-Mutanabbi (Tawil)", "إِذَا غَامَرْتَ فِي شَرَفٍ مَرُومِ", "فَلَا تَقْنَعْ بِمَا دُونَ النُّجُومِ"),
    ("Al-Khansa (Basit)", "أَعَيْنَيَّ جُودَا وَلَا تَجْمُدَا", "أَلَا تَبْكِيَانِ لِصَخْرِ النَّدَى"),
    ("Amr ibn Kulthum (Wafir)", "أَلَا هُبِّي بِصَحْنِكِ فَاصْبَحِينَا", "وَلَا تُبْقِي خُمُورَ الْأَنْدَرِينَا"),
    ("Tarafa (Tawil)", "لِخَوْلَةَ أَطْلَالٌ بِبُرْقَةِ ثَهْمَدِ", "تَلُوحُ كَبَاقِي الْوَشْمِ فِي ظَاهِرِ الْيَدِ"),
    ("Zuhayr (Tawil, medial ال + tanwin بَالِغًا)", "وَمَنْ يَجْعَلِ الْمَعْرُوفَ فِي غَيْرِ أَهْلِهِ", "يَكُنْ حَمْدُهُ ذَمًّا عَلَيْهِ وَيَنْدَمِ"),
    ("Medial ال with tanwin (بَالِغًا / وَالِدًا)", "رَأَيْتُ الْمَجْدَ فِي الْأَيَّامِ بَالِغًا", "وَقَدْ أَضْحَى لِكُلِّ الْخَلْقِ وَالِدًا"),
    ("Definite invariant (الَّذِي / الَّذِينَ) + plural/dual", "سَلَامٌ عَلَى الَّذِينَ مَضَوْا كِرَامًا", "وَعَنْ ذِكْرِ الْمُقِيمِينَ فِي الْعَالَمِينَ"),
    ("Interrogative مَنْ + definite nominative", "وَمَنْ الْكَرِيمُ إِذَا دَجَا لَيْلُ الْوَغَى", "فَالسَّيْفُ يُنْبِئُ عَنْ عُلَا الْفُرْسَانِ"),
    ("Defective jussives (يَدْعُ/يَرْجُ/يَغْزُ) & doubled (يَشُدَّ)", "وَلَمْ يَدْعُ إِلَّا اللَّهَ فِي كُلِّ كُرْبَةٍ", "وَلَمْ يَرْجُ غَيْرَ الْمَجْدِ حِينَ يَشُدُّ"),
    ("Pronoun-suffixed prepositions (فِيَّ / عَلَيَّ) + nominative", "فِيَّ الشَّوْقُ يَغْلِي وَالْجَوَى مُتَوَقِّدٌ", "وَعَلَيَّ الدَّيْنُ يَبْقَى لِلْكِرَامِ مُخَلَّدَا"),
    ("Verb عَنَّ (shadda) + nominative subject", "عَنَّ الْخَيَالُ بِلَيْلٍ طَالَ مَوْعِدُهُ", "وَمَنَّ الْكَرِيمُ بِجُودٍ لَا يُقَارَنُ"),
    ("Noun أَلَمٌ (pain) & past verb لَمَّ / أَلَمَّ before present verb", "بِي أَلَمٌ يَجُولُ فِي الصَّدْرِ دَائِمًا", "أَلَمَّ يَزُورُ الطَّيْفُ قَلْبِي الْمُتَيَّمَا"),
    ("Jussive with plural pronoun damma (لَمْ يَأْتِكُمُ / لَمْ يَنْصُرْهُمُ)", "وَلَمْ يَأْتِكُمُ النَّذِيرُ بِغَفْلَةٍ", "فَلَمْ يَنْصُرْهُمُ الْقَوْمُ فِي يَوْمِ الْوَغَى"),
    ("Form VIII indefinite masdars (الْتِفَاتًا / الْتِزَامًا / الْتِقَاءً)", "مَضَى فِي الدَّرْبِ لَا يُبْدِي الْتِفَاتًا", "وَصَارَ بِالْتِزَامٍ يَرْتَجِي الْتِقَاءً"),
    ("Attached لِلْـ with invariant (لِلْآنَ / وَلِلَّذِينَ)", "بَقِيتُ لِلْآنَ فِي شَوْقٍ وَتَذْكَارِ", "وَلِلَّذِينَ مَضَوْا فِي الْمَجْدِ أَشْعَارِي"),
    ("Compound number 11-19 (فِي الْخَمْسَةَ عَشَرَ)", "مَكَثْنَا فِي الْخَمْسَةَ عَشَرَ يَوْمًا", "نُقَاسِمُ الْكِرَامَ الزَّادَ وَالْأَمْنَا"),
    ("Classical Kufan مِنْ عَلَى", "نَزَلَ الْفَارِسُ مِنْ عَلَى ظَهْرِ جَوَادِهِ", "وَمَضَى إِلَى سَاحِ الْوَغَى مُتَقَدِّمَا"),
    ("Valid jussive/imperative fakk al-idgham (أَحْبِبْ / يَضْلِلْ / احْلِلْ)", "أَحْبِبْ بِقَوْمٍ وَمَنْ يَضْلِلْ فَلَا سَنَدٌ", "وَاحْلِلْ بِدَارٍ لِهَذَا الْخَلِيفَةِ الْمَجْدُ"),
    ("Valid إِنْ conditional + nominative & أَنَّ verb + nominative & إِنَّ + جمع مؤنث سالم", "إِنِ الْحُكْمُ إِلَّا لِلَّهِ وَأَنَّ الْجَرِيحُ", "وَإِنَّ الصَّالِحَاتِ الْبَاقِيَاتُ خَيْرُ ذُخْرِ"),
    ("Tanwin fath on final alif/maqsura (صَبْراً / صَبْرَاً / هُدَىً)", "صَبْراً جَمِيلَاً فَكُلُّ ذِي أَمَلٍ", "يَلْقَى هُدَىً وَفِيٌّ الْمَرْءُ وَمَنْ الْكَرِيمُ"),
    ("Attached لِلَّـ / وَلِلْـ / فَلِلشَّـ genitive", "لِلَّيْلِ سِرٌّ وَلِلْمَجْدِ بَابٌ", "فَلِلشَّمْسِ نُورٌ وَلِلَّهِ أَمْرٌ"),
]


@pytest.mark.parametrize("label,sadr,ajuz", CLASSICAL_MASTERPIECES)
def test_classical_masterpieces_have_zero_hard_errors(
    auditor: ArabicFluencyAuditor, label: str, sadr: str, ajuz: str
) -> None:
    res = auditor.audit_bayt(sadr, ajuz)
    assert isinstance(res, FluencyResult)
    assert res.ok, f"{label} had false-positive hard errors: {res.hard_errors}"


# ---------------------------------------------------------------------------
# 3. Hard Nahw, Diacritic & Orthography Error Detection
# ---------------------------------------------------------------------------

HARD_ERROR_CASES = [
    ("al + tanwin (الْجَمْعٍ)", "مَضَيْتُ إِلَى الْجَمْعٍ بِكُلِّ شَجَاعَةٍ", "وَقَدْ سَارَ فِي الدُّنْيَا بِغَيْرِ تَرَدُّدِ", "التنوين"),
    ("al + tanwin with prefix (وَالْبَحْرٌ)", "وَالْبَحْرٌ يَزْخَرُ بِالْمَوَاهِبِ وَالنَّدَى", "وَالْغَيْثُ يَهْمِي فِي الدِّيَارِ وَيَغْدُو", "التنوين"),
    ("prep + definite nominative (فِي الْبَيْتُ)", "سَكَنْتُ فِي الْبَيْتُ الْكَرِيمِ مُمَجَّدًا", "وَقَدْ طَابَ لِي فِيهِ الْمَقَامُ وَطَالَا", "رفع المجرور"),
    ("prep + definite accusative (مِنَ الْمَجْدَ)", "نَهَلْتُ مِنَ الْمَجْدَ الْعَظِيمِ مَآثِرًا", "وَسِرْتُ عَلَى نَهْجِ الْكِرَامِ طَوِيلَا", "نصب المجرور"),
    ("attached prep + definite nominative (بِالْمَجْدُ)", "سَمَوْتُ بِالْمَجْدُ التَّلِيدِ عَلَى الْوَرَى", "وَأَبْقَيْتُ ذِكْرًا فِي الزَّمَانِ جَمِيلَا", "رفع المجرور"),
    ("attached li + definite accusative (لِلْمَجْدَ)", "سَعَيْتُ لِلْمَجْدَ الَّذِي لَا يَنْقَضِي", "وَخُضْتُ غِمَارَ الْحَرْبِ دُونَ تَوَقُّفِ", "نصب المجرور"),
    ("jussive لَمْ + indicative damma (لَمْ أُبِيْحُ)", "وَلَمْ أُبِيْحُ سِرَّ الْقَلْبِ يَوْمًا لِحَاسِدٍ", "وَلَا خُنْتُ عَهْدًا لِلصَّدِيقِ الْمُقَرَّبِ", "رفع الفعل المضارع"),
    ("jussive لَمْ + hollow damma (لَمْ يَكُنُ)", "وَلَمْ يَكُنُ الْبَاغِي بِمَأْمَنِ غَدْرِهِ", "وَلَا نَالَ فِي دَارِ الْفَنَاءِ مُرَادَهُ", "رفع الفعل المضارع"),
    ("corrupted vowel on bare alif (وَالسَّفْلَاَلُ)", "تَرَى وَالسَّفْلَاَلُ فِي الدَّارِ مُظْلِمٌ", "وَقَدْ غَابَ عَنْهُ النُّورُ فِي كُلِّ مَشْهَدِ", "ألف عارية"),
    ("sukun before madd alif (مُحَرَّقْا)", "وَقَلْبُ الْمُعَنَّى قَدْ غَدَا مُحَرَّقْا", "وَلَمْ يَبْقَ مِنْهُ غَيْرُ ذِكْرَى تَجَدَّدُ", "سكون متبوع بألف مد"),
    ("double sukun internal (وَاحْلْلْا)", "دَعَا وَاحْلْلْا فِي رَبْعِ قَوْمٍ كَرَائِمٍ", "فَلَمْ يَلْقَ إِلَّا الْجُودَ مِنْ كُلِّ مَاجِدِ", "ساكنين"),
    ("shadda + sukun on same letter", "رَأَيْتُ الْحَقّْ يَعْلُو فَوْقَ كُلِّ مَكَانَةٍ", "وَيَبْقَى سَنَاهُ فِي الْعُيُونِ مُخَلَّدَا", "الشدة والسكون"),
    ("conflicting primary vowels", "سَرَى اللَّيْلُ بِالْبَدْرُِ الْمُنِيرِ عَلَى الرُّبَا", "فَأَشْرَقَ نُورٌ فِي الدُّجَى يَتَلَأْلَأُ", "تشكيل متضارب"),
    ("mid-word ta marbuta (رَحْمَةُهُ)", "أَفَاضَ عَلَيْنَا رَحْمَةُهُ وَعَطَاءَهُ", "فَعِشْنَا بِخَيْرٍ فِي ظِلَالِ نَعِيمِهِ", "تاء مربوطة"),
    ("mid-word alif maqsura (هُدَىهُ)", "تَبِعْنَا هُدَىهُ فِي الدُّرُوبِ جَمِيعِهَا", "فَكَانَ لَنَا نُورًا يَضِيءُ سَبِيلَنَا", "ألف مقصورة"),
    ("corrupted اأ spelling (رِيَاأَ)", "تَرَكْتُ رِيَاأَ النَّاسِ فِي كُلِّ مَجْلِسٍ", "وَعِشْتُ نَقِيَّ الْقَلْبِ دُونَ تَكَلُّفِ", "إملاء فاسد"),
    ("consecutive prepositions (فِي عَلَى)", "أَتَيْتُ فِي عَلَى السَّفْحِ الْبَعِيدِ مُبَادِرًا", "لِأَلْقَى حَبِيبًا فِي الدِّيَارِ مُقِيمَا", "تتابع حرفَي جر"),
    ("dangling article at sadr end (الْ)", "مَشَيْنَا إِلَى سَاحِ الْوَغَى وَسُيُوفُنَا الْ", "بَوَارِقُ تَهْوِي فَوْقَ هَامِ الْمُعَانِدِ", "بتر أداة"),
    ("dangling function word at ajuz end (فِي)", "قَضَيْنَا لَيَالِي الْعُمْرِ فِي طَلَبِ الْعُلَا", "وَخُضْنَا بِحَارَ الشَّوْقِ وَالْحُبِّ فِي", "نهاية بيت معلّقة"),
    ("masculine demonstrative + feminine noun (هَذَا الْخِلَافَةُ)", "هَذَا الْخِلَافَةُ الَّتِي فِيهَا الْوَرَى", "وَالنَّقْعُ وَالثَّنَاءُ فِيهَا الْحَرَرَا", "التذكير والتأنيث"),
    ("unassimilated kasra rhyme invention (الْغَابِبِ)", "وَعَلَى هَذَا الْحَدِيثِ غَدَا", "فِي الْبَقَاءِ الْبَارِقِ الْغَابِبِ", "فك إدغام مستحيل"),
    ("unassimilated kasra rhyme invention (مَكَاسِسِ)", "وَالْعَقْلُ يَصْرِفُ عَنْ بِلَادِ مُقَيَّدِ", "وَالنَّصْرُ أَقْرَبُ مِنْ وِصَالِ مَكَاسِسِ", "فك إدغام مستحيل"),
    ("unassimilated kasra rhyme invention (الْكِبْرِرْ)", "وَمَا الْمَرْجُلُّ مِنْ صَدْعِ", "وَلَا الْقُرْبَى وَلَا الْكِبْرِرْ", "فك إدغام مستحيل"),
    ("hemistich-initial shadda", "شَّمْسُ النَّهَارِ تُضِيءُ كُلَّ مَكَانِ", "وَالْبَدْرُ يَسْطَعُ فِي الدُّجَى بِأَمَانِ", "شدة على أول حرف"),
    ("non-final tanwin (بَيْتٍهُ)", "سَكَنْتُ بَيْتٍهُ الْكَرِيمَ مُعَظَّمًا", "وَقَدْ أَقَمْتُ بِهِ الزَّمَانَ طَوِيلَا", "تنوين في غير آخر"),
    ("triple identical consecutive letters (سسس)", "مَضَى الْفَتَى سسس فِي مَيْدَانِ وَغَاهُ", "فَلَمْ يَخَفْ أَحَدًا وَلَا أَعْدَاءَهُ", "ثلاثة أحرف متماثلة"),
    ("solar al with sukun on lam (الْسَّمَاءِ)", "رَفَعْتُ طَرْفِي إِلَى الْسَّمَاءِ مُنَاجِيًا", "رَبَّ الْوَرَى فِي ظُلْمَةِ الْأَسْحَارِ", "تسكين لام (ال) الشمسية"),
    ("subjunctive لَنْ + indicative damma (لَنْ يَذْهَبُ)", "وَلَنْ يَذْهَبُ الْمَجْدُ التَّلِيدُ بِعَزْمِنَا", "مَا دَامَ فِينَا صَارِمٌ وَسِنَانُ", "رفع الفعل المضارع"),
    ("إِنَّ + nominative definite noun (إِنَّ الْحَقُّ)", "إِنَّ الْحَقُّ يَعْلُو فَوْقَ كُلِّ مَكَانَةٍ", "وَيَبْقَى سَنَاهُ فِي الْعُيُونِ مُخَلَّدَا", "رفع اسم"),
    ("كَأَنَّ + nominative definite noun (كَأَنَّ الْبَدْرُ)", "كَأَنَّ الْبَدْرُ يَسْرِي فِي الدُّجَى مُتَأَلِّقًا", "يُضِيءُ رُبُوعَ الْأَرْضِ فِي كُلِّ مَوْطِنِ", "رفع اسم"),
    ("attached double-lam لِلَّـ + nominative (لِلَّيْلُ / لِلَّهُ)", "لِلَّيْلُ سِرٌّ عَظِيمٌ فِي مَسَارِيهِ", "وَالنَّجْمُ يَسْرِي بِنُورٍ فِي دَيَاجِيهِ", "رفع المجرور"),
    ("stacked conjunction + لِلْـ + nominative (وَلِلْمَجْدُ)", "وَلِلْمَجْدُ بَابٌ لَا يُغَلَّقُ دُونَنَا", "فَنَحْنُ بَنُو الْعَلْيَاءِ فِي كُلِّ مَوْقِفِ", "رفع المجرور"),
    ("stacked conjunction + solar فَلِلشَّـ + nominative (فَلِلشَّمْسُ)", "فَلِلشَّمْسُ نُورٌ يَغْمُرُ الْأَرْضَ كُلَّهَا", "وَيَبْعَثُ دِفْئًا فِي الرُّبُوعِ وَبَهْجَةً", "رفع المجرور"),
    ("attached لِلْـ + tanwin (لِلْمَجْدٍ)", "سَعَيْنَا لِلْمَجْدٍ التَّلِيدِ بِهِمَّةٍ", "تَفُوقُ الذُّرَا فِي كُلِّ يَوْمٍ وَمَشْهَدِ", "التنوين"),
    ("definite maqsura + tanwin (الْفَتًى)", "أَقْبَلَ الْفَتًى يَسْعَى إِلَى الْمَجْدِ مُسْرِعًا", "بِعَزْمٍ قَوِيٍّ لَا يَلِينُ لِحَادِثِ", "التنوين"),
    ("conjunction-prefixed prep + definite nominative (وَفِي الْبَيْتُ)", "أَقَمْنَا وَفِي الْبَيْتُ الْكَرِيمِ مَسَرَّةٌ", "وَعِزٌّ مُقِيمٌ لَا يَزُولُ مَدَى الدَّهْرِ", "رفع المجرور"),
    ("conjunction-prefixed prep + definite accusative (وَمِنَ الْمَجْدَ)", "نَهَلْنَا وَمِنَ الْمَجْدَ الْعَرِيقِ مَفَاخِرًا", "تُضِيءُ دُرُوبَ السَّائِرِينَ إِلَى الْعُلَا", "نصب المجرور"),
    ("corrupted tanwin damm on bare alif (نَوَاهْاٌ)", "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهْاٌ", "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي", "ألف عارية"),
    ("corrupted sukun before tanwin alif (مُحَرَّقْاً)", "وَقَلْبُ الْمُعَنَّى قَدْ غَدَا مُحَرَّقْاً", "وَلَمْ يَبْقَ مِنْهُ غَيْرُ ذِكْرَى تَجَدَّدُ", "ألف عارية"),
    ("non-verb noun after conditional إِذَا (إِذَا وَغَى)", "إِنِّي أَنَا اللَّيْثُ الْهُمَامُ إِذَا وَغَى", "أَحْمِي حِمَى الْجَارِ الَّذِي لَمْ يُظْلَمِ", "أداة الشرط"),
    ("plural participle + singular definite genitive adjective (الْخَائِنِينَ الْمُجْرِمِ)", "أَقْدِمْ إِلَى الْهَيْجَاءِ لَا تَخْشَ الرَّدَى", "وَتُبِيدُ جَمْعَ الْخَائِنِينَ الْمُجْرِمِ", "عدم تطابق العدد"),
    ("Form IV past fakk-al-idgham with kasra (أَحْبِبْتُ)", "أَحْبِبْتُ نَفْسِي فِي الْعُلَا وَحَفِظْتُهَا", "مِنْ ذِلَّةٍ وَالْحُبُّ مِنِّي مُنْتَقِمْ", "كسر عين الفعل الرباعي"),
    ("metric-cheating typo (الْمَرَاةُ)", "وَإِذَا الْمَرَاةُ بَدَتْ بِحُسْنِ خَلَائِقٍ", "فَالْحُسْنُ فِي عَيْنِي حَدِيثٌ مُنْتَظَمْ", "تحريف"),
    ("كَمْ مَنْ instead of كَمْ مِنْ", "كَمْ مَنْ يُنَازِعُنِي الْفَخَارَ وَمَا دَرَى", "أَنَّ الْفَخَارَ لِرَأْيِهِ لَا يُحْتَرَمْ", "كَمْ مِنْ"),
    ("quiescent indefinite participle modifying TAN_F noun (فَرْضًا مُحْتَتَمْ)", "أَرْضَى بِرَأْيِي فِي الْهَوَى وَإِقَامَتِي", "وَأَرَى وُجُودَ الْحُبِّ فَرْضًا مُحْتَتَمْ", "تسكين النعت المنصوب"),
    ("damma-prefix present verb + definite genitive object (أُسَاجِلُ الْمُتَجَهِّمِ)", "لَا أَرْتَضِي بِالدَّمْعِ فِي عَيْنِ الْعِدَى", "بَلْ بِالدِّمَاءِ أُسَاجِلُ الْمُتَجَهِّمِ", "جر المعرّف بـ (ال) بعد الفعل"),
    ("passive present verb + definite genitive subject (يُصَابَ الْمَعْصَمِ)", "مَا زَالَ سَيْفِي فِي الْعُلَا مُتَقَلِّدًا", "عِزًّا وَيَأْبَى أَنْ يُصَابَ الْمَعْصَمِ", "جر المعرّف بـ (ال) بعد الفعل"),
]


@pytest.mark.parametrize("label,sadr,ajuz,expected_substr", HARD_ERROR_CASES)
def test_hard_nahw_and_diacritic_errors_are_caught(
    auditor: ArabicFluencyAuditor, label: str, sadr: str, ajuz: str, expected_substr: str
) -> None:
    res = auditor.audit_bayt(sadr, ajuz)
    assert not res.ok, f"Expected hard error for {label}, but passed with score={res.score}"
    assert res.penalty >= 1.5
    joined = " | ".join(res.hard_errors)
    assert expected_substr in joined, f"For {label}, expected {expected_substr!r} in {joined!r}"


# ---------------------------------------------------------------------------
# 4. Soft fluency penalties (repetition, stopword padding, hanging sadr)
# ---------------------------------------------------------------------------

def test_soft_warnings_and_penalties(auditor: ArabicFluencyAuditor) -> None:
    # Immediate repetition + content repetition -> ok=True (no hard Nahw break), penalty > 0
    res = auditor.audit_bayt(
        "سَرَى الشَّوْقُ الشَّوْقُ فِي قَلْبِ الْمُحِبِّ",
        "وَبَاتَ الشَّوْقُ يُذْكِي نَارَ وَجْدِي",
    )
    assert res.ok
    assert res.penalty > 0.0
    assert res.score < 100
    assert any("تكرار" in w for w in res.soft_warnings)

    # High stopword padding -> soft warning
    res_pad = auditor.audit_bayt(
        "وَمَا فِي مَا عَلَى مَنْ كَانَ فِيهَا",
        "وَلَا مِنْ كُلِّ هَذَا فِي لَهَا",
    )
    assert res_pad.stopword_ratio >= 0.55
    assert any("حشو" in w for w in res_pad.soft_warnings)


# ---------------------------------------------------------------------------
# 5. Poem-level audit_poem
# ---------------------------------------------------------------------------

def test_audit_poem_clean_and_broken(auditor: ArabicFluencyAuditor) -> None:
    clean_poem = [
        ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
        ("فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا", "لِمَا نَسَجَتْهَا مِنْ جَنُوبٍ وَشَمْأَلِ"),
    ]
    pf_ok = auditor.audit_poem(clean_poem)
    assert isinstance(pf_ok, PoemFluencyResult)
    assert pf_ok.ok
    assert pf_ok.valid_bayts == 2
    assert pf_ok.num_bayts == 2
    assert pf_ok.score == 100
    assert pf_ok.hard_errors == []

    mixed_poem = clean_poem + [
        ("سَكَنْتُ فِي الْبَيْتُ الْكَرِيمِ مُمَجَّدًا", "وَلَمْ أُبِيْحُ سِرَّ الْقَلْبِ يَوْمًا لِحَاسِدٍ"),
    ]
    pf_bad = auditor.audit_poem(mixed_poem)
    assert not pf_bad.ok
    assert pf_bad.valid_bayts == 2
    assert pf_bad.num_bayts == 3
    assert any(e.startswith("البيت 3:") for e in pf_bad.hard_errors)

    # Cross-bayt template cloning detection (catches cloned sadrs/ajuzs/3-grams, zero FP on clean poem)
    assert pf_ok.template_cloning_errors == []
    cloned_poem = [
        ("إِنِّي أَنَا السَّيْفُ الصَّقِيلُ إِذَا سَطَا", "بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُذَمَّمِ"),
        ("إِنِّي أَنَا النَّصْلُ الصَّقِيلُ إِذَا سَطَا", "بَلْ أَلْتَقِي فِي الْحَرْبِ غَيْرَ مُسَلَّمِ"),
    ]
    pf_clone = auditor.audit_poem(cloned_poem)
    assert len(pf_clone.template_cloning_errors) >= 2

    # Repeated 1-word ajuz opening spam (وَفِي in 4/6 bayts -> caught!)
    spam_open = [
        ("أَنَا ابْنُ قَوْمٍ كِرَامٍ لَا عُدُولَ لَهُمْ", "وَفِي الْقَبَائِلِ عِنْدَ الْفَخْرِ أَحْتَكِمُ"),
        ("أَحْسَابُنَا فِي سَمَاءِ الْمَجْدِ قَدْ طَلَعَتْ", "وَفِي الْكِرَامِ عَلَى الْعَلْيَاءِ نَغْتَنِمُ"),
        ("فِي أَهْلِيَ الْعِزُّ وَالْأَحْسَابُ قَدْ عَظُمَتْ", "وَفِي الْوَغَى بِسُيُوفِ الْهِنْدِ نَنْتَقِمُ"),
        ("أَهْلِي كِرَامٌ وَقَدْ عَزَّتْ مَكَارِمُهُمْ", "وَفِي الْخُطُوبِ بِعَزْمٍ لَا نُنَهِزِمُ"),
        ("أَمْوَالُنَا لِفَخَارٍ وَهْيَ نَامِيَةٌ", "نَبْذُلُهَا فِي سَبِيلِ الْمَجْدِ نَبْتَسِمُ"),
    ]
    pf_spam = auditor.audit_poem(spam_open)
    assert any("تكرار مفرط" in e and "وفي" in e for e in pf_spam.template_cloning_errors)


def test_fluency_zero_false_positives_across_classical_100(auditor: ArabicFluencyAuditor) -> None:
    """Stress-test Nahw & diacritic auditor across all 100 classical masterpieces."""
    from test_verifier_redteam import CLASSICAL_100

    failures = []
    for vid, _meter, sadr, ajuz in CLASSICAL_100:
        res = auditor.audit_bayt(sadr, ajuz)
        if not res.ok:
            failures.append((vid, res.hard_errors))
    assert not failures, f"False positives on classical masterpieces: {failures}"
