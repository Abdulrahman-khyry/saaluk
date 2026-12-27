"""
fluency.py — Classical Arabic Nahw (Syntax), Diacritic Integrity & Surface Fluency Auditor.

Zero heavy dependencies (pure Python standard library). Designed to pair with
`ArudVerifier` both at generation-time (hard filtering + rerank penalty) and
in interactive verification UI.

Focuses strictly on HIGH-PRECISION rules with near-zero false positives on
classical Arabic poetry (respecting ممنوع من الصرف، الأسماء المبنية، المثنى
وجمع المذكر السالم، الفعل المضعّف، التضمين، وألف الإطلاق):
  1. Corrupted/impossible diacritics (vowel on bare ا/ى، sukun+ا، double sukun، shadda+sukun، conflicting vowels).
  2. Definite article `الـ` + Tanwin on the same word (`الْجَمْعٍ` — ignores medial `ال` like `بَالِغًا`).
  3. Definite `الـ`-noun case error after standalone preposition (`فِي الْبَيْتُ` / `مِنَ الْمَجْدَ` —
     definite nouns are never ممنوع من الصرف!).
  4. Definite attached-preposition (`بِالْـ` / `لِلْـ` / `كَالْـ`) case error (`بِالْمَجْدُ`).
  5. Indicative (`DAMMA`) sound present verb after jussive `لَمْ` (`لَمْ يَكُونُ`).
  6. Impossible Arabic orthography/morphology (mid-word `ة` or `ى`، `اأ`/`اإ`، consecutive prepositions،
     dangling article/clitic at hemistich end، dangling preposition at verse end).
  7. Immediate consecutive word repetition, content-word repetition, and stopword padding score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

SHADDA_CH = "\u0651"
SUKUN_CH = "\u0652"
FATHA_CH = "\u064E"
DAMMA_CH = "\u064F"
KASRA_CH = "\u0650"
TAN_F = "\u064B"
TAN_D = "\u064C"
TAN_K = "\u064D"
DAGGER_CH = "\u0670"
SILA_W_CH = "\u06E5"
SILA_Y_CH = "\u06E6"
TATWEEL_CH = "\u0640"

PRIMARY_VOWELS = frozenset({FATHA_CH, DAMMA_CH, KASRA_CH, TAN_F, TAN_D, TAN_K, SUKUN_CH})
DIACS = frozenset({
    FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH,
    TAN_F, TAN_D, TAN_K, DAGGER_CH, SILA_W_CH, SILA_Y_CH,
})
LETTERS = frozenset("ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىيٱ")
NON_AR_RE = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0671\u064B-\u0652\u0670\u06E5\u06E6\s]")
DIAC_STRIP_RE = re.compile(r"[\u064B-\u0652\u0670\u06E5\u06E6\u0640]")

SUN_LETTERS: FrozenSet[str] = frozenset("تثدذرزسشصضطظلن")

# Unambiguous standalone prepositions (bare skeleton, plus conjunction-prefixed و/ف forms)
STANDALONE_PREPS: FrozenSet[str] = frozenset({
    "في", "من", "عن", "على", "إلى", "الى",
    "وفي", "ففي", "ومن", "فمن", "وعن", "فعن", "وعلى", "فعلى", "وإلى", "فإلى", "والى", "فالى",
})
# Ambiguous forms excluded from prep check: مَنْ (who?) has fatha on mim!
# So we verify actual vocalization of `من` (must be مِنْ/مِنَ, NEVER مَنْ!)

# Definite relative pronouns & invariant words exempt from `الـ` genitive ending check
DEFINITE_INVARIANT: FrozenSet[str] = frozenset({
    "الذي", "التي", "الذين", "اللاتي", "اللائي", "اللواتي",
    "اللذان", "اللتان", "اللذين", "اللتين", "الألى", "الأولى",
    "الآن", "الان",
})

# Jussive & subjunctive particles (bare skeleton)
JAZM_PARTICLES: FrozenSet[str] = frozenset({"لم", "ولم", "فلم", "ألم", "الم"})
NASB_PARTICLES: FrozenSet[str] = frozenset({"لن", "ولن", "فلن"})
AN_NASB_PARTICLES: FrozenSet[str] = frozenset({"أن", "وأن", "فأن"})
# Unambiguous `إن وأخواتها` (excludes أَنَّ which homographs with past verb أَنَّ = groaned, and إِنْ)
INNA_PARTICLES: FrozenSet[str] = frozenset({
    "إن", "وإن", "فإن", "كأن", "وكأن", "فكأن", "لكن", "ولكن", "فلكن",
    "ليت", "وليت", "فليت", "لعل", "ولعل", "فلعل",
})
KANA_SISTERS: FrozenSet[str] = frozenset({
    "كان", "وكان", "فكان", "ليس", "وليس", "فليس", "صار", "وصار", "فصار",
    "أصبح", "وأصبح", "أضحى", "أمسى", "بات", "وبات", "ظل", "وظل",
})

# Dangling articles/proclitics (never valid at end of a non-tadwir hemistich)
DANGLING_ARTICLES: FrozenSet[str] = frozenset({
    "ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل",
    "و", "ف", "ب", "ك", "ل",
})

# Function words that cannot terminate an entire bayt (ajuz end)
DANGLING_AJUZ_ENDS: FrozenSet[str] = frozenset({
    "في", "من", "عن", "على", "إلى", "الى", "إن", "أن", "ان",
    "لم", "لن", "قد", "هل", "إذا", "اذا", "إلا", "الا", "كأن",
    "لكن", "ولكن", "الذي", "التي", "ولا", "فلا", "وما",
})

# Soft-penalized hanging sadr endings (allowed in classical تضمين, avoided in generation)
HANGING_SADR_ENDS: FrozenSet[str] = frozenset({
    "الذي", "التي", "كأن", "لكن", "ولكن", "إذا", "اذا", "إن", "أن", "ان",
    "في", "من", "عن", "على", "إلى", "الى", "إلا", "الا", "بلا",
    "كما", "لم", "لن", "قد", "هل", "ولا", "فلا", "كل",
})

# Masculine nouns ending in ة exempt from `هَذَا/ذَلِكَ + الـ...ة` gender mismatch rule
MASCULINE_TA_MARBUTA: FrozenSet[str] = frozenset({
    "الخليفة", "العلامة", "الراوية", "النسابة", "الداهية", "الرحالة",
    "الطغاة", "القضاة", "الولاة", "الرعاة", "الدعاة", "الحماة",
    "الهداة", "الغزاة", "البغاة", "العتاة", "السعاة",
})

MASCULINE_DEMONSTRATIVES: FrozenSet[str] = frozenset({
    "هذا", "ذلك", "وهذا", "فهذا", "وذلك", "فذلك",
})

# Nouns that are NEVER verbs and cannot stand alone as the verb after conditional إِذَا at hemistich end
NON_VERB_AFTER_IDHA: FrozenSet[str] = frozenset({
    "وغى", "حرب", "سيف", "رمح", "موت", "ليل", "فجر", "نور", "بحر", "دهر", "عزم", "مجد",
})

# Singular nouns ending in ـين that can take fatha (ـِينَ) in accusative — exempt from plural/singular mismatch check
SINGULAR_IN_NOUNS: FrozenSet[str] = frozenset({
    "اليمين", "اليقين", "الحنين", "الأنين", "الانين", "الكمين", "المتين", "المكين",
    "الأمين", "الامين", "المبين", "الثمين", "الحزين", "الرزين", "المهين", "المعين",
    "العرين", "الجبين", "الجنين", "الوتين", "الرهين", "الضنين", "الدفين", "القرين",
    "السنين", "الذين", "اللذين", "اللتين", "العالمين", "الوالدين", "اليدين", "العينين",
})

# High-precision metric-cheating misspellings (never valid Arabic words in poetry)
METRIC_CHEAT_TYPOS: Dict[str, str] = {
    "المراة": "المرأة / المرآة",
    "مراة": "مرأة / مرآة",
    "والمراة": "والمرأة / والمرآة",
    "فالمراة": "فالمرأة / فالمرآة",
    "بالمراة": "بالمرأة / بالمرآة",
    "كالمراة": "كالمرأة / كالمرآة",
    "للمراة": "للمرأة / للمرآة",
}

# Adverbial TAN_F words that may precede a non-modifying nominative/quiescent participle
ADVERB_TAN_F_EXEMPT: FrozenSet[str] = frozenset({
    "يوما", "دوما", "معا", "جدا", "دائما", "طويلا", "قليلا", "كثيرا", "سواء",
    "أبدا", "ابدا", "غدا", "ليلا", "نهارا", "صباحا", "مساء", "دهرا", "حينا",
    "سريعا", "بعيدا", "قريبا", "جهرا", "سرا", "حقا", "صدقا", "ظلما", "عمدا",
})

# Nouns starting with damma-vocalized أُ/تُ/نُ/يُ exempt from the unambiguous present-verb check
DAMMA_PREFIX_NOUNS: FrozenSet[str] = frozenset({
    "أم", "أخت", "أفق", "أذن", "أمم", "أصول", "أسود", "أمور", "أسلوب", "أستاذ", "أخرى", "أولى",
    "أسر", "أسد", "أنس", "أكف", "ألسن", "أنفس", "أعين", "أوجه", "أيدي", "أبناء", "أهل", "أناس",
    "تراب", "تراث", "تحف", "تجار", "تخم", "تؤم", "تفاح", "تخوم",
    "نور", "نجوم", "نفوس", "نصوص", "نطق", "نبل", "نصح", "نذر", "نعم", "نظم", "نهر", "نوب", "نسور",
    "نحاس", "نعاس", "نقاش", "نفاق", "نطاق", "نظام", "نضال",
    "يسر", "يمن", "يتم",
})


def _is_unambiguous_damma_present_verb(g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True for unambiguous Form II/III/IV active or passive present verbs (يُ/تُ/نُ/أُ, e.g. أُسَاجِلُ, يُصَابَ).

    Excludes nouns/broken plurals (أُمَرَاءُ, تُجَّارُ, نُجُومُ, نُحَاسُ, أُخْتُ, etc.) for 0% false positives.
    """
    if len(g) < 4:
        return False
    st = 1 if (len(g) >= 5 and g[0][0] in ("و", "ف", "س") and FATHA_CH in g[0][1]) else 0
    sub = g[st:]
    if len(sub) < 4:
        return False
    c0, d0 = sub[0]
    if c0 not in ("ي", "ت", "ن", "أ") or DAMMA_CH not in d0:
        return False
    skel = "".join(c for c, _ in sub)
    if skel in DAMMA_PREFIX_NOUNS or skel.endswith("ة") or skel.endswith("اء"):
        return False
    # Exclude فُعُول broken plurals (نُجُومُ, أُصُولُ, أُسُودُ) & فُعَّال / نُعَال nouns (تُجَّارُ, نُحَاسُ)
    if sub[-2][0] == "و" and not sub[-2][1] and c0 in ("ن", "ت", "أ"):
        return False
    if sub[-2][0] == "ا" and not sub[-2][1] and (
        (len(sub) >= 4 and SHADDA_CH in sub[-3][1]) or c0 in ("ن", "ت")
    ):
        return False
    # Final consonant must carry a verb mood vowel (never tanwin)
    lds = set(sub[-1][1])
    if lds & {TAN_F, TAN_D, TAN_K}:
        return False
    return bool(lds & {DAMMA_CH, FATHA_CH, SUKUN_CH, KASRA_CH})

STOPWORDS: FrozenSet[str] = frozenset({
    "في", "من", "عن", "على", "إلى", "الى", "ما", "لا", "لم", "لن", "قد",
    "إن", "أن", "ان", "إذا", "اذا", "إذ", "اذ", "إلا", "الا", "أو", "او",
    "ثم", "بل", "هل", "كم", "كل", "هذا", "هذه", "ذلك", "تلك", "هو", "هي",
    "هم", "هن", "أنا", "أنت", "نحن", "الذي", "التي", "الذين", "كان", "ليس",
    "وما", "ولا", "فما", "فلا", "وفي", "ومن", "وعلى", "بما", "لما", "كما",
    "بها", "فيها", "منها", "عنها", "عليها", "إليها", "له", "لها", "لهم",
    "به", "بهم", "فيه", "فيهم", "منه", "منهم", "عنه", "عليه", "عليهم", "إليه",
})

# Robotic LLM padding clichés ("حشو آلي / ركاكة"): NEVER treated as hard Nahw errors
# (so classical audits keep 0% false positives), but heavily punished in poetic quality
# tournaments (`audit_poetic_strength` / `evaluate_candidates`) so vivid poetry beats filler.
AI_CLICHE_FILLERS: Tuple[Tuple[str, str], ...] = (
    ("في كل حين", "حشو آلي مستهلك (في كل حين)"),
    ("بكل حين", "حشو آلي مستهلك (بكل حين)"),
    ("في كل مكان", "حشو آلي مستهلك (في كل مكان)"),
    ("بكل مكان", "حشو آلي مستهلك (بكل مكان)"),
    ("في كل مشهد", "حشو آلي مستهلك (في كل مشهد)"),
    ("في كل موطن", "حشو آلي مستهلك (في كل موطن)"),
    ("في كل موقف", "حشو آلي مستهلك (في كل موقف)"),
    ("على مر الزمان", "حشو آلي مستهلك (على مر الزمان)"),
    ("على مر الدهور", "حشو آلي مستهلك (على مر الدهور)"),
    ("مدى الدهر", "حشو آلي مستهلك (مدى الدهر)"),
    ("مدى الايام", "حشو آلي مستهلك (مدى الأيام)"),
    ("مدى الأيام", "حشو آلي مستهلك (مدى الأيام)"),
    ("مدى الأزمان", "حشو آلي مستهلك (مدى الأزمان)"),
    ("بغير تردد", "حشو نثري آلي (بغير تردد)"),
    ("دون تردد", "حشو نثري آلي (دون تردد)"),
    ("بدون توقف", "حشو نثري آلي (بدون توقف)"),
    ("دون توقف", "حشو نثري آلي (دون توقف)"),
    ("بكل شجاعة", "حشو نثري آلي (بكل شجاعة)"),
    ("بكل قوة", "حشو نثري آلي (بكل قوة)"),
    ("في هذا الزمان", "حشو نثري آلي (في هذا الزمان)"),
    ("في هذه الدنيا", "حشو نثري آلي (في هذه الدنيا)"),
    ("لا ينقضي", "قافية/حشو مكرر آلياً (لا ينقضي)"),
    ("لا ينتهي", "قافية/حشو مكرر آلياً (لا ينتهي)"),
)


@dataclass
class FluencyResult:
    """Result of Classical Arabic Nahw, Sarf (Morphology), Diacritics & Surface Fluency audit."""

    ok: bool                          # True if zero hard Nahw/Sarf/diacritic/orthography errors
    score: int                        # 0..100 overall surface fluency, Sarf & Nahw score
    penalty: float                    # Reranking penalty for branched generation (0.0 = spotless)
    hard_errors: List[str] = field(default_factory=list)
    soft_warnings: List[str] = field(default_factory=list)
    stopword_ratio: float = 0.0
    unique_content_ratio: float = 1.0
    categories: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class PoemFluencyResult:
    """Poem-level aggregate result from ArabicFluencyAuditor."""

    ok: bool
    score: int
    valid_bayts: int
    num_bayts: int
    hard_errors: List[str] = field(default_factory=list)
    soft_warnings: List[str] = field(default_factory=list)
    bayt_results: List[FluencyResult] = field(default_factory=list)
    template_cloning_errors: List[str] = field(default_factory=list)


def _bare_words(text: str) -> List[str]:
    clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
    return [DIAC_STRIP_RE.sub("", w) for w in clean.split() if DIAC_STRIP_RE.sub("", w)]


def detect_poem_template_cloning(bayts: Sequence[Tuple[str, str]]) -> List[str]:
    """Detect LLM copy-paste template cloning across different bayts of a poem.

    Catches:
      1. Exact 3-word consecutive phrase (with >=1 content word) repeated across different bayts
         (e.g. 'بل ألتقي في الحرب' or 'الصقيل إذا سطا').
      2. Near-duplicate hemistichs (>=60% word overlap on 4+ word sadrs or ajuzs across bayts,
         e.g. 'إني أنا السيف الصقيل إذا سطا' vs 'إني أنا النصل الصقيل إذا سطا').
      3. Same 2-word hemistich opening cloned in 3 or more bayts (e.g. 'إني أنا' ×4, 'أحمي حمى' ×3).
    """
    if len(bayts) < 2:
        return []
    errors: List[str] = []
    seen_msgs: set[str] = set()

    s_tokens: List[List[str]] = [_bare_words(s) for s, _ in bayts]
    a_tokens: List[List[str]] = [_bare_words(a) for _, a in bayts]

    # 1. Cross-bayt exact 3-gram repetition (requiring >= 1 non-stopword content word)
    trigram_bayts: Dict[Tuple[str, str, str], List[int]] = {}
    for idx in range(len(bayts)):
        b_grams: set[Tuple[str, str, str]] = set()
        for toks in (s_tokens[idx], a_tokens[idx]):
            for i in range(len(toks) - 2):
                tg = (toks[i], toks[i + 1], toks[i + 2])
                if any(w not in STOPWORDS and len(w) >= 3 for w in tg):
                    b_grams.add(tg)
        for tg in b_grams:
            trigram_bayts.setdefault(tg, []).append(idx + 1)
    for tg, b_idxs in trigram_bayts.items():
        if len(b_idxs) >= 2:
            msg = f"نسخ عبارة متكررة ({' '.join(tg)}) في الأبيات {b_idxs}"
            if msg not in seen_msgs:
                seen_msgs.add(msg)
                errors.append(msg)

    # 2. Hemistich near-clone (>=60% word overlap across different bayts on 4+ word hemistichs)
    for label, tok_list in (("الصدر", s_tokens), ("العجز", a_tokens)):
        for i in range(len(tok_list)):
            ti = tok_list[i]
            if len(ti) < 4:
                continue
            si = set(ti)
            for j in range(i + 1, len(tok_list)):
                tj = tok_list[j]
                if len(tj) < 4:
                    continue
                sj = set(tj)
                inter = len(si & sj)
                denom = max(len(si), len(sj))
                if denom > 0 and (inter / denom) >= 0.60:
                    pct = int(round(100 * inter / denom))
                    msg = f"نسخ قالب متشابه في {label} بين البيت {i + 1} والبيت {j + 1} (تشابه {pct}%)"
                    if msg not in seen_msgs:
                        seen_msgs.add(msg)
                        errors.append(msg)

    # 3. Same 2-word opening repeated in >= 3 bayts
    for label, tok_list in (("مطلع الصدر", s_tokens), ("مطلع العجز", a_tokens)):
        openings: Dict[Tuple[str, str], List[int]] = {}
        for idx, toks in enumerate(tok_list, start=1):
            if len(toks) >= 2:
                openings.setdefault((toks[0], toks[1]), []).append(idx)
        for op, b_idxs in openings.items():
            if len(b_idxs) >= 3:
                msg = f"تكرار قالب {label} ({' '.join(op)}) في {len(b_idxs)} أبيات: {b_idxs}"
                if msg not in seen_msgs:
                    seen_msgs.add(msg)
                    errors.append(msg)

    # 4. Same 1-word hemistich opening spammed in >= 4 bayts AND >= 45% of a 5+ bayt poem (e.g. وَفِي ×4/8)
    if len(bayts) >= 5:
        for label, tok_list in (("فاتحة الصدر", s_tokens), ("فاتحة العجز", a_tokens)):
            firsts: Dict[str, List[int]] = {}
            for idx, toks in enumerate(tok_list, start=1):
                if toks:
                    firsts.setdefault(toks[0], []).append(idx)
            for fw, b_idxs in firsts.items():
                if len(b_idxs) >= 4 and (len(b_idxs) / len(bayts)) >= 0.45:
                    msg = f"تكرار مفرط لـ {label} ({fw}) في {len(b_idxs)}/{len(bayts)} أبيات: {b_idxs}"
                    if msg not in seen_msgs:
                        seen_msgs.add(msg)
                        errors.append(msg)

    return errors


def _segment_graphemes(word: str) -> List[Tuple[str, List[str]]]:
    """Decompose a word into (letter, ordered_list_of_diacritics)."""
    out: List[Tuple[str, List[str]]] = []
    for ch in word:
        if ch in DIACS:
            if out:
                out[-1][1].append(ch)
        elif ch in LETTERS:
            out.append((ch, []))
    return out


def _normalize_word_final_tanwin(g: List[Tuple[str, List[str]]]) -> List[Tuple[str, List[str]]]:
    """Normalize standard Arabic word-final tanwin-fath on alif/maqsura (صَبْراً / صَبْرَاً / هُدَىً -> صَبْرًا / هُدًى).

    Called AFTER per-letter conflicting-vowel inspection so genuine errors like بَدْرُِ or مُحَرَّقْاً
    are never masked.
    """
    if len(g) < 2:
        return g
    last_ch, last_ds = g[-1]
    prev_ch, prev_ds = g[-2]
    if (
        last_ch in ("ا", "ى")
        and last_ds == [TAN_F]
        and prev_ch not in ("ا", "ى", "آ")
        and not (set(prev_ds) & {DAMMA_CH, KASRA_CH, SUKUN_CH, TAN_F, TAN_D, TAN_K})
    ):
        out = [(c, list(ds)) for c, ds in g]
        new_prev = [d for d in prev_ds if d != FATHA_CH] + [TAN_F]
        out[-2] = (prev_ch, new_prev)
        out[-1] = (last_ch, [])
        return out
    return g


def _is_definite_al_word(g: Sequence[Tuple[str, List[str]]], start: int = 0) -> bool:
    """True if graphemes[start:] genuinely starts with the Arabic definite article الـ.

    Requires explicit lunar `الْـ` before a MOON letter (excludes Form VIII indefinite
    masdars like الْتِفَاتًا / الْتِزَامًا / الْتِقَاءً where ت is a sun letter), or solar
    `ال + Cّ` (SHADDA on a sun letter), or geminated `اللّـ` (like الليل/الذي), so words
    like `بَالِغًا` or `وَالِدًا` are NEVER matched.
    """
    n = len(g)
    if start + 2 >= n:
        return False
    c0, d0 = g[start]
    c1, d1 = g[start + 1]
    c2, d2 = g[start + 2]
    if c0 not in ("ا", "ٱ") or d0:
        return False
    if c1 != "ل":
        return False
    # Lunar definite article: الْـ + moon letter (never sun letter -> excludes الْتِزَامًا / الْتِفَاتًا)
    if SUKUN_CH in d1 and c2 not in SUN_LETTERS:
        return True
    # Solar definite article: ال + sun-letter with shadda (lam unvocalized)
    if not d1 and c2 in SUN_LETTERS and SHADDA_CH in d2:
        return True
    # Double-lam definite article: اللَّـ / الَّـ
    if SHADDA_CH in d1:
        return True
    return False


def _is_li_definite_from(g: Sequence[Tuple[str, List[str]]], start: int) -> bool:
    """True if graphemes[start:] is attached preposition لِ + definite الـ (where ا drops: لِلْـ / لِلشَّـ / لِلَّـ)."""
    rem = len(g) - start
    if rem < 3:
        return False
    c0, d0 = g[start]
    c1, d1 = g[start + 1]
    if c0 != "ل" or KASRA_CH not in d0 or c1 != "ل":
        return False
    # Double-lam definite noun: لِلَّهِ / لِلَّيْلِ / لِلَّذِي (rem >= 3 covers لِلَّهِ)
    if SHADDA_CH in d1:
        return True
    if rem < 4:
        return False
    c2, d2 = g[start + 2]
    # Lunar definite noun: لِلْمَجْدِ (sukun on second lam before moon letter)
    if SUKUN_CH in d1 and c2 not in SUN_LETTERS:
        return True
    # Solar definite noun: لِلشَّمْسِ (bare second lam before geminated sun letter)
    if not d1 and c2 in SUN_LETTERS and SHADDA_CH in d2:
        return True
    return False


def _is_attached_prep_definite(g: Sequence[Tuple[str, List[str]]]) -> Tuple[bool, int]:
    """Detect definite noun with attached preposition: بِالْـ / كَالْـ / لِلْـ (or وَبِالْـ / فَبِالْـ / وَلِلْـ / فَلِلْـ).

    Returns (is_prep_def, stem_start_index_of_definite_noun).
    """
    n = len(g)
    if n < 3:
        return False, 0
    c0, d0 = g[0]
    # Single attached prep: بِالْـ / كَالْـ / لِلْـ
    if n >= 4 and c0 == "ب" and KASRA_CH in d0 and _is_definite_al_word(g, 1):
        return True, 1
    if n >= 4 and c0 == "ك" and FATHA_CH in d0 and _is_definite_al_word(g, 1):
        return True, 1
    if _is_li_definite_from(g, 0):
        return True, 1
    # Stacked conjunction + prep: وَبِالْـ / فَبِالْـ / وَكَالْـ / فَكَالْـ / وَلِلْـ / فَلِلْـ
    if c0 in ("و", "ف") and FATHA_CH in d0 and n >= 4:
        c1, d1 = g[1]
        if n >= 5 and c1 == "ب" and KASRA_CH in d1 and _is_definite_al_word(g, 2):
            return True, 2
        if n >= 5 and c1 == "ك" and FATHA_CH in d1 and _is_definite_al_word(g, 2):
            return True, 2
        if _is_li_definite_from(g, 1):
            return True, 2
    return False, 0


def _is_plural_or_dual_ending(skel: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """Exempt dual (-انِ / -ينِ) and sound masculine plural (-ونَ / -ينَ) from final-vowel check."""
    if len(g) < 4:
        return False
    # Check ending in bare و/ي/ا followed by ن with fatha or kasra
    last_c, last_ds = g[-1]
    prev_c, prev_ds = g[-2]
    if last_c == "ن":
        if prev_c == "ي" and not prev_ds and (FATHA_CH in last_ds or KASRA_CH in last_ds):
            return True
        if prev_c == "و" and not prev_ds and FATHA_CH in last_ds:
            return True
        if prev_c == "ا" and not prev_ds and KASRA_CH in last_ds:
            return True
        # Dual in oblique case: ـَيْنِ (ya with sukun + nun with kasra)
        if prev_c == "ي" and SUKUN_CH in prev_ds and KASRA_CH in last_ds:
            return True
    return False


def _is_pronoun_suffixed_noun(g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True if word ends with an attached possessive pronoun (ـهُ / ـهَا / ـهُمْ / ـكَ / ـنَا / ـي)."""
    if len(g) < 3:
        return False
    last_c, last_ds = g[-1]
    prev_c, _ = g[-2]
    # Pronoun suffixes: ـهُ/ـهِ, ـهَا, ـهُمْ, ـكَ/ـكِ, ـكُمْ, ـنَا
    if last_c == "ه" and bool(set(last_ds) & {DAMMA_CH, KASRA_CH, SUKUN_CH}):
        return True
    if last_c == "ا" and not last_ds and prev_c in ("ه", "ن"):
        return True
    if last_c == "م" and prev_c in ("ه", "ك"):
        return True
    if last_c == "ك" and bool(set(last_ds) & {FATHA_CH, KASRA_CH}):
        return True
    return False


def _is_standalone_prep(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True only when `word` is unambiguously a standalone preposition (with optional و/ف conjunction).

    Excludes interrogative مَنْ/وَمَنْ, verbs عَنَّ/مَنَّ, adjective وَفِيٌّ, and pronoun-suffixed فِيَّ/عَلَيَّ/إِلَيَّ.
    """
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in STANDALONE_PREPS or not g:
        return False
    # Standalone prepositions NEVER carry shadda (excludes فِيَّ، عَنَّ، مَنَّ، وَفِيٌّ، عَلَيَّ، إِلَيَّ)
    if any(SHADDA_CH in ds for _, ds in g):
        return False
    # Strip optional leading وَ / فَ conjunction (must carry FATHA)
    base_skel = skel
    base_g = g
    if skel in ("وفي", "ففي", "ومن", "فمن", "وعن", "فعن", "وعلى", "فعلى", "وإلى", "فإلى", "والى", "فالى"):
        if FATHA_CH not in g[0][1]:
            return False
        base_skel = skel[1:]
        base_g = g[1:]
    if not base_g:
        return False
    if base_skel == "من":
        # Must have KASRA on م (مِنْ / مِنَ), NEVER FATHA (مَنْ = who!) and no damma/kasra/tanwin on ن
        return (
            len(base_g) == 2
            and KASRA_CH in base_g[0][1]
            and not (set(base_g[1][1]) & {DAMMA_CH, KASRA_CH, TAN_F, TAN_D, TAN_K})
        )
    if base_skel == "في":
        # ف must carry KASRA and final ي must be bare madd (excludes فِيَّ / فِيَ = in me)
        return len(base_g) == 2 and KASRA_CH in base_g[0][1] and not base_g[1][1]
    if base_skel == "عن":
        # Must be عَنْ / عَنِ (excludes verbs/nouns with fatha/damma/tanwin on ن)
        return (
            len(base_g) == 2
            and FATHA_CH in base_g[0][1]
            and not (set(base_g[1][1]) & {FATHA_CH, DAMMA_CH, TAN_F, TAN_D, TAN_K})
        )
    return True


def _is_jazm_particle(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True only for genuine jussive particles (لَمْ/وَلَمْ/فَلَمْ/أَلَمْ), excluding nouns like أَلَمٌ and verbs لَمَّ/أَلَمَّ."""
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in JAZM_PARTICLES or len(g) < 2:
        return False
    # Final م must carry SUKUN or epenthetic KASRA (لَمِ), NEVER shadda/fatha/damma/tanwin
    m_ds = set(g[-1][1])
    if SHADDA_CH in m_ds:
        return False
    if not (m_ds & {SUKUN_CH, KASRA_CH}):
        return False
    if m_ds & {FATHA_CH, DAMMA_CH, TAN_F, TAN_D, TAN_K}:
        return False
    # For أَلَمْ / الم, verify ل carries FATHA (excludes أَلِمَ)
    if skel in ("ألم", "الم") and len(g) >= 3 and FATHA_CH not in g[1][1]:
        return False
    return True


def _is_nasb_lan_particle(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True only for genuine subjunctive particle لَنْ / وَلَنْ / فَلَنْ (sukun on ن, fatha on ل)."""
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in NASB_PARTICLES or len(g) < 2:
        return False
    n_ds = set(g[-1][1])
    l_ds = set(g[-2][1])
    if SHADDA_CH in n_ds or SUKUN_CH not in n_ds:
        return False
    if FATHA_CH not in l_ds:
        return False
    return True


def _is_inna_particle(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True only for genuine إِنَّ / كَأَنَّ / لَكِنَّ / لَعَلَّ (SHADDA+FATHA) or لَيْتَ (FATHA on ت)."""
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in INNA_PARTICLES or len(g) < 2:
        return False
    last_ds = set(g[-1][1])
    if skel in ("ليت", "وليت", "فليت"):
        return FATHA_CH in last_ds and SHADDA_CH not in last_ds
    return SHADDA_CH in last_ds and FATHA_CH in last_ds


def _is_an_nasb_particle(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True only for genuine subjunctive أَنْ / وَأَنْ / فَأَنْ (FATHA on أ, SUKUN on ن, NO shadda)."""
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in AN_NASB_PARTICLES or len(g) < 2:
        return False
    a_ds = set(g[-2][1])
    n_ds = set(g[-1][1])
    return FATHA_CH in a_ds and SUKUN_CH in n_ds and SHADDA_CH not in n_ds


def _is_kana_sister(word: str, g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True for unambiguous past-tense كَانَ وأخواتها (e.g. كَانَ, لَيْسَ, صَارَ, أَصْبَحَ, بَاتَ, ظَلَّ)."""
    skel = DIAC_STRIP_RE.sub("", word)
    if skel not in KANA_SISTERS or len(g) < 2:
        return False
    last_ds = set(g[-1][1])
    if skel in ("أضحى", "أمسى"):
        return True
    if skel in ("ظل", "وظل"):
        return SHADDA_CH in last_ds and FATHA_CH in last_ds
    return FATHA_CH in last_ds and SHADDA_CH not in last_ds


def _is_unambiguous_yafal_present_verb(g: Sequence[Tuple[str, List[str]]]) -> bool:
    """True for unambiguous 3ms Form I/etc. present verbs starting with يَ + Cْ (e.g. يَأْكُلُونَ, يَطْلُبُ, يَقْتُلُ)."""
    if len(g) < 4:
        return False
    st = 1 if (len(g) >= 5 and g[0][0] in ("و", "ف", "س") and FATHA_CH in g[0][1]) else 0
    sub = g[st:]
    if len(sub) < 4:
        return False
    if sub[0][0] != "ي" or FATHA_CH not in sub[0][1] or SUKUN_CH not in sub[1][1]:
        return False
    if sub[-1][0] == "ة":
        return False
    lds = set(sub[-1][1])
    if lds & {TAN_F, TAN_D, TAN_K}:
        return False
    return bool(lds & {DAMMA_CH, FATHA_CH, SUKUN_CH, KASRA_CH})


def _check_definite_genitive(
    word: str,
    g: Sequence[Tuple[str, List[str]]],
    is_hemistich_end: bool,
    next_skel: str = "",
) -> Optional[str]:
    """Verify a definite `الـ`-noun governed by a preposition does not carry nominative/accusative case."""
    if not g:
        return None
    skel = DIAC_STRIP_RE.sub("", word)
    # Strip leading clitics for invariant lookup (including لِلْـ / وَلِلْـ / فَلِلْـ where alif drops)
    core_skel = skel
    for pref in ("ولل", "فلل", "لل"):
        if core_skel.startswith(pref) and len(core_skel) > len(pref) + 1:
            core_skel = "ال" + core_skel[len(pref):]
            break
    else:
        for pref in ("وب", "فب", "وك", "فك", "و", "ف", "ب", "ك", "ل"):
            if core_skel.startswith(pref + "ال"):
                core_skel = core_skel[len(pref):]
                break
    if core_skel in DEFINITE_INVARIANT:
        return None
    if _is_plural_or_dual_ending(skel, g):
        return None
    # Poetic alif-itlaq at end of hemistich (e.g. بِالْحُكْمَا) ends in bare ا
    if is_hemistich_end and g[-1][0] in ("ا", "ى", "و", "ي") and not g[-1][1]:
        return None
    # Words ending in bare madd (مقصور/منقوص like الْهُدَى / الْقَاضِي / الْعُلَا) have estimated case
    if g[-1][0] in ("ا", "ى", "ي", "و") and not g[-1][1]:
        return None

    last_c, last_ds = g[-1]
    last_set = set(last_ds)
    # Definite noun governed by a preposition CANNOT take DAMMA or FATHA
    if DAMMA_CH in last_set or TAN_D in last_set:
        return f"خطأ نحوي: رفع المجرور المعرّف بـ (ال) في ({word})"
    if FATHA_CH in last_set or TAN_F in last_set:
        # Compound numbers 11-19 (e.g. فِي الْخَمْسَةَ عَشَرَ) are مبني على فتح الجزأين
        if next_skel in ("عشر", "عشرة"):
            return None
        return f"خطأ نحوي: نصب المجرور المعرّف بـ (ال) في ({word})"
    return None


class ArabicFluencyAuditor:
    """High-precision Classical Arabic Nahw, Diacritics & Surface Fluency Auditor."""

    def audit_hemistich(self, text: str, *, is_ajuz: bool = False, is_tadwir: bool = False) -> Tuple[List[str], List[str]]:
        hard: List[str] = []
        soft: List[str] = []
        clean = NON_AR_RE.sub(" ", text.replace(TATWEEL_CH, "").strip())
        words = [w for w in clean.split() if w]
        if not words:
            return hard, soft

        prev_word = ""
        prev_g: List[Tuple[str, List[str]]] = []
        prev_was_prep = False
        prev_was_jazm = False
        prev_was_lan = False
        prev_was_an = False
        prev_was_inna = False
        prev_was_kana = False

        for w_idx, raw_w in enumerate(words):
            is_last = (w_idx == len(words) - 1)
            skel = DIAC_STRIP_RE.sub("", raw_w)
            next_skel = DIAC_STRIP_RE.sub("", words[w_idx + 1]) if not is_last else ""
            raw_g = _segment_graphemes(raw_w)
            if not raw_g:
                continue

            # 1. Impossible / corrupted diacritics & Sarf orthography
            # First check per-letter conflicting vowels on raw graphemes BEFORE normalizing word-final اً/ىً
            raw_conflict = False
            for _ch, _ds in raw_g:
                if len({d for d in _ds if d in PRIMARY_VOWELS}) > 1:
                    hard.append(f"تشكيل متضارب على نفس الحرف في ({raw_w})")
                    raw_conflict = True
                    break
            g = _normalize_word_final_tanwin(raw_g)

            if w_idx == 0 and SHADDA_CH in g[0][1]:
                hard.append(f"تشكيل مستحيل: شدة على أول حرف في الشطر في ({raw_w})")
            for l_idx, (ch, ds) in enumerate(g):
                if raw_conflict:
                    break
                if SHADDA_CH in ds and SUKUN_CH in ds:
                    hard.append(f"اجتماع الشدة والسكون في ({raw_w})")
                    break
                if ch == "آ" and SHADDA_CH in ds:
                    hard.append(f"شدة مستحيلة على ألف المد (آ) في ({raw_w})")
                    break
                if ch in ("ا", "ى") and (
                    set(ds) & {FATHA_CH, DAMMA_CH, KASRA_CH, SUKUN_CH, SHADDA_CH, TAN_F, TAN_D, TAN_K}
                ):
                    hard.append(f"حركة على ألف عارية في ({raw_w})")
                    break
                # Tanwin can only appear on the last letter, penultimate before bare ا/ى (ـًا / ـًى),
                # or on ر before silent distinguishing و in عَمْرٌو / عَمْرٍو (واو عمرو الفارقة).
                if set(ds) & {TAN_F, TAN_D, TAN_K}:
                    is_valid_tanwin_pos = (
                        (l_idx == len(g) - 1)
                        or (l_idx == len(g) - 2 and TAN_F in ds and g[-1][0] in ("ا", "ى") and not g[-1][1])
                        or (l_idx == len(g) - 2 and ch == "ر" and g[-1][0] == "و" and not g[-1][1] and skel.endswith("عمرو"))
                    )
                    if not is_valid_tanwin_pos:
                        hard.append(f"خطأ صرفي: تنوين في غير آخر الكلمة في ({raw_w})")
                        break
                # Impossible mid-word ة or ى
                if ch == "ة" and l_idx < len(g) - 1:
                    hard.append(f"تاء مربوطة وسط الكلمة في ({raw_w})")
                    break
                if ch == "ى" and l_idx < len(g) - 1:
                    hard.append(f"ألف مقصورة وسط الكلمة في ({raw_w})")
                    break
                if l_idx + 2 < len(g) and ch == g[l_idx + 1][0] == g[l_idx + 2][0]:
                    hard.append(f"خطأ صرفي: تتابع ثلاثة أحرف متماثلة في ({raw_w})")
                    break
                if l_idx + 1 < len(g):
                    nch, nds = g[l_idx + 1]
                    # Solar assimilation error: الْ + sun-letter with shadda (e.g., الْسَّمَاءِ)
                    if (
                        ch == "ل"
                        and SUKUN_CH in ds
                        and nch in SUN_LETTERS
                        and SHADDA_CH in nds
                        and l_idx >= 1
                        and g[l_idx - 1][0] in ("ا", "ٱ")
                        and not g[l_idx - 1][1]
                    ):
                        hard.append(f"تشكيل خاطئ: تسكين لام (ال) الشمسية في ({raw_w})")
                        break
                    if SUKUN_CH in ds and nch in ("ا", "ى") and not nds:
                        if not (l_idx + 1 == len(g) - 1 and ch == "و" and nch == "ا"):
                            hard.append(f"سكون متبوع بألف مد في ({raw_w})")
                            break
                    if SUKUN_CH in ds and SUKUN_CH in nds and (l_idx + 1 < len(g) - 1):
                        hard.append(f"التقاء ساكنين حشواً في ({raw_w})")
                        break
                    if ch == "ا" and not ds and nch in ("أ", "إ"):
                        hard.append(f"إملاء فاسد (اأ/اإ) في ({raw_w})")
                        break

            # 2. Definite `الـ` (including attached `لِلْـ` where ا drops) + Tanwin on the same word
            is_att_prep, _ = _is_attached_prep_definite(g)
            has_def_al = (
                is_att_prep
                or _is_definite_al_word(g, 0)
                or (len(g) >= 4 and g[0][0] in ("و", "ف", "ب", "ك", "ل", "أ") and _is_definite_al_word(g, 1))
                or (len(g) >= 5 and g[0][0] in ("و", "ف") and g[1][0] in ("ب", "ك") and _is_definite_al_word(g, 2))
            )
            has_tanwin = bool(set(g[-1][1]) & {TAN_F, TAN_D, TAN_K}) or (
                len(g) >= 2 and g[-1][0] in ("ا", "ى") and not g[-1][1] and TAN_F in g[-2][1]
            )
            if has_def_al and has_tanwin:
                hard.append(f"اجتماع أداة التعريف (ال) والتنوين في ({raw_w})")

            # 3. Consecutive standalone prepositions (e.g., فِي عَلَى / مِنْ إِلَى; exempts classical مِنْ عَلَى
            # and prevents false fire when the second preposition carries وَ/فَ conjunction like فِي الدَّارِ وَفِي...)
            cur_is_prep = _is_standalone_prep(raw_w, g)
            prev_skel = DIAC_STRIP_RE.sub("", prev_word) if prev_word else ""
            prev_base_prep = prev_skel[1:] if prev_skel in ("وفي", "ففي", "ومن", "فمن", "وعن", "فعن", "وعلى", "فعلى", "وإلى", "فإلى", "والى", "فالى") else prev_skel
            if (
                prev_was_prep
                and cur_is_prep
                and skel in ("في", "من", "عن", "على", "إلى", "الى")
                and (prev_base_prep, skel) != ("من", "على")
            ):
                hard.append(f"تتابع حرفَي جر ({prev_word} {raw_w})")

            # 4. Definite `الـ`-noun case check after standalone preposition
            if prev_was_prep and _is_definite_al_word(g, 0):
                err = _check_definite_genitive(raw_w, g, is_hemistich_end=is_last, next_skel=next_skel)
                if err:
                    hard.append(err)

            # 5. Definite attached-preposition (`بِالْـ` / `كَالْـ` / `لِلْـ`) case check
            if is_att_prep:
                err = _check_definite_genitive(raw_w, g, is_hemistich_end=is_last, next_skel=next_skel)
                if err:
                    hard.append(err)

            # 5b. Masculine demonstrative (هَذَا / ذَلِكَ) directly before definite feminine `الـ...ة`
            if prev_skel in MASCULINE_DEMONSTRATIVES and _is_definite_al_word(g, 0):
                if skel.endswith("ة") and len(skel) >= 5 and skel not in MASCULINE_TA_MARBUTA:
                    hard.append(f"عدم تطابق التذكير والتأنيث ({prev_word} {raw_w})")

            # 5b2. Non-verb noun standing as verb after conditional إِذَا at hemistich end (e.g. إِذَا وَغَى)
            if is_last and prev_skel in ("إذا", "اذا", "وإذا", "فإذا") and skel in NON_VERB_AFTER_IDHA:
                hard.append(f"خطأ نحوي: استخدام الاسم ({raw_w}) كفعل بعد أداة الشرط ({prev_word})")

            # 5b2b. Metric-cheating misspellings (e.g. الْمَرَاةُ instead of الْمَرْأَةُ / الْمِرْآةُ)
            if skel in METRIC_CHEAT_TYPOS:
                hard.append(f"خطأ إملائي/صرفي: تحريف ({raw_w}) — الصواب ({METRIC_CHEAT_TYPOS[skel]})")

            # 5b2c. كَمْ مَنْ (fatha on مَنْ) instead of كَمْ مِنْ (kasra on مِنْ)
            if prev_skel in ("كم", "وكم", "فكم") and skel == "من" and g and FATHA_CH in g[0][1]:
                hard.append(f"خطأ نحوي: ({prev_word} {raw_w}) — الصواب (كَمْ مِنْ) بكسر الميم")

            # 5b2d. Form IV past fakk-al-idgham with kasra (أَحْبِبْتُ / أَعْدِدْتُ instead of أَحْبَبْتُ / أَعْدَدْتُ)
            f4_start = 1 if (len(g) >= 6 and g[0][0] in ("و", "ف")) else 0
            if len(g) >= f4_start + 5:
                a_c, a_d = g[f4_start]
                c1, d1 = g[f4_start + 1]
                c2, d2 = g[f4_start + 2]
                c3, d3 = g[f4_start + 3]
                c4, _ = g[f4_start + 4]
                if (
                    a_c == "أ" and FATHA_CH in a_d
                    and SUKUN_CH in d1
                    and c2 == c3
                    and KASRA_CH in d2 and SHADDA_CH not in d2
                    and SUKUN_CH in d3
                    and c4 in ("ت", "ن")
                ):
                    hard.append(f"خطأ صرفي: كسر عين الفعل الرباعي الماضي عند فك الإدغام في ({raw_w}) — الصواب بالفتح")

            # 5b2e. Accusative indefinite noun (ـًا) modified by hemistich-end quiescent indefinite participle (فَرْضًا مُحْتَتَمْ)
            if (
                is_last
                and prev_g
                and prev_skel not in ADVERB_TAN_F_EXEMPT
                and not _is_definite_al_word(prev_g, 0)
                and (
                    TAN_F in prev_g[-1][1]
                    or (len(prev_g) >= 2 and prev_g[-1][0] in ("ا", "ى") and not prev_g[-1][1] and TAN_F in prev_g[-2][1])
                )
                and len(g) >= 4
                and not _is_definite_al_word(g, 0)
                and g[0][0] == "م"
                and DAMMA_CH in g[0][1]
                and SUKUN_CH in g[-1][1]
            ):
                hard.append(f"خطأ نحوي: تسكين النعت المنصوب المنوّن وقفاً ({prev_word} {raw_w}) — الصواب الوقف بالألف")

            # 5b2f. Unambiguous present verb (يُ/تُ/نُ/أُ OR يَ+Cْ) or كَانَ وأخواتها followed directly by
            # definite genitive noun (الـ...ِ) — exempts sound feminine plural ـَاتِ where kasra IS accusative!
            is_fem_pl = len(g) >= 5 and g[-1][0] == "ت" and g[-2][0] == "ا" and not g[-2][1]
            if (
                prev_g
                and (
                    _is_unambiguous_damma_present_verb(prev_g)
                    or _is_unambiguous_yafal_present_verb(prev_g)
                    or prev_was_kana
                )
                and _is_definite_al_word(g, 0)
                and skel not in DEFINITE_INVARIANT
                and not _is_plural_or_dual_ending(skel, g)
                and not is_fem_pl
                and KASRA_CH in g[-1][1]
                and g[-1][0] not in ("ي", "ا", "ى", "و")
            ):
                hard.append(f"خطأ نحوي: جر المعرّف بـ (ال) بعد الفعل ({prev_word} {raw_w}) — حقّه الرفع أو النصب")

            # 5b3. Definite sound masculine plural participle (الْخَائِنِينَ / الظَّالِمِينَ) followed by
            # singular definite genitive adjective (الْمُجْرِمِ) — number agreement violation
            if (
                prev_g
                and len(prev_g) >= 7
                and _is_definite_al_word(prev_g, 0)
                and prev_skel not in SINGULAR_IN_NOUNS
                and prev_g[-1][0] == "ن"
                and FATHA_CH in prev_g[-1][1]
                and prev_g[-2][0] == "ي"
                and not prev_g[-2][1]
                and _is_definite_al_word(g, 0)
                and skel not in DEFINITE_INVARIANT
                and not _is_plural_or_dual_ending(skel, g)
                and not skel.endswith("ة")
                and KASRA_CH in g[-1][1]
                and g[-1][0] not in ("ي", "ا", "ى", "و")
            ):
                hard.append(f"خطأ نحوي: عدم تطابق العدد بين الجمع ({prev_word}) والنعت المفرد ({raw_w})")

            # 5c. Impossible unassimilated kasra reduplication at word end (فك الإدغام المكسور)
            # Catches model-invented fake rhyme words like الْغَابِبِ / مَكَاسِسِ / جَاحِحِ / الْكِبْرِرْ
            # while exempting valid 4-letter jussive/imperative verbs (أَحْبِبْ / يَضْلِلْ / احْلِلْ).
            end_i = len(g)
            while end_i > 2 and g[end_i - 1][0] in ("ا", "ى", "ي", "و", "ه") and not g[end_i - 1][1]:
                end_i -= 1
            if end_i >= 3:
                c1, d1 = g[end_i - 2]
                c2, d2 = g[end_i - 1]
                if c1 == c2 and KASRA_CH in d1 and SHADDA_CH not in d1 and SHADDA_CH not in d2:
                    # Check valid 4-letter jussive/imperative stem: [أ/ا/ي/ت/ن] + Cْ + Cِ + Cْ (with optional و/ف)
                    start_v = 1 if (g[0][0] in ("و", "ف") and end_i == 5) else 0
                    is_valid_jussive_fakk = (
                        SUKUN_CH in d2
                        and (end_i - start_v) == 4
                        and g[start_v][0] in ("أ", "ا", "ي", "ت", "ن")
                        and SUKUN_CH in g[start_v + 1][1]
                    )
                    if not is_valid_jussive_fakk:
                        hard.append(f"فك إدغام مستحيل / كلمة قافية مصطنعة ({raw_w})")

            # 6. Indicative (`DAMMA`) sound present verb after jussive `لَمْ` or subjunctive `لَنْ` / `أَنْ`
            # Exempt:
            #   - After `لَمْ`: 3-letter Form I defective-waw jussives: يَـ[Cْ]ـ[Cُ] (لَمْ يَعْفُ، لَمْ يَدْعُ)
            #   - Attached plural pronouns ـكُمُ / ـهُمُ (ضم ميم الجمع للوزن/الوصل: لَمْ يَأْتِكُمُ)
            if (prev_was_jazm or prev_was_lan or prev_was_an) and len(g) >= 3:
                c0, d0 = g[0]
                lc, lds = g[-1]
                is_defective_jussive_waw = (prev_was_jazm and len(g) == 3 and SUKUN_CH in g[1][1])
                is_plural_pron_damma = (lc == "م" and len(g) >= 2 and g[-2][0] in ("ه", "ك"))
                if (
                    not is_defective_jussive_waw
                    and not is_plural_pron_damma
                    and c0 in ("ي", "ت", "ن", "أ")
                    and bool(set(d0) & {FATHA_CH, DAMMA_CH})
                    and DAMMA_CH in lds
                    and (prev_was_lan or prev_was_an or SHADDA_CH not in lds)
                    and lc not in ("ه", "ك")
                    and not _is_definite_al_word(g, 0)
                ):
                    hard.append(f"خطأ نحوي: رفع الفعل المضارع بعد ({prev_word}) في ({raw_w})")

            # 6b. Nominative (`DAMMA`) or non-fem-plural Genitive (`KASRA`) definite `الـ`-noun directly after
            #     إِنَّ / كَأَنَّ / لَكِنَّ / لَيْتَ / لَعَلَّ
            if prev_was_inna and _is_definite_al_word(g, 0):
                if (
                    skel not in DEFINITE_INVARIANT
                    and not _is_plural_or_dual_ending(skel, g)
                    and not (g[-1][0] in ("ا", "ى", "ي", "و") and not g[-1][1])
                ):
                    if DAMMA_CH in g[-1][1] or TAN_D in g[-1][1]:
                        hard.append(f"خطأ نحوي: رفع اسم ({prev_word}) المعرّف بـ (ال) في ({raw_w})")
                    elif (KASRA_CH in g[-1][1] or TAN_K in g[-1][1]) and not is_fem_pl:
                        hard.append(f"خطأ نحوي: جر اسم ({prev_word}) المعرّف بـ (ال) في ({raw_w})")

            # 7. Immediate consecutive word repetition
            if prev_word and skel and skel == DIAC_STRIP_RE.sub("", prev_word) and len(skel) >= 2:
                soft.append(f"تكرار فوري متتالي ({raw_w})")

            # 8. Dangling hemistich-end checks
            if is_last and not is_tadwir:
                if skel in DANGLING_ARTICLES:
                    hard.append(f"بتر أداة/حرف متصل في نهاية الشطر ({raw_w})")
                elif is_ajuz and skel in DANGLING_AJUZ_ENDS:
                    hard.append(f"نهاية بيت معلّقة بحرف/أداة ناقصة ({raw_w})")
                elif (not is_ajuz) and skel in HANGING_SADR_ENDS:
                    soft.append(f"نهاية صدر معلّقة ({raw_w})")

            prev_word = raw_w
            prev_g = g
            prev_was_prep = cur_is_prep
            prev_was_jazm = _is_jazm_particle(raw_w, g)
            prev_was_lan = _is_nasb_lan_particle(raw_w, g)
            prev_was_an = _is_an_nasb_particle(raw_w, g)
            prev_was_inna = _is_inna_particle(raw_w, g)
            prev_was_kana = _is_kana_sister(raw_w, g)

        return hard, soft

    def audit_bayt(self, sadr: str, ajuz: str) -> FluencyResult:
        """Audit a full vocalized Arabic bayt for Nahw, diacritic integrity, and surface fluency."""
        is_tadwir = sadr.rstrip().endswith(TATWEEL_CH) or ajuz.lstrip().startswith(TATWEEL_CH)
        h_s, w_s = self.audit_hemistich(sadr, is_ajuz=False, is_tadwir=is_tadwir)
        h_a, w_a = self.audit_hemistich(ajuz, is_ajuz=True, is_tadwir=is_tadwir)
        hard = h_s + h_a
        soft = w_s + w_a

        # Bayt-level lexical diversity & repetition checks
        all_words = [
            DIAC_STRIP_RE.sub("", w)
            for w in NON_AR_RE.sub(" ", (sadr + " " + ajuz).replace(TATWEEL_CH, "")).split()
            if DIAC_STRIP_RE.sub("", w)
        ]
        n_total = max(1, len(all_words))
        n_stop = sum(1 for w in all_words if w in STOPWORDS)
        stop_ratio = round(n_stop / n_total, 3)

        content_words = [w for w in all_words if w not in STOPWORDS and len(w) >= 3]
        n_content = len(content_words)
        uniq_content = len(set(content_words))
        uniq_ratio = round(uniq_content / max(1, n_content), 3) if n_content else 1.0

        # Detect repeated content words inside the same bayt
        seen_c: Dict[str, int] = {}
        for cw in content_words:
            seen_c[cw] = seen_c.get(cw, 0) + 1
        for cw, cnt in seen_c.items():
            if cnt >= 2:
                soft.append(f"تكرار كلمة محتوى ({cw}×{cnt})")

        if stop_ratio >= 0.55:
            soft.append(f"حشو مرتفع بكلمات وظيفية ({int(stop_ratio * 100)}%)")

        # Compute clean 0..100 fluency score & generation rerank penalty
        raw_deduct = 30 * len(hard) + 12 * len(soft)
        score = max(0, min(100, 100 - raw_deduct))
        hanging_sadr_extra = sum(0.85 for w in soft if w.startswith("نهاية صدر معلّقة"))
        penalty = round(1.5 * len(hard) + 0.35 * len(soft) + hanging_sadr_extra, 3)

        # Categorize findings cleanly for MCP / API / scholarly reporting
        cats: Dict[str, List[str]] = {"diacritics": [], "sarf": [], "nahw": [], "style": list(soft)}
        for err in hard:
            if any(k in err for k in ("تشكيل", "الشدة والسكون", "ألف عارية", "ألف المد", "سكون متبوع", "التقاء ساكنين", "لام (ال) الشمسية")):
                cats["diacritics"].append(err)
            elif any(k in err for k in ("صرفي", "إدغام", "التنوين", "تاء مربوطة", "ألف مقصورة", "إملاء فاسد")):
                cats["sarf"].append(err)
            else:
                cats["nahw"].append(err)

        return FluencyResult(
            ok=(len(hard) == 0),
            score=score,
            penalty=penalty,
            hard_errors=hard,
            soft_warnings=soft,
            stopword_ratio=stop_ratio,
            unique_content_ratio=uniq_ratio,
            categories=cats,
        )

    def audit_poem(self, bayts: Sequence[Tuple[str, str]]) -> PoemFluencyResult:
        """Audit all verses of a poem and aggregate Nahw/diacritic integrity."""
        results = [self.audit_bayt(s, a) for s, a in bayts]
        num = len(results)
        valid_n = sum(1 for r in results if r.ok)
        all_hard: List[str] = []
        all_soft: List[str] = []
        for idx, r in enumerate(results, start=1):
            for err in r.hard_errors:
                all_hard.append(f"البيت {idx}: {err}")
            for warn in r.soft_warnings:
                all_soft.append(f"البيت {idx}: {warn}")
        avg_score = round(sum(r.score for r in results) / max(1, num)) if num else 100
        cloning_errors = detect_poem_template_cloning(bayts)
        return PoemFluencyResult(
            ok=(len(all_hard) == 0),
            score=int(avg_score),
            valid_bayts=valid_n,
            num_bayts=num,
            hard_errors=all_hard,
            soft_warnings=all_soft,
            bayt_results=results,
            template_cloning_errors=cloning_errors,
        )

    def audit_poetic_strength(self, sadr: str, ajuz: str = "") -> Dict[str, object]:
        """Detect AI cliché padding / rakaka (ركاكة وحشو آلي) for candidate tournament ranking.

        Does NOT alter `audit_bayt().ok` (keeps 0% false positives on classical heritage).
        Returns `{poetic_score: 0..100, rakaka_penalty: int, cliche_hits: [...], warnings: [...]}`.
        """
        combined = f"{sadr} {ajuz}".strip()
        bare = " ".join(DIAC_STRIP_RE.sub("", NON_AR_RE.sub(" ", combined.replace(TATWEEL_CH, ""))).split())
        cliche_hits: List[str] = []
        for phrase, label in AI_CLICHE_FILLERS:
            if phrase in bare:
                cliche_hits.append(label)

        fr = self.audit_bayt(sadr, ajuz) if ajuz.strip() else None
        warnings: List[str] = list(cliche_hits)
        deduct = 20 * len(cliche_hits)

        if fr is not None:
            for sw in fr.soft_warnings:
                if sw.startswith("نهاية صدر معلّقة"):
                    deduct += 15
                elif sw.startswith("تكرار"):
                    deduct += 12
                elif sw.startswith("حشو مرتفع"):
                    deduct += 15
                else:
                    deduct += 8
                warnings.append(sw)
            if fr.stopword_ratio >= 0.45 and not any("حشو مرتفع" in w for w in warnings):
                deduct += 8
                warnings.append(f"نسبة كلمات وظيفية مرتفعة نسبياً ({int(fr.stopword_ratio * 100)}%)")
            if fr.unique_content_ratio < 0.85:
                deduct += 10
        else:
            words = [w for w in bare.split() if w]
            n_tot = max(1, len(words))
            sw_r = sum(1 for w in words if w in STOPWORDS) / n_tot
            if sw_r >= 0.50:
                deduct += 15
                warnings.append(f"حشو مرتفع في الشطر ({int(sw_r * 100)}%)")
            if words and words[-1] in HANGING_SADR_ENDS:
                deduct += 15
                warnings.append(f"نهاية صدر معلّقة ({words[-1]})")

        poetic_score = max(0, min(100, 100 - deduct))
        return {
            "poetic_score": poetic_score,
            "rakaka_penalty": deduct,
            "cliche_hits": cliche_hits,
            "warnings": warnings,
        }


__all__ = [
    "ArabicFluencyAuditor",
    "FluencyResult",
    "PoemFluencyResult",
    "detect_poem_template_cloning",
]
