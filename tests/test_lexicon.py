"""Unit tests for optional external lexicon loading, filters and normalizer."""

from __future__ import annotations

import pytest

from arabic_poetry.lexicon import (
    Lexicon,
    default_lexicon_path,
    norm_word,
    rep_penalty_poem,
    rep_penalty_v3,
    rhyme_signature,
    split_ok,
    strip_diacritics,
)
from arabic_poetry.normalizer import (
    normalize_poetry_canonical,
    strip_sila_for_display,
)


@pytest.fixture(scope="module")
def lexicon(tmp_path_factory) -> Lexicon:
    path = tmp_path_factory.mktemp("external_lexicon") / "words.txt"
    path.write_text(
        "\n".join([
            "الكتاب", "كتاب", "بكتاب", "المربع", "السما", "قفا", "في", "إن",
        ]),
        encoding="utf-8",
    )
    return Lexicon.load(path)


def test_no_lexicon_is_bundled_or_required(monkeypatch):
    monkeypatch.delenv("ARABIC_LEXICON_PATH", raising=False)
    assert default_lexicon_path() is None
    with pytest.raises(FileNotFoundError, match="No lexicon configured"):
        Lexicon.load()


def test_optional_lexicon_loads_from_explicit_path_and_env(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit.txt"
    explicit.write_text("كلمة أخرى\n", encoding="utf-8")
    loaded = Lexicon.load(explicit)
    assert len(loaded) == 2 and "كلمة" in loaded

    env_file = tmp_path / "env.txt"
    env_file.write_text("بيت شعر\n", encoding="utf-8")
    monkeypatch.setenv("ARABIC_LEXICON_PATH", str(env_file))
    assert default_lexicon_path() == env_file
    loaded_env = Lexicon.load()
    assert len(loaded_env) == 2 and "بيت" in loaded_env


def test_empty_external_lexicon_is_rejected(tmp_path, monkeypatch):
    monkeypatch.delenv("ARABIC_LEXICON_PATH", raising=False)
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n\t", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        Lexicon.load(empty)


def test_strip_diacritics_and_norm_word():
    assert strip_diacritics("الْكِتَابُ") == "الكتاب"
    assert strip_diacritics("مُحَمَّدٌ") == "محمد"
    assert norm_word("وَالْكِتَابُ") == "كتاب"
    assert norm_word("الْفَتَى") == "فتى"


def test_words_ok(lexicon):
    assert lexicon.words_ok("إِنَّ الْمُرَبَّعِ فِي السَّمَا") is True
    assert lexicon.words_ok("كلمة") is False  # fewer than 2 words
    assert lexicon.lex_ok_word("زَنْقَرِيرُ") is False  # invented form absent from external lexicon
    assert lexicon.words_ok("قِفَا زَنْقَرِيرُ") is False
    assert lexicon.words_ok("قَزْمَرَانُ بَرْقَشٌ") is False


def test_prefix_suffix_handling(lexicon):
    assert lexicon.lex_ok_word("وَالْكِتَابُ") is True
    assert lexicon.lex_ok_word("بِكِتَابِهَا") is True
    assert lexicon.lex_ok_word("أَب") is True  # short words (< 3 letters) pass


def test_split_ok():
    assert split_ok("قِفَا نَبْكِ", "مِنْ ذِكْرَى") is True
    assert split_ok("قِفَا نَبْكِ", "وَكَانَ") is True
    # hemistich must not end on a bare article/particle or a single-letter word
    assert split_ok("قِفَا الْ", "كِتَابٌ") is False
    assert split_ok("قِفَا وَ", "كَتَبَ") is False
    assert split_ok("قِفَا", "بِ الْكِتَابِ") is False


def test_rhyme_signature_and_penalties():
    ends_ha, haraka = rhyme_signature("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "ل")
    assert ends_ha is False
    assert haraka == "\u0650"

    bayt = "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ  بِسِقْطِ اللِّوَى بَيْنَ الدُّخُولِ فَحَوْمَلِ"
    # sadr and ajuz share no content words beyond short particles -> low penalty
    assert rep_penalty_v3(bayt) == 0.0
    assert rep_penalty_poem(bayt, prev_words=set()) == 0.0

    repeated = "يَا لَيْلُ يَا لَيْلُ يَا لَيْلُ  يَا لَيْلُ يَا لَيْلُ يَا لَيْلُ"
    assert rep_penalty_v3(repeated) > 0.0
    assert rep_penalty_poem(repeated, prev_words={norm_word("لَيْلُ")}) > rep_penalty_v3(repeated)


def test_normalizer_canonical_rules():
    # Shadda/haraka ordering: haraka before shadda is fixed to shadda first (explicit escapes avoid editor reordering)
    canonical = "مُحَم\u0651\u064eدٌ"   # mu + ha + ma + shadda + fatha + dal + tanwin damm
    swapped = "مُحَم\u064e\u0651دٌ"     # fatha before shadda
    assert normalize_poetry_canonical(canonical, explicit_sukun=False) == canonical
    assert normalize_poetry_canonical(swapped, explicit_sukun=False) == canonical
    # Tatweel stripped, hamzas preserved, unvocalized words untouched
    assert normalize_poetry_canonical("أَحْـمَدُ", explicit_sukun=False) == "أَحْمَدُ"
    assert normalize_poetry_canonical("كتاب جديد", explicit_sukun=True) == "كتاب جديد"
    # Explicit sukun added to bare consonants in vocalized words
    assert normalize_poetry_canonical("الْكِتَابُ", explicit_sukun=True) == "الْكِتَابُ"
    assert normalize_poetry_canonical("بَيْتٌ", explicit_sukun=True) == "بَيْتٌ"
    out = normalize_poetry_canonical("كَتَبَ", explicit_sukun=True)
    assert "\u0652" not in out  # every letter is vocalized
    # Sila removal for display
    assert strip_sila_for_display("بِهِ\u06e6") == "بِهِ"
