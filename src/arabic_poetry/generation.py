"""Generation pipelines for Sa'luk v2.5.

Three modes are provided:

* ``generate_raw``        — single-shot sampling from ``<|bahr:M|> <|rawi:R|>\\n``.
                            Fast, but weight/rhyme accuracy is low (this is the
                            model's raw prior, not the verified protocol).
* ``generate_branched_bayt`` — faithful port of the reported branched protocol
                            (``branched_poetry_v3.py``): sample sadrs, keep those
                            that pass the prosodic verifier, branch ajuz candidates
                            for each, keep bayts where the independent verifier
                            confirms meter + rawi, and rerank by mean token
                            log-probability minus a repetition penalty.
                            ``BranchedConfig()`` defaults reproduce that protocol
                            (4 sadr batches, 2 ajuz batches, batch 32); the local
                            desktop app runs more tries via
                            ``app_runtime_branched_config()`` (6/3 loops, batch 32
                            on CUDA / 16 on CPU).
* ``generate_poem``       — multi-bayt extension of the branched protocol that
                            conditions each new bayt on the previous ones and
                            enforces hard poem-level rhyme rules by default:
                            no iqwaa (rawi vowel must match the first accepted
                            bayt), no itaa (no repeated normalized rhyme word),
                            and stable pronoun-hā wasl.  Passing
                            ``strict_rhyme=False`` is only a legacy opt-out that
                            turns iqwaa back into a rerank penalty.

No lexicon is bundled.  Lexicon filtering is an optional external heuristic:
leave ``BranchedConfig().use_lexicon`` at its ``False`` default, or supply a
``Lexicon`` / ``ARABIC_LEXICON_PATH`` together with ``use_lexicon=True``.

The branched modes are rejection-sampling pipelines guided by a rule-based
verifier, optional lexicon and log-probability reranker.  They improve prosodic
validity dramatically, but they do NOT fix semantics: meaning can remain
fragmented.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import torch
import torch.nn.functional as F

from .fluency import ArabicFluencyAuditor
from .lexicon import (
    Lexicon,
    norm_word,
    rep_penalty_poem,
    rep_penalty_v3,
    rhyme_signature,
    split_ok,
    strip_diacritics,
)
from .verifier import ArudVerifier

METERS: list[str] = [
    "tawil", "kamil", "basit", "wafir", "mutaqarib",
    "madid", "hazaj", "ramal", "khafif", "rajaz",
]
RAWIS: list[str] = ["م", "ب", "ر", "ل", "ن", "د", "ق", "ع", "س", "ت", "ح", "ف"]
EOS_TOKEN_ID = 2


# ---------------------------------------------------------------------------
# Model / tokenizer loading
# ---------------------------------------------------------------------------

def _resolve_dtype(device: torch.device, dtype: str | torch.dtype | None) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    name = (dtype or "auto").lower()
    if name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32  # bf16 matmul is slow on CPU; load bf16 weights as fp32 for CPU inference
    table = {
        "float32": torch.float32, "fp32": torch.float32,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float16": torch.float16, "fp16": torch.float16,
    }
    if name not in table:
        raise ValueError(f"Unknown dtype {dtype!r}; use auto/fp32/bf16/fp16.")
    return table[name]


def load_model_and_tokenizer(
    model_path: str | Path,
    device: str = "auto",
    dtype: str | torch.dtype = "auto",
):
    """Load the model and tokenizer from a local Hugging Face folder or Hub repo id.

    ``device='auto'`` uses CUDA when available, else CPU.  ``dtype='auto'`` uses
    bfloat16 on CUDA and float32 on CPU (recommended: CPU bf16 is very slow).
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install dependencies first: pip install -r requirements.txt") from exc

    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch_dtype = _resolve_dtype(dev, dtype)
    path = str(model_path)

    # transformers >= 4.56 renamed the precision kwarg to `dtype` (older versions use `torch_dtype`).
    import transformers

    version = tuple(int(part) for part in transformers.__version__.split(".")[:2] if part.isdigit())
    if version >= (4, 56):
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, dtype=torch_dtype)
    else:  # pragma: no cover - compatibility path for transformers 4.44–4.55
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch_dtype)
    model.to(dev)
    model.eval()
    # Re-tie after `.to()`: on some torch/transformers combinations `.to()` can replace parameters.
    if getattr(model, "lm_head", None) is not None and hasattr(model, "emb"):
        model.lm_head.weight = model.emb.weight
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return model, tokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_prompt(meter: str, rawi: str) -> str:
    """Training-format conditioning header for meter + rawi."""
    return f"<|bahr:{meter}|> <|rawi:{rawi}|>\n"


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return [int(x) for x in (ids.ids if hasattr(ids, "ids") else ids)]


def decode_ids(tokenizer, ids: Sequence[int]) -> str:
    """Decode token ids, skipping special tokens (matches the original generation scripts)."""
    try:
        return tokenizer.decode(list(ids), skip_special_tokens=True)
    except TypeError:  # pragma: no cover
        return tokenizer.decode(list(ids))


def _forward_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids, use_cache=False)
    return out.logits if hasattr(out, "logits") else out[0]


def _max_ctx(model) -> int:
    cfg = getattr(model, "config", None)
    return int(getattr(cfg, "max_position_embeddings", 1024))


# ---------------------------------------------------------------------------
# Batched sampling (temperature + nucleus top-p), same sampler as the original scripts
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    prompt_ids: Sequence[int],
    batch_size: int = 32,
    max_new_tokens: int = 24,
    stop_strings: Sequence[str] = (),
    temperature: float = 0.85,
    top_p: float = 0.95,
    eos_token_id: int = EOS_TOKEN_ID,
) -> list[list[int]]:
    """Sample ``batch_size`` continuations of ``prompt_ids`` with temperature + top-p.

    Stops each sequence at EOS, ``max_new_tokens``, or when a decoded continuation
    contains any stop string.  Returns newly generated token ids (without prompt).
    """
    device = next(model.parameters()).device
    prompt = [int(t) for t in prompt_ids]
    plen = len(prompt)
    seqs = [list(prompt) for _ in range(batch_size)]
    done = [False] * batch_size

    for _ in range(max_new_tokens):
        if all(done):
            break
        max_len = max(len(s) for s in seqs)
        x = torch.full((batch_size, max_len), eos_token_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            if s:
                x[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        logits = _forward_logits(model, x)[:, -1].float()
        if temperature <= 0:
            nxt = logits.argmax(dim=-1).tolist()
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            sv, idx = torch.sort(probs, descending=True, dim=-1)
            mask = (torch.cumsum(sv, dim=-1) - sv) > top_p
            sv = sv.masked_fill(mask, 0.0)
            sv = sv / sv.sum(dim=-1, keepdim=True)
            nxt = idx.gather(1, torch.multinomial(sv, 1)).squeeze(1).tolist()
        for i, token in enumerate(nxt):
            if done[i]:
                continue
            token = int(token)
            seqs[i].append(token)
            if token == eos_token_id:
                done[i] = True
            elif stop_strings:
                text = decode_ids(tokenizer, seqs[i][plen:])
                if any(stop in text for stop in stop_strings):
                    done[i] = True
    return [s[plen:] for s in seqs]


# ---------------------------------------------------------------------------
# Single-shot generation
# ---------------------------------------------------------------------------

def parse_bayts_from_text(text: str, max_bayts: Optional[int] = None) -> list[str]:
    """Extract normalized ``sadr  ajuz`` lines (two spaces) from generated text."""
    bayts: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if "  " not in line:
            continue
        sadr, ajuz = line.split("  ", 1)
        sadr, ajuz = sadr.strip(), ajuz.strip()
        if not sadr or not ajuz:
            continue
        bayts.append(f"{sadr}  {ajuz}")
        if max_bayts is not None and len(bayts) >= max_bayts:
            break
    return bayts


@torch.no_grad()
def generate_raw(
    model,
    tokenizer,
    meter: str = "tawil",
    rawi: str = "م",
    num_bayts: int = 3,
    num_samples: int = 1,
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.85,
    top_p: float = 0.95,
    seed: Optional[int] = None,
) -> list[dict]:
    """Single-shot sampling without verifier guidance (shows the raw model prior)."""
    if meter not in METERS:
        raise ValueError(f"Unknown meter {meter!r}; supported: {METERS}")
    if seed is not None:
        set_seed(seed)
    prompt = build_prompt(meter, rawi)
    pids = _encode(tokenizer, prompt)
    if max_new_tokens is None:
        max_new_tokens = min(_max_ctx(model) - len(pids) - 1, 34 * num_bayts + 8)
    max_new_tokens = max(1, min(max_new_tokens, _max_ctx(model) - len(pids)))
    generations = generate_batch(
        model, tokenizer, pids, batch_size=num_samples, max_new_tokens=max_new_tokens,
        stop_strings=(), temperature=temperature, top_p=top_p,
    )
    results = []
    for gen in generations:
        raw_text = decode_ids(tokenizer, gen)
        results.append({
            "meter": meter,
            "rawi": rawi,
            "prompt": prompt,
            "raw_text": raw_text,
            "bayts": parse_bayts_from_text(raw_text, max_bayts=num_bayts),
            "completion_tokens": len(gen),
        })
    return results


# ---------------------------------------------------------------------------
# Branched generation (verified protocol)
# ---------------------------------------------------------------------------

@dataclass
class BranchedConfig:
    """Settings of the reported v3 branched protocol (defaults match branched_poetry_v3.py)."""

    batch_size: int = 32
    max_sadr_loops: int = 4          # batches of sadrs per bayt (batch_size samples each)
    max_good_sadrs: int = 4          # stop after collecting this many verifier-valid sadrs
    max_ajuz_loops: int = 2          # batches of ajuz per good sadr
    max_candidates: int = 6          # valid bayt candidates kept for reranking
    max_new_tokens: int = 24         # per hemistich (sadr or ajuz)
    temperature: float = 0.85
    top_p: float = 0.95
    use_lexicon: bool = False        # optional external lexicon; none is bundled
    enforce_nahw: bool = True        # hard Nahw/diacritic filter + surface fluency rerank penalty


# Runtime preset of the local Sa'luk127M desktop app (core/inference.py):
# poetry mode uses 6 sadr batches, 3 ajuz batches per good sadr, and halves the
# batch size on CPU.  Hard post-verifier poem filters (iqwaa / itaa / ha-wasl)
# are enforced in the app engine; in this package ``generate_poem`` enforces
# the same hard iqwaa + itaa + ha-wasl policy by default (``strict_rhyme=True``).
APP_RUNTIME_BATCH_SIZE_CUDA = 32
APP_RUNTIME_BATCH_SIZE_CPU = 16
APP_RUNTIME_SADR_LOOPS = 6
APP_RUNTIME_AJUZ_LOOPS = 3
APP_RUNTIME_GOOD_SADRS = 4
APP_RUNTIME_CANDIDATES = 6
APP_RUNTIME_HEMISTICH_TOKENS = 24


def app_runtime_branched_config(device: str = "cuda") -> BranchedConfig:
    """BranchedConfig matching the local app's poetry runtime (6/3 loops, adaptive batch)."""
    batch = (
        APP_RUNTIME_BATCH_SIZE_CUDA
        if str(device).lower().startswith("cuda")
        else APP_RUNTIME_BATCH_SIZE_CPU
    )
    return BranchedConfig(
        batch_size=batch,
        max_sadr_loops=APP_RUNTIME_SADR_LOOPS,
        max_good_sadrs=APP_RUNTIME_GOOD_SADRS,
        max_ajuz_loops=APP_RUNTIME_AJUZ_LOOPS,
        max_candidates=APP_RUNTIME_CANDIDATES,
        max_new_tokens=APP_RUNTIME_HEMISTICH_TOKENS,
        temperature=0.85,
        top_p=0.95,
        use_lexicon=False,
    )


@dataclass
class BranchedResult:
    meter: str
    rawi: str
    found: Optional[str]
    candidates: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    good_sadrs: int = 0
    sadr_tries: int = 0
    ajuz_tries: int = 0
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def bayt_logprob(model, tokenizer, prompt: str, bayt: str) -> float:
    """Mean token log-probability of ``bayt`` given ``prompt`` (teacher-forced, fp32 log-softmax)."""
    ids = _encode(tokenizer, prompt + bayt)
    pids = _encode(tokenizer, prompt)
    if len(ids) > _max_ctx(model):
        raise ValueError(f"prompt+bayt length {len(ids)} exceeds max context {_max_ctx(model)}")
    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = _forward_logits(model, x)
    logprobs = F.log_softmax(logits[0, :-1].float(), dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    token_lp = logprobs.gather(1, targets.unsqueeze(1)).squeeze(1)
    return float(token_lp[len(pids) - 1:].mean().item())


def sadr_valid(
    verifier: ArudVerifier,
    sadr: str,
    meter: str,
    *,
    allow_tasri: bool = False,
    variant: Optional[str] = None,
) -> bool:
    """Prosodic check on a candidate sadr enforcing Khalil arud rules (fixes multi-reading join bug)."""
    if len(sadr.split()) < 2 or "<|" in sadr:
        return False
    try:
        return verifier.is_valid_sadr(
            sadr, meter, allow_tasri=allow_tasri, variant=variant, strict_arud=True
        )
    except Exception:
        return False


def poem_rhyme_ok(
    ajuz: str,
    rawi: str,
    used_rhymes: set[str],
    target_ha_wasl: Optional[bool] = None,
    target_haraka: Optional[str] = None,
    *,
    strict_rhyme: bool = True,
    verifier: Optional[ArudVerifier] = None,
) -> bool:
    """Hard poem-level rhyme checks used by :func:`generate_poem`.

    Rejects **itaa** (the normalized final rhyme word already occurred in the
    poem) and **ha-wasl** inconsistency.  With the default ``strict_rhyme=True``
    it also rejects **iqwaa** by requiring the current rawi vowel/majra
    (``ArudVerifier.analyze_qafiya`` haraka label) to equal the first accepted
    bayt's vowel.  ``strict_rhyme=False`` is a legacy compatibility opt-out for
    iqwaa only; itaa stays a hard rejection.
    """
    words = ajuz.split()
    if not words:
        return False
    rhyme_w = norm_word(words[-1])
    if not rhyme_w or rhyme_w in used_rhymes:
        return False
    ends_ha, _ = rhyme_signature(ajuz, rawi)
    if target_ha_wasl is not None and ends_ha != target_ha_wasl:
        return False
    if strict_rhyme and target_haraka is not None:
        if verifier is None:
            verifier = ArudVerifier()
        _, haraka, _ = verifier.analyze_qafiya(ajuz)
        if haraka != target_haraka:
            return False
    return True


def _branched_core(
    model,
    tokenizer,
    meter: str,
    rawi: str,
    config: BranchedConfig,
    verifier: ArudVerifier,
    lexicon: Optional[Lexicon],
    full_context: str,
    sadr_filter: Optional[Callable[[str], bool]] = None,
    ajuz_extra_filter: Optional[Callable[[str, str], bool]] = None,
    penalty_fn: Optional[Callable[[str], float]] = None,
    allow_tasri: bool = True,
    target_variant: Optional[str] = None,
    target_darb_class: Optional[str] = None,
    target_ridf: Optional[str] = None,
    enforce_ridf: bool = False,
) -> BranchedResult:
    t0 = time.time()
    result = BranchedResult(meter=meter, rawi=rawi, found=None)
    fluency = ArabicFluencyAuditor() if config.enforce_nahw else None
    fl_penalties: dict[str, float] = {}
    use_lexicon = config.use_lexicon and lexicon is not None
    if config.use_lexicon and lexicon is None:
        lexicon = Lexicon.load()
        use_lexicon = True

    cache: dict[tuple[str, str], bool] = {}

    def _words_ok(text: str) -> bool:
        if not use_lexicon:
            return True
        if text not in cache:
            cache[text] = lexicon.words_ok(text)  # type: ignore[union-attr]
        return cache[text]

    def _words_ok_sadr(sadr: str) -> bool:
        # Verifier requires >=2 words for sadrs; when lexicon is disabled keep that guard.
        if not use_lexicon:
            return len(sadr.split()) >= 2
        return _words_ok(sadr)

    pids = _encode(tokenizer, full_context)
    good: list[str] = []
    seen: set[str] = set()

    with torch.inference_mode():
        # ---- Phase 1: sample sadrs and keep prosodically valid ones ----
        for _ in range(config.max_sadr_loops):
            if len(good) >= config.max_good_sadrs:
                break
            for gen in generate_batch(
                model, tokenizer, pids, batch_size=config.batch_size,
                max_new_tokens=config.max_new_tokens, stop_strings=("  ", "\n"),
                temperature=config.temperature, top_p=config.top_p,
            ):
                result.sadr_tries += 1
                txt = decode_ids(tokenizer, gen)
                if "  " not in txt:
                    continue
                sadr = txt.split("  ")[0].split("\n")[0].strip()
                if not sadr or sadr in seen:
                    continue
                if not _words_ok_sadr(sadr):
                    continue
                if sadr_filter is not None and not sadr_filter(sadr):
                    continue
                if fluency is not None and fluency.audit_hemistich(sadr, is_ajuz=False)[0]:
                    continue
                if sadr_valid(verifier, sadr, meter, allow_tasri=allow_tasri, variant=target_variant):
                    seen.add(sadr)
                    good.append(sadr)
                    if len(good) >= config.max_good_sadrs:
                        break

        # ---- Phase 2: branch ajuz for each good sadr and verify the full bayt ----
        candidates: list[str] = []
        for sadr in good:
            if len(candidates) >= config.max_candidates:
                break
            prefix_ids = _encode(tokenizer, f"{full_context}{sadr}  ")
            for _ in range(config.max_ajuz_loops):
                if len(candidates) >= config.max_candidates:
                    break
                for gen in generate_batch(
                    model, tokenizer, prefix_ids, batch_size=config.batch_size,
                    max_new_tokens=config.max_new_tokens, stop_strings=("\n",),
                    temperature=config.temperature, top_p=config.top_p,
                ):
                    result.ajuz_tries += 1
                    ajuz = decode_ids(tokenizer, gen).split("\n")[0].split("  ")[0].strip()
                    if len(ajuz.split()) < 2 or "<|" in ajuz or ajuz == sadr:
                        continue
                    if use_lexicon and not _words_ok(ajuz):
                        continue
                    if not split_ok(sadr, ajuz):
                        continue
                    if ajuz_extra_filter is not None and not ajuz_extra_filter(sadr, ajuz):
                        continue
                    check = verifier.evaluate_bayt(
                        sadr, ajuz, target_meter=meter, strict_arud=True, allow_tasri=allow_tasri, allow_rare_zihafat=False
                    )
                    if not (check.valid and check.detected_meter == meter and check.rawi == rawi):
                        continue
                    if target_variant is not None and check.variant != target_variant:
                        continue
                    if target_darb_class is not None and check.darb_class != target_darb_class:
                        continue
                    if enforce_ridf and check.ridf != target_ridf:
                        continue
                    fl_pen = 0.0
                    if fluency is not None:
                        fl = fluency.audit_bayt(sadr, ajuz)
                        if not fl.ok:
                            continue
                        fl_pen = fl.penalty
                    bayt = f"{sadr}  {ajuz}"
                    if bayt not in candidates:
                        candidates.append(bayt)
                        fl_penalties[bayt] = fl_pen
                        if len(candidates) >= config.max_candidates:
                            break

        # ---- Phase 3: rerank valid candidates by log-probability - repetition - fluency ----
        result.candidates = candidates
        if candidates:
            penalty = penalty_fn or rep_penalty_v3
            for bayt in candidates:
                result.scores[bayt] = (
                    bayt_logprob(model, tokenizer, full_context, bayt)
                    - penalty(bayt)
                    - fl_penalties.get(bayt, 0.0)
                )
            result.found = max(candidates, key=lambda b: result.scores[b])
        result.good_sadrs = len(good)
    result.elapsed_sec = round(time.time() - t0, 3)
    return result


def generate_branched_bayt(
    model,
    tokenizer,
    meter: str = "tawil",
    rawi: str = "م",
    verifier: Optional[ArudVerifier] = None,
    lexicon: Optional[Lexicon] = None,
    config: Optional[BranchedConfig] = None,
    seed: Optional[int] = None,
    use_lexicon: Optional[bool] = None,
) -> BranchedResult:
    """Generate one bayt with the reported branched verification protocol.

    This is a faithful port of ``branched_poetry_v3.py`` (single bayt per prompt).
    It performs rejection sampling over up to ``max_sadr_loops * batch_size`` sadrs
    and ``max_good_sadrs * max_ajuz_loops * batch_size`` ajuz candidates; it is not
    single-shot generation.  The returned ``found`` (or ``None``) is the best
    candidate among those that passed the verifier and optional filters.  No
    lexicon is bundled; enable ``use_lexicon=True`` only with an external list.
    """
    if meter not in METERS:
        raise ValueError(f"Unknown meter {meter!r}; supported: {METERS}")
    config = replace(config or BranchedConfig())
    if use_lexicon is not None:
        config.use_lexicon = use_lexicon
    if verifier is None:
        verifier = ArudVerifier()
    if seed is not None:
        set_seed(seed)
    return _branched_core(
        model, tokenizer, meter, rawi, config, verifier, lexicon, build_prompt(meter, rawi)
    )


@torch.no_grad()
def generate_poem(
    model,
    tokenizer,
    meter: str = "tawil",
    rawi: str = "م",
    num_bayts: int = 4,
    verifier: Optional[ArudVerifier] = None,
    lexicon: Optional[Lexicon] = None,
    config: Optional[BranchedConfig] = None,
    seed: Optional[int] = None,
    strict_rhyme: bool = True,
) -> dict:
    """Generate a multi-bayt poem (up to ``num_bayts``) with the branched protocol.

    Each bayt conditions on the previous accepted bayts.  The generator enforces:
      * the same meter and rawi letter (checked by the independent verifier),
      * no itaa: no repeated normalized rhyme word within the poem (hard),
      * no iqwaa: the rawi vowel/majra must match the first accepted bayt (hard
        by default; ``strict_rhyme=False`` is a legacy opt-out that only applies
        a rerank penalty to a vowel shift),
      * consistent use of pronoun-hā as wasl (when present),
      * unique sadr openings across the poem.

    Lexicon filtering is optional and off by default (no lexicon is bundled);
    pass ``lexicon=...`` together with ``config.use_lexicon=True`` to enable it.
    """
    if meter not in METERS:
        raise ValueError(f"Unknown meter {meter!r}; supported: {METERS}")
    config = replace(config or BranchedConfig())
    if verifier is None:
        verifier = ArudVerifier()
    if lexicon is None and config.use_lexicon:
        lexicon = Lexicon.load()
    if seed is not None:
        set_seed(seed)

    header = build_prompt(meter, rawi)
    bayts: list[str] = []
    prev_words: set[str] = set()
    used_rhymes: set[str] = set()
    used_starts: set[tuple[str, ...]] = set()
    poem_ha_wasl: Optional[bool] = None
    poem_haraka: Optional[str] = None      # verifier qafiya label, e.g. "kasra"
    poem_vowel: Optional[str] = None       # legacy raw vowel char for penalty opt-out
    poem_variant: Optional[str] = None     # structural variant ("tam" / "majzu")
    poem_darb_class: Optional[str] = None  # canonical darb class (enforces توحيد الضرب)
    poem_darb_tafila: Optional[str] = None
    poem_ridf: Optional[str] = None
    has_first_bayt = False
    steps: list[BranchedResult] = []

    for bayt_idx in range(num_bayts):
        context = header + ("\n".join(bayts) + "\n" if bayts else "")

        def sadr_filter(sadr: str, _starts=used_starts) -> bool:
            start_key = tuple(norm_word(w) for w in sadr.split()[:2])
            return start_key not in _starts

        def ajuz_filter(sadr: str, ajuz: str, _rhymes=used_rhymes, _ha=poem_ha_wasl,
                        _haraka=poem_haraka) -> bool:
            return poem_rhyme_ok(
                ajuz, rawi, _rhymes, target_ha_wasl=_ha, target_haraka=_haraka,
                strict_rhyme=strict_rhyme, verifier=verifier,
            )

        def penalty(bayt: str, _prev=prev_words, _vowel=poem_vowel) -> float:
            # strict_rhyme=True already hard-rejects iqwaa before reranking;
            # keep the historical penalty only for the legacy opt-out path.
            target = _vowel if not strict_rhyme else None
            return rep_penalty_poem(bayt, _prev, target, rawi)

        step = _branched_core(
            model, tokenizer, meter, rawi, config, verifier, lexicon, context,
            sadr_filter=sadr_filter, ajuz_extra_filter=ajuz_filter, penalty_fn=penalty,
            allow_tasri=(bayt_idx == 0),
            target_variant=poem_variant,
            target_darb_class=poem_darb_class,
            target_ridf=poem_ridf,
            enforce_ridf=(strict_rhyme and has_first_bayt),
        )
        steps.append(step)
        if step.found is None:
            break
        best = step.found
        bayts.append(best)
        best_sadr, best_ajuz = best.split("  ", 1)
        best_eval = verifier.evaluate_bayt(
            best_sadr, best_ajuz, target_meter=meter, strict_arud=True, allow_tasri=(bayt_idx == 0), allow_rare_zihafat=False
        )
        used_rhymes.add(norm_word(best_ajuz.split()[-1]))
        used_starts.add(tuple(norm_word(w) for w in best_sadr.split()[:2]))
        if poem_ha_wasl is None:
            poem_ha_wasl = rhyme_signature(best_ajuz, rawi)[0]
        if poem_haraka is None:
            poem_haraka = best_eval.rawi_haraka
        if poem_vowel is None:
            poem_vowel = rhyme_signature(best_ajuz, rawi)[1]
        if not has_first_bayt:
            poem_variant = best_eval.variant
            poem_darb_class = best_eval.darb_class
            poem_darb_tafila = best_eval.darb_tafila
            poem_ridf = best_eval.ridf
            has_first_bayt = True
        prev_words |= {norm_word(w) for w in best.split() if len(norm_word(w)) >= 2}

    return {
        "meter": meter,
        "rawi": rawi,
        "variant": poem_variant,
        "darb_class": poem_darb_class,
        "darb_tafila": poem_darb_tafila,
        "bayts": bayts,
        "complete": len(bayts) == num_bayts,
        "strict_rhyme": strict_rhyme,
        "steps": [s.to_dict() for s in steps],
    }


def run_branched_benchmark(
    model,
    tokenizer,
    n_prompts: int = 100,
    seed: int = 23,
    config: Optional[BranchedConfig] = None,
    use_lexicon: bool = False,
    verifier: Optional[ArudVerifier] = None,
    lexicon: Optional[Lexicon] = None,
    meters: Sequence[str] = METERS,
    rawis: Sequence[str] = RAWIS,
    progress: Optional[Callable[[int, int, int], None]] = None,
) -> dict:
    """Reproduce the 100-request branched benchmark (random meter/rawi combos from seed 23).

    A request counts as successful if at least one candidate bayt passed the
    verifier (meter + rawi) and optional filters; the best candidate is then
    selected by log-probability reranking.  Returns per-request records and a
    summary (success count/percentage, average tries).  No lexicon is bundled;
    ``use_lexicon=True`` requires an external word list via ``lexicon`` or
    ``ARABIC_LEXICON_PATH``.
    """
    config = replace(config or BranchedConfig(), use_lexicon=use_lexicon)
    if verifier is None:
        verifier = ArudVerifier()
    if lexicon is None and use_lexicon:
        lexicon = Lexicon.load()

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    combos = [(random.choice(list(meters)), random.choice(list(rawis))) for _ in range(n_prompts)]

    records: list[dict] = []
    t0 = time.time()
    for i, (meter, rawi) in enumerate(combos, 1):
        res = _branched_core(
            model, tokenizer, meter, rawi, config, verifier, lexicon, build_prompt(meter, rawi)
        )
        records.append(res.to_dict())
        if progress is not None and (i % 10 == 0 or i == n_prompts):
            ok = sum(1 for r in records if r["found"])
            progress(i, n_prompts, ok)

    ok = [r for r in records if r["found"]]
    summary = {
        "n_prompts": n_prompts,
        "success": len(ok),
        "success_pct": round(100.0 * len(ok) / max(1, n_prompts), 2),
        "avg_good_sadrs": round(sum(r["good_sadrs"] for r in records) / max(1, n_prompts), 2),
        "avg_sadr_tries": round(sum(r["sadr_tries"] for r in records) / max(1, n_prompts), 2),
        "avg_ajuz_tries": round(sum(r["ajuz_tries"] for r in records) / max(1, n_prompts), 2),
        "avg_candidates": round(sum(len(r["candidates"]) for r in records) / max(1, n_prompts), 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "seed": seed,
        "use_lexicon": use_lexicon,
        "config": asdict(config),
    }
    return {"summary": summary, "results": records}


def format_bayt(bayt: str) -> str:
    """Two-line display for a bayt (sadr / ajuz)."""
    if "  " in bayt:
        sadr, ajuz = bayt.split("  ", 1)
        return f"{sadr}\n{ajuz}"
    return bayt
