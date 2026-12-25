"""
Poetry + chat inference engine for Sa'luk v2.5 (vocab 36,864).

Three modes share the same public interface (load/status/cancel_generation/
stream_generate/generate) so app.py and server.py stay almost untouched:
  * poetry (default): branched sadr->ajuz search + verifier + log-prob
    reranking + repetition penalty, then hard post-verifier filters
    for إقواء (rawi vowel consistency) and إيطاء (no repeated rhyme word).
  * chat: v25_chat_v2_ep3.pt chat-SFT checkpoint with its SFT prompt template
    and fixed decoding config (temperature=0.5, top_p=0.85, top_k=40,
    repetition_penalty=1.12, no_repeat_ngram_size=4).
  * base: v25_phase2_r2_end.pt pre-chat-SFT checkpoint used for raw completion.
"""

from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .fluency import ArabicFluencyAuditor
from .model import ArabicLLM, LoadedModelInfo, load_arabic_llm
from .verifier_eval import EvalArudVerifier

METERS = ["tawil", "kamil", "basit", "wafir", "mutaqarib",
          "madid", "hazaj", "ramal", "khafif", "rajaz"]
RAWIS = ["م", "ب", "ر", "ل", "ن", "د", "ق", "ع", "س", "ت", "ح", "ف"]

DIAC = re.compile(r"[\u064b-\u0652\u0670]")
PUNCT = '،؛؟!.:"«»()'

# Fixed decoding config for the v25_chat_v2_ep3 chat-SFT checkpoint.
CHAT_GENERATION_CONFIG: Dict[str, Any] = {
    "temperature": 0.5,
    "top_p": 0.85,
    "top_k": 40,
    "repetition_penalty": 1.12,
    "no_repeat_ngram_size": 4,
}
CHAT_DEFAULT_MAX_NEW_TOKENS = 256
CHAT_STOP_STRINGS = ("\nالمستخدم:", "المستخدم:", "\nالمساعد:", "المساعد:")
BASE_MODEL_FILENAME = "v25_phase2_r2_end.pt"
CHAT_MODEL_FILENAME = "v25_chat_v2_ep3.pt"


def norm_word(word: str) -> str:
    """Strip diacritics, punctuation and one common prefix (for rhyme/repetition checks)."""
    w = DIAC.sub("", word).strip(PUNCT)
    for p in ("وال", "فال", "بال", "كال", "ال", "و", "ف", "ب", "ل", "ك"):
        if w.startswith(p) and len(w) - len(p) >= 2:
            return w[len(p):]
    return w


def rhyme_ends_ha(ajuz: str, rawi: str) -> bool:
    """True if the rhyme word ends with pronoun hā' (ه) and the rawi is not ه."""
    last_raw = ajuz.split()[-1].strip(PUNCT)
    stripped = DIAC.sub("", last_raw)
    return (rawi != "ه") and stripped.endswith("ه")


def find_earliest_stop_string(text: str, stop_strings) -> Tuple[int, Optional[str]]:
    """Return (earliest_index, matched_stop_string) or (-1, None) when none matched."""
    best_idx = -1
    best_stop: Optional[str] = None
    for s in stop_strings:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (best_idx == -1 or idx < best_idx):
            best_idx = idx
            best_stop = s
    return best_idx, best_stop


def apply_repetition_penalty_(logits: torch.Tensor, token_ids, penalty: float) -> None:
    """In-place Keskar et al. repetition penalty over the supplied recent token window."""
    if penalty <= 1.0 or not token_ids:
        return
    for tid in set(int(t) for t in token_ids):
        if 0 <= tid < logits.shape[-1]:
            val = logits[tid]
            logits[tid] = val / penalty if val > 0 else val * penalty


def compute_banned_ngram_tokens(seq, ngram_size: int) -> set:
    """Token IDs that would repeat an n-gram if appended to `seq`."""
    if ngram_size <= 0:
        return set()
    if ngram_size == 1:
        return set(int(t) for t in seq)
    prefix_len = ngram_size - 1
    if len(seq) < prefix_len:
        return set()
    prefix = tuple(seq[-prefix_len:])
    banned = set()
    limit = len(seq) - ngram_size + 1
    for i in range(limit):
        if tuple(seq[i:i + prefix_len]) == prefix:
            banned.add(int(seq[i + prefix_len]))
    return banned


def apply_no_repeat_ngram_(logits: torch.Tensor, generated_ids, ngram_size: int) -> None:
    """Ban tokens that would repeat an n-gram inside the generated reply."""
    if ngram_size <= 0:
        return
    banned = compute_banned_ngram_tokens(generated_ids, ngram_size)
    if not banned or len(banned) >= logits.shape[-1]:
        return
    vocab = logits.shape[-1]
    for tid in banned:
        if 0 <= tid < vocab:
            logits[tid] = float("-inf")


def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> int:
    """Greedy (temperature <= 0) or top-k then top-p sampling, matching the chat reference."""
    if temperature <= 1e-5:
        return int(torch.argmax(logits).item())
    scaled = logits / temperature
    vocab_size = scaled.shape[-1]
    if 0 < top_k < vocab_size:
        cutoff = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    if 0.0 < top_p < 1.0:
        cumprobs = torch.cumsum(probs, dim=-1)
        remove_mask = cumprobs > top_p
        if remove_mask.numel() > 1:
            remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(sorted_idx[0].item())
    choice = torch.multinomial(probs, num_samples=1)
    return int(sorted_idx[choice].item())


@dataclass
class GenerationConfig:
    meter: str = "tawil"
    rawi: str = "م"
    bayts: int = 4
    temperature: float = 0.85
    top_p: float = 0.95
    seed: Optional[int] = None
    mode: str = "poetry"  # "poetry" | "chat" | "base"
    max_new_tokens: int = 180

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]] = None) -> "GenerationConfig":
        if not data:
            return cls()
        d = cls()
        meter = str(data.get("meter", d.meter)).strip().lower()
        if meter not in METERS:
            meter = d.meter
        rawi = str(data.get("rawi", d.rawi)).strip()
        if rawi not in RAWIS:
            rawi = d.rawi
        try:
            bayts = max(1, min(10, int(data.get("bayts", d.bayts))))
        except (TypeError, ValueError):
            bayts = d.bayts
        try:
            temperature = max(0.1, min(1.5, float(data.get("temperature", d.temperature))))
        except (TypeError, ValueError):
            temperature = d.temperature
        top_p = d.top_p
        mode_raw = str(data.get("mode", d.mode)).strip().lower()
        if mode_raw in ("base", "completion", "raw"):
            mode = "base"
        elif mode_raw in ("chat", "assistant", "conversation"):
            mode = "chat"
        else:
            mode = "poetry"
        if mode == "chat":
            # Chat mode always runs with the fixed v25_chat_v2_ep3 decoding config.
            temperature = float(CHAT_GENERATION_CONFIG["temperature"])
            top_p = float(CHAT_GENERATION_CONFIG["top_p"])
        default_max_new = CHAT_DEFAULT_MAX_NEW_TOKENS if mode == "chat" else d.max_new_tokens
        max_new_raw = data.get("max_new_tokens")
        if max_new_raw in (None, ""):
            max_new_raw = default_max_new
        try:
            max_new_tokens = max(16, min(512, int(max_new_raw)))
        except (TypeError, ValueError):
            max_new_tokens = default_max_new
        seed_raw = data.get("seed")
        seed: Optional[int] = None
        if seed_raw not in (None, "", "null"):
            try:
                seed = int(seed_raw)
            except (TypeError, ValueError):
                seed = None
        return cls(meter=meter, rawi=rawi, bayts=bayts,
                   temperature=temperature, top_p=top_p, seed=seed,
                   mode=mode, max_new_tokens=max_new_tokens)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_tokenizer(path: str | Path) -> Any:
    tok = Tokenizer.from_file(str(path))
    if not hasattr(tok, "encode") and hasattr(tok, "compile"):
        tok = tok.compile()
    return tok


class ArabicChatEngine:
    """Same name/interface as chat app; generates verified poetry instead."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._gen_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.model: Optional[ArabicLLM] = None
        self.model_info: Optional[LoadedModelInfo] = None
        self.tokenizer: Optional[Any] = None
        self.tokenizer_path: Optional[str] = None
        self.base_model: Optional[ArabicLLM] = None
        self.base_info: Optional[LoadedModelInfo] = None
        self.base_model_path: Optional[str] = None
        self.base_error: Optional[str] = None
        self.chat_model: Optional[ArabicLLM] = None
        self.chat_info: Optional[LoadedModelInfo] = None
        self.chat_model_path: Optional[str] = None
        self.chat_error: Optional[str] = None
        self.eos_id: int = 2
        self.pad_id: int = 0
        self.chat_user_id: int = 36780
        self.chat_middle_id: int = 36781
        self.chat_assist_id: int = 36782
        self.last_error: Optional[str] = None
        self.is_generating: bool = False
        self.verifier = EvalArudVerifier()
        self.fluency = ArabicFluencyAuditor()

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self, model_path, tokenizer_path, device="auto", dtype="auto",
             base_model_path=None, chat_model_path=None) -> Dict[str, Any]:
        with self._lock:
            self.last_error = None
            if base_model_path:
                try:
                    self.base_model_path = str(Path(base_model_path).expanduser().resolve())
                except OSError:
                    self.base_model_path = str(base_model_path)
                self.base_error = None
            if chat_model_path:
                try:
                    self.chat_model_path = str(Path(chat_model_path).expanduser().resolve())
                except OSError:
                    self.chat_model_path = str(chat_model_path)
                self.chat_error = None
            tok_file = Path(tokenizer_path).expanduser().resolve()
            if not tok_file.is_file():
                raise FileNotFoundError(f"ملف التوكنايزر غير موجود: {tok_file}")
            tok = load_tokenizer(tok_file)
            model, info = load_arabic_llm(model_path, device=device, dtype=dtype)
            if tok.get_vocab_size() != model.vocab_size:
                raise ValueError(
                    f"عدم تطابق حجم المفردات: التوكنايزر={tok.get_vocab_size()} "
                    f"والموديل={model.vocab_size} (المطلوب 36864)"
                )
            self.model = model
            self.model_info = info
            self.tokenizer = tok
            self.tokenizer_path = str(tok_file)
            eos = tok.token_to_id("<|eos|>")
            pad = tok.token_to_id("<|pad|>")
            self.eos_id = int(eos) if eos is not None else 2
            self.pad_id = int(pad) if pad is not None else 0
            # v25_chat_v2_ep3 was trained with fim_prefix=USER (36780) and fim_suffix=ASSIST (36782).
            fim_prefix = tok.token_to_id("<|fim_prefix|>")
            fim_middle = tok.token_to_id("<|fim_middle|>")
            fim_suffix = tok.token_to_id("<|fim_suffix|>")
            self.chat_user_id = int(fim_prefix) if fim_prefix is not None else 36780
            self.chat_middle_id = int(fim_middle) if fim_middle is not None else 36781
            self.chat_assist_id = int(fim_suffix) if fim_suffix is not None else 36782
            return self.status()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            base_p = Path(self.base_model_path) if self.base_model_path else None
            chat_p = Path(self.chat_model_path) if self.chat_model_path else None
            return {
                "ready": self.is_ready,
                "generating": self.is_generating,
                "error": self.last_error,
                "model": asdict(self.model_info) if self.model_info else None,
                "tokenizer": {
                    "path": self.tokenizer_path,
                    "vocab_size": self.tokenizer.get_vocab_size() if self.tokenizer else None,
                    "eos_id": self.eos_id,
                    "pad_id": self.pad_id,
                },
                "base": {
                    "available": bool(base_p and base_p.is_file()),
                    "path": str(base_p) if base_p else None,
                    "checkpoint_name": BASE_MODEL_FILENAME,
                    "loaded": self.base_model is not None,
                    "error": self.base_error,
                    "model": asdict(self.base_info) if self.base_info else None,
                },
                "chat": {
                    "available": bool(chat_p and chat_p.is_file()),
                    "path": str(chat_p) if chat_p else None,
                    "checkpoint_name": CHAT_MODEL_FILENAME,
                    "loaded": self.chat_model is not None,
                    "error": self.chat_error,
                    "model": asdict(self.chat_info) if self.chat_info else None,
                    "generation_config": dict(CHAT_GENERATION_CONFIG),
                    "default_max_new_tokens": CHAT_DEFAULT_MAX_NEW_TOKENS,
                },
                "modes": ["poetry", "chat", "base"],
                "meters": METERS,
                "rawis": RAWIS,
                "default_generation": GenerationConfig().to_dict(),
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }

    def cancel_generation(self) -> None:
        self._cancel_event.set()

    # ---- branched generation (v3 logic, device-adaptive batch) ----
    @staticmethod
    def _words_ok(text: str) -> bool:
        """Structural guard: at least two words (no lexicon is bundled or used)."""
        return len(text.split()) >= 2

    def _sadr_valid(
        self,
        sadr: str,
        meter: str,
        *,
        allow_tasri: bool = False,
        variant: Optional[str] = None,
    ) -> bool:
        if len(sadr.split()) < 2 or "<|" in sadr:
            return False
        try:
            return self.verifier.is_valid_sadr(
                sadr, meter, allow_tasri=allow_tasri, variant=variant, strict_arud=True
            )
        except Exception:
            return False

    @staticmethod
    def _split_ok(sadr: str, ajuz: str) -> bool:
        sw, aw = sadr.split(), ajuz.split()
        if not sw or not aw:
            return False
        last, first = DIAC.sub("", sw[-1]), DIAC.sub("", aw[0])
        return not (last in ("ال", "وال", "فال", "بال", "كال", "لل", "ولل", "فلل", "و", "ف", "ب", "ل", "ك")
                    or len(last) == 1 or len(first) == 1)

    @staticmethod
    def _cuda_amp_dtype() -> torch.dtype:
        """Best autocast dtype for the current GPU (bf16 when supported, else fp16)."""
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16

    def _forward(self, x: torch.Tensor, kv_cache=None, use_cache: bool = False,
                 model: Optional[ArabicLLM] = None):
        """Device/dtype-aware forward pass (autocast only on CUDA)."""
        m = model if model is not None else self.model
        if m is None:
            raise RuntimeError("الموديل غير محمّل بعد.")
        if x.device.type == "cuda":
            with torch.autocast("cuda", dtype=self._cuda_amp_dtype()):
                return m(x, kv_cache=kv_cache, use_cache=use_cache)
        return m(x, kv_cache=kv_cache, use_cache=use_cache)

    @staticmethod
    def _filtered_probs(logits_last: torch.Tensor, cfg: GenerationConfig):
        probs_raw = F.softmax(logits_last.float() / cfg.temperature, dim=-1)
        sv, idx = torch.sort(probs_raw, descending=True)
        mask = (torch.cumsum(sv, dim=-1) - sv) > cfg.top_p
        sv = sv.masked_fill(mask, 0.0)
        probs = sv / sv.sum(dim=-1, keepdim=True)
        return probs, idx

    def _sample_shared(self, logits_last: torch.Tensor, batch: int,
                       cfg: GenerationConfig) -> List[int]:
        """Sample `batch` independent first tokens from one shared prompt row."""
        probs, idx = self._filtered_probs(logits_last, cfg)
        picks = torch.multinomial(probs[0], batch, replacement=True)
        return idx[0].gather(0, picks).tolist()

    def _sample_next(self, logits_last: torch.Tensor,
                     cfg: GenerationConfig) -> List[int]:
        probs, idx = self._filtered_probs(logits_last, cfg)
        return idx.gather(1, torch.multinomial(probs, 1)).squeeze(1).tolist()

    def _gen_batch(self, pids, batch, max_new, stop_strs, cfg) -> List[List[int]]:
        """Batched KV-cached sampling (prompt prefilled once, then 1-token steps)."""
        dev = next(self.model.parameters()).device
        max_seq = int(getattr(self.model, "max_seq_len", 1024))
        pids = list(pids)
        if len(pids) >= max_seq:
            pids = pids[-(max_seq - 1):]
        plen = len(pids)
        max_new = min(int(max_new), max_seq - plen)
        if not pids or max_new <= 0:
            return [[] for _ in range(batch)]

        seqs = [list(pids) for _ in range(batch)]
        done = [False] * batch
        stop_strs = tuple(stop_strs or ())

        # Prefill the shared prompt once (batch 1), then expand the KV cache to batch copies.
        x = torch.tensor([pids], dtype=torch.long, device=dev)
        logits, cache = self._forward(x, use_cache=True)
        last_logits = logits[:, -1, :]
        del logits
        if cache is not None:
            cache = [
                (
                    k.expand(batch, -1, -1, -1).contiguous(),
                    v.expand(batch, -1, -1, -1).contiguous(),
                )
                for (k, v) in cache
            ]
        nxt = self._sample_shared(last_logits, batch, cfg)

        for step in range(max_new):
            if self._cancel_event.is_set():
                break
            for i, t in enumerate(nxt):
                if done[i]:
                    continue
                seqs[i].append(int(t))
                if int(t) == self.eos_id:
                    done[i] = True
                elif stop_strs:
                    txt = self.tokenizer.decode(seqs[i][plen:])
                    if any(ss in txt for ss in stop_strs):
                        done[i] = True
            if all(done) or step == max_new - 1:
                break
            # Advance the KV cache one token for every row (finished rows are ignored).
            feed = [int(t) if not done[i] else self.eos_id for i, t in enumerate(nxt)]
            x = torch.tensor(feed, dtype=torch.long, device=dev).unsqueeze(1)
            logits, cache = self._forward(x, kv_cache=cache, use_cache=True)
            last_logits = logits[:, -1, :]
            del logits
            nxt = self._sample_next(last_logits, cfg)
        return [s[plen:] for s in seqs]

    @torch.inference_mode()
    def _bayt_logprob(self, prompt: str, bayt: str) -> float:
        dev = next(self.model.parameters()).device
        ids = self.tokenizer.encode(prompt + bayt).ids
        pids = self.tokenizer.encode(prompt).ids
        x = torch.tensor([ids], device=dev)
        logits, _ = self._forward(x)
        lp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        tgt = torch.tensor(ids[1:], device=dev)
        return lp.gather(1, tgt.unsqueeze(1)).squeeze(1)[len(pids) - 1:].mean().item()

    @staticmethod
    def _rep_penalty(bayt: str, prev_words: set) -> float:
        s, a = bayt.split("  ", 1)
        sw = {DIAC.sub("", w) for w in s.split() if len(DIAC.sub("", w)) > 2}
        aw = [DIAC.sub("", w) for w in a.split() if len(DIAC.sub("", w)) > 2]
        if not aw:
            return 0.0
        frac = sum(1 for w in aw if w in sw) / len(aw)
        pen = 2.0 * frac if frac > 0.35 else 0.5 * frac
        if prev_words:
            bw = [DIAC.sub("", w) for w in bayt.split() if len(DIAC.sub("", w)) > 2]
            pen += 0.5 * sum(1 for w in bw if w in prev_words) / max(1, len(bw))
        return pen

    @staticmethod
    def _rhyme_key(ajuz: str) -> str:
        """Normalized final word of the ajuz (used for the إيطاء duplicate-rhyme guard)."""
        return norm_word(ajuz.split()[-1])

    def _one_bayt(self, context: str, cfg: GenerationConfig,
                  prev_words: set, prev_bayts: List[str],
                  used_rhymes: Optional[set] = None,
                  poem_haraka: Optional[str] = None,
                  poem_ha_wasl: Optional[bool] = None,
                  poem_variant: Optional[str] = None,
                  poem_darb_class: Optional[str] = None,
                  poem_ridf: Optional[str] = None,
                  enforce_ridf: bool = False) -> Optional[str]:
        dev = next(self.model.parameters()).device
        batch = 32 if dev.type == "cuda" else 16
        pids = self.tokenizer.encode(context).ids
        good, seen = [], set()
        if used_rhymes is None:
            used_rhymes = set()
        allow_tasri = (len(prev_bayts) == 0)
        for _ in range(6):
            if len(good) >= 4 or self._cancel_event.is_set():
                break
            for gen in self._gen_batch(pids, batch, 24, ("  ", "\n"), cfg):
                txt = self.tokenizer.decode(gen)
                if "  " not in txt:
                    continue
                sadr = txt.split("  ")[0].split("\n")[0].strip()
                if sadr in seen or not self._words_ok(sadr):
                    continue
                if self.fluency.audit_hemistich(sadr, is_ajuz=False)[0]:
                    continue
                if self._sadr_valid(sadr, cfg.meter, allow_tasri=allow_tasri, variant=poem_variant):
                    seen.add(sadr)
                    good.append(sadr)
                    if len(good) >= 4:
                        break
        cands: List[str] = []
        cand_penalties: Dict[str, float] = {}
        for sadr in good:
            if len(cands) >= 6 or self._cancel_event.is_set():
                break
            prefix_ids = self.tokenizer.encode(f"{context}{sadr}  ").ids
            for _ in range(3):
                if len(cands) >= 6:
                    break
                for gen in self._gen_batch(prefix_ids, batch, 24, ("\n",), cfg):
                    ajuz = self.tokenizer.decode(gen).split("\n")[0].split("  ")[0].strip()
                    if len(ajuz.split()) < 2 or "<|" in ajuz or ajuz == sadr:
                        continue
                    if not self._words_ok(ajuz) or not self._split_ok(sadr, ajuz):
                        continue
                    r = self.verifier.evaluate_bayt(
                        sadr, ajuz, target_meter=cfg.meter,
                        strict_arud=True, allow_tasri=allow_tasri, allow_rare_zihafat=False,
                    )
                    if not (r.valid and r.detected_meter == cfg.meter and r.rawi == cfg.rawi):
                        continue
                    # --- Post-verifier hard filters (توحيد الوزن والضرب / إيطاء / إقواء / سناد الردف / هاء الوصل) ---
                    # 1) Same structural variant (tam vs majzu) & same darb class across the entire poem.
                    if poem_variant is not None and r.variant != poem_variant:
                        continue
                    if poem_darb_class is not None and r.darb_class != poem_darb_class:
                        continue
                    # 2) إيطاء: never reuse the same rhyme word within one poem.
                    if self._rhyme_key(ajuz) in used_rhymes:
                        continue
                    # 3) إقواء: the rawi (majra) vowel must match every earlier bayt.
                    haraka = r.rawi_haraka
                    if haraka is None:
                        _, haraka, _ = self.verifier.analyze_qafiya(ajuz)
                    if poem_haraka is not None and haraka != poem_haraka:
                        continue
                    # 4) سناد الردف: consistent ridf (alif / waw_ya / none) across the poem.
                    if enforce_ridf and r.ridf != poem_ridf:
                        continue
                    # 5) Consistent use of pronoun hā' (ه) as wasl across the poem.
                    ends_ha = rhyme_ends_ha(ajuz, cfg.rawi)
                    if poem_ha_wasl is not None and ends_ha != poem_ha_wasl:
                        continue
                    # 6) Hard Nahw & diacritic integrity check + soft surface-fluency penalty.
                    fl = self.fluency.audit_bayt(sadr, ajuz)
                    if not fl.ok:
                        continue
                    b = f"{sadr}  {ajuz}"
                    if b not in cands and b not in prev_bayts:
                        cands.append(b)
                        cand_penalties[b] = fl.penalty
                    if len(cands) >= 6:
                        break
        if not cands:
            return None
        return max(cands, key=lambda b: self._bayt_logprob(context, b)
                   - self._rep_penalty(b, prev_words)
                   - cand_penalties.get(b, 0.0))

    def _ensure_optional_model(self, kind: str) -> ArabicLLM:
        """Lazily load an optional checkpoint (base/chat) on the main model's device & dtype."""
        if self.model is None or self.model_info is None:
            raise RuntimeError("الموديل الرئيسي غير محمّل بعد.")
        dev = next(self.model.parameters()).device
        label = str(self.model_info.runtime_dtype or "").lower()
        if label.startswith("bf16"):
            dtype_req, want_dtype = "bf16", torch.bfloat16
        elif label.startswith("fp16"):
            dtype_req, want_dtype = "fp16", torch.float16
        else:
            dtype_req, want_dtype = "fp32", torch.float32

        if kind == "chat":
            cur_model, path_str = self.chat_model, self.chat_model_path
            filename, human = CHAT_MODEL_FILENAME, "نسخة الشات"
        else:
            cur_model, path_str = self.base_model, self.base_model_path
            filename, human = BASE_MODEL_FILENAME, "نسخة base"

        def _set_error(msg: Optional[str]) -> None:
            if kind == "chat":
                self.chat_error = msg
            else:
                self.base_error = msg

        def _set_loaded(model: Optional[ArabicLLM], info: Optional[LoadedModelInfo]) -> None:
            if kind == "chat":
                self.chat_model = model
                self.chat_info = info
            else:
                self.base_model = model
                self.base_info = info

        if cur_model is not None:
            cur = next(cur_model.parameters())
            if cur.device == dev and cur.dtype == want_dtype:
                return cur_model
            _set_loaded(None, None)

        if not path_str:
            msg = f"ملف أوزان {human} غير موجود (ضع {filename} داخل مجلد model/)."
            _set_error(msg)
            raise FileNotFoundError(msg)
        bp = Path(path_str)
        if not bp.is_file():
            msg = f"ملف أوزان {human} غير موجود: {bp}"
            _set_error(msg)
            raise FileNotFoundError(msg)
        try:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            model, info = load_arabic_llm(bp, device=str(dev), dtype=dtype_req)
        except Exception as exc:
            _set_error(f"فشل تحميل {human}: {exc}")
            raise
        _set_loaded(model, info)
        _set_error(None)
        return model

    def _ensure_base_model(self) -> ArabicLLM:
        return self._ensure_optional_model("base")

    def _ensure_chat_model(self) -> ArabicLLM:
        return self._ensure_optional_model("chat")

    @torch.inference_mode()
    def _stream_chat(self, message: str, cfg: GenerationConfig) -> Generator[Dict[str, Any], None, None]:
        """General chat with v25_chat_v2_ep3.pt (SFT template + fixed decoding config)."""
        with self._gen_lock:
            self._cancel_event.clear()
            self.is_generating = True
            try:
                chat_model = self._ensure_chat_model()
                text = (message or "").strip()
                if not text:
                    raise ValueError("اكتب رسالتك أو سؤالك أولاً.")
                assert self.tokenizer is not None
                max_seq = int(getattr(chat_model, "max_seq_len", 1024))
                max_new = max(1, min(int(cfg.max_new_tokens), max_seq - 8))
                tail_ids = list(self.tokenizer.encode("\n").ids)
                # v25_chat_v2_ep3 training/inference template (see model/test_chat.py):
                # [USER=fim_prefix] + encode("\n" + text + "\n") + [ASSIST=fim_suffix] + encode("\n")
                budget = max(1, max_seq - max_new - 2 - len(tail_ids))
                msg_ids = list(self.tokenizer.encode("\n" + text + "\n").ids)
                if len(msg_ids) > budget:
                    msg_ids = msg_ids[-budget:]
                ids = [self.chat_user_id] + msg_ids + [self.chat_assist_id] + tail_ids

                if cfg.seed is not None:
                    torch.manual_seed(cfg.seed)
                dev = next(chat_model.parameters()).device
                t0 = time.perf_counter()
                yield {"type": "start", "mode": "chat", "prompt_tokens": len(ids)}

                x = torch.tensor([ids], dtype=torch.long, device=dev)
                logits, cache = self._forward(x, use_cache=True, model=chat_model)
                next_logits = logits[0, -1, :].float()
                del logits

                gen_ids: List[int] = []
                all_ids = list(ids)
                emitted = ""
                stop_strings = CHAT_STOP_STRINGS
                holdback = max(len(s) for s in stop_strings)
                stop_reason = "max_tokens"
                matched_stop: Optional[str] = None
                final_text = ""
                chat_cfg = CHAT_GENERATION_CONFIG

                def _emit_prefix(target_text: str, tok_count: int) -> Optional[Dict[str, Any]]:
                    nonlocal emitted
                    if target_text == emitted:
                        return None
                    if target_text.startswith(emitted):
                        delta = target_text[len(emitted):]
                        emitted = target_text
                        return {"type": "token", "delta": delta, "tokens": tok_count}
                    emitted = target_text
                    return {"type": "replace", "text": target_text, "tokens": tok_count}

                marker_stops = (self.chat_user_id, self.chat_middle_id, self.chat_assist_id)
                for step in range(max_new):
                    if self._cancel_event.is_set():
                        stop_reason = "cancelled"
                        break
                    step_logits = next_logits.clone()
                    # 1) repetition penalty on recent prompt+generated tokens (last 128)
                    apply_repetition_penalty_(
                        step_logits, all_ids[-128:], float(chat_cfg["repetition_penalty"])
                    )
                    # 2) strict no_repeat_ngram_size over generated reply only
                    apply_no_repeat_ngram_(
                        step_logits, gen_ids, int(chat_cfg["no_repeat_ngram_size"])
                    )
                    # 3) temperature + top-k + top-p sampling
                    nxt = sample_next_token(
                        step_logits,
                        temperature=float(chat_cfg["temperature"]),
                        top_k=int(chat_cfg["top_k"]),
                        top_p=float(chat_cfg["top_p"]),
                    )
                    if nxt == self.eos_id:
                        stop_reason = "eos"
                        break
                    if nxt in marker_stops:
                        stop_reason = "stop_token"
                        id_to_token = getattr(self.tokenizer, "id_to_token", None)
                        matched_stop = id_to_token(nxt) if callable(id_to_token) else str(nxt)
                        break
                    gen_ids.append(nxt)
                    all_ids.append(nxt)

                    decoded = self.tokenizer.decode(gen_ids).lstrip(" \t\n")
                    cut_idx, matched = find_earliest_stop_string(decoded, stop_strings)
                    if cut_idx != -1:
                        final_text = decoded[:cut_idx].rstrip()
                        ev = _emit_prefix(final_text, len(gen_ids))
                        if ev is not None:
                            yield ev
                        stop_reason = "stop_string"
                        matched_stop = matched
                        break

                    safe = decoded
                    if "\ufffd" in safe:
                        safe = safe[:safe.find("\ufffd")]
                    safe_end = len(safe) - holdback
                    if safe_end > 0:
                        ev = _emit_prefix(safe[:safe_end], len(gen_ids))
                        if ev is not None:
                            yield ev

                    if step + 1 < max_new:
                        x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                        logits, cache = self._forward(x, kv_cache=cache, use_cache=True, model=chat_model)
                        next_logits = logits[0, -1, :].float()
                        del logits

                if stop_reason != "stop_string":
                    decoded = self.tokenizer.decode(gen_ids).strip()
                    cut_idx, matched = find_earliest_stop_string(decoded, stop_strings)
                    if cut_idx != -1:
                        decoded = decoded[:cut_idx].rstrip()
                        stop_reason = "stop_string"
                        matched_stop = matched
                    final_text = decoded
                    ev = _emit_prefix(final_text, len(gen_ids))
                    if ev is not None:
                        yield ev

                elapsed = max(1e-4, time.perf_counter() - t0)
                tok_count = len(gen_ids)
                yield {
                    "type": "done",
                    "mode": "chat",
                    "text": final_text,
                    "tokens": tok_count,
                    "elapsed_s": round(elapsed, 2),
                    "tok_per_s": round(tok_count / elapsed, 2),
                    "stop_reason": stop_reason,
                    "matched_stop": matched_stop,
                    "generation_config": dict(chat_cfg),
                }
            finally:
                self.is_generating = False

    @torch.inference_mode()
    def _stream_base(self, prompt_text: str, cfg: GenerationConfig) -> Generator[Dict[str, Any], None, None]:
        """Raw continuation with the pre-SFT base checkpoint (single sequence + KV-cache)."""
        with self._gen_lock:
            self._cancel_event.clear()
            self.is_generating = True
            try:
                base_model = self._ensure_base_model()
                prompt = (prompt_text or "").strip()
                if not prompt:
                    raise ValueError("اكتب بداية النص المطلوب إكماله أولاً.")
                assert self.tokenizer is not None
                ids = self.tokenizer.encode(prompt).ids
                if not ids:
                    raise ValueError("تعذر ترميز النص المدخل.")
                max_seq = int(getattr(base_model, "max_seq_len", 1024))
                max_new = max(1, min(int(cfg.max_new_tokens), max_seq - 1))
                if len(ids) > max_seq - max_new:
                    ids = ids[-(max_seq - max_new):]

                if cfg.seed is not None:
                    torch.manual_seed(cfg.seed)
                dev = next(base_model.parameters()).device
                t0 = time.perf_counter()
                yield {"type": "start", "mode": "base", "prompt_tokens": len(ids)}

                x = torch.tensor([ids], dtype=torch.long, device=dev)
                logits, cache = self._forward(x, use_cache=True, model=base_model)
                next_logits = logits[:, -1, :].float()
                del logits

                gen_ids: List[int] = []
                emitted = ""
                stop_reason = "max_tokens"
                for step in range(max_new):
                    if self._cancel_event.is_set():
                        stop_reason = "cancelled"
                        break
                    nxt = self._sample_next(next_logits, cfg)[0]
                    if int(nxt) == self.eos_id:
                        stop_reason = "eos"
                        break
                    gen_ids.append(int(nxt))
                    decoded = self.tokenizer.decode(gen_ids).lstrip(" \t\n")
                    safe = decoded
                    if "\ufffd" in decoded:
                        safe = decoded[:decoded.find("\ufffd")]
                    if safe.startswith(emitted):
                        delta = safe[len(emitted):]
                        if delta:
                            emitted = safe
                            yield {"type": "token", "delta": delta, "tokens": len(gen_ids)}
                    else:
                        emitted = safe
                        yield {"type": "replace", "text": safe, "tokens": len(gen_ids)}
                    if step == max_new - 1:
                        break
                    x = torch.tensor([[int(nxt)]], dtype=torch.long, device=dev)
                    logits, cache = self._forward(x, kv_cache=cache, use_cache=True, model=base_model)
                    next_logits = logits[:, -1, :].float()
                    del logits

                final_text = self.tokenizer.decode(gen_ids).strip()
                if final_text != emitted:
                    yield {"type": "replace", "text": final_text, "tokens": len(gen_ids)}
                elapsed = max(1e-4, time.perf_counter() - t0)
                tok_count = len(gen_ids)
                yield {
                    "type": "done",
                    "mode": "base",
                    "text": final_text,
                    "tokens": tok_count,
                    "elapsed_s": round(elapsed, 2),
                    "tok_per_s": round(tok_count / elapsed, 2),
                    "stop_reason": stop_reason,
                    "matched_stop": None,
                }
            finally:
                self.is_generating = False

    @torch.inference_mode()
    def stream_generate(self, message="", history=None, cfg=None) -> Generator[Dict[str, Any], None, None]:
        if not self.is_ready:
            raise RuntimeError("الموديل أو التوكنايزر غير محمّل بعد.")
        cfg = cfg or GenerationConfig()
        if cfg.mode == "base":
            yield from self._stream_base(message, cfg)
            return
        if cfg.mode == "chat":
            yield from self._stream_chat(message, cfg)
            return
        with self._gen_lock:
            self._cancel_event.clear()
            self.is_generating = True
            t0 = time.perf_counter()
            try:
                if cfg.seed is not None:
                    random.seed(cfg.seed)
                    torch.manual_seed(cfg.seed)
                header = f"<|bahr:{cfg.meter}|> <|rawi:{cfg.rawi}|>\n"
                yield {"type": "start", "mode": "poetry",
                       "prompt_tokens": len(self.tokenizer.encode(header).ids)}
                bayts: List[str] = []
                prev_words: set = set()
                used_rhymes: set = set()
                poem_haraka: Optional[str] = None
                poem_ha_wasl: Optional[bool] = None
                poem_variant: Optional[str] = None
                poem_darb_class: Optional[str] = None
                poem_darb_tafila: Optional[str] = None
                poem_ridf: Optional[str] = None
                has_first_bayt = False
                for _ in range(cfg.bayts):
                    if self._cancel_event.is_set():
                        break
                    context = header + ("\n".join(bayts) + "\n" if bayts else "")
                    bayt = self._one_bayt(
                        context, cfg, prev_words, bayts,
                        used_rhymes=used_rhymes,
                        poem_haraka=poem_haraka,
                        poem_ha_wasl=poem_ha_wasl,
                        poem_variant=poem_variant,
                        poem_darb_class=poem_darb_class,
                        poem_ridf=poem_ridf,
                        enforce_ridf=has_first_bayt,
                    )
                    if bayt is None:
                        break
                    bayts.append(bayt)
                    # Update poem-level prosody & rhyme guards from the accepted bayt.
                    sadr, ajuz = bayt.split("  ", 1)
                    used_rhymes.add(self._rhyme_key(ajuz))
                    if poem_ha_wasl is None:
                        poem_ha_wasl = rhyme_ends_ha(ajuz, cfg.rawi)
                    if not has_first_bayt:
                        ev1 = self.verifier.evaluate_bayt(
                            sadr, ajuz, target_meter=cfg.meter, strict_arud=True, allow_tasri=True, allow_rare_zihafat=False
                        )
                        poem_haraka = ev1.rawi_haraka
                        poem_variant = ev1.variant
                        poem_darb_class = ev1.darb_class
                        poem_darb_tafila = ev1.darb_tafila
                        poem_ridf = ev1.ridf
                        has_first_bayt = True
                    prev_words |= {DIAC.sub("", w) for w in bayt.split()
                                   if len(DIAC.sub("", w)) > 2}
                    yield {"type": "token",
                           "delta": (bayt if len(bayts) == 1 else "\n" + bayt),
                           "tokens": len(bayts)}
                elapsed = max(1e-4, time.perf_counter() - t0)
                yield {
                    "type": "done",
                    "mode": "poetry",
                    "text": "\n".join(bayts),
                    "tokens": len(bayts),
                    "elapsed_s": round(elapsed, 2),
                    "tok_per_s": round(len(bayts) / elapsed, 2),
                    "stop_reason": "cancelled" if self._cancel_event.is_set() else "complete",
                    "matched_stop": None,
                    "meter": cfg.meter,
                    "rawi": cfg.rawi,
                    "variant": poem_variant,
                    "darb_class": poem_darb_class,
                    "darb_tafila": poem_darb_tafila,
                    "bayts": len(bayts),
                    "rhyme_haraka": poem_haraka,
                    "used_rhymes": len(used_rhymes),
                    "filters": {"arud": True, "darb": True, "iqwaa": True, "sinad_ridf": True, "itaa": True, "nahw": True},
                }
            finally:
                self.is_generating = False

    def generate(self, message="", history=None, cfg=None) -> Dict[str, Any]:
        final: Dict[str, Any] = {}
        for ev in self.stream_generate(message, history=history, cfg=cfg):
            if ev.get("type") == "done":
                final = ev
        return final
