"""Sa'luk 127M — local test interface (Streamlit), meant to run on 127.0.0.1:8501.

* Poetry / Chat / Base: each model variant is downloaded (HF) or read (local .pt) and loaded
  on the FIRST use of its tab only. Exactly one variant is kept in RAM; the previous one is
  freed when switching.
* Prosody verifier: runs standalone, never touches model weights.

Weights source:
    SAALUK_LOCAL_DIR=<dir with v25_*.pt + tokenizer>  -> local checkpoints
    (unset)                                            -> safetensors from HF `alucardx2010/saaluk`
"""
from __future__ import annotations

import datetime as _dt
import gc
import hashlib
import hmac
import html
import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

from core.inference import ArabicChatEngine, GenerationConfig, METERS, RAWIS, load_tokenizer  # noqa: E402
from core.model import load_arabic_llm  # noqa: E402
from core.verifier_eval import METER_LATTICE_GRAMMAR, EvalArudVerifier  # noqa: E402

HF_REPO = "alucardx2010/saaluk"
HF_FILES = {"poetry": "poetry/model.safetensors", "chat": "chat/model.safetensors",
            "base": "base/model.safetensors", "tokenizer": "poetry/tokenizer.json"}
LOCAL_FILES = {"poetry": "v25_phase3_ep2.pt", "chat": "v25_chat_v2_ep3.pt",
               "base": "v25_phase2_r2_end.pt", "tokenizer": "tokenizer-shair-hybrid-36k.json"}

# ---- Demo limits (enforced server-side, not only by widgets) ----
MAX_BAYTS = 4
MAX_CHAT_CHARS = 400
MAX_CHAT_TOKENS = 160
MAX_CHAT_HISTORY = 20
MAX_BASE_CHARS = 400
MIN_BASE_TOKENS = 32
MAX_BASE_TOKENS = 200
MAX_HEMISTICH_CHARS = 150

# ---- Usage telemetry (JSONL + optional async webhook + optional secret admin viewer) ----
USAGE_LOG_DIR = Path(os.environ.get("SAALUK_LOG_DIR") or (Path(__file__).resolve().parent / "logs"))
USAGE_LOG_FILE = USAGE_LOG_DIR / "usage_events.jsonl"
_LOG_LOCK = threading.Lock()


def _has_secrets_file() -> bool:
    # Check file paths directly with Path.is_file() without touching st.secrets,
    # because even getattr(st.secrets, ...) triggers Streamlit's red "No secrets found" UI banner!
    candidates = [
        Path.home() / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml",
        Path("/mount/src/saaluk/.streamlit/secrets.toml"),
    ]
    return any(p.is_file() for p in candidates)


def _get_secret(key: str) -> str:
    val = os.environ.get(key, "")
    if val:
        return val.strip()
    if not _has_secrets_file():
        return ""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def _client_meta() -> Dict[str, str]:
    """Extract non-sensitive request metadata (Cloudflare country, hashed IP, UA, host)."""
    meta: Dict[str, str] = {"host": "", "country": "", "ip_hash": "", "ua": "", "referer": ""}
    try:
        hdrs = {k.lower(): v for k, v in dict(st.context.headers).items()}
        meta["host"] = hdrs.get("host", "")
        meta["country"] = hdrs.get("cf-ipcountry", "") or hdrs.get("x-country-code", "")
        meta["ua"] = hdrs.get("user-agent", "")[:180]
        meta["referer"] = hdrs.get("referer", "")[:200]
        raw_ip = (
            hdrs.get("cf-connecting-ip")
            or (hdrs.get("x-forwarded-for", "").split(",")[0].strip())
            or hdrs.get("x-real-ip", "")
        )
        if raw_ip:
            salt = _get_secret("SAALUK_IP_SALT") or "saaluk-v25-telemetry"
            meta["ip_hash"] = hashlib.sha256(f"{salt}:{raw_ip}".encode("utf-8")).hexdigest()[:12]
    except Exception:
        pass
    return meta


def _get_session_id() -> str:
    if "_saaluk_sid" not in st.session_state:
        st.session_state["_saaluk_sid"] = uuid.uuid4().hex[:10]
    return str(st.session_state["_saaluk_sid"])


def _send_webhook_async(url: str, record: Dict[str, Any]) -> None:
    def _post() -> None:
        try:
            if "discord.com/api/webhooks/" in url:
                ev = record.get("event", "?")
                country = record.get("country") or "??"
                host = record.get("host") or "?"
                summary = json.dumps(record.get("data", {}), ensure_ascii=False)[:1400]
                payload = {"content": f"**[{ev}]** `{host}` | `{country}` | sid=`{record.get('sid')}`\n```json\n{summary}\n```"}
            else:
                payload = record
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "saaluk-demo-logger/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3):
                pass
        except Exception:
            pass

    threading.Thread(target=_post, daemon=True).start()


def log_usage(event: str, **data: Any) -> None:
    """Thread-safe, zero-crash JSONL event logger (+ optional webhook)."""
    try:
        now_utc = _dt.datetime.now(_dt.timezone.utc)
        record: Dict[str, Any] = {
            "ts_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ts_local": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sid": _get_session_id(),
            "event": event,
            **_client_meta(),
            "data": data,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            USAGE_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line)
        webhook = _get_secret("SAALUK_LOG_WEBHOOK")
        if webhook and event != "visit":
            _send_webhook_async(webhook, record)
    except Exception:
        pass


def _maybe_render_admin_panel() -> None:
    """Hidden admin log viewer triggered via ?admin=1 with a masked password input
    (accepts ANY strong password with #, &, +, spaces, etc., and never puts the password in the URL)."""
    admin_key = _get_secret("SAALUK_ADMIN_KEY")
    if not admin_key:
        return
    try:
        flag = str(st.query_params.get("admin", "")).strip()
    except Exception:
        return
    if not flag:
        return

    # Support either ?admin=1 (password input box) or legacy direct match
    if hmac.compare_digest(flag, admin_key):
        st.session_state["_saaluk_admin_ok"] = True

    if not st.session_state.get("_saaluk_admin_ok"):
        with st.expander("🔐 Admin Login", expanded=True):
            pw = st.text_input("Admin password", type="password", key="_saaluk_admin_pw")
            if st.button("Unlock logs", key="_saaluk_admin_btn"):
                if pw and hmac.compare_digest(pw, admin_key):
                    st.session_state["_saaluk_admin_ok"] = True
                    st.rerun()
                else:
                    st.error("Invalid password.")
        return

    with st.expander("🔐 Admin: Usage Telemetry Logs", expanded=True):
        if st.button("Lock / Sign out", key="_saaluk_admin_logout"):
            st.session_state["_saaluk_admin_ok"] = False
            st.rerun()
        if not USAGE_LOG_FILE.is_file():
            st.info("No usage events logged yet.")
            return
        raw = USAGE_LOG_FILE.read_text(encoding="utf-8", errors="replace")
        lines = [l for l in raw.splitlines() if l.strip()]
        st.caption(f"Total logged events: **{len(lines)}** · File: `{USAGE_LOG_FILE.name}`")
        st.download_button("Download usage_events.jsonl", raw, file_name="usage_events.jsonl", mime="application/json")
        rows = []
        for l in reversed(lines[-100:]):
            try:
                r = json.loads(l)
                rows.append({
                    "time": r.get("ts_local"),
                    "event": r.get("event"),
                    "country": r.get("country") or "-",
                    "host": r.get("host") or "-",
                    "sid": r.get("sid"),
                    "ip_hash": r.get("ip_hash") or "-",
                    "details": json.dumps(r.get("data", {}), ensure_ascii=False)[:240],
                })
            except Exception:
                pass
        if rows:
            st.dataframe(rows, use_container_width=True)

# Generation meters (10, supported by the poetry protocol)
GEN_METER_LABEL = {m: f"{m.capitalize()} ({METER_LATTICE_GRAMMAR[m][0]})" for m in METERS}
# Verifier meters (all 16 Khalil meters)
VERIFY_METERS = list(METER_LATTICE_GRAMMAR.keys())
VERIFY_LABEL = {m: f"{m.capitalize()} ({ar})" for m, (ar, _) in METER_LATTICE_GRAMMAR.items()}


def esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def resolve_file(kind: str) -> Path:
    local = os.environ.get("SAALUK_LOCAL_DIR")
    if local:
        p = Path(local) / LOCAL_FILES[kind]
        if kind == "tokenizer" and not p.is_file():
            p = Path(local) / "tokenizer.json"
        return p
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(HF_REPO, HF_FILES[kind]))


class SingleSlotEngine(ArabicChatEngine):
    """Holds exactly one model variant in RAM; nothing is loaded until first generation."""

    def __init__(self) -> None:
        super().__init__()
        self.slot_mode: Optional[str] = None
        self.slot_path: Optional[str] = None
        self.slot_lock = threading.Lock()

    def _ensure_tokenizer(self) -> None:
        if self.tokenizer is not None:
            return
        path = resolve_file("tokenizer")
        tok = load_tokenizer(path)
        tid = tok.token_to_id
        self.tokenizer, self.tokenizer_path = tok, str(path)
        self.eos_id = int(tid("<|eos|>") or 2)
        self.pad_id = int(tid("<|pad|>") or 0)
        self.chat_user_id = int(tid("<|fim_prefix|>") or 36780)
        self.chat_middle_id = int(tid("<|fim_middle|>") or 36781)
        self.chat_assist_id = int(tid("<|fim_suffix|>") or 36782)

    def _free(self) -> None:
        self.model = self.model_info = None
        self.chat_model = self.chat_info = None
        self.base_model = self.base_info = None
        self.slot_mode = self.slot_path = None
        gc.collect()

    def _activate(self, mode: str) -> None:
        if self.slot_mode == mode and self.model is not None:
            return
        self._ensure_tokenizer()
        self._free()
        path = resolve_file(mode)
        model, info = load_arabic_llm(path, device="cpu", dtype="fp32")
        if model.vocab_size != self.tokenizer.get_vocab_size():
            raise ValueError("Tokenizer / model vocabulary mismatch")
        # Same object as `model` and as the mode attribute -> parent never loads a 2nd copy.
        self.model, self.model_info = model, info
        if mode == "chat":
            self.chat_model, self.chat_info = model, info
        elif mode == "base":
            self.base_model, self.base_info = model, info
        self.slot_mode, self.slot_path = mode, str(path)

    def run(self, message: str, cfg: GenerationConfig) -> Generator[Dict[str, Any], None, None]:
        with self.slot_lock:  # one request at a time; no model swap during a generation
            self._activate(cfg.mode)
            yield from self.stream_generate(message, cfg=cfg)


@st.cache_resource
def get_engine() -> SingleSlotEngine:
    return SingleSlotEngine()


@st.cache_resource
def get_verifier() -> EvalArudVerifier:
    return EvalArudVerifier()


def make_cfg(mode: str, **kw: Any) -> GenerationConfig:
    cfg = GenerationConfig.from_dict({"mode": mode, **kw})
    cfg.bayts = max(1, min(MAX_BAYTS, cfg.bayts))
    if mode == "chat":
        cfg.max_new_tokens = max(16, min(cfg.max_new_tokens, MAX_CHAT_TOKENS))
    elif mode == "base":
        cfg.max_new_tokens = max(MIN_BASE_TOKENS, min(cfg.max_new_tokens, MAX_BASE_TOKENS))
    return cfg


def run_stream(message: str, cfg: GenerationConfig, render):
    text, final = "", {}
    for ev in get_engine().run(message, cfg):
        t = ev.get("type")
        if t == "token":
            text += ev.get("delta", "")
        elif t in ("replace", "done"):
            text = ev.get("text", text)
            final = ev if t == "done" else final
        elif t == "error":
            st.error(ev.get("message"))
            continue
        else:
            continue
        render(text)
    return text, final


def rtl_html(text: str) -> str:
    return f"<div class='rtl'>{esc(text)}</div>"


def poem_html(text: str) -> str:
    rows = []
    for line in filter(None, (l.strip() for l in text.split("\n"))):
        parts = line.split("  ", 1)
        rows.append("<div class='bayt'>" + "".join(f"<span>{esc(x)}</span>" for x in parts) + "</div>")
    return "<div class='poem'>" + "".join(rows) + "</div>"


# =============================== UI ===============================
st.set_page_config(page_title="Sa'luk v2.5 — 127M", page_icon="📜", layout="centered")
st.markdown(
    """<style>
    .rtl {direction: rtl; text-align: right; white-space: pre-wrap; font-size: 1.1rem; line-height: 1.9;}
    textarea, .stTextInput input, .stChatInput textarea {direction: rtl; text-align: right;}
    .poem {font-size: 1.35rem; line-height: 2.4; text-align: center; direction: rtl;
           background: rgba(127,127,127,.08); border-radius: 12px; padding: 1rem 1.2rem;}
    .poem .bayt {display: flex; justify-content: center; gap: 3rem; flex-wrap: wrap;}
    </style>""",
    unsafe_allow_html=True,
)
st.title("📜 Sa'luk v2.5 — 127M (صعلوك)")
st.caption("A small (127M) Arabic language model for vocalized classical poetry · "
           "[Code](https://github.com/Abdulrahman-khyry/saaluk) · "
           "[Weights](https://huggingface.co/alucardx2010/saaluk)")
model_caption = st.empty()


def render_model_caption() -> None:
    # Placeholder re-rendered after each generation; a plain st.caption here would
    # keep showing the pre-run slot for the whole rerun.
    model_caption.caption(
        f"Model in memory: **{get_engine().slot_mode or 'none'}** — one variant at a time; "
        "first load in a tab takes longer, and generation can take 20–60 s on CPU.")


render_model_caption()

# Log a single visit event once per browser session
if not st.session_state.get("_visit_logged"):
    st.session_state["_visit_logged"] = True
    log_usage("visit")

_maybe_render_admin_panel()

tab_poetry, tab_chat, tab_base, tab_verify, tab_about = st.tabs(
    ["✒️ Poetry", "💬 Chat", "✍️ Base completion", "🔍 Prosody verifier", "ℹ️ Limitations"])

# ---------------- Poetry ----------------
with tab_poetry:
    st.caption("Branched search + independent prosody verifier + reranking, "
               "with rhyme filters (iqwaa / itaa / ha-wasl).")
    c1, c2, c3 = st.columns(3)
    meter = c1.selectbox("Meter (البحر)", METERS, format_func=GEN_METER_LABEL.get)
    rawi = c2.selectbox("Rhyme letter (الروي)", RAWIS)
    bayts = c3.slider("Verses", 1, MAX_BAYTS, 2)
    with st.expander("Advanced"):
        temp = st.slider("Temperature", 0.3, 1.2, 0.85, 0.05)
        seed = st.number_input("Seed (0 = random)", 0, 10**6, 0)
    if st.button("Generate poem", type="primary", use_container_width=True):
        box = st.empty()
        with st.spinner("Generating and verifying… first load takes longer; generation may take 20–60 s on CPU."):
            text, final = run_stream("", make_cfg("poetry", meter=meter, rawi=rawi, bayts=bayts,
                                                  temperature=temp, seed=seed or None),
                                     lambda t: box.markdown(poem_html(t), unsafe_allow_html=True))
        render_model_caption()
        log_usage(
            "poetry",
            meter=meter,
            rawi=rawi,
            requested_bayts=bayts,
            generated_bayts=final.get("bayts", 0) if final else 0,
            temperature=temp,
            seed=seed or None,
            elapsed_s=final.get("elapsed_s") if final else None,
            success=bool(text),
            output=text,
        )
        if final:
            st.success(f"{final.get('bayts')} verse(s) · {GEN_METER_LABEL.get(final.get('meter'), '')} · "
                       f"rhyme {final.get('rawi')}\u200e · {final.get('elapsed_s')} s")
        if not text:
            st.warning("No verse passed verification. Try again or change meter / rhyme letter.")

# ---------------- Chat ----------------
with tab_chat:
    st.caption(f"Chat SFT variant. Each message is answered independently (no memory). "
               f"Max {MAX_CHAT_CHARS} characters in, {MAX_CHAT_TOKENS} tokens out.")
    st.session_state.setdefault("chat", [])
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(rtl_html(msg), unsafe_allow_html=True)
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()
    prompt = st.chat_input("اكتب رسالة بالعربي… مثال: اهلا، ما هي عاصمة مصر؟", max_chars=MAX_CHAT_CHARS)
    if prompt and prompt.strip():
        prompt = prompt.strip()[:MAX_CHAT_CHARS]
        st.session_state.chat = (st.session_state.chat + [("user", prompt)])[-MAX_CHAT_HISTORY:]
        st.chat_message("user").markdown(rtl_html(prompt), unsafe_allow_html=True)
        with st.chat_message("assistant"):
            box = st.empty()
            t0_chat = time.perf_counter()
            with st.spinner("Generating reply… first load takes longer; generation may take 20–60 s on CPU."):
                text, _ = run_stream(prompt, make_cfg("chat", max_new_tokens=MAX_CHAT_TOKENS),
                                     lambda t: box.markdown(rtl_html(t + " ▌"), unsafe_allow_html=True))
            box.markdown(rtl_html(text), unsafe_allow_html=True)
        render_model_caption()
        log_usage(
            "chat",
            prompt=prompt,
            output=text,
            elapsed_s=round(time.perf_counter() - t0_chat, 2),
        )
        st.session_state.chat = (st.session_state.chat + [("assistant", text)])[-MAX_CHAT_HISTORY:]

# ---------------- Base ----------------
with tab_base:
    st.caption("Raw continuation with the pre-chat-SFT checkpoint: no header, no verifier, no filters.")
    base_prompt = st.text_area("Prompt", "اذكركم ونفسي بتقوى الله", height=100, max_chars=MAX_BASE_CHARS)
    n_tok = st.slider("New tokens", MIN_BASE_TOKENS, MAX_BASE_TOKENS, 160, 16)
    if st.button("Continue text", type="primary") and base_prompt.strip():
        p = base_prompt.strip()[:MAX_BASE_CHARS]
        box = st.empty()
        t0_base = time.perf_counter()
        with st.spinner("Generating… first load takes longer; generation may take 20–60 s on CPU."):
            base_out, _ = run_stream(p, make_cfg("base", max_new_tokens=n_tok),
                       lambda t: box.markdown(f"<div class='rtl'><b>{esc(p)}</b> {esc(t)}</div>",
                                              unsafe_allow_html=True))
        render_model_caption()
        log_usage(
            "base",
            prompt=p,
            max_new_tokens=n_tok,
            output=base_out,
            elapsed_s=round(time.perf_counter() - t0_base, 2),
        )

# ---------------- Verifier (no weights) ----------------
with tab_verify:
    st.caption("Independent arud verifier — no model weights are loaded. Enter a fully vocalized verse.")
    sadr = st.text_input("First hemistich (الصدر)", "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
                         max_chars=MAX_HEMISTICH_CHARS)
    ajuz = st.text_input("Second hemistich (العجز)", "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
                         max_chars=MAX_HEMISTICH_CHARS)
    target = st.selectbox("Target meter", ["auto"] + VERIFY_METERS,
                          format_func=lambda m: "Auto-detect" if m == "auto" else VERIFY_LABEL[m])
    if st.button("Verify", type="primary") and sadr.strip() and ajuz.strip():
        t0 = time.perf_counter()
        r = get_verifier().evaluate_bayt(sadr.strip()[:MAX_HEMISTICH_CHARS], ajuz.strip()[:MAX_HEMISTICH_CHARS],
                                         target_meter=None if target == "auto" else target)
        ms = (time.perf_counter() - t0) * 1000
        detected = VERIFY_LABEL.get(r.detected_meter, "none")
        log_usage(
            "verify",
            sadr=sadr.strip()[:MAX_HEMISTICH_CHARS],
            ajuz=ajuz.strip()[:MAX_HEMISTICH_CHARS],
            target_meter=target,
            valid=bool(r.valid),
            detected_meter=r.detected_meter,
            rawi=r.rawi,
            rawi_haraka=r.rawi_haraka,
            min_edit_distance=r.min_edit_distance,
            elapsed_ms=round(ms, 2),
        )
        (st.success if r.valid else st.error)(
            f"{'Valid' if r.valid else 'Not valid'} · detected meter: {detected} · {ms:.1f} ms")
        st.json({
            "first_hemistich_tafail": " | ".join(r.sadr_tafail),
            "second_hemistich_tafail": " | ".join(r.ajuz_tafail),
            "first_hemistich_weights": r.sadr_weights,
            "second_hemistich_weights": r.ajuz_weights,
            "rawi": r.rawi, "rawi_haraka": r.rawi_haraka,
            "all_matched_meters": r.all_matched_meters,
            "min_edit_distance": r.min_edit_distance,
            "notes": r.notes,
        })

# ---------------- About ----------------
with tab_about:
    st.markdown(f"""
- Small research model (127.4M params) trained from scratch: strong on **form** (meter, rhyme,
  vocalization), weak on **meaning**.
- Poetry mode = branched search + independent prosody verifier + reranking, not one raw sample.
  It supports 10 meters; the verifier covers all 16.
- **Do not trust** generated religious, historical or heritage claims.
- Runs on a single CPU machine: one model variant in memory, requests served one at a time.
- Limits: {MAX_BAYTS} verses · chat {MAX_CHAT_CHARS} chars / {MAX_CHAT_TOKENS} tokens ·
  base {MAX_BASE_CHARS} chars / {MAX_BASE_TOKENS} tokens.
- **Usage logging:** Prompts, verses, and outputs submitted in this demo may be logged
  anonymously (without personal accounts) to evaluate quality and improve Sa'luk. Please avoid
  entering personal or sensitive information.
""")
