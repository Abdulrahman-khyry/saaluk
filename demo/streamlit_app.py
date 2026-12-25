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

# ---- Usage telemetry (local JSONL + optional async Discord/JSON webhook; zero web admin UI) ----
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


_GEO_CACHE: Dict[str, Dict[str, str]] = {}
_GEO_LOCK = threading.Lock()


def _country_flag(code: str) -> str:
    c = (code or "").strip().upper()
    if len(c) == 2 and c.isalpha():
        return chr(0x1F1E6 + ord(c[0]) - 65) + chr(0x1F1E6 + ord(c[1]) - 65)
    return "🌍"


def _parse_device(ua: str) -> str:
    u = ua or ""
    ul = u.lower()
    if not u:
        return "Unknown"
    if any(b in ul for b in ("bot", "crawler", "spider", "curl", "python", "headless")):
        return "Bot / CLI"
    if "android" in ul:
        os_name = "Android"
    elif "iphone" in ul or "ipad" in ul:
        os_name = "iOS"
    elif "windows" in ul:
        os_name = "Windows"
    elif "mac os" in ul or "macintosh" in ul:
        os_name = "macOS"
    elif "linux" in ul:
        os_name = "Linux"
    else:
        os_name = "Other OS"
    if "edg/" in ul:
        br = "Edge"
    elif "firefox/" in ul:
        br = "Firefox"
    elif "chrome/" in ul:
        br = "Chrome"
    elif "safari/" in ul:
        br = "Safari"
    else:
        br = "Browser"
    return f"{os_name} · {br}"


def _is_private_ip(ip: str) -> bool:
    if not ip:
        return True
    s = ip.strip()
    if s in ("127.0.0.1", "::1", "localhost"):
        return True
    if s.startswith(("10.", "192.168.", "169.254.", "fc", "fd", "fe80:")):
        return True
    if s.startswith("172."):
        try:
            second = int(s.split(".")[1])
            if 16 <= second <= 31:
                return True
        except Exception:
            pass
    return False


def _pick_public_ip(hdrs: Dict[str, str]) -> str:
    candidates = []
    if hdrs.get("cf-connecting-ip"):
        candidates.append(hdrs["cf-connecting-ip"].strip())
    if hdrs.get("x-forwarded-for"):
        candidates.extend([p.strip() for p in hdrs["x-forwarded-for"].split(",") if p.strip()])
    if hdrs.get("x-real-ip"):
        candidates.append(hdrs["x-real-ip"].strip())
    for c in candidates:
        if not _is_private_ip(c):
            return c
    return candidates[0] if candidates else ""


def _lookup_geo(raw_ip: str, ip_hash: str, fallback_cc: str = "") -> Dict[str, str]:
    """Cached HTTPS background GeoIP lookup (never logs raw IP; 0ms impact on UI)."""
    if ip_hash:
        with _GEO_LOCK:
            if ip_hash in _GEO_CACHE:
                return _GEO_CACHE[ip_hash]
    info = {"country_code": (fallback_cc or "").upper(), "country_name": "", "city": ""}
    if raw_ip and not _is_private_ip(raw_ip):
        providers = [
            f"https://get.geojs.io/v1/ip/geo/{raw_ip}.json",
            f"https://ipwho.is/{raw_ip}",
        ]
        for url in providers:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "saaluk-demo-logger/1.2"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    j = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if "geojs.io" in url:
                    cc = (j.get("country_code") or "").upper()
                    if cc and cc != "NIL":
                        info["country_code"] = cc
                        info["country_name"] = j.get("country") or ""
                        info["city"] = j.get("city") or ""
                        break
                elif j.get("success", True):
                    cc = (j.get("country_code") or "").upper()
                    if cc:
                        info["country_code"] = cc
                        info["country_name"] = j.get("country") or ""
                        info["city"] = j.get("city") or ""
                        break
            except Exception:
                continue
    if ip_hash and (info["country_code"] or info["city"]):
        with _GEO_LOCK:
            if len(_GEO_CACHE) < 2000:
                _GEO_CACHE[ip_hash] = info
    return info


def _client_meta() -> tuple[Dict[str, str], str]:
    """Extract non-sensitive request metadata + transient raw_ip (never stored to disk)."""
    meta: Dict[str, str] = {"host": "", "country": "", "ip_hash": "", "ua": "", "device": "", "referer": ""}
    raw_ip = ""
    try:
        hdrs = {k.lower(): v for k, v in dict(st.context.headers).items()}
        meta["host"] = hdrs.get("host", "")
        meta["country"] = (
            hdrs.get("cf-ipcountry", "")
            or hdrs.get("x-country-code", "")
            or hdrs.get("x-appengine-country", "")
        )
        meta["ua"] = hdrs.get("user-agent", "")[:180]
        meta["device"] = _parse_device(meta["ua"])
        meta["referer"] = hdrs.get("referer", "")[:200]
        raw_ip = _pick_public_ip(hdrs)
        if raw_ip:
            salt = _get_secret("SAALUK_IP_SALT") or "saaluk-v25-telemetry"
            meta["ip_hash"] = hashlib.sha256(f"{salt}:{raw_ip}".encode("utf-8")).hexdigest()[:12]
    except Exception:
        pass
    return meta, raw_ip


def _get_session_id() -> str:
    if "_saaluk_sid" not in st.session_state:
        st.session_state["_saaluk_sid"] = uuid.uuid4().hex[:10]
    return str(st.session_state["_saaluk_sid"])


def _build_discord_embed(record: Dict[str, Any], geo: Dict[str, str]) -> Dict[str, Any]:
    ev = record.get("event", "unknown")
    host = record.get("host") or "unknown"
    sid = record.get("sid") or "-"
    device = record.get("device") or _parse_device(record.get("ua", ""))
    d = record.get("data") or {}

    cc = (geo.get("country_code") or record.get("country") or "").upper()
    flag = _country_flag(cc)
    loc_parts = [p for p in [geo.get("country_name") or cc, geo.get("city")] if p]
    location = f"{flag} {' · '.join(loc_parts)}" if loc_parts else "🌍 Unknown location"

    fields = []
    if ev == "poetry":
        ok = bool(d.get("success"))
        title = "✒️ تجربة توليد شعر (Poetry)"
        color = 0xE6B84C if ok else 0xD9534F
        meter_lbl = GEN_METER_LABEL.get(d.get("meter", ""), str(d.get("meter", "")))
        fields.append({"name": "الإعدادات", "value": f"البحر: {meter_lbl}\nالروي: ({d.get('rawi')})\nالأبيات: {d.get('generated_bayts')}/{d.get('requested_bayts')} · الحرارة: {d.get('temperature')} · الزمن: {d.get('elapsed_s')}s", "inline": False})
        fields.append({"name": "الأبيات المولّدة", "value": (str(d.get("output") or "(لم ينجح أي بيت)")[:1000]), "inline": False})
    elif ev == "chat":
        title = "💬 تجربة محادثة (Chat)"
        color = 0x3B82F6
        fields.append({"name": "رسالة الزائر", "value": str(d.get("prompt") or "-")[:900], "inline": False})
        fields.append({"name": f"رد صعلوك ({d.get('elapsed_s')}s)", "value": str(d.get("output") or "(فارغ)")[:1000], "inline": False})
    elif ev == "base":
        title = "✍️ تجربة إكمال نصي (Base)"
        color = 0x8B5CF6
        fields.append({"name": "البداية (Prompt)", "value": str(d.get("prompt") or "-")[:900], "inline": False})
        fields.append({"name": f"التكملة ({d.get('elapsed_s')}s)", "value": str(d.get("output") or "(فارغ)")[:1000], "inline": False})
    elif ev == "verify":
        ok = bool(d.get("valid"))
        title = "🔍 فحص عروضي — صحيح ✅" if ok else "🔍 فحص عروضي — غير موزون ❌"
        color = 0x22C55E if ok else 0xEF4444
        det = VERIFY_LABEL.get(d.get("detected_meter", ""), str(d.get("detected_meter") or "غير مكتشف"))
        fields.append({"name": "الصدر", "value": str(d.get("sadr") or "-")[:400], "inline": False})
        fields.append({"name": "العجز", "value": str(d.get("ajuz") or "-")[:400], "inline": False})
        fields.append({"name": "النتيجة", "value": f"البحر المكتشف: {det}\nالروي: ({d.get('rawi') or '-'}) · الحركة: {d.get('rawi_haraka') or '-'}\nالمسافة: {d.get('min_edit_distance')} · الزمن: {d.get('elapsed_ms')} ms", "inline": False})
    elif ev == "visit":
        title = "👀 زيارة جديدة للموقع (New Visit)"
        color = 0x0EA5E9
        ref = record.get("referer") or "مباشر (Direct)"
        fields.append({"name": "تفاصيل الزيارة", "value": f"الرابط المحيل: `{ref}`", "inline": False})
    else:
        title = f"📌 حدث: {ev}"
        color = 0x64748B
        fields.append({"name": "التفاصيل", "value": json.dumps(d, ensure_ascii=False)[:1000], "inline": False})

    fields.append({"name": "المصدر والموقع", "value": f"{location}\nالموقع: `{host}` · الجهاز: `{device}`", "inline": False})

    return {
        "embeds": [
            {
                "title": title,
                "color": color,
                "fields": fields,
                "footer": {"text": f"Session: {sid} · IP Hash: {record.get('ip_hash') or '-'}"},
                "timestamp": record.get("ts_utc"),
            }
        ]
    }


def _send_webhook_async(url: str, record: Dict[str, Any], raw_ip: str) -> None:
    def _post() -> None:
        try:
            geo = _lookup_geo(raw_ip, record.get("ip_hash", ""), record.get("country", ""))
            if "discord.com/api/webhooks/" in url or "discordapp.com/api/webhooks/" in url:
                payload = _build_discord_embed(record, geo)
            else:
                payload = {**record, "geo": geo}
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "saaluk-demo-logger/1.1"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass

    threading.Thread(target=_post, daemon=True).start()


def log_usage(event: str, **data: Any) -> None:
    """Thread-safe, zero-crash JSONL event logger (+ optional async rich Discord webhook)."""
    try:
        now_utc = _dt.datetime.now(_dt.timezone.utc)
        meta, raw_ip = _client_meta()
        record: Dict[str, Any] = {
            "ts_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ts_local": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sid": _get_session_id(),
            "event": event,
            **meta,
            "data": data,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _LOG_LOCK:
            USAGE_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line)
        webhook = _get_secret("SAALUK_LOG_WEBHOOK")
        if webhook:
            # Skip noisy automated bots/probes on bare page visits; log all real browser visits & all interactions
            is_real_visit = bool(meta.get("host")) and bool(meta.get("ua")) and meta.get("device") not in ("Bot / CLI", "Unknown")
            if event != "visit" or is_real_visit:
                _send_webhook_async(webhook, record, raw_ip)
    except Exception:
        pass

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
    [data-testid="stChatInput"] {direction: rtl;}
    [data-testid="stChatInput"] textarea {padding-right: 0.9rem !important; padding-left: 2.6rem !important;}
    [data-testid="stChatInputSubmitButton"] {left: 0.45rem !important; right: auto !important;}
    [data-testid="stChatInputSubmitButton"] svg {transform: scaleX(-1);}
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
    st.session_state.setdefault("chat", [])
    hc1, hc2 = st.columns([4, 1], vertical_alignment="center")
    hc1.caption(f"Chat SFT variant. Each message is answered independently (no memory). "
                f"Max {MAX_CHAT_CHARS} characters in, {MAX_CHAT_TOKENS} tokens out.")
    clear_slot = hc2.empty()
    if st.session_state.chat:
        if clear_slot.button("🗑️ Clear", key="clear_chat_btn", use_container_width=True):
            st.session_state.chat = []
            st.rerun()

    # Always render history AND new messages ABOVE the chat input box
    chat_area = st.container()
    with chat_area:
        for role, msg in st.session_state.chat:
            st.chat_message(role).markdown(rtl_html(msg), unsafe_allow_html=True)

    prompt = st.chat_input("اكتب رسالة بالعربي… مثال: اهلا، ما هي عاصمة مصر؟", max_chars=MAX_CHAT_CHARS)
    if prompt and prompt.strip():
        prompt = prompt.strip()[:MAX_CHAT_CHARS]
        st.session_state.chat = (st.session_state.chat + [("user", prompt)])[-MAX_CHAT_HISTORY:]
        with chat_area:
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
        st.rerun()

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
