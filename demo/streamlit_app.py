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
import ipaddress
import json
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, Generator, Optional
from urllib.parse import urlparse

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

from core.fluency import ArabicFluencyAuditor, FluencyResult  # noqa: E402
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
MAX_LOG_BYTES = 20 * 1024 * 1024  # 20 MB per file (~60 MB max with 2 rotated backups)
MAX_LOG_BACKUPS = 2
_LOG_LOCK = threading.Lock()

# ---- Abuse protection (per-client sliding-window rate limits + bounded webhook/queue) ----
GEN_RATE_LIMIT = 10       # max heavy model generations per window per visitor
GEN_RATE_WINDOW_S = 300   # 5 minutes
VERIFY_RATE_LIMIT = 30    # max verifier checks per window per visitor
VERIFY_RATE_WINDOW_S = 60 # 1 minute
WEBHOOK_RATE_LIMIT = 20   # max outbound Discord/webhook posts per 60s globally
WEBHOOK_RATE_WINDOW_S = 60
MAX_PENDING_GENERATIONS = 2  # 1 running + at most 1 queued to prevent CPU/RAM exhaustion

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, deque[float]] = {}
_WEBHOOK_SEM = threading.Semaphore(4)
_WEBHOOK_RATE_LOCK = threading.Lock()
_WEBHOOK_TIMESTAMPS: deque[float] = deque()
_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:[^'\"<>\r\n:]*\\)?[^\s'\"<>\r\n]+|/(?:home|Users|mnt|mount|var|tmp|etc|opt|srv|root)/[^\s'\"<>\r\n]+)"
)

# ---- Keep-alive probe suppression & VIP mention settings ----
_KEEPALIVE_SADR = "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ"
_KEEPALIVE_AJUZ = "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي"
_KEEPALIVE_CITIES = ("shubra", "shobra", "qalyub", "شبرا", "قليوب")
_KEEPALIVE_HOLDBACK_S = 60.0
_KEEPALIVE_MAX_ENTRIES = 512
_VIP_MENTION_COOLDOWN_S = 900.0  # at most 1 @mention ping per visitor IP hash every 15 min
_KEEPALIVE_LOCK = threading.Lock()
_KEEPALIVE_SUPPRESSED_SIDS: Dict[str, float] = {}
_KEEPALIVE_REAL_SIDS: Dict[str, float] = {}
_KEEPALIVE_EVENTS: Dict[str, threading.Event] = {}
_VIP_MENTION_LOCK = threading.Lock()
_VIP_MENTION_LAST: Dict[str, float] = {}

_DEFAULT_VIP_COUNTRIES = frozenset({"QA", "SA"})
_VIP_ORG_KEYWORDS = (
    "hbku", "qcri", "qatar foundation", "kaust", "kfupm", "ksu", "sdaia", "humain",
    "mbzuai", "g42", "core42", "university", "college", "institute", "research",
    "academy", "ministry", "government", "google", "deepmind", "openai", "anthropic",
    "microsoft", "meta", "nvidia", "huggingface", "github", "apple", "amazon",
)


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


def _parse_valid_ip(raw: str) -> Optional[ipaddress._BaseAddress]:
    """Strictly parse an IPv4/IPv6 literal (rejects paths, queries, hostnames, CRLF)."""
    s = (raw or "").strip()
    if not s or len(s) > 45:
        return None
    try:
        return ipaddress.ip_address(s)
    except ValueError:
        return None


def _parse_global_ip(raw: str) -> str:
    """Return canonical global public IP string, or '' for private/loopback/invalid input."""
    ip = _parse_valid_ip(raw)
    if ip is None or not ip.is_global:
        return ""
    return str(ip)


def _pick_public_ip(hdrs: Dict[str, str]) -> str:
    candidates = []
    if hdrs.get("cf-connecting-ip"):
        candidates.append(hdrs["cf-connecting-ip"].strip())
    if hdrs.get("x-forwarded-for"):
        candidates.extend([p.strip() for p in hdrs["x-forwarded-for"].split(",") if p.strip()])
    if hdrs.get("x-real-ip"):
        candidates.append(hdrs["x-real-ip"].strip())
    first_valid = ""
    for c in candidates:
        ip = _parse_valid_ip(c)
        if ip is None:
            continue
        if ip.is_global:
            return str(ip)
        if not first_valid:
            first_valid = str(ip)
    return first_valid


def _lookup_geo(raw_ip: str, ip_hash: str, fallback_cc: str = "") -> Dict[str, str]:
    """Cached HTTPS background GeoIP lookup (strictly validated global IP only; never logs raw IP)."""
    if ip_hash:
        with _GEO_LOCK:
            if ip_hash in _GEO_CACHE:
                return _GEO_CACHE[ip_hash]
    info = {"country_code": (fallback_cc or "").upper(), "country_name": "", "city": "", "org": ""}
    safe_ip = _parse_global_ip(raw_ip)
    if safe_ip:
        providers = [
            f"https://get.geojs.io/v1/ip/geo/{safe_ip}.json",
            f"https://ipwho.is/{safe_ip}",
        ]
        for url in providers:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "saaluk-demo-logger/1.4"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    j = json.loads(resp.read(16_384).decode("utf-8", errors="ignore"))
                if "geojs.io" in url:
                    cc = (j.get("country_code") or "").upper()
                    if cc and cc != "NIL":
                        info["country_code"] = cc
                        info["country_name"] = str(j.get("country") or "")[:64]
                        info["city"] = str(j.get("city") or "")[:64]
                        info["org"] = str(j.get("organization_name") or j.get("organization") or "")[:80]
                        break
                elif j.get("success", True):
                    cc = (j.get("country_code") or "").upper()
                    if cc:
                        info["country_code"] = cc
                        info["country_name"] = str(j.get("country") or "")[:64]
                        info["city"] = str(j.get("city") or "")[:64]
                        conn = j.get("connection") or {}
                        info["org"] = str(conn.get("org") or conn.get("isp") or "")[:80]
                        break
            except Exception:
                continue
    if ip_hash and (info["country_code"] or info["city"] or info["org"]):
        with _GEO_LOCK:
            if len(_GEO_CACHE) < 2000:
                _GEO_CACHE[ip_hash] = info
    return info


def _clean_inline(text: str, limit: int = 160) -> str:
    """Strip backticks and control chars before embedding inside Discord inline code."""
    return str(text or "").replace("`", "'").replace("\r", " ").replace("\n", " ").strip()[:limit]


def _is_safe_webhook_url(url: str) -> bool:
    """Allow only HTTPS webhooks pointing to non-local hosts."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return False
    ip = _parse_valid_ip(host)
    if ip is not None and not ip.is_global:
        return False
    return True


def _safe_error_message(msg: Any) -> str:
    """Redact local filesystem paths before rendering errors to public visitors."""
    s = str(msg or "An unexpected error occurred.")
    s = _PATH_RE.sub("<path>", s)
    return s[:300]


def _check_rate_limit(bucket_kind: str, limit: int, window_s: int) -> tuple[bool, int]:
    """Per-client in-memory sliding-window rate limiter keyed by ip_hash (fallback: sid)."""
    meta, _ = _client_meta()
    client_id = meta.get("ip_hash") or _get_session_id()
    key = f"{bucket_kind}:{client_id}"
    now = time.monotonic()
    cutoff = now - window_s
    with _RATE_LOCK:
        if len(_RATE_BUCKETS) > 2000:
            stale = [k for k, dq in _RATE_BUCKETS.items() if not dq or dq[-1] < cutoff]
            for k in stale:
                _RATE_BUCKETS.pop(k, None)
        dq = _RATE_BUCKETS.setdefault(key, deque())
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry_after = max(1, int(window_s - (now - dq[0])) + 1)
            return False, retry_after
        dq.append(now)
        return True, 0


def _rotate_log_if_needed() -> None:
    """Rotate usage_events.jsonl when it exceeds MAX_LOG_BYTES (caller holds _LOG_LOCK)."""
    try:
        if not USAGE_LOG_FILE.is_file() or USAGE_LOG_FILE.stat().st_size < MAX_LOG_BYTES:
            return
        for idx in range(MAX_LOG_BACKUPS, 0, -1):
            src = USAGE_LOG_FILE if idx == 1 else USAGE_LOG_FILE.with_name(f"{USAGE_LOG_FILE.name}.{idx - 1}")
            dst = USAGE_LOG_FILE.with_name(f"{USAGE_LOG_FILE.name}.{idx}")
            if src.is_file():
                os.replace(src, dst)
    except Exception:
        pass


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


def _webhook_for_event(event: str) -> str:
    """Route each event type strictly to its dedicated Discord channel webhook.

    `visit`, `chat`, and `base` NEVER fall back to SAALUK_LOG_WEBHOOK (#poetry-and-verify)
    when dedicated routing is configured, preventing visit/chat spam in #poetry-and-verify.
    """
    if event == "visit":
        return _get_secret("SAALUK_WEBHOOK_VISITS")
    if event == "chat":
        return _get_secret("SAALUK_WEBHOOK_CHAT") or _get_secret("SAALUK_LOG_WEBHOOK")
    if event == "base":
        return _get_secret("SAALUK_WEBHOOK_BASE") or _get_secret("SAALUK_LOG_WEBHOOK")
    if event in ("verify", "poetry"):
        return _get_secret("SAALUK_WEBHOOK_VERIFY") or _get_secret("SAALUK_LOG_WEBHOOK")
    return _get_secret("SAALUK_LOG_WEBHOOK")


def _is_vip_visitor(record: Dict[str, Any], geo: Dict[str, str]) -> tuple[bool, str]:
    """Identify high-interest visitors (Qatar, Saudi Arabia, or notable academic/research/tech networks)."""
    cc = (geo.get("country_code") or record.get("country") or "").upper()
    org = (geo.get("org") or "").strip()
    org_l = org.lower()
    ip_hash = (record.get("ip_hash") or "").strip()

    raw_vip_cc = _get_secret("SAALUK_VIP_COUNTRIES")
    vip_ccs = (
        frozenset(c.strip().upper() for c in raw_vip_cc.split(",") if c.strip())
        if raw_vip_cc
        else _DEFAULT_VIP_COUNTRIES
    )
    if cc in vip_ccs:
        cname = geo.get("country_name") or cc
        city = geo.get("city") or ""
        loc = f"{cname} ({city})" if city else cname
        return True, f"دخول مثير من {loc} {_country_flag(cc)}"

    raw_vip_hashes = _get_secret("SAALUK_VIP_IP_HASHES")
    if ip_hash and raw_vip_hashes:
        vip_hashes = {h.strip() for h in raw_vip_hashes.split(",") if h.strip()}
        if ip_hash in vip_hashes:
            return True, f"IP مميز ({ip_hash})"

    if org_l:
        for kw in _VIP_ORG_KEYWORDS:
            if kw in org_l:
                return True, f"شبكة مميزة ({_clean_inline(org, 60)})"
    return False, ""


def _is_shubra_city(geo: Dict[str, str]) -> bool:
    city_l = (geo.get("city") or "").lower()
    return any(tok in city_l for tok in _KEEPALIVE_CITIES)


_DIAC_STRIP_RE = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_KEEPALIVE_SADR_SKEL = "ولقد ذكرتك والرماح نواهل"
_KEEPALIVE_AJUZ_SKEL = "مني وبيض الهند تقطر من دمي"


def _is_keepalive_verify_data(d: Dict[str, Any]) -> bool:
    s = _DIAC_STRIP_RE.sub("", str(d.get("sadr") or "")).strip()
    a = _DIAC_STRIP_RE.sub("", str(d.get("ajuz") or "")).strip()
    return s == _KEEPALIVE_SADR_SKEL and a == _KEEPALIVE_AJUZ_SKEL


def _prune_keepalive_maps(now: float) -> None:
    cutoff = now - 300.0
    for store in (_KEEPALIVE_SUPPRESSED_SIDS, _KEEPALIVE_REAL_SIDS):
        stale = [k for k, ts in store.items() if ts < cutoff]
        for k in stale:
            store.pop(k, None)
        while len(store) > _KEEPALIVE_MAX_ENTRIES:
            oldest = next(iter(store))
            store.pop(oldest, None)
    while len(_KEEPALIVE_EVENTS) > _KEEPALIVE_MAX_ENTRIES:
        oldest = next(iter(_KEEPALIVE_EVENTS))
        ev = _KEEPALIVE_EVENTS.pop(oldest, None)
        if ev is not None:
            ev.set()


def _should_ping_vip(client_key: str) -> bool:
    """Rate-limit @mention pings to at most once per 15 min per visitor key (prevents F5 ping spam)."""
    now = time.monotonic()
    key = client_key or "anon"
    with _VIP_MENTION_LOCK:
        cutoff = now - _VIP_MENTION_COOLDOWN_S
        stale = [k for k, ts in _VIP_MENTION_LAST.items() if ts < cutoff]
        for k in stale:
            _VIP_MENTION_LAST.pop(k, None)
        while len(_VIP_MENTION_LAST) > _KEEPALIVE_MAX_ENTRIES:
            _VIP_MENTION_LAST.pop(next(iter(_VIP_MENTION_LAST)), None)
        if key in _VIP_MENTION_LAST:
            return False
        _VIP_MENTION_LAST[key] = now
        return True


def _mark_keepalive_keys(keys: tuple[str, ...], suppressed: bool) -> None:
    now = time.monotonic()
    with _KEEPALIVE_LOCK:
        _prune_keepalive_maps(now)
        for k in keys:
            if not k:
                continue
            if suppressed:
                _KEEPALIVE_SUPPRESSED_SIDS[k] = now
            else:
                _KEEPALIVE_REAL_SIDS[k] = now
            ev = _KEEPALIVE_EVENTS.get(k)
            if ev is not None:
                ev.set()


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
    org = _clean_inline(geo.get("org") or "", 70)
    is_vip, vip_reason = _is_vip_visitor(record, geo)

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
        nahw_str = f" · النحو: {d.get('nahw_score')}%" if d.get("nahw_score") is not None else ""
        fields.append({"name": "النتيجة", "value": f"البحر المكتشف: {det}\nالروي: ({d.get('rawi') or '-'}) · الحركة: {d.get('rawi_haraka') or '-'}{nahw_str}\nالمسافة: {d.get('min_edit_distance')} · الزمن: {d.get('elapsed_ms')} ms", "inline": False})
    elif ev == "visit":
        title = "🌟 زيارة مميزة للموقع (VIP Visit)" if is_vip else "👀 زيارة جديدة للموقع (New Visit)"
        color = 0xF59E0B if is_vip else 0x0EA5E9
        ref = _clean_inline(record.get("referer") or "مباشر (Direct)", 180)
        fields.append({"name": "تفاصيل الزيارة", "value": f"الرابط المحيل: `{ref}`", "inline": False})
    else:
        title = f"📌 حدث: {ev}"
        color = 0x64748B
        fields.append({"name": "التفاصيل", "value": json.dumps(d, ensure_ascii=False)[:1000], "inline": False})

    org_line = f"\nالشبكة: `{org}`" if org else ""
    fields.append({"name": "المصدر والموقع", "value": f"{location}{org_line}\nالموقع: `{_clean_inline(host, 80)}` · الجهاز: `{_clean_inline(device, 60)}`", "inline": False})

    payload: Dict[str, Any] = {
        "embeds": [
            {
                "title": title,
                "color": color,
                "fields": fields,
                "footer": {"text": f"Session: {sid} · IP Hash: {record.get('ip_hash') or '-'}"},
                "timestamp": record.get("ts_utc"),
            }
        ],
    }

    mention_uid = _get_secret("SAALUK_DISCORD_MENTION_USER_ID")
    if ev == "visit":
        vip_key = str(record.get("ip_hash") or sid or "")
        if is_vip and mention_uid.isdigit() and _should_ping_vip(vip_key):
            safe_reason = _clean_inline(vip_reason, 120).replace("@", "").replace("*", "")
            payload["content"] = f"🚨 <@{mention_uid}> **{safe_reason}**"
            payload["allowed_mentions"] = {"users": [mention_uid]}
        else:
            # Non-VIP visits (or repeat VIP reloads within cooldown) => silent delivery (flags=4096)
            payload["flags"] = 4096
            payload["allowed_mentions"] = {"parse": []}
    else:
        # Actual usage (chat / base / poetry / verify) => normal Discord message (neither silent nor @mention)
        payload["allowed_mentions"] = {"parse": []}
    return payload


def _send_webhook_async(url: str, record: Dict[str, Any], raw_ip: str) -> None:
    if not _is_safe_webhook_url(url):
        return

    def _post() -> None:
        ev = record.get("event", "")
        sid = str(record.get("sid") or "")
        ip_hash = str(record.get("ip_hash") or "")
        d = record.get("data") or {}
        geo = _lookup_geo(raw_ip, ip_hash, record.get("country", ""))
        cc = (geo.get("country_code") or record.get("country") or "").upper()
        is_shubra_or_eg = (cc == "EG") and (_is_shubra_city(geo) or not geo.get("city"))

        # Optional explicit ignore list via env/secrets
        raw_ignored = _get_secret("SAALUK_IGNORE_IP_HASHES")
        if ip_hash and raw_ignored:
            if ip_hash in {h.strip() for h in raw_ignored.split(",") if h.strip()}:
                return

        # Keep-alive probe detection runs BEFORE global webhook rate-limit so cancellation never drops.
        # Works on BOTH demo.saaluk.me (Shubra El Kheima, EG) AND saaluk.streamlit.app (where GeoIP may be Unknown).
        is_keepalive_origin = is_shubra_or_eg or (not cc)
        match_keys = tuple(k for k in (f"sid:{sid}" if sid else "", f"ip:{ip_hash}" if ip_hash else "") if k)
        if ev == "verify" and _is_keepalive_verify_data(d):
            _mark_keepalive_keys(match_keys, suppressed=True)
            return
        if ev in ("chat", "base", "poetry") or (ev == "verify" and not _is_keepalive_verify_data(d)):
            _mark_keepalive_keys(match_keys, suppressed=False)
        elif ev == "visit" and is_keepalive_origin and not record.get("referer") and record.get("device") == "Windows · Chrome":
            # Hold back suspected keep-alive visit for up to 60s; cancel if default Antara verify arrives!
            wait_ev = threading.Event()
            with _KEEPALIVE_LOCK:
                _prune_keepalive_maps(time.monotonic())
                if any(k in _KEEPALIVE_SUPPRESSED_SIDS for k in match_keys):
                    return
                if not any(k in _KEEPALIVE_REAL_SIDS for k in match_keys):
                    for k in match_keys:
                        _KEEPALIVE_EVENTS[k] = wait_ev
                else:
                    wait_ev = None
            if wait_ev is not None:
                wait_ev.wait(timeout=_KEEPALIVE_HOLDBACK_S)
                with _KEEPALIVE_LOCK:
                    for k in match_keys:
                        if _KEEPALIVE_EVENTS.get(k) is wait_ev:
                            _KEEPALIVE_EVENTS.pop(k, None)
                    if any(k in _KEEPALIVE_SUPPRESSED_SIDS for k in match_keys):
                        return

        now = time.monotonic()
        with _WEBHOOK_RATE_LOCK:
            cutoff = now - WEBHOOK_RATE_WINDOW_S
            while _WEBHOOK_TIMESTAMPS and _WEBHOOK_TIMESTAMPS[0] <= cutoff:
                _WEBHOOK_TIMESTAMPS.popleft()
            if len(_WEBHOOK_TIMESTAMPS) >= WEBHOOK_RATE_LIMIT:
                return
            _WEBHOOK_TIMESTAMPS.append(now)

        if not _WEBHOOK_SEM.acquire(timeout=5.0):
            return
        try:
            parsed_host = (urlparse(url).hostname or "").lower()
            if parsed_host in ("discord.com", "discordapp.com") and "/api/webhooks/" in url:
                payload = _build_discord_embed(record, geo)
            else:
                payload = {**record, "geo": geo}
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "saaluk-demo-logger/1.4"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
        except Exception:
            pass
        finally:
            _WEBHOOK_SEM.release()

    threading.Thread(target=_post, daemon=True).start()


def log_usage(event: str, **data: Any) -> None:
    """Thread-safe, zero-crash JSONL event logger with rotation (+ per-channel async Discord webhooks)."""
    try:
        # Allow explicit ?keepalive=1 opt-out for automated health monitors
        try:
            if str(st.query_params.get("keepalive", "")).strip().lower() in ("1", "true", "yes"):
                return
        except Exception:
            pass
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
            _rotate_log_if_needed()
            with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line)
        webhook = _webhook_for_event(event)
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
        self._pending_lock = threading.Lock()
        self._pending = 0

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
        with self._pending_lock:
            if self._pending >= MAX_PENDING_GENERATIONS:
                yield {
                    "type": "error",
                    "message": "Server is currently busy with other requests. Please try again in 15–30 seconds.",
                }
                return
            self._pending += 1
        try:
            with self.slot_lock:  # one request at a time; no model swap during a generation
                self._activate(cfg.mode)
                yield from self.stream_generate(message, cfg=cfg)
        finally:
            with self._pending_lock:
                self._pending = max(0, self._pending - 1)


@st.cache_resource
def get_engine() -> SingleSlotEngine:
    return SingleSlotEngine()


@st.cache_resource
def get_verifier() -> EvalArudVerifier:
    return EvalArudVerifier()


@st.cache_resource
def get_fluency() -> ArabicFluencyAuditor:
    return ArabicFluencyAuditor()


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
            st.error(_safe_error_message(ev.get("message")))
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


def _render_tafail_row(title: str, tafail: list[str], zihafat: list[str], arud_writing: str, symbols: str, weights: str, role_last: str) -> str:
    chips = []
    for idx, t in enumerate(tafail):
        z = zihafat[idx] if idx < len(zihafat) else ""
        is_end = idx == len(tafail) - 1
        cls = "tf-chip tf-end" if is_end else ("tf-chip tf-clean" if z == "سالمة" else "tf-chip tf-zihaf")
        role_tag = f" · {role_last}" if is_end else ""
        chips.append(
            f"<div class='{cls}'>"
            f"<div class='tf-name'>{esc(t)}</div>"
            f"<div class='tf-meta'>{esc(z)}{esc(role_tag)}</div>"
            f"</div>"
        )
    chips_html = "".join(chips) if chips else "<div class='tf-broken'>لم يطابق تفاعيل بحر صحيح</div>"
    return (
        "<div class='arud-box'>"
        f"<div class='arud-hdr'>{esc(title)}</div>"
        f"<div class='tf-row'>{chips_html}</div>"
        f"<div class='arud-line'><b>الكتابة العروضية:</b> {esc(arud_writing)}</div>"
        f"<div class='arud-sym'><b>الرموز:</b> <code>{esc(symbols)}</code> · <b>المقاطع:</b> <code>{esc(weights)}</code></div>"
        "</div>"
    )


def _render_qafiya_card(q: Dict[str, Any], is_tasri: bool) -> str:
    items = [
        ("الروي", str(q.get("rawi") or "—")),
        ("المجرى", str(q.get("haraka_ar") or "—")),
        ("النوع", str(q.get("type") or "—")),
        ("اسم القافية", str(q.get("name") or "—")),
        ("الوصل", str(q.get("wasl") or "—")),
        ("الردف", str(q.get("ridf_ar") or "—")),
        ("التأسيس", f"نعم (الدخيل: {q.get('dakhil')})" if q.get("tasis") else "لا يوجد"),
        ("التصريع", "نعم ✓" if is_tasri else "لا"),
    ]
    cells = "".join(
        f"<div class='q-cell'><span class='q-k'>{esc(k)}</span><strong class='q-v'>{esc(v)}</strong></div>"
        for k, v in items
    )
    return f"<div class='q-grid'>{cells}</div>"


def _render_fluency_card(fr: FluencyResult) -> str:
    if not fr.ok:
        badge_cls = "fl-bad"
        badge_txt = f"ملاحظات نحوية / تشكيلية ❌ ({fr.score}%)"
    elif fr.soft_warnings:
        badge_cls = "fl-warn"
        badge_txt = f"سليم نحوياً مع تنبيهات أسلوبية ⚠️ ({fr.score}%)"
    else:
        badge_cls = "fl-ok"
        badge_txt = f"سليم نحوياً وتشكيلُه منضبط ✅ ({fr.score}%)"

    rows = []
    for err in fr.hard_errors:
        rows.append(f"<div class='fl-item fl-err'>❌ {esc(err)}</div>")
    for warn in fr.soft_warnings:
        rows.append(f"<div class='fl-item fl-w'>⚠️ {esc(warn)}</div>")
    body = "".join(rows) if rows else "<div class='fl-item'>لا توجد أخطاء نحوية أو تشكيلية أو حشو زائد.</div>"
    stats = (
        f"<div class='fl-meta'>"
        f"نسبة الكلمات الوظيفية: <b>{int(round(fr.stopword_ratio * 100))}%</b> · "
        f"تنوع مفردات المحتوى: <b>{int(round(fr.unique_content_ratio * 100))}%</b>"
        f"</div>"
    )
    return (
        "<div class='arud-box'>"
        "<div class='fl-top'>"
        "<span class='arud-hdr' style='margin:0;'>فحص النحو والتشكيل وسلامة السبك</span>"
        f"<span class='fl-badge {badge_cls}'>{esc(badge_txt)}</span>"
        "</div>"
        f"{body}{stats}"
        "</div>"
    )


VERIFY_PRESETS: Dict[str, tuple[str, str, str]] = {
    "عنترة بن شداد — الكامل (الافتراضي)": (
        "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
        "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
        "auto",
    ),
    "امرؤ القيس — الطويل (معلقة قفا نبك)": (
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        "tawil",
    ),
    "امرؤ القيس — الطويل (تصريع صحيح)": (
        "أَلَا عِمْ صَبَاحًا أَيُّهَا الطَّلَلُ الْبَالِي",
        "وَهَلْ يَعِمَنْ مَنْ كَانَ فِي الْعُصُرِ الْخَالِي",
        "tawil",
    ),
    "أبو تمام — البسيط (السيف أصدق أنباءً)": (
        "السَّيْفُ أَصْدَقُ أَنْبَاءً مِنَ الْكُتُبِ",
        "فِي حَدِّهِ الْحَدُّ بَيْنَ الْجِدِّ وَاللَّعِبِ",
        "basit",
    ),
    "اختبار كسر: عروض الطويل خارج التصريع": (
        "أَلَيْسَ عَلَى الْفَتْحِ الصَّرِيخِ إِذَا مَا",
        "شَرَحْتُ إِلَيْهِ وَالْفُتُوحُ رَمَاكُلُ",
        "tawil",
    ),
    "اختبار كسر: الألف المنطوقة في (اللَّهِ)": (
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ",
        "وَعِنْدَ اللَّهِ لَيْسَ الْمَشَاعِرُ بِالْفَخْمَا",
        "tawil",
    ),
    "اختبار نحو وتشكيل: أخطاء إعراب وتنوين": (
        "وَلَقَدْ مَضَيْتُ إِلَى الْجَمْعٍ بِقُوَّتِهِ",
        "وَلَمْ أُبِيْحُ سِرَّ الْقَلْبِ فِي الْبَيْتُ",
        "auto",
    ),
}


# =============================== UI ===============================
st.set_page_config(page_title="Sa'luk v2.5 — 127M", page_icon="📜", layout="centered")
st.markdown(
    """<style>
    .rtl {direction: rtl; text-align: right; white-space: pre-wrap; font-size: 1.1rem; line-height: 1.9;}
    textarea, .stTextInput input, .stChatInput textarea {direction: rtl; text-align: right;}
    [data-testid="stChatInput"] textarea {padding-right: 3.4rem !important; padding-left: 0.9rem !important;}
    .poem {font-size: 1.35rem; line-height: 2.4; text-align: center; direction: rtl;
           background: rgba(127,127,127,.08); border-radius: 12px; padding: 1rem 1.2rem;}
    .poem .bayt {display: flex; justify-content: center; gap: 3rem; flex-wrap: wrap;}
    .arud-box {direction: rtl; text-align: right; background: rgba(127,127,127,.07);
               border: 1px solid rgba(127,127,127,.22); border-radius: 12px; padding: .85rem 1rem; margin: .55rem 0;}
    .arud-hdr {font-weight: 700; font-size: .95rem; margin-bottom: .5rem; opacity: .9;}
    .tf-row {display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: .6rem;}
    .tf-chip {padding: .42rem .75rem; border-radius: 10px; text-align: center; min-width: 92px;
              border: 1px solid rgba(127,127,127,.28);}
    .tf-clean {background: rgba(34,197,94,.13); border-color: rgba(34,197,94,.42);}
    .tf-zihaf {background: rgba(59,130,246,.13); border-color: rgba(59,130,246,.42);}
    .tf-end {background: rgba(234,179,8,.16); border-color: rgba(234,179,8,.5);}
    .tf-broken {color: #ef4444; font-weight: 600; padding: .2rem 0;}
    .tf-name {font-size: 1.12rem; font-weight: 700;}
    .tf-meta {font-size: .76rem; opacity: .82; margin-top: .12rem;}
    .arud-line {font-size: .98rem; line-height: 1.8; margin-top: .25rem;}
    .arud-sym {font-size: .82rem; opacity: .85; margin-top: .2rem; direction: ltr; text-align: right;}
    .q-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: .45rem;
             direction: rtl; margin: .55rem 0;}
    .q-cell {background: rgba(127,127,127,.07); border: 1px solid rgba(127,127,127,.2);
             border-radius: 10px; padding: .48rem .65rem; display: flex; flex-direction: column; gap: .15rem;}
    .q-k {font-size: .74rem; opacity: .75;}
    .q-v {font-size: .94rem;}
    .gate-row {display: flex; flex-wrap: wrap; gap: .45rem; direction: rtl; margin: .5rem 0;}
    .gate-ok {background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.45);
              border-radius: 999px; padding: .24rem .7rem; font-size: .84rem; font-weight: 600;}
    .gate-bad {background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.45);
               border-radius: 999px; padding: .24rem .7rem; font-size: .84rem; font-weight: 600;}
    .fl-top {display: flex; justify-content: space-between; align-items: center; gap: .5rem; flex-wrap: wrap; margin-bottom: .45rem;}
    .fl-badge {border-radius: 999px; padding: .2rem .68rem; font-size: .82rem; font-weight: 700;}
    .fl-ok {background: rgba(34,197,94,.14); border: 1px solid rgba(34,197,94,.45);}
    .fl-warn {background: rgba(234,179,8,.16); border: 1px solid rgba(234,179,8,.5);}
    .fl-bad {background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.45);}
    .fl-item {font-size: .92rem; line-height: 1.7; padding: .12rem 0;}
    .fl-err {color: #ef4444; font-weight: 600;}
    .fl-w {color: #eab308;}
    .fl-meta {font-size: .8rem; opacity: .8; margin-top: .35rem;}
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
    st.caption("Branched search + independent Khalil prosody verifier + Classical Arabic Nahw & diacritic filter + reranking, "
               "with strict arud/darb rules and poem filters (darb unity / iqwaa / sinad al-ridf / itaa / ha-wasl / Nahw).")
    c1, c2, c3 = st.columns(3)
    meter = c1.selectbox("Meter (البحر)", METERS, format_func=GEN_METER_LABEL.get)
    rawi = c2.selectbox("Rhyme letter (الروي)", RAWIS)
    bayts = c3.slider("Verses", 1, MAX_BAYTS, 2)
    with st.expander("Advanced"):
        temp = st.slider("Temperature", 0.3, 1.2, 0.85, 0.05)
        seed = st.number_input("Seed (0 = random)", 0, 10**6, 0)
    if st.button("Generate poem", type="primary", use_container_width=True):
        allowed, wait_s = _check_rate_limit("gen", GEN_RATE_LIMIT, GEN_RATE_WINDOW_S)
        if not allowed:
            st.warning(f"Rate limit reached ({GEN_RATE_LIMIT} generations per 5 min). Please wait {wait_s} s.")
        else:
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
    if hc2.button("🗑️ Clear", key="clear_chat_btn", disabled=not st.session_state.chat, use_container_width=True):
        st.session_state.chat = []
        st.rerun()

    # Always render history AND new messages ABOVE the chat input box
    chat_area = st.container()
    with chat_area:
        for role, msg in st.session_state.chat:
            st.chat_message(role).markdown(rtl_html(msg), unsafe_allow_html=True)

    prompt = st.chat_input(" ", max_chars=MAX_CHAT_CHARS)
    if prompt and prompt.strip():
        allowed, wait_s = _check_rate_limit("gen", GEN_RATE_LIMIT, GEN_RATE_WINDOW_S)
        if not allowed:
            st.warning(f"Rate limit reached ({GEN_RATE_LIMIT} generations per 5 min). Please wait {wait_s} s.")
        else:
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

# ---------------- Base ----------------
with tab_base:
    st.caption("Raw continuation with the pre-chat-SFT checkpoint: no header, no verifier, no filters.")
    base_prompt = st.text_area("Prompt", "اذكركم ونفسي بتقوى الله", height=100, max_chars=MAX_BASE_CHARS)
    n_tok = st.slider("New tokens", MIN_BASE_TOKENS, MAX_BASE_TOKENS, 160, 16)
    if st.button("Continue text", type="primary") and base_prompt.strip():
        allowed, wait_s = _check_rate_limit("gen", GEN_RATE_LIMIT, GEN_RATE_WINDOW_S)
        if not allowed:
            st.warning(f"Rate limit reached ({GEN_RATE_LIMIT} generations per 5 min). Please wait {wait_s} s.")
        else:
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
    st.caption("Independent Khalil arud verifier + Classical Arabic Nahw & diacritic auditor — all 16 meters, strict arud/darb rules, "
               "zihafat/ilal analysis, full Qafiya anatomy, Nahw & vocalization checks, and poem-level darb unity.")
    verify_mode = st.radio(
        "Verification mode",
        ["Single verse (بيت واحد)", "Full poem (قصيدة كاملة)"],
        horizontal=True,
    )
    classical_zihafat = st.checkbox(
        "الوضع الخليلي الكامل (يقبل الزحافات الكلاسيكية النادرة كالشكل والوقص والخزل والخبل وكف مستفعِ لُ)",
        value=True,
        help="أغلق هذا الخيار لتفعيل الوضع الصارم المستخدم في التوليد (يرفض الزحافات النادرة/الثقيلة).",
    )

    if verify_mode.startswith("Single"):
        preset_names = list(VERIFY_PRESETS.keys())
        chosen_preset = st.selectbox("Quick examples (أمثلة سريعة)", preset_names, index=0)
        p_sadr, p_ajuz, p_meter = VERIFY_PRESETS[chosen_preset]
        if st.session_state.get("_last_verify_preset") != chosen_preset:
            st.session_state["_last_verify_preset"] = chosen_preset
            st.session_state["verify_sadr_in"] = p_sadr
            st.session_state["verify_ajuz_in"] = p_ajuz
            st.session_state["verify_target_in"] = p_meter

        sadr = st.text_input("First hemistich (الصدر)", key="verify_sadr_in", max_chars=MAX_HEMISTICH_CHARS)
        ajuz = st.text_input("Second hemistich (العجز)", key="verify_ajuz_in", max_chars=MAX_HEMISTICH_CHARS)
        target = st.selectbox("Target meter", ["auto"] + VERIFY_METERS, key="verify_target_in",
                              format_func=lambda m: "Auto-detect" if m == "auto" else VERIFY_LABEL[m])
        if st.button("Verify", type="primary", use_container_width=True) and sadr.strip() and ajuz.strip():
            allowed, wait_s = _check_rate_limit("verify", VERIFY_RATE_LIMIT, VERIFY_RATE_WINDOW_S)
            if not allowed:
                st.warning(f"Rate limit reached ({VERIFY_RATE_LIMIT} checks per minute). Please wait {wait_s} s.")
            else:
                t0 = time.perf_counter()
                sadr_clean = sadr.strip()[:MAX_HEMISTICH_CHARS]
                ajuz_clean = ajuz.strip()[:MAX_HEMISTICH_CHARS]
                r = get_verifier().evaluate_bayt(
                    sadr_clean,
                    ajuz_clean,
                    target_meter=None if target == "auto" else target,
                    allow_rare_zihafat=classical_zihafat,
                )
                fr = get_fluency().audit_bayt(sadr_clean, ajuz_clean)
                ms = (time.perf_counter() - t0) * 1000
                detected = VERIFY_LABEL.get(r.detected_meter, "none")
                closest_lbl = VERIFY_LABEL.get(r.closest_meter, "none")
                var_ar = {"tam": "تام", "majzu": "مجزوء"}.get(r.variant or "", "")
                log_usage(
                    "verify",
                    sadr=sadr_clean,
                    ajuz=ajuz_clean,
                    target_meter=target,
                    valid=bool(r.valid),
                    detected_meter=r.detected_meter,
                    rawi=r.rawi,
                    rawi_haraka=r.rawi_haraka,
                    min_edit_distance=r.min_edit_distance,
                    nahw_ok=fr.ok,
                    nahw_score=fr.score,
                    elapsed_ms=round(ms, 2),
                )
                if r.valid:
                    circle_txt = f" · {r.khalil_circle}" if r.khalil_circle else ""
                    tasri_txt = " · تصريع ✓" if r.is_tasri else ""
                    st.success(
                        f"صحيح موزون ✅ · {detected} ({var_ar}){circle_txt}{tasri_txt} · "
                        f"العروض: {r.prosody_score}% · النحو والتشكيل: {fr.score}% · {ms:.1f} ms"
                    )
                else:
                    st.error(
                        f"غير موزون ❌ · أقرب بحر: {closest_lbl} · "
                        f"العروض: {r.prosody_score}% · النحو والتشكيل: {fr.score}% · مسافة التعديل: {r.min_edit_distance} · {ms:.1f} ms"
                    )
                    if r.diagnosis:
                        st.warning("\n".join(f"• {d}" for d in r.diagnosis))

                st.markdown(
                    _render_tafail_row(
                        "الصدر (الشطر الأول)", r.sadr_tafail, r.sadr_zihafat,
                        r.sadr_arud_writing, r.sadr_symbols, r.sadr_weights, "العروض",
                    )
                    + _render_tafail_row(
                        "العجز (الشطر الثاني)", r.ajuz_tafail, r.ajuz_zihafat,
                        r.ajuz_arud_writing, r.ajuz_symbols, r.ajuz_weights, f"الضرب ({r.darb_class or ''})",
                    )
                    + _render_qafiya_card(r.qafiya_info, r.is_tasri)
                    + _render_fluency_card(fr),
                    unsafe_allow_html=True,
                )
                with st.expander("Raw JSON (للمطورين والباحثين)"):
                    st.json({
                        "valid": r.valid,
                        "detected_meter": r.detected_meter,
                        "khalil_circle": r.khalil_circle,
                        "variant": r.variant,
                        "arud": r.arud_tafila,
                        "darb": r.darb_tafila,
                        "darb_class": r.darb_class,
                        "tasri": r.is_tasri,
                        "prosody_score": r.prosody_score,
                        "vocalization_ratio": r.vocalization_ratio,
                        "sadr_tafail": r.sadr_tafail,
                        "sadr_zihafat": r.sadr_zihafat,
                        "ajuz_tafail": r.ajuz_tafail,
                        "ajuz_zihafat": r.ajuz_zihafat,
                        "sadr_arud_writing": r.sadr_arud_writing,
                        "ajuz_arud_writing": r.ajuz_arud_writing,
                        "sadr_weights": r.sadr_weights,
                        "ajuz_weights": r.ajuz_weights,
                        "qafiya": r.qafiya_info,
                        "all_matched_meters": r.all_matched_meters,
                        "min_edit_distance": r.min_edit_distance,
                        "diagnosis": r.diagnosis,
                        "notes": r.notes,
                        "nahw_fluency": {
                            "ok": fr.ok,
                            "score": fr.score,
                            "penalty": fr.penalty,
                            "hard_errors": fr.hard_errors,
                            "soft_warnings": fr.soft_warnings,
                            "stopword_ratio": fr.stopword_ratio,
                            "unique_content_ratio": fr.unique_content_ratio,
                        },
                    })
    else:
        target = st.selectbox("Target meter", ["auto"] + VERIFY_METERS, key="verify_poem_target",
                              format_func=lambda m: "Auto-detect" if m == "auto" else VERIFY_LABEL[m])
        default_poem = (
            "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ  بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ\n"
            "فَتُوضِحَ فَالْمِقْرَاةِ لَمْ يَعْفُ رَسْمُهَا  لِمَا نَسَجَتْهَا مِنْ جَنُوبٍ وَشَمْأَلِ"
        )
        poem_txt = st.text_area(
            "Enter one verse per line (separate sadr and ajuz with two spaces, `*`, `|`, or `//`)",
            default_poem,
            height=160,
            max_chars=MAX_HEMISTICH_CHARS * 2 * 16,
        )
        if st.button("Verify poem", type="primary", use_container_width=True) and poem_txt.strip():
            allowed, wait_s = _check_rate_limit("verify", VERIFY_RATE_LIMIT, VERIFY_RATE_WINDOW_S)
            if not allowed:
                st.warning(f"Rate limit reached ({VERIFY_RATE_LIMIT} checks per minute). Please wait {wait_s} s.")
            else:
                parsed_bayts = []
                bad_lines = []
                for idx, raw_line in enumerate(poem_txt.splitlines(), start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    parts = re.split(r"\s{2,}|\s*(?:\*|\||//|\t)\s*", line, maxsplit=1)
                    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                        parsed_bayts.append((parts[0].strip()[:MAX_HEMISTICH_CHARS], parts[1].strip()[:MAX_HEMISTICH_CHARS]))
                    else:
                        bad_lines.append(idx)
                if bad_lines:
                    st.warning(f"Skipped line(s) without sadr/ajuz separator: {bad_lines}")
                if not parsed_bayts:
                    st.error("Please enter at least one verse with sadr and ajuz separated by two spaces, `*`, `|`, or `//`.")
                else:
                    t0 = time.perf_counter()
                    pr = get_verifier().evaluate_poem(
                        parsed_bayts[:16],
                        target_meter=None if target == "auto" else target,
                        allow_rare_zihafat=classical_zihafat,
                    )
                    pf = get_fluency().audit_poem(parsed_bayts[:16])
                    ms = (time.perf_counter() - t0) * 1000
                    detected = VERIFY_LABEL.get(pr.meter, "none")
                    log_usage(
                        "verify",
                        sadr=parsed_bayts[0][0],
                        ajuz=parsed_bayts[0][1],
                        target_meter=target,
                        valid=bool(pr.valid),
                        detected_meter=pr.meter,
                        rawi=pr.rawi,
                        rawi_haraka=pr.rawi_haraka,
                        min_edit_distance=0 if pr.valid else 1,
                        nahw_ok=pf.ok,
                        nahw_score=pf.score,
                        elapsed_ms=round(ms, 2),
                        poem_bayts=pr.num_bayts,
                        poem_errors=pr.errors[:5],
                    )
                    no_cloning = len(pf.template_cloning_errors) == 0
                    all_ok = bool(pr.valid and pf.ok and no_cloning)
                    (st.success if all_ok else (st.warning if pr.valid else st.error))(
                        f"{'قصيدة سليمة عروضياً ونحوياً وأصالةً ✅' if all_ok else ('سليمة عروضياً مع ملاحظات نحوية أو تكرار قوالب ⚠️' if pr.valid else 'القصيدة بها ملاحظات عروضية ❌')} · "
                        f"{pr.valid_bayts}/{pr.num_bayts} أبيات موزونة · "
                        f"النحو والتشكيل: {pf.score}% ({pf.valid_bayts}/{pf.num_bayts}) · {detected} · "
                        f"الضرب: {pr.darb_tafila or '-'} ({pr.darb_class or '-'}) · {ms:.1f} ms"
                    )
                    gates = [
                        ("وحدة البحر والوزن", pr.meter_consistent),
                        ("توحيد الضرب", pr.darb_consistent),
                        ("وحدة الروي", pr.rawi_consistent),
                        ("السلامة من الإقواء", not pr.iqwaa_detected),
                        ("السلامة من سناد الردف", not pr.sinad_ridf_detected),
                        ("السلامة من سناد التأسيس", not pr.sinad_tasis_detected),
                        ("السلامة من سناد التوجيه", classical_zihafat or (not pr.sinad_tawjih_detected)),
                        ("السلامة من الإيطاء", not pr.itaa_detected),
                        ("ثبات هاء الوصل", pr.ha_wasl_consistent),
                        ("السلامة النحوية والتشكيل", pf.ok),
                        ("الأصالة ومنع نسخ القوالب", no_cloning),
                    ]
                    gate_html = "<div class='gate-row'>" + "".join(
                        f"<span class='{'gate-ok' if ok else 'gate-bad'}'>{'✅' if ok else '❌'} {esc(lbl)}</span>"
                        for lbl, ok in gates
                    ) + "</div>"
                    st.markdown(gate_html, unsafe_allow_html=True)
                    all_poem_alerts = list(pr.errors) + list(pf.hard_errors) + list(pf.template_cloning_errors)
                    if all_poem_alerts:
                        st.warning("\n".join(f"• {e}" for e in all_poem_alerts))
                    for i, br in enumerate(pr.bayt_results, start=1):
                        bfr = pf.bayt_results[i - 1]
                        icon = "✅" if (br.valid and bfr.ok) else ("⚠️" if br.valid else "❌")
                        with st.expander(f"{icon} البيت {i}: {parsed_bayts[i-1][0]}  //  {parsed_bayts[i-1][1]}", expanded=(not br.valid or not bfr.ok)):
                            if br.diagnosis:
                                st.warning("\n".join(f"• {d}" for d in br.diagnosis))
                            st.markdown(
                                _render_tafail_row(
                                    "الصدر", br.sadr_tafail, br.sadr_zihafat,
                                    br.sadr_arud_writing, br.sadr_symbols, br.sadr_weights, "العروض",
                                )
                                + _render_tafail_row(
                                    "العجز", br.ajuz_tafail, br.ajuz_zihafat,
                                    br.ajuz_arud_writing, br.ajuz_symbols, br.ajuz_weights, f"الضرب ({br.darb_class or ''})",
                                )
                                + _render_fluency_card(bfr),
                                unsafe_allow_html=True,
                            )
                    with st.expander("Raw JSON (للمطورين والباحثين)"):
                        st.json({
                            "valid": pr.valid,
                            "meter": pr.meter,
                            "khalil_circle": pr.khalil_circle,
                            "variant": pr.variant,
                            "darb_tafila": pr.darb_tafila,
                            "darb_class": pr.darb_class,
                            "qafiya": pr.qafiya_info,
                            "errors": pr.errors,
                            "nahw_fluency": {
                                "ok": pf.ok,
                                "score": pf.score,
                                "valid_bayts": pf.valid_bayts,
                                "num_bayts": pf.num_bayts,
                                "hard_errors": pf.hard_errors,
                                "soft_warnings": pf.soft_warnings,
                            },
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
