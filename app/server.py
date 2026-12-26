"""
Lightweight local HTTP + SSE streaming server using Python stdlib only.
Zero third-party server dependencies -> rock-solid PyInstaller .exe packaging.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import socket
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

from core.inference import (
    CHAT_GENERATION_CONFIG,
    ArabicChatEngine,
    GenerationConfig,
)
from core.paths import AppPaths, discover_base_model_file, discover_chat_model_file

MODEL_LIMITS_METADATA: Dict[str, Any] = {
    "model_name": "Sa'luk-v2.5-127M",
    "checkpoint_tag": "v25_phase3_ep2.pt",
    "chat_checkpoint_tag": "v25_chat_v2_ep3.pt (chat SFT, optional)",
    "base_checkpoint_tag": "v25_phase2_r2_end.pt (pre-chat-SFT raw continuation, optional)",
    "params_total": "127.42M",
    "params_non_emb": "99.11M",
    "pretrain_tokens": "500M continued-pretraining + 67.8M mid-training mix + poetry/chat SFT (v2.5)",
    "architecture": "Llama/Qwen-style (14 layers, d=768, 12 heads, SwiGLU d_ff=2048, RoPE 1024, RMSNorm, vocab 36,864)",
    "modes": {
        "poetry": "النسخة الشعرية SFT (v25_phase3_ep2.pt): بحث متفرع + تحقق عروضي مستقل + فلاتر صارمة بعد التحقق لمنع الإقواء (توحيد حركة الروي/المجرى) والإيطاء (منع تكرار كلمة القافية) وهاء الوصل. لا يوجد معجم مرفق ولا فلترة معجمية.",
        "chat": "نسخة الشات SFT (v25_chat_v2_ep3.pt): محادثة عربية عامة وأسئلة وأجوبة، بإعدادات توليد ثابتة: temperature=0.5, top_p=0.85, top_k=40, repetition_penalty=1.12, no_repeat_ngram_size=4.",
        "base": "نسخة base قبل Chat SFT (v25_phase2_r2_end.pt): إكمال نصي خام بدون وزن ولا قافية ولا فلاتر.",
    },
    "chat_generation_config": dict(CHAT_GENERATION_CONFIG),
    "benchmarks": {
        "Branched meter+rawi (author-reported saved results)": "100/100 with the lexicon filter and 100/100 without it (raw per-request records in eval/results/branched_results.json; post-hoc independent re-verification passed 200/200 across 68 meter/rawi pairs per mode)",
        "Phase3 SFT val loss (checkpoint metadata)": "2.4977",
        "Chat v2 ep3 val SFT loss (checkpoint metadata)": "2.6254",
    },
    "honest_limits": [
        "نموذج شعر بحثي صغير (127M): الوزن والقافية والتشكيل مضبوطة بالبحث المتفرع والتحقق العروضي، لكن المعنى أحياناً مفكك.",
        "كل بيت معروض موزون ومقفى حسب البحر والروي المختارين ومتحقق منه آلياً، مع منع الإقواء (توحيد حركة الروي) والإيطاء (عدم تكرار كلمة القافية) وهاء الوصل داخل القصيدة؛ جودة المعنى والسبك متفاوتة.",
        "نسخة الشات (v25_chat_v2_ep3.pt) نموذج محادثة صغير قد يخطئ في الحقائق أو يكرر أو يخرج عن الموضوع؛ إعدادات التوليد الثابتة (repetition_penalty=1.12, no_repeat_ngram_size=4) تقلل التكرار ولا تمنعه نهائياً.",
        "نسخة base (v25_phase2_r2_end.pt، قبل Chat SFT) تكمّل النص الخام فقط ولا تتقيد بوزن أو قافية ولا تمر على الفلاتر؛ جودتها أقل من النسخة الشعرية المدرّبة.",
        "قد ينتج النموذج ادعاءات دينية أو تراثية أو تاريخية غير صحيحة؛ لا تعتمد عليها كمرجع أو فتوى أو معلومة موثوقة، وراجع النصوص المقتبسة قبل النشر.",
        "يعمل محلياً بالكامل بلا إنترنت. على CPU توليد قصيدة 4 أبيات قد يأخذ دقائق؛ GPU أسرع بكثير.",
    ],
    "best_uses": [
        "توليد أبيات وقصائد قصيرة موزونة مقفاة مشكّلة باختيار البحر والقافية.",
        "محادثة عربية عامة وأسئلة وأجوبة وشرح وطلبات شعرية بسيطة عبر نسخة الشات.",
        "استكشاف سلوك النموذج الأساسي (base) عبر الإكمال النصي الخام.",
    ],
}


def find_free_port(host: str = "127.0.0.1", preferred: int = 0) -> int:
    if preferred > 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, preferred))
                return preferred
            except OSError:
                pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


class LocalChatServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        engine: ArabicChatEngine,
        paths: AppPaths,
        pick_file_cb: Optional[Callable[[str, str], Optional[str]]] = None,
    ) -> None:
        self.engine = engine
        self.paths = paths
        self.pick_file_cb = pick_file_cb
        self.load_lock = threading.Lock()
        self.loading = False
        super().__init__(server_address, ChatRequestHandler)


_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_BODY_BYTES = 2 * 1024 * 1024
_PATH_REDACT_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:[^'\"<>\r\n:]*\\)?[^\s'\"<>\r\n]+|/(?:home|Users|mnt|mount|var|tmp|etc|opt|srv|root)/[^\s'\"<>\r\n]+)"
)


def _safe_err(exc: Any) -> str:
    msg = str(exc)
    if _is_public_mode():
        msg = _PATH_REDACT_RE.sub("<path>", msg)
    return msg[:300]


class _PayloadTooLargeError(ValueError):
    pass


def _is_public_mode() -> bool:
    return os.environ.get("SAALUK_PUBLIC") == "1"


def _extract_hostname(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else ""
    return h.split(":", 1)[0]


class ChatRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request console logs (safe when frozen with console=False)
        return

    @property
    def srv(self) -> LocalChatServer:
        return self.server  # type: ignore[return-value]

    def _send_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _validate_request_origin(self, require_same_origin: bool = False) -> bool:
        """Prevent DNS rebinding (Host check) and cross-site POST CSRF (Origin / Sec-Fetch-Site)."""
        host_hdr = self.headers.get("Host", "")
        host_name = _extract_hostname(host_hdr)
        public_mode = _is_public_mode()

        if not public_mode and host_name not in _LOCAL_HOSTS:
            self._send_json({"ok": False, "error": "Forbidden host"}, status=HTTPStatus.FORBIDDEN)
            return False

        if require_same_origin:
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if fetch_site == "cross-site":
                self._send_json({"ok": False, "error": "Cross-site request blocked"}, status=HTTPStatus.FORBIDDEN)
                return False

            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                parsed_origin = urlparse(origin)
                origin_host = (parsed_origin.hostname or "").lower()
                if public_mode:
                    if parsed_origin.netloc.lower() != host_hdr.strip().lower():
                        self._send_json({"ok": False, "error": "Cross-origin request blocked"}, status=HTTPStatus.FORBIDDEN)
                        return False
                elif origin_host not in _LOCAL_HOSTS:
                    self._send_json({"ok": False, "error": "Cross-origin request blocked"}, status=HTTPStatus.FORBIDDEN)
                    return False
        return True

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        if length > _MAX_BODY_BYTES:
            raise _PayloadTooLargeError("Request body exceeds maximum size")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def _serve_static(self, rel_path: str) -> None:
        web_dir = self.srv.paths.web_dir.resolve()
        if rel_path in ("", "/"):
            rel_path = "index.html"
        rel_path = rel_path.lstrip("/")
        target = (web_dir / rel_path).resolve()

        # Prevent directory traversal outside web_dir
        try:
            target.relative_to(web_dir)
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        if not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        data = target.read_bytes()
        mime, _ = mimetypes.guess_type(str(target))
        if not mime:
            mime = "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            content_type = f"{mime}; charset=utf-8"
        else:
            content_type = mime

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self._send_security_headers()
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if not self._validate_request_origin(require_same_origin=False):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/status":
            status = self.srv.engine.status()
            status["loading"] = self.srv.loading
            if _is_public_mode():
                # Never leak local host filesystem paths in public deployments
                if isinstance(status.get("model"), dict) and status["model"].get("model_path"):
                    status["model"] = {**status["model"], "model_path": Path(status["model"]["model_path"]).name}
                if isinstance(status.get("base"), dict) and status["base"].get("path"):
                    status["base"] = {**status["base"], "path": Path(status["base"]["path"]).name}
                if isinstance(status.get("chat"), dict) and status["chat"].get("path"):
                    status["chat"] = {**status["chat"], "path": Path(status["chat"]["path"]).name}
                status["detected_paths"] = {}
            else:
                status["detected_paths"] = {
                    "model_path": str(self.srv.paths.model_path) if self.srv.paths.model_path else "",
                    "tokenizer_path": str(self.srv.paths.tokenizer_path) if self.srv.paths.tokenizer_path else "",
                    "base_model_path": str(self.srv.paths.base_model_path) if self.srv.paths.base_model_path else "",
                    "chat_model_path": str(self.srv.paths.chat_model_path) if self.srv.paths.chat_model_path else "",
                    "model_dirs": [str(d) for d in self.srv.paths.model_dirs[:3]],
                }
            status["metadata"] = MODEL_LIMITS_METADATA
            self._send_json(status)
            return

        if path == "/api/health":
            self._send_json({"ok": True})
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        if not self._validate_request_origin(require_same_origin=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/stop":
            self.srv.engine.cancel_generation()
            self._send_json({"ok": True})
            return

        if path in ("/api/pick-file", "/api/load") and _is_public_mode():
            # Public demo deployment: never let visitors pick files or reload weights.
            self._send_json({"ok": False, "supported": False, "error": "disabled in public demo"}, status=HTTPStatus.FORBIDDEN)
            return

        if path == "/api/pick-file":
            try:
                body = self._read_json_body()
                kind = str(body.get("kind", "model"))
                if self.srv.pick_file_cb is None:
                    self._send_json({"supported": False, "path": None})
                    return
                chosen = self.srv.pick_file_cb(kind, str(self.srv.paths.app_root))
                self._send_json({"supported": True, "path": chosen})
            except _PayloadTooLargeError as exc:
                self._send_json({"supported": False, "error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except Exception as exc:
                self._send_json({"supported": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/load":
            try:
                body = self._read_json_body()
            except _PayloadTooLargeError as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            except Exception as exc:
                self._send_json({"ok": False, "error": f"JSON غير صالح: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            model_path = (body.get("model_path") or "").strip()
            tok_path = (body.get("tokenizer_path") or "").strip()
            device = (body.get("device") or "auto").strip()
            dtype = (body.get("dtype") or "auto").strip()

            if not model_path or not tok_path:
                self._send_json(
                    {"ok": False, "error": "يرجى تحديد مسار ملف الأوزان ومسار ملف التوكنايزر."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            with self.srv.load_lock:
                self.srv.loading = True
                try:
                    model_file = Path(model_path).expanduser().resolve()
                    search_dirs = [model_file.parent] + list(self.srv.paths.model_dirs)
                    base_path = self.srv.paths.base_model_path
                    if not (base_path and Path(base_path).is_file()):
                        base_path = discover_base_model_file(search_dirs)
                    chat_path = self.srv.paths.chat_model_path
                    if not (chat_path and Path(chat_path).is_file()):
                        chat_path = discover_chat_model_file(search_dirs)
                    st = self.srv.engine.load(
                        model_path, tok_path, device=device, dtype=dtype,
                        base_model_path=str(base_path) if base_path else None,
                        chat_model_path=str(chat_path) if chat_path else None,
                    )
                    self.srv.paths.model_path = model_file
                    self.srv.paths.tokenizer_path = Path(tok_path).expanduser().resolve()
                    self.srv.paths.base_model_path = base_path
                    self.srv.paths.chat_model_path = chat_path
                    self._send_json({"ok": True, "status": st})
                except Exception as exc:
                    self.srv.engine.last_error = str(exc)
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                finally:
                    self.srv.loading = False
            return

        if path == "/api/chat/stream":
            try:
                body = self._read_json_body()
            except _PayloadTooLargeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            except Exception as exc:
                self._send_json({"error": f"طلب غير صالح: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            message = str(body.get("message", "")).strip()
            if _is_public_mode():
                message = message[:500]

            if not self.srv.engine.is_ready:
                self._send_json(
                    {"error": "الموديل غير محمّل بعد. يرجى اختيار ملف الأوزان والتوكنايزر أولاً."},
                    status=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                return

            history = body.get("history") if isinstance(body.get("history"), list) else None
            if _is_public_mode() and history:
                history = history[-20:]
            cfg = GenerationConfig.from_dict(body.get("config"))

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._send_security_headers()
            self.end_headers()

            try:
                for event in self.srv.engine.stream_generate(message, history=history, cfg=cfg):
                    chunk = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.srv.engine.cancel_generation()
            except Exception as exc:
                try:
                    err_payload = {"type": "error", "message": _safe_err(exc)}
                    chunk = f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except OSError:
                    pass
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
