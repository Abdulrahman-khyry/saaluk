#!/usr/bin/env python3
"""
Sa'luk v2.5 Local Desktop Application (v25_phase3_ep2.pt + chat + base).

Launches a local HTTP+SSE backend bound strictly to 127.0.0.1 and opens a native
Windows desktop window via pywebview (Edge WebView2) with automatic fallback to
the user's default web browser if pywebview is unavailable or --browser is set.
Three optional checkpoints live side by side in model/:
  * v25_phase3_ep2.pt     poetry SFT (default mode)
  * v25_chat_v2_ep3.pt    chat SFT (lazy-loaded, fixed decoding config)
  * v25_phase2_r2_end.pt  pre-chat-SFT base for raw continuation (lazy-loaded)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Optional


def _configure_safe_stdio() -> None:
    """Prevent crashes in PyInstaller --windowed builds where stdout/stderr can be None."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _log(msg: str) -> None:
    try:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(Path(__file__).resolve().parent / "app.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _make_desktop_file_picker(window_holder: dict):
    """Native file dialog via pywebview (if active) or tkinter fallback."""

    def pick_file(kind: str, initial_dir: str) -> Optional[str]:
        win = window_holder.get("window")
        if win is not None:
            try:
                import webview

                if kind == "tokenizer":
                    file_types = ("Tokenizer JSON (*.json)", "All files (*.*)")
                else:
                    file_types = ("PyTorch / Safetensors (*.pt;*.pth;*.safetensors)", "All files (*.*)")
                res = win.create_file_dialog(
                    webview.OPEN_DIALOG,
                    directory=initial_dir,
                    allow_multiple=False,
                    file_types=file_types,
                )
                if res and len(res) > 0:
                    return str(res[0])
                return None
            except Exception:
                pass

        # Fallback to tkinter dialog if available
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            if kind == "tokenizer":
                ft = [("Tokenizer JSON", "*.json"), ("All files", "*.*")]
                title = "اختر ملف التوكنايزر (tokenizer-shair-hybrid-36k.json)"
            else:
                ft = [("Model weights", "*.pt *.pth *.safetensors"), ("All files", "*.*")]
                title = "اختر ملف أوزان الموديل (v25_phase3_ep2.pt)"
            path = filedialog.askopenfilename(initialdir=initial_dir, title=title, filetypes=ft)
            root.destroy()
            return path or None
        except Exception:
            return None

    return pick_file


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="صعلوك 127M — شعر ومحادثة عربية محلية، واجهة RTL (v2.5: شعر · شات · base)"
    )
    ap.add_argument("--model", default=None, help="مسار ملف أوزان نسخة الشعر (v25_phase3_ep2.pt)")
    ap.add_argument("--base-model", default=None, help="مسار ملف أوزان نسخة base (v25_phase2_r2_end.pt) — اختياري")
    ap.add_argument("--chat-model", default=None, help="مسار ملف أوزان نسخة الشات (v25_chat_v2_ep3.pt) — اختياري")
    ap.add_argument("--tokenizer", default=None, help="مسار ملف التوكنايزر (tokenizer-shair-hybrid-36k.json)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="جهاز التشغيل")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32", "fp16"], help="دقة الحساب")
    ap.add_argument("--host", default="127.0.0.1", help="عنوان الاستماع المحلي (الافتراضي 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="المنفذ المحلي (0 = اختيار منفذ حر تلقائياً)")
    ap.add_argument("--browser", action="store_true", default=True, help="فتح الواجهة في المتصفح الافتراضي بدل نافذة سطح المكتب")
    ap.add_argument("--no-open", action="store_true", help="تشغيل الخادم فقط دون فتح نافذة أو متصفح")
    ap.add_argument("--no-gpu-relaunch", action="store_true", help="تعطيل التحويل التلقائي إلى بيئة GPU المدمجة gpu_runtime")
    return ap.parse_args()


def _sanitize_sys_path() -> None:
    """Keep the app dir *after* stdlib/site-packages so packaged .pyd files never shadow the host interpreter's."""
    app_dir = Path(__file__).resolve().parent
    cleaned = []
    for entry in list(sys.path):
        try:
            resolved = Path(entry or os.getcwd()).resolve()
        except OSError:
            cleaned.append(entry)
            continue
        if resolved == app_dir:
            continue
        cleaned.append(entry)
    cleaned.append(str(app_dir))
    sys.path[:] = cleaned


def _relaunch_with_gpu_runtime() -> bool:
    """
    The bundled embedded interpreter (pythonw.exe + Lib\\site-packages\\torch) is CPU-only.
    When a CUDA-enabled runtime exists in gpu_runtime\\python\\pythonw.exe, hand the launch
    over to it once (before torch is imported) so the model loads on the GPU.
    Falls back silently to the current interpreter when no GPU runtime is present.
    """
    if os.environ.get("ARABIC_POETRY_GPU_CHILD") == "1":
        return False
    if os.environ.get("ARABIC_POETRY_NO_GPU") == "1":
        return False
    if getattr(sys, "frozen", False):
        return False

    app_dir = Path(__file__).resolve().parent
    candidates = []
    override = os.environ.get("ARABIC_POETRY_GPU_PYTHON", "").strip().strip('"')
    if override:
        candidates.append(Path(override))
    candidates += [
        app_dir / "gpu_runtime" / "python" / "pythonw.exe",
        app_dir / "gpu_runtime" / "python" / "python.exe",
        app_dir / "gpu_runtime" / "pythonw.exe",
    ]
    target = None
    for cand in candidates:
        if cand.is_file():
            target = cand
            break
    if target is None:
        return False
    try:
        if target.resolve() == Path(sys.executable).resolve():
            return False
    except OSError:
        pass

    env = os.environ.copy()
    env["ARABIC_POETRY_GPU_CHILD"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONSAFEPATH"] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    argv = [str(target), str(Path(__file__).resolve()), *sys.argv[1:]]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(app_dir),
            env=env,
            close_fds=True,
            creationflags=creationflags,
        )
        _log(f"[GPU] Handing off to CUDA runtime: {target} (pid {proc.pid})")
        return True
    except Exception as exc:
        _log(f"[GPU] CUDA runtime handoff failed ({exc}); trying current interpreter.")
        return False


def main() -> int:
    _configure_safe_stdio()
    args = parse_args()

    if (
        not args.no_gpu_relaunch
        and args.device != "cpu"
        and _relaunch_with_gpu_runtime()
    ):
        # The GPU runtime child process now owns the app (server, autoload, browser).
        return 0

    _sanitize_sys_path()
    from core.inference import ArabicChatEngine
    from core.paths import resolve_app_paths
    from server import LocalChatServer, find_free_port

    import torch
    _log(
        f"[APP] Python {sys.version.split()[0]} ({sys.executable}) · "
        f"torch {torch.__version__} · cuda_available={bool(torch.cuda.is_available())}"
    )

    paths = resolve_app_paths(
        model_override=args.model,
        tokenizer_override=args.tokenizer,
        base_model_override=args.base_model,
        chat_model_override=args.chat_model,
    )
    if paths.base_model_path and paths.base_model_path.is_file():
        _log(f"[APP] Base (pre-SFT) model: {paths.base_model_path}")
    else:
        _log("[APP] Base (pre-SFT) model: not found (v25_phase2_r2_end.pt in model/)")
    if paths.chat_model_path and paths.chat_model_path.is_file():
        _log(f"[APP] Chat model: {paths.chat_model_path}")
    else:
        _log("[APP] Chat model: not found (v25_chat_v2_ep3.pt in model/)")
    if not paths.web_dir.is_dir():
        _log(f"[ERROR] مجلد الواجهة غير موجود: {paths.web_dir}")
        return 2

    engine = ArabicChatEngine()
    window_holder: dict = {"window": None}

    port = find_free_port(args.host, preferred=args.port)
    url = f"http://{args.host}:{port}/"

    server = LocalChatServer(
        (args.host, port),
        engine=engine,
        paths=paths,
        pick_file_cb=_make_desktop_file_picker(window_holder),
    )

    # Start HTTP server immediately so UI opens fast while model loads in background
    server_thread = threading.Thread(target=server.serve_forever, daemon=True, name="local-http")
    server_thread.start()
    _log(f"[APP] Local server listening on {url}")

    def _autoload_worker() -> None:
        if paths.model_path and paths.model_path.is_file() and paths.tokenizer_path and paths.tokenizer_path.is_file():
            with server.load_lock:
                server.loading = True
                try:
                    _log(f"[LOAD] Loading model: {paths.model_path}")
                    _log(f"[LOAD] Loading tokenizer: {paths.tokenizer_path}")
                    st = engine.load(
                        paths.model_path,
                        paths.tokenizer_path,
                        device=args.device,
                        dtype=args.dtype,
                        base_model_path=str(paths.base_model_path) if paths.base_model_path else None,
                        chat_model_path=str(paths.chat_model_path) if paths.chat_model_path else None,
                    )
                    m = st.get("model") or {}
                    _log(
                        f"[READY] Loaded {m.get('total_params', 0):,} params "
                        f"({m.get('source_dtype')} -> {m.get('runtime_dtype')} on {m.get('device')}) "
                        f"in {m.get('load_seconds')}s"
                    )
                    base_st = st.get("base") or {}
                    chat_st = st.get("chat") or {}
                    _log(f"[READY] Base (pre-SFT) weights: {'available' if base_st.get('available') else 'not found'}")
                    _log(f"[READY] Chat weights: {'available' if chat_st.get('available') else 'not found'}")
                except Exception as exc:
                    engine.last_error = str(exc)
                    _log(f"[LOAD ERROR] {exc}")
                finally:
                    server.loading = False
        else:
            missing = []
            if not (paths.model_path and paths.model_path.is_file()):
                missing.append("ملف الأوزان (v25_phase3_ep2.pt)")
            if not (paths.tokenizer_path and paths.tokenizer_path.is_file()):
                missing.append("ملف التوكنايزر (tokenizer-shair-hybrid-36k.json)")
            engine.last_error = (
                "لم يتم العثور تلقائياً على: "
                + " و ".join(missing)
                + ". ضعهما داخل مجلد model/ أو اخترهما من إعدادات الموديل."
            )
            _log(f"[WARN] {engine.last_error}")

    threading.Thread(target=_autoload_worker, daemon=True, name="model-autoload").start()

    # Try native desktop window via pywebview unless --browser or --no-open is specified
    if not args.browser and not args.no_open:
        try:
            import webview

            win = webview.create_window(
                title="صعلوك 127M — v2.5 (شعر · شات · base)",
                url=url,
                width=1180,
                height=800,
                min_size=(860, 600),
                background_color="#0b1220",
                text_select=True,
            )
            window_holder["window"] = win
            _log("[UI] Starting native desktop window (pywebview)...")
            webview.start(debug=False)
            _log("[APP] Desktop window closed; shutting down server.")
            server.shutdown()
            server.server_close()
            return 0
        except Exception as exc:
            _log(f"[UI] pywebview unavailable ({exc}); falling back to default web browser.")

    if not args.no_open:
        try:
            webbrowser.open(url)
            _log(f"[UI] Opened {url} in default browser. Press Ctrl+C to stop.")
        except Exception as exc:
            _log(f"[UI] browser open failed: {exc}")

    stop_event = threading.Event()

    def _handle_sig(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        engine.cancel_generation()
        server.shutdown()
        server.server_close()
        _log("[APP] Shutdown complete.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback
        try:
            with open(Path(__file__).resolve().parent / "app.log", "a", encoding="utf-8") as f:
                f.write(traceback.format_exc() + "\n")
        except Exception:
            pass
        raise
