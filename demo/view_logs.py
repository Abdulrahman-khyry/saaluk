"""Quick viewer for Sa'luk demo usage telemetry (`demo/logs/usage_events.jsonl`).

Usage:
    python demo/view_logs.py                  # Summary + last 30 interactions
    python demo/view_logs.py --all            # Include page visits too
    python demo/view_logs.py --last 100       # Show last 100 events
    python demo/view_logs.py --country QA     # Filter by Cloudflare country code
    python demo/view_logs.py --event chat     # Filter by event (poetry/chat/base/verify/visit)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_LOG = Path(__file__).resolve().parent / "logs" / "usage_events.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect Sa'luk demo usage logs.")
    ap.add_argument("--file", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--last", type=int, default=30)
    ap.add_argument("--all", action="store_true", help="Include 'visit' events (hidden by default)")
    ap.add_argument("--country", type=str, default="", help="Filter by country code (e.g. QA, EG, US)")
    ap.add_argument("--event", type=str, default="", help="Filter by event type (poetry/chat/base/verify/visit)")
    args = ap.parse_args()

    if not args.file.is_file():
        print(f"No log file yet at: {args.file}")
        return

    events = []
    with open(args.file, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                pass

    by_event = Counter(e.get("event", "?") for e in events)
    by_country = Counter(e.get("country") or "local/unknown" for e in events)
    unique_sessions = len({e.get("sid") for e in events if e.get("sid")})
    unique_ips = len({e.get("ip_hash") for e in events if e.get("ip_hash")})

    print("=" * 72)
    print(f"Sa'luk Usage Telemetry | file={args.file}")
    print(f"Total events: {len(events)} | Unique sessions: {unique_sessions} | Unique hashed IPs: {unique_ips}")
    print("By event:   ", dict(by_event))
    print("By country: ", dict(by_country))
    print("=" * 72)

    filtered = []
    for e in events:
        ev = e.get("event", "")
        if not args.all and not args.event and ev == "visit":
            continue
        if args.event and ev != args.event:
            continue
        if args.country and (e.get("country") or "").upper() != args.country.upper():
            continue
        filtered.append(e)

    shown = filtered[-args.last :]
    if not shown:
        print("(No matching interaction events yet. Use --all to include page visits.)")
        return

    for e in shown:
        ts = e.get("ts_local") or e.get("ts_utc")
        ev = e.get("event")
        country = e.get("country") or "-"
        sid = e.get("sid") or "-"
        ip_h = e.get("ip_hash") or "-"
        d = e.get("data") or {}
        print(f"\n[{ts}] [{ev.upper()}] country={country} | sid={sid} | ip={ip_h} | host={e.get('host', '-')}")
        if ev == "poetry":
            print(f"  Request: meter={d.get('meter')} | rawi={d.get('rawi')} | bayts={d.get('requested_bayts')} | temp={d.get('temperature')} | seed={d.get('seed')}")
            print(f"  Result:  ok={d.get('success')} | generated={d.get('generated_bayts')} | elapsed={d.get('elapsed_s')}s")
            if d.get("output"):
                print("  Output:\n    " + str(d["output"]).replace("\n", "\n    "))
        elif ev == "chat":
            print(f"  Prompt:  {d.get('prompt')}")
            print(f"  Reply ({d.get('elapsed_s')}s): {d.get('output')}")
        elif ev == "base":
            print(f"  Prompt (n={d.get('max_new_tokens')}): {d.get('prompt')}")
            print(f"  Output ({d.get('elapsed_s')}s): {d.get('output')}")
        elif ev == "verify":
            print(f"  Sadr:    {d.get('sadr')}")
            print(f"  Ajuz:    {d.get('ajuz')}")
            print(f"  Result:  valid={d.get('valid')} | detected={d.get('detected_meter')} | target={d.get('target_meter')} | rawi={d.get('rawi')} ({d.get('rawi_haraka')}) | {d.get('elapsed_ms')}ms")
        else:
            print(f"  UA: {e.get('ua', '')} | Referer: {e.get('referer', '')}")


if __name__ == "__main__":
    main()
