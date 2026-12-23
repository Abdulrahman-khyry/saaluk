#!/usr/bin/env python3
"""Verify a classical bayt with the independent prosodic verifier (no model required).

Usage:
    python examples/verify_bayt.py
"""

from __future__ import annotations

import sys

from arabic_poetry.verifier import ArudVerifier

BAYT = (
    "وَلَقَدْ ذَكَرْتُكِ وَالرِّمَاحُ نَوَاهِلٌ",
    "مِنِّي وَبِيضُ الْهِنْدِ تَقْطُرُ مِنْ دَمِي",
)
METER = "kamil"
RAWI = "م"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    verifier = ArudVerifier()
    res = verifier.evaluate_bayt(*BAYT, target_meter=METER)
    print("الصدر:", BAYT[0])
    print("العجز:", BAYT[1])
    print(f"البحر: {res.detected_meter_ar} ({res.detected_meter}) | مطابق للمطلوب ({METER}): {res.valid}")
    print("تفعيلات الصدر:", " | ".join(res.sadr_tafail))
    print("تفعيلات العجز:", " | ".join(res.ajuz_tafail))
    print(f"الروي: {res.rawi} (المطلوب {RAWI}: {res.rawi == RAWI}) | حركة الروي: {res.rawi_haraka}")
    return 0 if (res.valid and res.rawi == RAWI) else 1


if __name__ == "__main__":
    raise SystemExit(main())
