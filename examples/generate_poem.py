#!/usr/bin/env python3
"""Generate a short verified poem with the branched protocol.

Default poem guards are hard rejections: no iqwaa (rawi vowel/majra must
match the first accepted bayt), no itaa (no repeated rhyme word) and stable
ha-wasl. No lexicon is bundled or used unless you opt in with ``--use-lexicon``
plus ``--lexicon-path`` or ``ARABIC_LEXICON_PATH``.

Usage:
    python examples/generate_poem.py --model models/saaluk --meter basit --rawi ب --num-bayts 4 --seed 7

Tip: on CPU pass ``--batch-size 16 --dtype auto`` (fp32) for the app runtime preset
(6/3 loops); use ``--batch-size 32`` on CUDA. ``BranchedConfig()`` defaults stay at the
reported protocol (4/2 loops, batch 32).
"""

from __future__ import annotations

import argparse
import sys
import time


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Local model folder or HF repo id")
    ap.add_argument("--meter", default="basit")
    ap.add_argument("--rawi", default="ب")
    ap.add_argument("--num-bayts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--use-lexicon", action="store_true", help="Enable optional external lexicon filter")
    ap.add_argument("--lexicon-path", default=None, help="External UTF-8 word list (default: ARABIC_LEXICON_PATH)")
    ap.add_argument("--no-strict-rhyme", action="store_true", help="Legacy opt-out: allow iqwaa with rerank penalty")
    args = ap.parse_args()

    from arabic_poetry.generation import BranchedConfig, format_bayt, generate_poem, load_model_and_tokenizer
    from arabic_poetry.lexicon import Lexicon
    from arabic_poetry.verifier import ArudVerifier

    lexicon = Lexicon.load(args.lexicon_path) if args.use_lexicon else None
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    config = BranchedConfig(batch_size=args.batch_size, use_lexicon=args.use_lexicon)
    verifier = ArudVerifier()

    t0 = time.time()
    poem = generate_poem(
        model, tokenizer, meter=args.meter, rawi=args.rawi, num_bayts=args.num_bayts,
        verifier=verifier, lexicon=lexicon, config=config, seed=args.seed,
        strict_rhyme=not args.no_strict_rhyme,
    )
    print(f"البحر: {args.meter} | الروي: {args.rawi} | مكتملة: {poem['complete']} ({len(poem['bayts'])}/{args.num_bayts}) | {time.time() - t0:.1f}ث\n")
    for i, bayt in enumerate(poem["bayts"], 1):
        sadr, ajuz = bayt.split("  ", 1)
        chk = verifier.evaluate_bayt(sadr, ajuz, target_meter=args.meter)
        print(f"--- البيت {i} (تحقق: valid={chk.valid}, meter={chk.detected_meter}, rawi={chk.rawi}, haraka={chk.rawi_haraka}) ---")
        print(format_bayt(bayt))
        print()
    return 0 if poem["bayts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
