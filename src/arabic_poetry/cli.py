"""Command-line interface for Sa'luk v2.5.

Examples::

    # prosodic verification (no model needed)
    python -m arabic_poetry verify \\
        --sadr "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ" \\
        --ajuz "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ" --meter tawil

    # single-shot sampling (raw model prior)
    python -m arabic_poetry generate --model /path/to/model --meter tawil --rawi م --mode raw

    # verified branched bayt (rejection sampling + verifier + logprob rerank; no bundled lexicon)
    python -m arabic_poetry generate --model /path/to/model --meter kamil --rawi م --mode branched --seed 23

    # multi-bayt poem (hard default iqwaa + itaa + ha-wasl filters)
    python -m arabic_poetry generate --model /path/to/model --meter basit --rawi ب --mode poem --num-bayts 4 --seed 7

    # reproduce the 100-request branched benchmark (no lexicon by default)
    python -m arabic_poetry benchmark --model /path/to/model --n-prompts 100 --seed 23 --out benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__


def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def _result_to_dict(res) -> dict:
    return {
        "valid": res.valid,
        "detected_meter": res.detected_meter,
        "detected_meter_ar": res.detected_meter_ar,
        "all_matched_meters": res.all_matched_meters,
        "rawi": res.rawi,
        "rawi_haraka": res.rawi_haraka,
        "ridf": res.ridf,
        "min_edit_distance": res.min_edit_distance,
        "sadr_weights": res.sadr_weights,
        "ajuz_weights": res.ajuz_weights,
        "sadr_tafail": res.sadr_tafail,
        "ajuz_tafail": res.ajuz_tafail,
        "notes": res.notes,
    }


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------

def cmd_verify(args: argparse.Namespace) -> int:
    from .verifier import ArudVerifier, _rawi_matches

    verifier = ArudVerifier()
    res = verifier.evaluate_bayt(args.sadr, args.ajuz, target_meter=args.meter)
    rawi_ok = _rawi_matches(res.rawi, args.rawi)
    ok = bool(res.valid) and rawi_ok

    if args.json:
        payload = _result_to_dict(res)
        payload["target_meter"] = args.meter
        payload["target_rawi"] = args.rawi
        payload["rawi_matches"] = rawi_ok
        payload["accepted"] = ok
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    print(f"البحر المكتشف: {res.detected_meter_ar or '—'} ({res.detected_meter or '—'})")
    if args.meter:
        print(f"البحر المطلوب: {args.meter} → {'مطابق ✓' if res.valid else 'غير مطابق ✗'}")
    print(f"التفعيلات (الصدر): {' | '.join(res.sadr_tafail) or '—'}")
    print(f"التفعيلات (العجز): {' | '.join(res.ajuz_tafail) or '—'}")
    rawi_line = f"الروي: {res.rawi or '—'}"
    if res.rawi_haraka:
        rawi_line += f"  (حركة الروي: {res.rawi_haraka})"
    if res.ridf:
        rawi_line += f"  (الردف: {res.ridf})"
    if args.rawi:
        rawi_line += f"  [المطلوب: {args.rawi} → {'مطابق ✓' if rawi_ok else 'غير مطابق ✗'}]"
    print(rawi_line)
    print(f"مسافة التعديل الدنيا: {res.min_edit_distance}")
    if res.notes:
        print("ملاحظات: " + "؛ ".join(res.notes))
    print("النتيجة: " + ("مقبول ✓" if ok else "مرفوض ✗"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# generate / benchmark
# ---------------------------------------------------------------------------

def _add_model_and_protocol_args(parser: argparse.ArgumentParser, include_mode: bool = True) -> None:
    parser.add_argument("--model", required=True, help="Local Hugging Face model folder or Hub repo id")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda / cuda:0")
    parser.add_argument("--dtype", default="auto", help="auto / fp32 / bf16 / fp16")
    parser.add_argument("--batch-size", type=int, default=32, help="Samples sampled per batch (default 32)")
    parser.add_argument("--max-sadr-loops", type=int, default=4, help="Sadr batches per bayt (default 4)")
    parser.add_argument("--max-good-sadrs", type=int, default=4, help="Valid sadrs collected before branching (default 4)")
    parser.add_argument("--max-ajuz-loops", type=int, default=2, help="Ajuz batches per good sadr (default 2)")
    parser.add_argument("--max-candidates", type=int, default=6, help="Valid bayt candidates kept for reranking (default 6)")
    parser.add_argument(
        "--max-new-tokens", type=int, default=None,
        help="Max new tokens (branched/poem: per hemistich, default 24; raw: total, default 34*num_bayts+8)",
    )
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--use-lexicon", action="store_true",
        help="Enable the optional external lexicon filter (default: off; no lexicon is bundled)",
    )
    parser.add_argument(
        "--lexicon-path", default=None,
        help="Path to an external UTF-8 word list (default: ARABIC_LEXICON_PATH); requires --use-lexicon",
    )
    parser.add_argument("--no-lexicon", action="store_true", help=argparse.SUPPRESS)
    if include_mode:
        parser.add_argument("--meter", default="tawil", help="Meter key (default tawil)")
        parser.add_argument("--rawi", default="م", help="Rawi letter (default م)")


def _use_lexicon(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "use_lexicon", False)) and not bool(getattr(args, "no_lexicon", False))


def _load_cli_lexicon(args: argparse.Namespace):
    from .lexicon import Lexicon

    if not _use_lexicon(args):
        return None
    return Lexicon.load(args.lexicon_path)


def _branched_config_from_args(args):
    from .generation import BranchedConfig

    return BranchedConfig(
        batch_size=args.batch_size,
        max_sadr_loops=args.max_sadr_loops,
        max_good_sadrs=args.max_good_sadrs,
        max_ajuz_loops=args.max_ajuz_loops,
        max_candidates=args.max_candidates,
        max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else 24,
        temperature=args.temperature,
        top_p=args.top_p,
        use_lexicon=_use_lexicon(args),
    )


def cmd_generate(args: argparse.Namespace) -> int:
    from .generation import (
        METERS,
        RAWIS,
        build_prompt,
        format_bayt,
        generate_branched_bayt,
        generate_poem,
        generate_raw,
        load_model_and_tokenizer,
    )
    from .verifier import ArudVerifier

    if args.meter not in METERS:
        print(f"Unknown meter {args.meter!r}. Supported: {', '.join(METERS)}", file=sys.stderr)
        return 2
    if args.rawi not in RAWIS:
        print(f"Unsupported rawi {args.rawi!r}. Supported: {', '.join(RAWIS)}", file=sys.stderr)
        return 2

    if args.mode == "raw":
        verifier = lexicon = config = None
    else:
        try:
            lexicon = _load_cli_lexicon(args)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Lexicon error: {exc}", file=sys.stderr)
            return 2
        verifier = ArudVerifier()
        config = _branched_config_from_args(args)

    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    out: dict = {"meter": args.meter, "rawi": args.rawi, "mode": args.mode, "prompt": build_prompt(args.meter, args.rawi)}

    if args.mode == "raw":
        results = generate_raw(
            model, tokenizer, meter=args.meter, rawi=args.rawi,
            num_bayts=args.num_bayts, num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p, seed=args.seed,
        )
        out["samples"] = results
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            for i, r in enumerate(results, 1):
                print(f"--- عينة {i} ({r['completion_tokens']} توكن) ---")
                print(r["raw_text"] or "(فراغ)")
        return 0

    if args.mode == "branched":
        res = generate_branched_bayt(
            model, tokenizer, meter=args.meter, rawi=args.rawi,
            verifier=verifier, lexicon=lexicon, config=config, seed=args.seed,
        )
        out.update(res.to_dict())
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            if res.found:
                print("البيت المختار (صدر / عجز):")
                print(format_bayt(res.found))
                print(f"\nالمحاولات: صدر {res.sadr_tries}، عجز {res.ajuz_tries}، صدور صالحة {res.good_sadrs}، مرشحات {len(res.candidates)}، الزمن {res.elapsed_sec}ث")
            else:
                print("لم يُعثر على بيت مستوفٍ للشروط في حدود هذه المحاولات.")
                print(f"المحاولات: صدر {res.sadr_tries}، عجز {res.ajuz_tries}، صدور صالحة {res.good_sadrs}، الزمن {res.elapsed_sec}ث")
        return 0 if res.found else 1

    poem = generate_poem(
        model, tokenizer, meter=args.meter, rawi=args.rawi, num_bayts=args.num_bayts,
        verifier=verifier, lexicon=lexicon, config=config, seed=args.seed, strict_rhyme=args.strict_rhyme,
    )
    out.update(poem)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        if not poem["bayts"]:
            print("لم يُعثر على أبيات مستوفية للشروط.")
        for i, bayt in enumerate(poem["bayts"], 1):
            print(f"--- البيت {i} ---")
            print(format_bayt(bayt))
            print()
        print(f"اكتملت القصيدة: {'نعم' if poem['complete'] else 'لا'} ({len(poem['bayts'])}/{args.num_bayts})")
        for i, step in enumerate(poem["steps"], 1):
            print(f"  خطوة {i}: found={bool(step['found'])} sadr_tries={step['sadr_tries']} ajuz_tries={step['ajuz_tries']} candidates={len(step['candidates'])} time={step['elapsed_sec']}s")
    return 0 if poem["bayts"] else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .generation import load_model_and_tokenizer, run_branched_benchmark
    from .verifier import ArudVerifier

    try:
        lexicon = _load_cli_lexicon(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Lexicon error: {exc}", file=sys.stderr)
        return 2
    use_lexicon = _use_lexicon(args)
    model, tokenizer = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    verifier = ArudVerifier()
    config = _branched_config_from_args(args)

    def progress(i: int, n: int, ok: int) -> None:
        print(f"[{i}/{n}] success={ok} ({100.0 * ok / i:.1f}%)", flush=True)

    payload = run_branched_benchmark(
        model, tokenizer, n_prompts=args.n_prompts, seed=args.seed, config=config,
        use_lexicon=use_lexicon, verifier=verifier, lexicon=lexicon, progress=progress,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {out_path}")
    return 0


# ---------------------------------------------------------------------------
# info
# ---------------------------------------------------------------------------

def cmd_info(args: argparse.Namespace) -> int:
    from .generation import METERS, RAWIS
    from .lexicon import default_lexicon_path
    from .verifier import ArudVerifier

    v = ArudVerifier()
    meters = sorted({info[0] for info in v._grammar.values()}) if hasattr(v, "_grammar") else []
    lex_path = default_lexicon_path()
    print(f"arabic-poetry v{__version__}")
    print(f"generation meters ({len(METERS)}): {', '.join(METERS)}")
    print(f"generation rawis ({len(RAWIS)}): {' '.join(RAWIS)}")
    print(f"verifier meters ({len(meters)}): {', '.join(v._grammar.keys())}")
    print("lexicon: not bundled (optional external word list)")
    if lex_path is not None:
        print(f"ARABIC_LEXICON_PATH: {lex_path} (exists={lex_path.is_file()})")
    else:
        print("ARABIC_LEXICON_PATH: unset (enable with --use-lexicon and an external UTF-8 word list)")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import run_stdio_server

    return run_stdio_server()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m arabic_poetry",
        description="Sa'luk v2.5 — prosodic verifier, generation and benchmark CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--version", action="version", version=f"arabic-poetry {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Check meter/rawi of a bayt with the independent prosodic verifier")
    p_verify.add_argument("--sadr", required=True, help="First hemistich (fully vocalized)")
    p_verify.add_argument("--ajuz", required=True, help="Second hemistich (fully vocalized)")
    p_verify.add_argument("--meter", default=None, help="Expected meter key (e.g. tawil); if omitted any meter is accepted")
    p_verify.add_argument("--rawi", default=None, help="Expected rawi letter; if omitted not checked")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON")
    p_verify.set_defaults(func=cmd_verify)

    p_gen = sub.add_parser("generate", help="Generate poetry (raw single-shot, verified branched bayt, or poem)")
    _add_model_and_protocol_args(p_gen)
    p_gen.add_argument("--mode", choices=["raw", "branched", "poem"], default="branched")
    p_gen.add_argument("--num-bayts", type=int, default=4, help="Bayts requested (poem mode) or parsed (raw mode)")
    p_gen.add_argument("--num-samples", type=int, default=1, help="Samples (raw mode)")
    p_gen.add_argument("--seed", type=int, default=None)
    rhyme_group = p_gen.add_mutually_exclusive_group()
    rhyme_group.add_argument(
        "--strict-rhyme", dest="strict_rhyme", action="store_true",
        help="Poem mode: hard-reject rawi vowel/majra shift (default)",
    )
    rhyme_group.add_argument(
        "--no-strict-rhyme", dest="strict_rhyme", action="store_false",
        help="Legacy poem opt-out: penalize rawi vowel shift during reranking instead of rejecting it",
    )
    p_gen.add_argument("--json", action="store_true", help="Emit JSON")
    p_gen.set_defaults(func=cmd_generate, strict_rhyme=True)

    p_bench = sub.add_parser("benchmark", help="Run the 100-request branched benchmark (random meter/rawi combos from seed)")
    _add_model_and_protocol_args(p_bench, include_mode=False)
    p_bench.add_argument("--n-prompts", type=int, default=100)
    p_bench.add_argument("--seed", type=int, default=23)
    p_bench.add_argument("--out", default=None, help="Write full per-request JSON results to this path")
    p_bench.set_defaults(func=cmd_benchmark)

    p_info = sub.add_parser("info", help="Show supported meters, rawis and lexicon status")
    p_info.set_defaults(func=cmd_info)

    p_mcp = sub.add_parser("mcp", help="Run the zero-dependency Al-Khalil v3 + Nahw/Sarf MCP server over stdio")
    p_mcp.set_defaults(func=cmd_mcp)

    return ap


def main(argv: list[str] | None = None) -> int:
    _force_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
