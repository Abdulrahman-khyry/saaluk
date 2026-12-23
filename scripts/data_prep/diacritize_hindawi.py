#!/usr/bin/env python3
"""Diacritize Hindawi literary prose (Bayanat-Labs) with tashkeel-nano-1p1m.
Output: jsonl.gz shards on Drive one-billion-mix/diacritized_hindawi/.
Resumable: existing shard files are skipped by index."""
import os
import argparse, gzip, json, random, re, sys, time, unicodedata
from pathlib import Path

CATS = {"history","literature","biographies","novels","literary.criticism",
        "travel.literature","philosophy","detective.fiction","children.stories",
        "plays","science.fiction","social.sciences","politics","arts"}
DIAC = re.compile(r"[\u064b-\u065f\u0670\u06e5\u06e6]")

def log(*a): print(time.strftime("[%H:%M:%S]"), *a, flush=True)

def pieces(text, limit=220):
    out, cur = [], ""
    for word in text.split(" "):
        if len(cur) + len(word) + 1 > limit and cur:
            out.append(cur); cur = word
        else:
            cur = (cur + " " + word) if cur else word
    if cur: out.append(cur)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-base", default=os.environ.get("ARABIC_MODEL_WORKDIR", "work_dir/arabic-model-pro"))
    ap.add_argument("--target-words", type=int, default=30_000_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--test-words", type=int, default=0)
    args = ap.parse_args()
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download
    import pyarrow.parquet as pq

    snap = Path(snapshot_download("ahmadsy/tashkeel-nano-1p1m",
                    allow_patterns=["*.safetensors","*.json","*.py"]))
    sys.path.insert(0, str(snap))
    from tashkeel_nano import TashkeelNano
    from tashkeel_nano.tokenizer import encode
    from tashkeel_nano.labels import marks_for_label
    from tashkeel_nano.passthrough import is_arabic_base
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nano = TashkeelNano.from_pretrained("ahmadsy/tashkeel-nano-1p1m", device=device)
    model = nano.model
    log("device", device, "torch", torch.__version__,
        torch.cuda.get_device_name(0) if device == "cuda" else "")

    def diacritize_texts(texts):
        # texts: list[str] docs -> list[str] diacritized, batched 220-char pieces
        all_pieces, owner = [], []
        for i, t in enumerate(texts):
            bare = DIAC.sub("", unicodedata.normalize("NFC", t))
            for pc in pieces(bare):
                all_pieces.append(pc); owner.append(i)
        rendered = [""] * len(all_pieces)
        with torch.no_grad():
            for s in range(0, len(all_pieces), args.batch):
                chunk = all_pieces[s:s+args.batch]
                encoded = [encode(c) for c in chunk]
                maxlen = max(len(e) for e in encoded)
                ids = torch.zeros(len(chunk), maxlen, dtype=torch.long)
                for r, e in enumerate(encoded): ids[r, :len(e)] = torch.tensor(e)
                logits = model(ids.to(device))["logits"]
                pred = logits.argmax(-1).cpu().tolist()
                for r, pc in enumerate(chunk):
                    out = []
                    for wi, ch in enumerate(pc):
                        out.append(ch)
                        if is_arabic_base(ch):
                            out.append(marks_for_label(pred[r][wi]))
                    rendered[s+r] = unicodedata.normalize("NFC", "".join(out))
        docs = [""] * len(texts)
        for pc, i in zip(rendered, owner):
            docs[i] = (docs[i] + " " + pc) if docs[i] else pc
        return docs

    # Download Hindawi chapters
    files = []
    for name in ["data/chapters/part-00000.parquet", "data/chapters/part-00001.parquet"]:
        files.append(hf_hub_download("Bayanat-Labs/open-arabic-books", name, repo_type="dataset"))
    meta_file = hf_hub_download("Bayanat-Labs/open-arabic-books",
                                 "data/metadata/part-00000.parquet", repo_type="dataset")
    book_cat = {}
    pf = pq.ParquetFile(meta_file)
    for batch in pf.iter_batches(batch_size=1024, columns=["book_id","category_main","categories","title"]):
        for row in batch.to_pylist():
            book_cat[row["book_id"]] = row
    chapters = []
    for f in files:
        pf = pq.ParquetFile(f)
        cols = [c for c in pf.schema_arrow.names]
        want = [c for c in ["book_id","title","category_main","categories","section_type","text_raw","n_words"] if c in cols]
        for batch in pf.iter_batches(batch_size=512, columns=want):
            for row in batch.to_pylist():
                meta = book_cat.get(row.get("book_id"), {})
                row["category_main"] = meta.get("category_main") or ""
                row["title"] = row.get("title") or meta.get("title") or ""
                cat = row["category_main"]
                cats = meta.get("categories") or []
                if isinstance(cats, str):
                    cats = [c.strip(" '[]") for c in cats.split(",")]
                if cat not in CATS and not (set(cats) & CATS):
                    continue
                if row.get("section_type") in {"caption","references","glossary"}:
                    continue
                txt = row.get("text_raw") or ""
                if len(txt.split()) < 100:
                    continue
                chapters.append(row)
    random.Random(42).shuffle(chapters)
    log("chapters selected", len(chapters),
        "words", sum(len((c.get('text_raw') or '').split()) for c in chapters))

    out_dir = Path(args.drive_base) / "one-billion-mix" / "diacritized_hindawi"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = args.test_words or args.target_words
    words_done, shard_idx, docs_buf, shard_words = 0, 0, [], 0
    t0 = time.time()
    # resume: count existing shards words from filenames manifest if present
    existing = sorted(out_dir.glob("hindawi_*.jsonl.gz"))
    if existing and not args.test_words:
        log("existing shards", len(existing), "- resuming after them; "
            "chapter order is deterministic, skipping by word count in manifest")
        man = out_dir / "progress.json"
        if man.exists():
            prog = json.loads(man.read_text())
            words_done = prog["words"]; shard_idx = prog["shards"]
            log("resume words", words_done, "shards", shard_idx)
    skip_words = words_done
    for ch in chapters:
        if words_done >= target: break
        txt = re.sub(r"\s+", " ", ch.get("text_raw") or "").strip()
        words = txt.split()
        if skip_words > 0:
            skip_words -= len(words)
            continue
        # split chapter into ~400-word docs
        for s in range(0, len(words), 400):
            doc_words = words[s:s+400]
            if len(doc_words) < 50: continue
            docs_buf.append((" ".join(doc_words), ch))
            shard_words += len(doc_words)
            words_done += len(doc_words)
            if shard_words >= 1_000_000 or words_done >= target:
                texts = [d[0] for d in docs_buf]
                diac = diacritize_texts(texts)
                shard_path = out_dir / f"hindawi_{shard_idx:03d}.jsonl.gz"
                with gzip.open(shard_path, "wt", encoding="utf-8", compresslevel=5) as f:
                    for (raw, meta), dtext in zip(docs_buf, diac):
                        f.write(json.dumps({
                            "source": "hindawi_diacritized", "text": dtext,
                            "words": len(dtext.split()),
                            "meta": {"title": meta.get("title",""),
                                     "category": meta.get("category_main",""),
                                     "diacritizer": "ahmadsy/tashkeel-nano-1p1m"}},
                            ensure_ascii=False) + "\n")
                shard_idx += 1
                (out_dir / "progress.json").write_text(json.dumps(
                    {"words": words_done, "shards": shard_idx}))
                rate = words_done / max(1, time.time()-t0)
                log("shard", shard_path.name, "words_done", words_done,
                    "rate_wps", int(rate), "sample", diac[0][:160])
                docs_buf, shard_words = [], 0
            if words_done >= target: break
    log("DIACRITIZE_DONE words", words_done, "shards", shard_idx,
        "elapsed_s", int(time.time()-t0))

if __name__ == "__main__":
    main()
