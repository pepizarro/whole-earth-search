# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "sentence-transformers"]
# ///
"""Chunk pages and embed them into data/emb.npy (+ data/emb_ids.npy). Incremental and resumable:
re-run any time; it chunks pages not seen yet, adds summary/topic chunks for pages enriched since,
and embeds every chunk whose id is not yet in emb_ids.npy."""
import json, os, re, sqlite3, sys, time
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("WES_DATA", Path(__file__).resolve().parent.parent / "data"))
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge-v1.5: queries only, never passages
WORDS, OVERLAP, MIN_WORDS = 200, 40, 10


def connect():
    con = sqlite3.connect(DATA / "wes.db", timeout=60)
    con.execute("PRAGMA busy_timeout=60000")
    return con


def load_model():
    from sentence_transformers import SentenceTransformer
    import torch
    return SentenceTransformer(MODEL, device="mps" if torch.backends.mps.is_available() else "cpu")


def embed(model, texts, batch_size=64):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True).astype(np.float32)


def clean_words(text):
    return re.sub(r"\s+", " ", text or "").strip().split(" ")


def is_junk(words):
    # OCR garbage: few real words. Count tokens that look like words (2+ letters).
    real = sum(1 for w in words if re.fullmatch(r"[\"(“‘]?[A-Za-z][A-Za-z'’-]+[.,;:!?)\"”’]*", w))
    return real < MIN_WORDS or real < 0.4 * len(words)


def split_text(text):
    words = [w for w in clean_words(text) if w]
    out, step = [], WORDS - OVERLAP
    for start in range(0, len(words), step):
        part = words[start:start + WORDS]
        if out and len(part) < WORDS // 3:  # short tail: fold into previous passage
            out[-1] = " ".join(words[start - step:start + WORDS])
            break
        out.append(" ".join(part))
        if start + WORDS >= len(words):
            break
    return [p for p in out if not is_junk(p.split(" "))]


def enrich_chunks(summary, topics, tags):
    out = []
    if summary:
        tags = json.loads(tags or "[]")
        out.append(("summary", None, summary + (f"\nTags: {', '.join(tags)}" if tags else "")))
    for t in json.loads(topics or "[]"):
        if t.get("title") or t.get("summary"):
            out.append(("topic", t.get("title"), f"{t.get('title', '')}: {t.get('summary', '')}"))
    return out


def chunk_new_pages(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, page_id INTEGER, kind TEXT, title TEXT, text TEXT);
        CREATE INDEX IF NOT EXISTS chunks_page ON chunks(page_id);
        -- bookkeeping: which pages were chunked, and whether their enrichment was chunked too
        CREATE TABLE IF NOT EXISTS chunked(page_id INTEGER PRIMARY KEY, enriched INTEGER);
    """)
    rows = con.execute("""
        SELECT p.id, p.text, p.summary, p.topics, p.tags, c.page_id IS NOT NULL
        FROM pages p LEFT JOIN chunked c ON c.page_id = p.id
        WHERE p.text IS NOT NULL AND (c.page_id IS NULL OR (c.enriched = 0 AND p.summary IS NOT NULL))
    """).fetchall()
    added = 0
    with con:
        for pid, text, summary, topics, tags, seen in rows:
            new = [] if seen else [("text", None, t) for t in split_text(text)]
            new += enrich_chunks(summary, topics, tags)
            con.executemany("INSERT INTO chunks(page_id, kind, title, text) VALUES (?,?,?,?)",
                            [(pid, *c) for c in new])
            con.execute("INSERT OR REPLACE INTO chunked VALUES (?,?)", (pid, int(summary is not None)))
            added += len(new)
    print(f"chunked {len(rows)} pages -> {added} new chunks")


def save(emb, ids):
    # write-then-rename so a running server never reads a half-written file; ids first, emb last
    for name, arr in (("emb_ids", ids), ("emb", emb)):
        tmp = DATA / f"{name}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, DATA / f"{name}.npy")


def main():
    con = connect()
    chunk_new_pages(con)
    if (DATA / "emb.npy").exists():
        emb, ids = np.load(DATA / "emb.npy"), np.load(DATA / "emb_ids.npy")
        assert len(emb) == len(ids), "emb.npy / emb_ids.npy out of sync: delete both to rebuild"
    else:
        emb, ids = np.zeros((0, 384), np.float32), np.zeros(0, np.int64)
    done = set(ids.tolist())
    todo = [(i, t) for i, t in con.execute("SELECT id, text FROM chunks ORDER BY id") if i not in done]
    print(f"{len(todo)} chunks to embed ({len(ids)} already embedded)")
    if not todo:
        return
    model = load_model()
    t0, n, CKPT = time.time(), 0, 8192
    for start in range(0, len(todo), CKPT):
        part = todo[start:start + CKPT]
        vecs = embed(model, [t for _, t in part])
        emb = np.concatenate([emb, vecs])
        ids = np.concatenate([ids, np.array([i for i, _ in part], np.int64)])
        save(emb, ids)
        n += len(part)
        print(f"  {n}/{len(todo)}  {n / (time.time() - t0):.0f} chunks/s", flush=True)
    print(f"done: {len(ids)} chunks embedded in total")


if __name__ == "__main__":
    sys.exit(main())
