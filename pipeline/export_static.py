# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Export wes.db + emb.npy into flat files the browser can search without a server -> data/static/.
Re-run after embed.py, then deploy.py.

  emb.i8          int8 vectors, row order = emb_ids.npy (4x smaller than float32, same ranking in practice)
  chunk_page.u32  page index of each vector row
  snip.txt/.off   result-card excerpt of each row; UTF-8, sliced by byte offsets (HTTP Range requests)
  pages.txt/.off  one JSON record per page (text, + summary/topics/tags when enriched), same slicing
  meta.json       catalog + per-page publication/leaf/label columns; pages are sorted by (publication, leaf)

  uv run --python 3.12 pipeline/export_static.py"""
import json, sqlite3
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "data" / "static"
SNIPPET = 270  # characters shown on a result card


def excerpt(text, n=SNIPPET):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def blob(name, records):
    """Concatenate UTF-8 records into `name`, with n+1 uint32 byte offsets in `name`.off."""
    off, pos = [0], 0
    with open(OUT / name, "wb") as f:
        for r in records:
            b = r.encode()
            f.write(b)
            pos += len(b)
            off.append(pos)
    np.array(off, "<u4").tofile(OUT / (name + ".off"))


def main():
    OUT.mkdir(exist_ok=True)
    con = sqlite3.connect(f"file:{DATA / 'wes.db'}?mode=ro", uri=True)
    emb, ids = np.load(DATA / "emb.npy"), np.load(DATA / "emb_ids.npy")
    assert len(emb) == len(ids)

    cat = json.loads((DATA / "catalog.json").read_text())
    have = {r[0] for r in con.execute("SELECT DISTINCT identifier FROM pages")}
    pubs = [{k: p.get(k) for k in ("identifier", "title", "collection", "season", "year", "pages")}
            for p in cat["publications"] if p["identifier"] in have]
    pub_ix = {p["identifier"]: i for i, p in enumerate(pubs)}
    assert have <= set(pub_ix), have - set(pub_ix)
    used = {p["collection"] for p in pubs}

    pages = con.execute("SELECT id, identifier, leaf, page_label, text, summary, topics, tags FROM pages").fetchall()
    pages.sort(key=lambda r: (pub_ix[r[1]], r[2]))
    page_ix = {r[0]: i for i, r in enumerate(pages)}

    def record(text, summary, topics, tags):
        d = {"text": text or ""}
        if summary: d["summary"] = summary
        if topics: d["topics"] = json.loads(topics)
        if tags: d["tags"] = json.loads(tags)
        return json.dumps(d, ensure_ascii=False)
    blob("pages.txt", (record(*r[4:]) for r in pages))

    chunks = {r[0]: r[1:] for r in con.execute("SELECT id, page_id, kind, title, text FROM chunks")}
    rows = [chunks[int(i)] for i in ids]  # KeyError = vectors out of sync with the DB: re-run embed.py
    blob("snip.txt", (excerpt(t) if kind == "text" else t for _, kind, _, t in rows))
    np.array([page_ix[r[0]] for r in rows], "<u4").tofile(OUT / "chunk_page.u32")

    scale = 127 / float(np.abs(emb).max())
    np.round(emb * scale).astype(np.int8).tofile(OUT / "emb.i8")

    (OUT / "meta.json").write_text(json.dumps({
        "n": len(emb), "dim": emb.shape[1], "scale": scale,
        "collections": [{"title": c["title"], "slug": c["slug"]} for c in cat["collections"] if c["title"] in used],
        "publications": pubs,
        "page_pub": [pub_ix[r[1]] for r in pages], "page_leaf": [r[2] for r in pages],
        "page_label": [r[3] for r in pages],
        # non-text chunks (summary/topic, after enrichment): row -> [kind, title]
        "extra": {i: [kind, title] for i, (_, kind, title, _) in enumerate(rows) if kind != "text"},
    }, ensure_ascii=False, separators=(",", ":")))
    for f in sorted(OUT.iterdir()):
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")


if __name__ == "__main__":
    main()
