# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "sentence-transformers", "fastapi", "uvicorn", "httpx"]
# ///
"""Whole Earth Search server. `uv run --python 3.12 server.py` -> http://127.0.0.1:8765
`uv run --python 3.12 server.py --check` runs a self-test against the real index."""
import json, os, sqlite3, sys, threading, urllib.parse, urllib.request
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("WES_DATA", ROOT / "data"))
sys.path.insert(0, str(ROOT / "pipeline"))
import embed as E  # same model + query prefix as the indexer

CACHE = {"Cache-Control": "public, max-age=31536000, immutable"}
UA = {"User-Agent": "whole-earth-search/0.1"}
app = FastAPI()
model = E.load_model()
lock, model_lock = threading.Lock(), threading.Lock()
idx = {"mtime": None}


def db():
    con = sqlite3.connect(f"file:{DATA / 'wes.db'}?mode=ro", uri=True, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def index():
    """(Re)load emb.npy when embed.py has rewritten it, so a running server picks up new pages."""
    global idx
    mtime = os.stat(DATA / "emb.npy").st_mtime
    with lock:
        if idx["mtime"] != mtime:
            emb, ids = np.load(DATA / "emb.npy"), np.load(DATA / "emb_ids.npy")
            n = min(len(emb), len(ids))  # tolerate catching the rename between the two files
            emb, ids = emb[:n], ids[:n]
            rows = {r[0]: (r[1], r[2]) for r in db().execute(
                "SELECT c.id, c.page_id, p.identifier FROM chunks c JOIN pages p ON p.id = c.page_id")}
            pubs = sorted({r[1] for r in rows.values()})
            pub_ix = {p: i for i, p in enumerate(pubs)}
            meta = [rows.get(int(i), (-1, None)) for i in ids]
            # new dict, swapped in whole: requests already running keep a consistent snapshot
            idx = dict(mtime=mtime, emb=emb, ids=ids, pubs=pubs,
                       page=np.array([m[0] for m in meta], np.int64),
                       pub=np.array([pub_ix.get(m[1], -1) for m in meta], np.int32))
        return idx


def publication_meta(con):
    return {r["identifier"]: dict(r) for r in con.execute("SELECT * FROM publications")}


@app.get("/api/catalog")
def catalog():
    cat = json.loads((DATA / "catalog.json").read_text())
    with db() as con:
        have = {r[0] for r in con.execute("SELECT DISTINCT identifier FROM pages")}
    pubs = [{k: p.get(k) for k in ("identifier", "title", "collection", "season", "year", "pages")}
            for p in cat["publications"] if p["identifier"] in have]
    used = {p["collection"] for p in pubs}
    return {"collections": [{"title": c["title"], "slug": c["slug"]} for c in cat["collections"] if c["title"] in used],
            "publications": pubs}


@app.get("/api/search")
def search(q: str, collection: list[str] = Query([]), publication: list[str] = Query([]), k: int = 30):
    k = max(1, min(k, 200))
    ix = index()
    con = db()
    pubmeta = publication_meta(con)
    # Filter semantics: each non-empty list must match (AND); empty list = no constraint. So publications
    # narrow within the selected collections. Applied as a row mask BEFORE ranking, not after top-k.
    allowed = [i for i, p in enumerate(ix["pubs"])
               if (not publication or p in publication)
               and (not collection or pubmeta.get(p, {}).get("collection") in collection)]
    rows = np.flatnonzero(np.isin(ix["pub"], allowed))
    if not len(rows):
        return {"results": []}
    with model_lock:  # one MPS forward pass at a time; FastAPI runs sync handlers in a threadpool
        qv = E.embed(model, [E.QUERY_PREFIX + q])[0]
    # ponytail: brute-force matmul over every chunk (~200k x 384, tens of ms); ANN index if it reaches millions
    sims = ix["emb"] @ qv
    out = np.ones(len(sims), bool)
    out[rows] = False
    sims[out] = -np.inf  # filter mask before ranking
    take = min(len(rows), k * 40)
    while True:  # group the best `take` chunks by page; widen if they cover fewer than k pages
        top = np.argpartition(-sims, take - 1)[:take]
        top = top[np.argsort(-sims[top])]
        pages = {}  # page_id -> [row,...], insertion order = best match first
        for r in top:
            p = int(ix["page"][r])
            if p in pages:
                if len(pages[p]) < 5:
                    pages[p].append(r)
            elif len(pages) < k:
                pages[p] = [r]
        if len(pages) >= k or take == len(rows):
            break
        take = min(len(rows), take * 4)
    sim_of = {int(r): float(sims[r]) for v in pages.values() for r in v}
    chunk_ids = [int(ix["ids"][r]) for v in pages.values() for r in v]
    chunks = {r["id"]: r for r in con.execute(
        f"SELECT id, kind, title, text FROM chunks WHERE id IN ({','.join('?' * len(chunk_ids))})", chunk_ids)}
    prow = {r["id"]: r for r in con.execute(
        f"SELECT id, identifier, leaf, page_label FROM pages WHERE id IN ({','.join('?' * len(pages))})", list(pages))}
    results = []
    for pid, rs in pages.items():
        p = prow[pid]
        pm = pubmeta.get(p["identifier"], {})
        matches = []
        for r in rs:
            c = chunks[int(ix["ids"][r])]
            text = c["text"] if c["kind"] != "text" else excerpt(c["text"])
            matches.append({"kind": c["kind"], "title": c["title"], "text": text,
                            "distance": round(1 - sim_of[int(r)], 3)})
        results.append({"page_id": pid, "identifier": p["identifier"], "publication": pm.get("title"),
                        "collection": pm.get("collection"), "leaf": p["leaf"], "page_label": p["page_label"],
                        "image": f"/img/{p['identifier']}/{p['leaf']}.jpg", "matches": matches})
    return {"results": results}


def excerpt(text, n=270):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


@app.get("/api/page/{identifier}/{leaf}")
def page(identifier: str, leaf: int):
    con = db()
    p = con.execute("""SELECT p.*, u.title AS publication, u.collection FROM pages p
                       JOIN publications u USING(identifier) WHERE p.identifier=? AND p.leaf=?""", (identifier, leaf)).fetchone()
    if not p:
        raise HTTPException(404)
    near = lambda sql: con.execute(f"SELECT leaf, page_label FROM pages WHERE identifier=? AND {sql} LIMIT 1",
                                   (identifier, leaf)).fetchone() or (None, None)
    prev, nxt = near("leaf<? ORDER BY leaf DESC"), near("leaf>? ORDER BY leaf")
    npages = con.execute("SELECT count(*) FROM pages WHERE identifier=?", (identifier,)).fetchone()[0]
    return {"page_id": p["id"], "identifier": identifier, "publication": p["publication"], "collection": p["collection"],
            "leaf": leaf, "page_label": p["page_label"], "image": f"/img/{identifier}/{leaf}.jpg",
            "summary": p["summary"], "topics": json.loads(p["topics"] or "[]"), "tags": json.loads(p["tags"] or "[]"),
            "text": p["text"], "prev_leaf": prev[0], "prev_label": prev[1], "next_leaf": nxt[0], "next_label": nxt[1],
            "pages": npages,
            # reader's n{N} skips non-displayed leaves, so prefer the printed label; n{leaf} is approximate
            "archive_url": f"https://archive.org/details/{identifier}/page/"
                           f"{urllib.parse.quote(p['page_label']) if p['page_label'] else f'n{leaf}'}/mode/1up"}


def known(identifier):
    with db() as con:
        return con.execute("SELECT pages FROM publications WHERE identifier=?", (identifier,)).fetchone()


@app.get("/img/{identifier}/{leaf}.jpg")
def img(identifier: str, leaf: int):
    pub = known(identifier)  # whitelist identifier before touching disk/network; leaf is an int by type
    if not pub or leaf < 0 or (pub[0] and leaf >= pub[0] + 10):
        raise HTTPException(404)
    dest = DATA / "img" / identifier / f"{leaf}.jpg"
    if not dest.exists():  # nothing is stored locally: the browser loads the scan straight from archive.org
        return RedirectResponse(f"https://archive.org/download/{identifier}/page/leaf{leaf}_w700.jpg")
    return FileResponse(dest, media_type="image/jpeg", headers=CACHE)


@app.get("/cover/{identifier}.jpg")
def cover(identifier: str):
    if not known(identifier):
        raise HTTPException(404)
    dest = DATA / "cover" / f"{identifier}.jpg"
    if not dest.exists():
        return RedirectResponse(f"https://archive.org/services/img/{identifier}")
    return FileResponse(dest, media_type="image/jpeg", headers=CACHE)


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")


def check():
    from fastapi.testclient import TestClient
    c = TestClient(app)
    cat = c.get("/api/catalog").json()
    assert cat["publications"] and cat["collections"]
    for q in ("geodesic domes", "composting toilet", "personal computers and modems"):
        res = c.get("/api/search", params={"q": q, "k": 10}).json()["results"]
        assert 0 < len(res) <= 10 and len({r["page_id"] for r in res}) == len(res)
        best = [r["matches"][0]["distance"] for r in res]
        assert best == sorted(best), "pages not ordered by best match"
        for r in res:
            assert set(r) == {"page_id", "identifier", "publication", "collection", "leaf", "page_label", "image", "matches"}
            assert 1 <= len(r["matches"]) <= 5 and all(len(m["text"]) <= 401 or m["kind"] != "text" for m in r["matches"])
        print(f"{q!r}: {res[0]['publication']} leaf {res[0]['leaf']} d={best[0]}")
    # filters are applied before top-k: a single-publication filter still yields k pages from that issue
    ix = index()  # pick the issue with the most indexed chunks (DB may hold pages not embedded yet)
    best = ix["pubs"][np.bincount(ix["pub"][ix["pub"] >= 0]).argmax()]
    pub = next(p for p in cat["publications"] if p["identifier"] == best)
    res = c.get("/api/search", params={"q": "tools", "publication": pub["identifier"], "k": 5}).json()["results"]
    assert len(res) == 5 and all(r["identifier"] == pub["identifier"] for r in res), res
    col = pub["collection"]
    res = c.get("/api/search", params={"q": "tools", "collection": col, "k": 20}).json()["results"]
    assert res and all(r["collection"] == col for r in res)
    other = next(p for p in cat["publications"] if p["collection"] != col)
    both = lambda pubs: c.get("/api/search", params=[("q", "tools"), ("collection", col)] +
                              [("publication", p) for p in pubs]).json()["results"]
    res = both([pub["identifier"], other["identifier"]])  # publications narrow within selected collections
    assert res and all(r["identifier"] == pub["identifier"] for r in res), "publication must narrow within collection"
    assert both([other["identifier"]]) == []
    r0 = res[0]
    pg = c.get(f"/api/page/{r0['identifier']}/{r0['leaf']}").json()
    assert pg["page_id"] == r0["page_id"] and pg["archive_url"].startswith("https://archive.org/details/")
    assert {"prev_label", "next_label"} <= set(pg) and pg["pages"] >= 1
    assert c.get("/api/page/nope/1").json() == {"detail": "Not Found"}
    assert c.get("/img/..%2F..%2Fetc/1.jpg").status_code == 404
    assert c.get("/img/not-a-real-id/1.jpg").status_code == 404
    assert c.get("/img/x/abc.jpg").status_code == 422
    print("check OK")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        import uvicorn
        uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8765)))
