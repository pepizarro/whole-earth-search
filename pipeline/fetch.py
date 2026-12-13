# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx"]
# ///
"""Load per-page OCR text (and optionally page scans) from archive.org into data/wes.db.

  uv run --python 3.12 pipeline/fetch.py            # text for all publications (resumable)
  uv run --python 3.12 pipeline/fetch.py --images   # page scans -> data/img, covers -> data/cover (resumable)
  uv run --python 3.12 pipeline/fetch.py --check    # sanity-check counts against catalog.json
"""
import argparse, gzip, json, sqlite3, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB = DATA / "wes.db"
IA = "https://archive.org"
WIDTH = 700  # archive.org serves the smallest power-of-2 reduction still >= this width
client = httpx.Client(headers={"User-Agent": "whole-earth-search-rebuild/0.1"}, follow_redirects=True, timeout=120)

SCHEMA = """
CREATE TABLE IF NOT EXISTS publications(identifier TEXT PRIMARY KEY, title TEXT, collection TEXT, season TEXT,
  year INTEGER, pages INTEGER, slug TEXT, link TEXT);
CREATE TABLE IF NOT EXISTS pages(id INTEGER PRIMARY KEY, identifier TEXT, leaf INTEGER, page_label TEXT, text TEXT,
  summary TEXT, topics TEXT, tags TEXT, UNIQUE(identifier, leaf));
"""


def get(url):
    for attempt in range(6):
        try:
            r = client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                raise httpx.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.content
        except httpx.HTTPError as e:
            if attempt == 5:
                raise
            print(f"  retry {url}: {e}", file=sys.stderr)
            time.sleep(2 ** attempt * 2)


def db():
    con = sqlite3.connect(DB, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def page_texts(ident):
    """-> (list of page texts indexed by leaf, {leaf: printed page label})."""
    files = {f["name"] for f in json.loads(get(f"{IA}/metadata/{ident}"))["files"]}

    def named(suffix):
        name = next((n for n in sorted(files) if n.endswith(suffix)), None)
        return name and get(f"{IA}/download/{ident}/{name}")

    text, index = named("_hocr_searchtext.txt.gz"), named("_hocr_pageindex.json.gz")
    if not (text and index):
        raise RuntimeError("no hocr searchtext/pageindex files")
    text = gzip.decompress(text).decode("utf-8", "replace")
    # pageindex: one [char_start, char_end, ...] entry per leaf; offsets are characters, not bytes
    pages = [" ".join(text[s:e].split()) for s, e, *_ in json.loads(gzip.decompress(index))]
    labels = {}
    if raw := named("_page_numbers.json"):
        for p in json.loads(raw).get("pages", []):
            if str(p.get("pageNumber") or "").strip():
                labels[int(p["leafNum"])] = str(p["pageNumber"]).strip()
    return pages, labels


def load_text(catalog):
    con, failed = db(), []
    for i, p in enumerate(catalog, 1):
        ident = p["identifier"]
        con.execute("INSERT OR REPLACE INTO publications VALUES(?,?,?,?,?,?,?,?)",
                    [ident] + [p.get(k) for k in ("title", "collection", "season", "year", "pages", "slug", "link")])
        if con.execute("SELECT count(*) FROM pages WHERE identifier=?", (ident,)).fetchone()[0]:
            con.commit()
            continue
        try:
            pages, labels = page_texts(ident)
        except Exception as e:
            failed.append((ident, str(e)))
            print(f"[{i}/{len(catalog)}] FAILED {ident}: {e}")
            con.commit()
            continue
        # INSERT OR IGNORE: never clobber rows (and their summary/topics/tags) that already exist
        con.executemany("INSERT OR IGNORE INTO pages(identifier, leaf, page_label, text) VALUES(?,?,?,?)",
                        [(ident, n, labels.get(n), t) for n, t in enumerate(pages)])
        con.commit()
        print(f"[{i}/{len(catalog)}] {ident}: {len(pages)} pages, {sum(map(len, pages)):,} chars")
        time.sleep(0.5)
    print(f"done; {len(failed)} failed", *failed, sep="\n  ")


def fetch_image(url, dest):
    """Download a jpeg to dest. Returns True if written."""
    if dest.exists():
        return False
    body = get(url)
    if not body:
        print(f"  missing {url}", file=sys.stderr)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.rename(dest)
    return True


def load_images():
    con = db()
    for (ident,) in con.execute("SELECT identifier FROM publications"):
        cover = DATA / "cover" / f"{ident}.jpg"
        if not cover.exists() and (body := get(f"{IA}/services/img/{ident}")):
            cover.parent.mkdir(parents=True, exist_ok=True)
            cover.write_bytes(body)
    jobs = [(f"{IA}/download/{ident}/page/leaf{leaf}_w{WIDTH}.jpg", DATA / "img" / ident / f"{leaf}.jpg")
            for ident, leaf in con.execute("SELECT identifier, leaf FROM pages ORDER BY id")]
    jobs = [j for j in jobs if not j[1].exists()]
    print(f"{len(jobs)} page images to fetch")
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(lambda j: fetch_image(*j), jobs), 1):
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)


def check(catalog):
    con = db()
    got = dict(con.execute("SELECT identifier, count(*) FROM pages GROUP BY identifier"))
    missing = [p["identifier"] for p in catalog if p["identifier"] not in got]
    # scans carry a few extra leaves (covers, colour cards) beyond the catalog's page count
    off = [(p["identifier"], p["pages"], got[p["identifier"]]) for p in catalog
           if p["identifier"] in got and abs(got[p["identifier"]] - p["pages"]) > 8]
    total, empty, chars = con.execute("SELECT count(*), sum(text=''), sum(length(text)) FROM pages").fetchone()
    print(f"{len(got)}/{len(catalog)} publications, {total} pages ({empty} empty), {chars:,} chars")
    print("missing:", missing or "none")
    print("page-count mismatches (id, catalog, db):", off or "none")
    assert total and not missing, "text load incomplete"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N publications")
    a = ap.parse_args()
    catalog = json.loads((DATA / "catalog.json").read_text())["publications"][: a.limit]
    check(catalog) if a.check else load_images() if a.images else load_text(catalog)
