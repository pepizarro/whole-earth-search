# /// script
# requires-python = ">=3.12"
# dependencies = ["anthropic"]
# ///
"""LLM enrichment: for each page with text and no summary, ask Claude for {summary, topics, tags} and
store it in pages.summary/topics/tags. Resumable (only touches pages whose summary IS NULL).
  uv run --python 3.12 pipeline/enrich.py --dry-run            # page/token counts + cost estimate, no API calls
  uv run --python 3.12 pipeline/enrich.py --limit 50            # try a few first
  uv run --python 3.12 pipeline/enrich.py --publication ID      # one issue
Then re-run pipeline/embed.py to index the new summary/topic chunks.
Needs ANTHROPIC_API_KEY (or `ant auth login`)."""
import argparse, asyncio, json, os, sqlite3, sys
from pathlib import Path

DATA = Path(os.environ.get("WES_DATA", Path(__file__).resolve().parent.parent / "data"))
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # $/MTok, claude-haiku-5-5 prompts <=100K tokens
MAX_CHARS = 40_000  # no page comes close; guards against a pathological OCR blob
EST_OUT = 450  # output tokens/page estimate (JSON + a little adaptive thinking at low effort)

SYSTEM = """You index scanned pages of the Whole Earth Catalog family of publications (1968-2002: \
Whole Earth Catalog, CoEvolution Quarterly, Whole Earth Review, Whole Earth Software Review, etc.).
You receive the raw OCR text of ONE page. OCR is noisy: broken words, merged columns, stray symbols, \
captions mixed into body text, fragments of ads and order info. Read through the noise and describe \
what the page is actually about. Never invent content that is not supported by the text.

Return:
1. summary: 2-4 sentences describing the page's content (reviews, articles, letters, tools, books, \
ideas). If the page is mostly unreadable or near-empty (cover art, blank, index fragment), say so briefly.
2. topics: the key topics on the page (usually 1-6). Each has a short title (e.g. the book, tool, \
article or idea) and a 1-2 sentence summary of what the page says about it. Empty list if none.
3. tags: short tags for the topics, titles of books/tools/articles, and names of people mentioned \
(authors, reviewers, makers). Lowercase for subjects, proper capitalization for names and titles. \
At most 25."""

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "topics": {"type": "array", "items": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "summary": {"type": "string"}},
            "required": ["title", "summary"], "additionalProperties": False}},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "topics", "tags"],
    "additionalProperties": False,
}


def validate(d):
    """Strict check before anything touches the DB; returns normalized dict or raises ValueError."""
    if not (isinstance(d, dict) and isinstance(d.get("summary"), str) and d["summary"].strip()):
        raise ValueError("missing summary")
    topics = d.get("topics")
    if not isinstance(topics, list) or not all(
            isinstance(t, dict) and isinstance(t.get("title"), str) and isinstance(t.get("summary"), str) for t in topics):
        raise ValueError("bad topics")
    tags = d.get("tags")
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError("bad tags")
    return {"summary": d["summary"].strip(),
            "topics": [{"title": t["title"].strip(), "summary": t["summary"].strip()} for t in topics if t["title"].strip()],
            "tags": list(dict.fromkeys(t.strip() for t in tags if t.strip()))[:25]}


def todo(con, args):
    sql = """SELECT p.id, p.text, p.leaf, u.title FROM pages p JOIN publications u USING(identifier)
             WHERE p.summary IS NULL AND length(trim(p.text)) >= 40"""
    params = []
    if args.publication:
        sql += " AND p.identifier = ?"
        params.append(args.publication)
    sql += " ORDER BY p.id" + (f" LIMIT {int(args.limit)}" if args.limit else "")
    return con.execute(sql, params).fetchall()


async def enrich_one(client, sem, con, row, stats):
    import anthropic
    pid, text, leaf, pub = row
    async with sem:
        try:
            r = await client.messages.create(
                model=MODEL, max_tokens=4000, system=SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": f"Publication: {pub}, scan {leaf}\n\nOCR text:\n{text[:MAX_CHARS]}"}],
            )
        except anthropic.APIStatusError as e:  # SDK already retried 429/5xx; leave the page NULL for next run
            stats["failed"] += 1
            print(f"  page {pid}: API {e.status_code} {e.message[:120]}", file=sys.stderr)
            return
        except anthropic.APIConnectionError as e:
            stats["failed"] += 1
            print(f"  page {pid}: connection error {e}", file=sys.stderr)
            return
    stats["in"] += r.usage.input_tokens
    stats["out"] += r.usage.output_tokens
    if r.stop_reason != "end_turn":  # refusal / max_tokens: output is not trustworthy, don't write it
        stats["failed"] += 1
        print(f"  page {pid}: stop_reason={r.stop_reason}", file=sys.stderr)
        return
    try:
        d = validate(json.loads(next(b.text for b in r.content if b.type == "text")))
    except (StopIteration, ValueError) as e:  # json.JSONDecodeError is a ValueError
        stats["failed"] += 1
        print(f"  page {pid}: invalid output ({e})", file=sys.stderr)
        return
    con.execute("UPDATE pages SET summary=?, topics=?, tags=? WHERE id=? AND summary IS NULL",
                (d["summary"], json.dumps(d["topics"], ensure_ascii=False), json.dumps(d["tags"], ensure_ascii=False), pid))
    con.commit()
    stats["done"] += 1
    if stats["done"] % 100 == 0:
        cost = stats["in"] / 1e6 * PRICE_IN + stats["out"] / 1e6 * PRICE_OUT
        print(f"  {stats['done']} pages, {stats['failed']} failed, ${cost:.2f} so far", flush=True)


async def run(rows, concurrency):
    import anthropic
    con = sqlite3.connect(DATA / "wes.db", timeout=60)
    sem, stats = asyncio.Semaphore(concurrency), {"done": 0, "failed": 0, "in": 0, "out": 0}
    async with anthropic.AsyncAnthropic(max_retries=5) as client:
        await asyncio.gather(*(enrich_one(client, sem, con, r, stats) for r in rows))
    cost = stats["in"] / 1e6 * PRICE_IN + stats["out"] / 1e6 * PRICE_OUT
    print(f"done: {stats['done']} enriched, {stats['failed']} failed (re-run to retry); "
          f"{stats['in']:,} in / {stats['out']:,} out tokens, ${cost:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--publication")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rows = todo(sqlite3.connect(DATA / "wes.db", timeout=60), args)
    # ponytail: chars/3.5 token estimate (noisy OCR tokenizes worse than prose); exact needs count_tokens + a key
    tin = sum(len(r[1][:MAX_CHARS]) for r in rows) / 3.5 + len(rows) * (len(SYSTEM) / 4 + 30)
    tout = len(rows) * EST_OUT
    print(f"{len(rows)} pages to enrich with {MODEL}: ~{tin / 1e6:.1f}M input + ~{tout / 1e6:.1f}M output tokens "
          f"≈ ${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:.2f}")
    if args.dry_run or not rows:
        return
    # ponytail: plain concurrent requests; the Message Batches API would halve the cost if latency doesn't matter
    asyncio.run(run(rows, args.concurrency))


if __name__ == "__main__":
    main()
