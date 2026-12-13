---
title: Whole Earth Search
emoji: 🌍
colorFrom: yellow
colorTo: green
sdk: static
---

# Whole Earth Search

Semantic search over 22,464 scanned pages from 147 Whole Earth publications (1968-2002),
a rebuild of https://aaren.blog/projects/whole-earth-search/. OCR text comes from archive.org;
scans are shown straight from archive.org.

(The block above is Hugging Face Space config.)

## How it works

There is no server. The site is three static files (`static/`), and the search runs in the
visitor's browser:

- `static/wes.js` downloads the search index once (~80 MB: 44 MB of int8 vectors + a 34 MB
  bge-small-en-v1.5 model run by transformers.js), keeps it in the browser's cache, embeds the
  query and scans all 115k vectors (~60 ms).
- Snippets and page text are sliced out of two big files with HTTP Range requests.
- The data lives in a public Hugging Face dataset; `static/config.js` says where.

## Run locally

    cd static && python3 -m http.server 8790    # http://127.0.0.1:8790, data comes from the dataset

## Rebuild the data

    uv run --python 3.12 pipeline/fetch.py            # OCR text from archive.org -> data/wes.db
    uv run --python 3.12 pipeline/embed.py            # vectors -> data/emb.npy
    uv run --python 3.12 pipeline/export_static.py    # browser files -> data/static/

`server.py` is the earlier Python server (same search, done server-side); `server.py --check`
still self-tests the database and vectors. The site no longer calls it.

## Publish (Hugging Face, free tier)

1. Create a **Write** token at https://huggingface.co/settings/tokens.
2. Put it in a `.env` file in the project folder (gitignored, never uploaded):

       HF_TOKEN=hf_...

3. Deploy:

       uv run --python 3.12 deploy.py           # data + site
       uv run --python 3.12 deploy.py --site    # site only, after UI changes

This uploads `data/static/` to the dataset `<you>/whole-earth-search-data` and `static/` to
the static Space `<you>/whole-earth-search`, pinning the site to that exact dataset commit.
