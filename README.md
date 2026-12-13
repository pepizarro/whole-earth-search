---
title: Whole Earth Search
emoji: 🌍
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
---

# Whole Earth Search

Semantic search over 22,464 scanned pages from 147 Whole Earth publications (1968-2002),
a local rebuild of https://aaren.blog/projects/whole-earth-search/. OCR text comes from
archive.org; scans are shown straight from archive.org. SQLite + bge-small-en-v1.5 + numpy.

(The block above is Hugging Face Space config.)

## Run locally

    uv run --python 3.12 server.py           # http://127.0.0.1:8765
    uv run --python 3.12 server.py --check   # self-test

`data/wes.db`, `data/emb.npy`, `data/emb_ids.npy` are not in git (too big). Rebuild them with
`pipeline/fetch.py` then `pipeline/embed.py`, or download them from the dataset repo.

## Deploy to Hugging Face (free CPU Space, public)

One-time setup:

1. Make an account at https://huggingface.co.
2. Create a **Write** token at https://huggingface.co/settings/tokens.
3. Log in with it (it asks for the token; don't paste it anywhere else):

       uvx --from huggingface_hub hf auth login

4. Deploy:

       uv run --python 3.12 deploy.py

   This creates `<you>/whole-earth-search-data` (public dataset, ~440 MB upload) and
   `<you>/whole-earth-search` (public Docker Space), then prints the Space URL.
   The first build takes a few minutes; watch it in the Space's "Logs" tab.

Later:

- Code/UI changes: `uv run --python 3.12 deploy.py --code` (no data re-upload).
- New data (after enrichment + embed.py): `uv run --python 3.12 deploy.py`, then
  "Restart" the Space (Settings) so it downloads the new files.
- Free tier: the Space sleeps after ~48 h without visitors; the next visit wakes it (slow first load).
