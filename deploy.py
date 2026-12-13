# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=0.34"]
# ///
"""Publish to Hugging Face, all free tier: the exported search data goes to a public dataset, the
site (static/) to a public static Space that reads the data straight from the dataset.
Token: HF_TOKEN in .env (gitignored, never uploaded) or `hf auth login`. Safe to re-run.

  uv run --python 3.12 pipeline/export_static.py   # first, if the data changed
  uv run --python 3.12 deploy.py                   # data + site
  uv run --python 3.12 deploy.py --site            # site only (after UI changes)
  uv run --python 3.12 deploy.py --raw             # also back up wes.db + emb.npy to the dataset"""
import os, sqlite3, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if (ROOT / ".env").exists():  # KEY=value lines; real env vars win
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
from huggingface_hub import HfApi  # after .env: the hub reads HF_TOKEN at import

api = HfApi()
user = api.whoami()["name"]
DATASET, SPACE = f"{user}/whole-earth-search-data", f"{user}/whole-earth-search"
api.create_repo(DATASET, repo_type="dataset", private=False, exist_ok=True)

if "--raw" in sys.argv:
    with tempfile.TemporaryDirectory() as tmp:
        # Self-contained copy: no -wal/-shm sidecars, safe while something has the db open.
        db = Path(tmp) / "wes.db"
        src = sqlite3.connect(f"file:{ROOT / 'data/wes.db'}?mode=ro", uri=True)
        dst = sqlite3.connect(db)
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.close(), src.close()
        for path in (db, ROOT / "data/emb.npy", ROOT / "data/emb_ids.npy"):
            print("uploading", path.name)
            api.upload_file(path_or_fileobj=path, path_in_repo=path.name, repo_id=DATASET, repo_type="dataset")

if "--site" not in sys.argv:
    print("uploading data/static")
    api.upload_folder(folder_path=ROOT / "data/static", path_in_repo="static", repo_id=DATASET, repo_type="dataset")

# Pin the site to the dataset commit it was published with: data and offsets can never mismatch,
# and browsers can cache the big downloads forever.
sha = api.dataset_info(DATASET).sha
config = f'window.WES_DATA = "https://huggingface.co/datasets/{DATASET}/resolve/{sha}/static";\n'
api.create_repo(SPACE, repo_type="space", space_sdk="static", private=False, exist_ok=True)
api.upload_folder(folder_path=ROOT / "static", repo_id=SPACE, repo_type="space", ignore_patterns=["config.js"])
api.upload_file(path_or_fileobj=config.encode(), path_in_repo="config.js", repo_id=SPACE, repo_type="space")
api.upload_file(path_or_fileobj=ROOT / "README.md", path_in_repo="README.md", repo_id=SPACE, repo_type="space")
print(f"data pinned at {sha[:8]}\ndone: https://huggingface.co/spaces/{SPACE}")
