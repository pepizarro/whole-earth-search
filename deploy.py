# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=0.34"]
# ///
"""Deploy to Hugging Face: public dataset (wes.db + vectors) and public Docker Space (code).
Token: HF_TOKEN in .env (gitignored, never uploaded) or `hf auth login`. Safe to re-run: repos are reused, files re-uploaded.

  uv run --python 3.12 deploy.py            # code + data
  uv run --python 3.12 deploy.py --code     # code only (after UI/server changes)"""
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

if "--code" not in sys.argv:
    api.create_repo(DATASET, repo_type="dataset", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        # Self-contained copy: no -wal/-shm sidecars, safe while the local server has it open.
        db = Path(tmp) / "wes.db"
        src = sqlite3.connect(f"file:{ROOT / 'data/wes.db'}?mode=ro", uri=True)
        dst = sqlite3.connect(db)
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=DELETE")
        dst.close(), src.close()
        for path in (db, ROOT / "data/emb.npy", ROOT / "data/emb_ids.npy"):
            print("uploading", path.name)
            api.upload_file(path_or_fileobj=path, path_in_repo=path.name, repo_id=DATASET, repo_type="dataset")

api.create_repo(SPACE, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
api.add_space_variable(SPACE, "WES_DATASET", DATASET)
api.upload_folder(folder_path=ROOT, repo_id=SPACE, repo_type="space",
                  allow_patterns=["Dockerfile", "README.md", "server.py", "pipeline/embed.py",
                                  "static/*", "data/catalog.json"])
print(f"done: https://huggingface.co/spaces/{SPACE}")
