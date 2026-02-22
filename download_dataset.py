import os, sys, json
import zipfile
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path.cwd()
TARGET_DIR = ROOT / "kaggle" / "jaguar-re-id"
TARGET_DIR.mkdir(parents=True, exist_ok=True)

print("Env process:", os.getenv("SHELL", "N/A"), "HOME=", os.getenv("HOME"))

kaggle_json_in_root = ROOT / "kaggle.json"
kaggle_json_home = Path.home() / ".kaggle" / "kaggle.json"

candidates = [ROOT / "kaggle.json", Path.home() / ".kaggle" / "kaggle.json"]
kaggle_path = next((p for p in candidates if p.exists()), None)

data = json.loads(kaggle_path.read_text(encoding="utf-8"))
if "username" not in data or "key" not in data:
    sys.exit("`kaggle.json` doit contenir `username` et `key`.")

os.environ["KAGGLE_API_TOKEN"] = data["key"]
os.environ["KAGGLE_USERNAME"] = data["username"]
os.environ["KAGGLE_CONFIG_DIR"] = str(kaggle_path.parent)


api = KaggleApi()
api.authenticate()

COMPETITION_SLUG = "jaguar-re-id"

api.competition_download_files(COMPETITION_SLUG, path=str(TARGET_DIR))
for zpath in TARGET_DIR.glob("*.zip"):
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(TARGET_DIR)
    zpath.unlink()
