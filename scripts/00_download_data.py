"""
Stage 0 - Get the data.

Downloads Telco_customer_churn.xlsx from the public Kaggle page into data/raw/.
We do not re-host the file (its licence does not clearly allow redistribution),
so every user fetches it from the original source. The SHA-256 checksum is compared
with the one in data/README.md, for a new download and for a file that is already there,
so everyone works with exactly the file behind the reported results.

Input : internet access
Output: data/raw/Telco_customer_churn.xlsx

If the automatic download fails (Kaggle sometimes asks for a login), download
the file by hand from the link printed below and place it in data/raw/.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config


def verify_checksum(data: bytes) -> None:
    """Raise ValueError if `data` is not the dataset file this project used."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != config.DATASET_SHA256:
        raise ValueError(f"SHA-256 mismatch: expected {config.DATASET_SHA256}, got {digest}")


def main() -> None:
    target = config.RAW_DATA_PATH
    if target.exists():
        try:
            verify_checksum(target.read_bytes())
        except ValueError as exc:
            print(f"{target} is not the file this project used. {exc}")
            print("It may be damaged, re-saved in Excel or a newer release. Delete it and run this script again.")
            sys.exit(1)
        print(f"Already present, checksum OK: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {config.DATASET_URL} ...")
    try:
        with urllib.request.urlopen(config.DATASET_DOWNLOAD_URL, timeout=120) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            data = zf.read("Telco_customer_churn.xlsx")
        verify_checksum(data)  # before writing, so a wrong file never lands in data/raw/
        target.write_bytes(data)
        print(f"Saved {target} ({len(data):,} bytes, checksum OK)")
    except Exception as exc:  # network errors, login walls, changed archive layout, changed file
        print(f"Automatic download failed: {exc}")
        print(f"Please download the file manually from {config.DATASET_URL}")
        print(f"and save it as {target}")
        sys.exit(1)


if __name__ == "__main__":
    main()
