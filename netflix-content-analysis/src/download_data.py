from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA_URL = (
    "https://huggingface.co/datasets/HaDo25678/Lab4_netflix_titles/"
    "resolve/main/netflix_titles.csv"
)
RAW_FILE = ROOT / "data" / "raw" / "netflix_titles.csv"
EXPECTED_COLUMNS = {
    "show_id",
    "type",
    "title",
    "director",
    "cast",
    "country",
    "date_added",
    "release_year",
    "rating",
    "duration",
    "listed_in",
    "description",
}


def download_data() -> Path:
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATA_URL, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"Dataset download failed with HTTP {response.status}")
        payload = response.read()

    header = payload.decode("utf-8-sig").splitlines()[0]
    columns = set(header.split(","))
    if not EXPECTED_COLUMNS.issubset(columns):
        raise ValueError(f"Downloaded CSV has unexpected columns: {sorted(columns)}")

    RAW_FILE.write_bytes(payload)
    print(f"Downloaded {len(payload):,} bytes to {RAW_FILE}")
    return RAW_FILE


if __name__ == "__main__":
    download_data()
