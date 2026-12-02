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
