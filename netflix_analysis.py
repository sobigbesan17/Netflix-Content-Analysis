from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "netflix_titles.csv"
CLEAN_FILE = ROOT / "data" / "cleaned_netflix_titles.csv"
IMAGE_DIR = ROOT / "images"
REPORT_FILE = ROOT / "reports" / "netflix_insights.pdf"
RED = "#e50914"
DARK = "#171717"
LIGHT = "#f4f4f4"


def _split_values(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def clean_titles(data: pd.DataFrame) -> pd.DataFrame:
    required = {
        "show_id", "type", "title", "director", "cast", "country",
        "date_added", "release_year", "rating", "duration", "listed_in",
        "description",
    }
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    clean = data.drop_duplicates().copy()
    clean["show_id"] = clean["show_id"].astype("string").str.strip()
    clean = clean.drop_duplicates(subset="show_id", keep="first")

    for column in ("type", "title", "rating", "duration", "listed_in"):
        clean[column] = clean[column].astype("string").str.strip()

    for column in ("director", "cast", "country", "description"):
        clean[column] = clean[column].fillna("Unknown").astype("string").str.strip()
        clean[column] = clean[column].replace("", "Unknown")

    clean["country"] = clean["country"].apply(
        lambda value: ", ".join(_split_values(value)) if value != "Unknown" else "Unknown"
    )
    clean["genres"] = clean["listed_in"].apply(_split_values)
    clean["countries"] = clean["country"].apply(_split_values)
    clean["date_added"] = pd.to_datetime(clean["date_added"], errors="coerce")
    clean["release_year"] = pd.to_numeric(clean["release_year"], errors="coerce").astype("Int64")
    clean["duration_value"] = pd.to_numeric(
        clean["duration"].str.extract(r"(\d+)")[0], errors="coerce"
    ).astype("Int64")
    clean["duration_unit"] = clean["duration"].str.extract(r"([A-Za-z]+)$")[0].str.lower()
    clean["duration_unit"] = clean["duration_unit"].replace(
        {"min": "minutes", "season": "seasons"}
    )
    return clean


def load_clean_data(raw_file: Path = RAW_FILE) -> pd.DataFrame:
    if not raw_file.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_file}. Run `python src/download_data.py` first."
        )
    raw = pd.read_csv(raw_file)
    clean = clean_titles(raw)
    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_FILE, index=False, date_format="%Y-%m-%d")
    return clean


def _save_chart(fig: plt.Figure, filename: str) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", color=DARK, pad=12)
    ax.set_facecolor("white")
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=DARK, labelsize=12)
    ax.xaxis.label.set_color(DARK)
    ax.yaxis.label.set_color(DARK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def create_visualizations(df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "Arial",
            "font.size": 12,
            "axes.labelsize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "text.color": DARK,
        }
    )

    counts = df["type"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.pie(
        counts.values,
        labels=counts.index,
        colors=[RED, "#555555"][: len(counts)],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
        textprops={"color": DARK, "fontsize": 12},
    )
    ax.set_title("Netflix catalog: Movies vs TV Shows", loc="left", fontweight="bold")
    _save_chart(fig, "movies_vs_tvshows.png")

    country_counts = (
        df.explode("countries").query("countries != 'Unknown'")["countries"]
        .value_counts().head(10).sort_values()
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    country_counts.plot.barh(ax=ax, color=RED)
    _style_axis(ax, "Top 10 production countries")
    ax.set_xlabel("Titles (a title may count for multiple countries)")
    ax.set_ylabel("")
    _save_chart(fig, "content_by_country.png")

    genre_counts = (
        df.explode("genres").query("genres != ''")["genres"].value_counts().head(12).sort_values()
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    genre_counts.plot.barh(ax=ax, color="#555555")
    _style_axis(ax, "Most common genres")
    ax.set_xlabel("Titles (a title may belong to multiple genres)")
    ax.set_ylabel("")
    _save_chart(fig, "genre_distribution.png")

    release_counts = df["release_year"].dropna().astype(int).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    release_counts.loc[release_counts.index >= 1940].plot(ax=ax, color=RED, linewidth=2)
    _style_axis(ax, "Titles by original release year")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Titles")
    _save_chart(fig, "release_trends.png")

    rating_counts = df["rating"].fillna("Unknown").value_counts().head(12).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    rating_counts.plot.barh(ax=ax, color="#555555")
    _style_axis(ax, "Most common audience ratings")
    ax.set_xlabel("Titles")
    ax.set_ylabel("")
    _save_chart(fig, "rating_distribution.png")

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_counts = df["date_added"].dropna().dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(month_labels, month_counts.values, color=RED)
    _style_axis(ax, "Netflix additions by month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Titles added")
    _save_chart(fig, "monthly_additions.png")

    director_counts = (
        df.loc[df["director"] != "Unknown", "director"]
        .apply(_split_values).explode().value_counts().head(20).sort_values()
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    director_counts.plot.barh(ax=ax, color="#555555")
    _style_axis(ax, "Directors with the most catalog titles")
    ax.set_xlabel("Titles")
    ax.set_ylabel("")
    _save_chart(fig, "top_directors.png")

    actor_counts = (
        df.loc[df["cast"] != "Unknown", "cast"]
        .apply(_split_values).explode().value_counts().head(20).sort_values()
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    actor_counts.plot.barh(ax=ax, color=RED)
    _style_axis(ax, "Actors with the most catalog titles")
    ax.set_xlabel("Titles")
    ax.set_ylabel("")
    _save_chart(fig, "top_actors.png")
