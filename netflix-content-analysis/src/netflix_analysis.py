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


def build_insights(df: pd.DataFrame) -> list[str]:
    types = df["type"].value_counts()
    movie_share = 100 * types.get("Movie", 0) / max(len(df), 1)
    country_counts = (
        df.explode("countries").query("countries != 'Unknown'")["countries"].value_counts()
    )
    genre_counts = df.explode("genres")["genres"].value_counts()
    tv_yearly = (
        df.loc[df["type"] == "TV Show"].groupby("release_year").size()
    )
    movie_yearly = (
        df.loc[df["type"] == "Movie"].groupby("release_year").size()
    )
    top_country = country_counts.index[0] if not country_counts.empty else "Unknown"
    top_genre = genre_counts.index[0] if not genre_counts.empty else "Unknown"
    peak_year = int(df["release_year"].value_counts().idxmax()) if df["release_year"].notna().any() else "Unknown"
    tv_recent = int(tv_yearly.loc[tv_yearly.index >= 2015].sum())
    movie_recent = int(movie_yearly.loc[movie_yearly.index >= 2015].sum())

    return [
        f"Movies represent {movie_share:.1f}% of titles in this dataset snapshot. "
        "Review format mix against audience demand and completion metrics before changing the slate.",
        f"{top_country} is the most frequently listed production country. "
        "Country fields can contain multiple countries per title, so counts are non-exclusive.",
        f"{top_genre} is the most common listed genre. "
        "Use genre-level engagement and regional performance to prioritize acquisitions.",
        f"The most common release year in this snapshot is {peak_year}. "
        "Release year is not the same as the date content was added to Netflix.",
        f"For titles released since 2015, the catalog contains {tv_recent:,} TV Shows and "
        f"{movie_recent:,} Movies. Compare retention and viewing hours before prioritizing either format.",
    ]


def create_insights_report(df: pd.DataFrame) -> None:
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
        }
    )
    page_width, page_height = 8.27, 11.69
    charts = {
        "format": IMAGE_DIR / "movies_vs_tvshows.png",
        "countries": IMAGE_DIR / "content_by_country.png",
        "genres": IMAGE_DIR / "genre_distribution.png",
        "releases": IMAGE_DIR / "release_trends.png",
        "ratings": IMAGE_DIR / "rating_distribution.png",
        "months": IMAGE_DIR / "monthly_additions.png",
        "directors": IMAGE_DIR / "top_directors.png",
        "actors": IMAGE_DIR / "top_actors.png",
    }

    def add_header(fig: plt.Figure, section: str, page: int) -> None:
        fig.patches.append(
            plt.Rectangle(
                (0, 0.925), 1, 0.075, transform=fig.transFigure,
                facecolor=DARK, edgecolor="none", zorder=-1,
            )
        )
        logo_ax = fig.add_axes((0.075, 0.929, 0.055, 0.064))
        logo_ax.imshow(plt.imread(ROOT / "assets" / "branding" / "netflix-logo.png"))
        logo_ax.axis("off")
        logo_ax.patch.set_alpha(0)
        fig.text(
            0.14, 0.948, "NETFLIX", fontsize=20, weight="bold",
            color="white", va="center", fontfamily="Arial",
        )
        fig.text(
            0.925, 0.948, section.upper(), fontsize=9, weight="bold",
            color="white", ha="right", va="center",
        )
        fig.text(
            0.925, 0.025, f"INDEPENDENT CATALOG ANALYSIS  •  {page:02d}",
            fontsize=7, color="#777777", ha="right",
        )
        fig.lines.append(
            plt.Line2D([0.075, 0.925], [0.055, 0.055], transform=fig.transFigure,
                       color="#dddddd", linewidth=0.7)
        )

    def add_chart(
        fig: plt.Figure,
        key: str,
        title: str,
        rect: tuple[float, float, float, float],
    ) -> None:
        ax = fig.add_axes(rect)
        image = plt.imread(charts[key])
        ax.imshow(image, interpolation="lanczos")
        ax.set_title(title, fontsize=12, loc="left", fontweight="bold", color=DARK, pad=8)
        ax.axis("off")

    def new_page(section: str, page: int) -> plt.Figure:
        fig = plt.figure(figsize=(page_width, page_height), facecolor="white")
        add_header(fig, section, page)
        return fig

    def add_kpi(
        fig: plt.Figure,
        x: float,
        y: float,
        width: float,
        label: str,
        value: str,
    ) -> None:
        card = plt.Rectangle(
            (x, y), width, 0.105, transform=fig.transFigure,
            facecolor=LIGHT, edgecolor="#e6e6e6", linewidth=0.8,
            zorder=-1,
        )
        fig.patches.append(card)
        fig.text(x + 0.12 * width, y + 0.064, value, fontsize=16,
                 weight="bold", color=DARK, va="center")
        fig.text(x + 0.12 * width, y + 0.027, label.upper(), fontsize=7,
                 color="#666666", va="center")

    total = len(df)
    movies = int((df["type"] == "Movie").sum())
    shows = int((df["type"] == "TV Show").sum())
    countries_count = (
        df.explode("countries").query("countries != 'Unknown'")["countries"].nunique()
    )
    genres_count = df.explode("genres")["genres"].nunique()
    movie_share = 100 * movies / max(total, 1)
    insights = build_insights(df)

    with PdfPages(REPORT_FILE) as pdf:
        fig = new_page("Executive summary", 1)
        fig.text(0.075, 0.86, "CONTENT", fontsize=30, weight="bold", color=DARK)
        fig.text(0.075, 0.81, "ANALYSIS", fontsize=30, weight="bold", color=RED)
        fig.text(
            0.075, 0.775,
            "A descriptive review of the Netflix title catalog",
            fontsize=12, color="#555555",
        )
        fig.text(
            0.075, 0.738,
            "Independent analysis  |  Catalog metadata snapshot",
            fontsize=9, color="#777777",
        )

        gap = 0.012
        card_width = (0.85 - 4 * gap) / 5
        for index, (label, value) in enumerate(
            [
                ("Titles", f"{total:,}"),
                ("Movies", f"{movies:,}"),
                ("TV Shows", f"{shows:,}"),
                ("Countries", f"{countries_count:,}"),
                ("Genres", f"{genres_count:,}"),
            ]
        ):
            add_kpi(fig, 0.075 + index * (card_width + gap), 0.60, card_width, label, value)

        add_chart(fig, "format", "Catalog format mix", (0.12, 0.30, 0.76, 0.25))
        fig.text(
            0.075, 0.225, "AT A GLANCE", fontsize=10, weight="bold", color=RED,
        )
        fig.text(
            0.075, 0.185,
            f"Movies make up {movie_share:.1f}% of the titles in this snapshot. "
            "Country and genre counts may include multiple values per title.",
            fontsize=10, color=DARK, wrap=True,
        )
        fig.text(
            0.075, 0.105,
            "This report summarizes catalog metadata only. It does not measure viewing, "
            "subscriber behavior, availability today, or business performance.",
            fontsize=8, color="#666666", wrap=True,
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Catalog profile", 2)
        fig.text(0.075, 0.89, "Catalog profile", fontsize=20, weight="bold", color=DARK)
        fig.text(
            0.075, 0.855, "Format, genre, and audience rating distribution",
            fontsize=10, color="#666666",
        )
        add_chart(fig, "format", "Movies and TV Shows", (0.10, 0.55, 0.38, 0.27))
        add_chart(fig, "genres", "Most common genres", (0.52, 0.53, 0.38, 0.30))
        add_chart(fig, "ratings", "Audience ratings", (0.12, 0.16, 0.76, 0.32))
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Geographic profile", 3)
        fig.text(0.075, 0.89, "Where titles are produced", fontsize=20,
                 weight="bold", color=DARK)
        fig.text(
            0.075, 0.855,
            "Top production countries in the catalog snapshot",
            fontsize=10, color="#666666",
        )
        add_chart(fig, "countries", "Top production countries", (0.09, 0.26, 0.82, 0.55))
        fig.text(
            0.09, 0.18,
            "A title linked to more than one country is counted once for each country listed.",
            fontsize=8, color="#666666",
        )
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Time trends", 4)
        fig.text(0.075, 0.89, "Catalog timing", fontsize=20, weight="bold", color=DARK)
        fig.text(
            0.075, 0.855,
            "Original release years and recorded additions are distinct timelines",
            fontsize=10, color="#666666",
        )
        add_chart(fig, "releases", "Titles by original release year",
                  (0.12, 0.49, 0.76, 0.31))
        add_chart(fig, "months", "Titles added by month",
                  (0.12, 0.12, 0.76, 0.29))
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Directors", 5)
        fig.text(0.075, 0.89, "Directors in the catalog", fontsize=20,
                 weight="bold", color=DARK)
        fig.text(
            0.075, 0.855, "Top 20 directors by title count",
            fontsize=10, color="#666666",
        )
        add_chart(fig, "directors", "Titles by director", (0.09, 0.12, 0.82, 0.70))
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Cast", 6)
        fig.text(0.075, 0.89, "Actors in the catalog", fontsize=20,
                 weight="bold", color=DARK)
        fig.text(
            0.075, 0.855, "Top 20 actors by title count",
            fontsize=10, color="#666666",
        )
        add_chart(fig, "actors", "Titles by actor", (0.09, 0.12, 0.82, 0.70))
        pdf.savefig(fig)
        plt.close(fig)

        fig = new_page("Findings and recommendations", 7)
        fig.text(0.075, 0.89, "Findings and recommendations", fontsize=19,
                 weight="bold", color=DARK)
        fig.text(
            0.075, 0.855,
            "Descriptive observations to guide further analysis",
            fontsize=10, color="#666666",
        )
        y = 0.79
        for index, insight in enumerate(insights, start=1):
            fig.text(
                0.09, y, f"{index:02d}", fontsize=14, weight="bold",
                color=RED, va="top",
            )
            fig.text(
                0.16, y, insight, fontsize=10, color=DARK, va="top",
                wrap=True,
            )
            y -= 0.125
        fig.text(
            0.075, 0.125,
            "SOURCE & LIMITATIONS",
            fontsize=9, weight="bold", color=RED,
        )
        fig.text(
            0.075, 0.095,
            "Source: public Netflix titles dataset mirror hosted on Hugging Face, based on the "
            "Netflix Movies and TV Shows catalog dataset. Snapshot contents may vary. "
            "The brand image was user-supplied; its original URL was not provided. "
            "This dataset contains descriptive metadata only; recommendations should be tested "
            "against viewing, retention, regional, and cost data.",
            fontsize=8, color="#666666", wrap=True,
        )
        pdf.savefig(fig)
        plt.close(fig)


def run_analysis() -> pd.DataFrame:
    df = load_clean_data()
    create_visualizations(df)
    create_insights_report(df)
    print(f"Analyzed {len(df):,} titles.")
    print(f"Cleaned data: {CLEAN_FILE}")
    print(f"Charts: {IMAGE_DIR}")
    print(f"Report: {REPORT_FILE}")
    return df


if __name__ == "__main__":
    run_analysis()
