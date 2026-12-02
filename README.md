# Netflix Content Analysis
[![View PDF Report](https://img.shields.io/badge/View-Netflix_Insights_PDF-red?style=for-the-badge&logo=adobeacrobatreader)](https://github.com/sobigbesan17/Netflix-Content-Analysis/blob/main/netflix-content-analysis/reports/netflix_insights.pdf)

![Netflix logo](netflix-content-analysis/assets/branding/netflix-logo.png)

This project explores Netflix movie and TV-show catalog metadata. It downloads a public CSV, cleans the data, looks at how the catalog is made up, creates eight charts, and produces a short PDF of findings.

> **Scope note:** This dataset covers catalog metadata only. It does not include Netflix viewing, subscriber, revenue, or recommendation data, so it cannot tell us what audiences prefer or whether catalog choices affect retention or other outcomes.

## Brand image

The Netflix N-mark image is stored in `assets/branding/netflix-logo.png`. It was provided as a local image file, and its original public URL was not included. It is used as a project visual and does not imply Netflix sponsorship or endorsement.

## Project overview

This project takes a raw title-level CSV and turns it into a cleaned dataset, an exploratory analysis, charts, and questions for further research.

## Business problem

How does the catalog break down by format, country, genre, rating, and time? This analysis describes the catalog and can help guide further questions about content planning. Title counts alone do not show popularity or profitability.

## Dataset description

The downloaded snapshot has one row per title and includes these fields:

| Column | Description |
|---|---|
| `show_id` | Unique content ID |
| `type` | Movie or TV Show |
| `title` | Content title |
| `director` | Director name(s) |
| `cast` | Main cast |
| `country` | Production country/countries |
| `date_added` | Date added to Netflix |
| `release_year` | Original release year |
| `rating` | Content rating |
| `duration` | Movie runtime or TV seasons |
| `listed_in` | Catalog categories and genres |
| `description` | Short synopsis |

`data/raw/netflix_titles.csv` is downloaded from a public mirror hosted by [Hugging Face](https://huggingface.co/datasets/HaDo25678/Lab4_netflix_titles). The mirror is based on the commonly used Netflix Movies and TV Shows dataset, which is also distributed on [Kaggle](https://www.kaggle.com/datasets/shivamb/netflix-shows). Dataset contents and completeness can vary between snapshots. Raw and cleaned CSV files are excluded from version control, so run the downloader to fetch the source data.

## Data cleaning

`src/netflix_analysis.py` prepares the data by:

- Removing exact duplicate rows and duplicate `show_id` records.
- Replacing missing director, cast, country, and description values with `Unknown`.
- Trimming whitespace and standardizing comma-separated country and genre values.
- Parsing `date_added` as a date and `release_year` as a nullable integer.
- Splitting genres and countries into lists for analysis.
- Extracting the numeric duration and its unit into separate fields.
- Saving the result as `data/cleaned_netflix_titles.csv`.

Dates, ratings, and durations that are missing from the source are left missing rather than filled with guessed values.

## Exploratory analysis

The analysis looks at:

1. Which countries are listed most often?
2. How many titles are Movies and how many are TV Shows?
3. Which genres and content ratings appear most often?
4. How are titles distributed by original release year?
5. Which months have the most recorded additions?
6. Which directors and actors appear most often?
7. How do recent release counts compare for Movies and TV Shows?

Country and genre counts are non-exclusive: a title linked to multiple countries or genres is counted under each one.

## Visualizations

Running the analysis creates eight charts:

![Movies vs TV Shows](netflix-content-analysis/images/movies_vs_tvshows.png)

![Top production countries](netflix-content-analysis/images/content_by_country.png)

![Most common genres](netflix-content-analysis/images/genre_distribution.png)

![Titles by release year](netflix-content-analysis/images/release_trends.png)

![Content ratings](netflix-content-analysis/images/rating_distribution.png)

![Additions by month](netflix-content-analysis/images/monthly_additions.png)

![Top directors](images/top_directors.png)

![Top actors](images/top_actors.png)

The PDF is saved to `reports/netflix_insights.pdf`.

## Notebooks

The notebooks follow a cleaning → EDA → visualization workflow and use the same project functions as the command-line analysis:

- `notebooks/01_data_cleaning.ipynb`
- `notebooks/02_eda.ipynb`
- `notebooks/03_visualizations.ipynb`

## Run the project

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/download_data.py
python src/netflix_analysis.py
