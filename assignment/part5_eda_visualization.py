"""
PART 5 — Exploratory Data Analysis & Visualisation                (15 points)
==============================================================================
Course topics: 12 EDA Workflow (overview, univariate, bivariate, multivariate),
               13 Matplotlib (line/bar/hist/scatter, subplots, customisation),
               14 Seaborn (distributions, box/violin, heatmaps)

Scenario
--------
Use ``data/titanic.csv`` to answer: *who survived the Titanic disaster, and
why?* You will compute grouped survival rates and build charts.

Rules for every plotting function
---------------------------------
- Create the figure yourself: ``fig, ax = plt.subplots(...)`` and draw on ``ax``
  (for seaborn pass ``ax=ax``).
- Every axes must have a non-empty title, x-label and y-label.
- RETURN the ``matplotlib.figure.Figure`` (do not call ``plt.show()``).
- If ``save_path`` is given, save the figure there with ``fig.savefig``.

Run your code:      python -m assignment.part5_eda_visualization
                    (charts are written to the outputs/ folder)
Run the tests:      pytest tests/test_part5_eda_visualization.py -v
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, not to a window (needed for CI)

from pathlib import Path
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402,F401
import seaborn as sns  # noqa: E402,F401

from assignment.paths import OUTPUT_DIR, TITANIC_CSV  # noqa: E402

def save_fig(fig, save_path):
    """Function to save a figure when save_path is provided"""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)

def load_titanic(path=TITANIC_CSV):
    """Load the Titanic dataset into a DataFrame."""
    return pd.read_csv(path)


def survival_rate_by(df, column):
    """Survival rate (%) for each group in ``column``.

    Return a Series indexed by the group values (sorted by index), values are
    the mean of ``Survived`` * 100, rounded to 2 decimals.

    Example: survival_rate_by(df, "Sex") -> female ~74.2, male ~18.89
    """
    rates = df.groupby(column, observed=False)["Survived"].mean() * 100
    return rates.round(2).sort_index()


def add_age_group(df):
    """Return a copy of ``df`` with a new ``AgeGroup`` column created with
    ``pd.cut`` using these bins and labels:

        bins   = [0, 12, 18, 35, 60, 120]
        labels = ["Child", "Teen", "Young Adult", "Adult", "Senior"]

    Passengers with missing Age get a missing AgeGroup.
    """
    result = df.copy()
    bins   = [0, 12, 18, 35, 60, 120]
    labels = ["Child", "Teen", "Young Adult", "Adult", "Senior"]
    result["AgeGroup"] = pd.cut(result["Age"], bins = bins, labels = labels)
    return result


def plot_age_distribution(df, save_path=None):
    """Histogram of passenger Age (drop missing ages first), 30 bins."""
    fig, ax = plt.subplots()
    ages = df["Age"].dropna()
    ax.hist(ages, bins=30, edgecolor="black")
    ax.set_title("Passenger Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    save_fig(fig, save_path)
    return fig


def plot_survival_by_class(df, save_path=None):
    """Bar chart of survival rate (%) for each Pclass (exactly 3 bars).

    Bonus (not graded): add value labels on top of each bar.
    """
    fig, ax = plt.subplots()
    rates = survival_rate_by(df, "Pclass")
    bars = ax.bar(rates.index.astype(str), rates.values)
    ax.set_title("Survival Rate by Passenger Class")
    ax.set_xlabel("Passenger Class (Pclass)")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0,100)
    ax.bar_label(bars, fmt="%.1 f%%", padding= 3)
    save_fig(fig, save_path)
    return fig


def plot_fare_by_class(df, save_path=None):
    """Seaborn box plot of Fare (y) for each Pclass (x)."""
    fig, ax = plt.subplots()
    sns.boxenplot(data=df, x="Pclass", y="Fare" , ax=ax)
    ax.set_title("Fare Distribution by Passenger Class")
    ax.set_xlabel("Passenger Class (Pclass)")
    ax.set_ylabel("Fare")
    save_fig(fig, save_path)
    return fig


def plot_age_vs_fare(df, save_path=None):
    """Scatter plot of Age (x) vs Fare (y), coloured by Survived.

    Include a legend so the reader knows which colour means survived.
    """
    fig, ax = plt.subplots()
    for survived_val, label in [(0, "Did Not Survive"), (1, "Survived")]:
        subset = df[df["Survived"] == survived_val]
        ax.scatter(subset["Age"], subset["Fare"], label=label, alpha = 0.6)
    ax.set_title("Age vs Fare by Survival Status")
    ax.set_xlabel("Age")
    ax.set_ylabel("Fare")
    ax.legend(title = "Outcome")
    save_fig(fig, save_path)
    return fig


def plot_correlation_heatmap(df, save_path=None):
    """Seaborn heatmap of the correlation matrix of the NUMERIC columns
    (excluding PassengerId), annotated with values (``annot=True``).

    Note: a heatmap's axes have no x/y-label by default; set them anyway,
    e.g. "Feature".
    """
    fig, ax = plt.subplots(figsize = (8,6))
    numeric_df = df.select_dtypes(include = "number"). drop(
        columns = ["PassengerId"], errors="ignore"
    )
    corr= numeric_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation")
    ax.set_xlabel ("Feature")
    ax.set_ylabel("Feature")
    save_fig(fig,save_path)
    return fig


def create_dashboard(df, save_path=OUTPUT_DIR / "eda_dashboard.png"):
    """Build ONE figure with a 2 x 2 grid of subplots summarising the data:

        [0, 0] Age histogram          [0, 1] Survival rate by Sex (bar)
        [1, 0] Survival rate by Pclass [1, 1] Fare box plot by Pclass

    - Give the whole figure a title with ``fig.suptitle(...)``.
    - Every subplot needs a title, x-label and y-label.
    - Call ``fig.tight_layout()``.
    - Save to ``save_path`` (create the folder if needed) and return the Figure.
    """
    fig, axes = plt.subplots(2,2, figsize=(12, 10))

    # [0,0] Age Histogram
    axes[0,0].hist(df["Age"].dropna(), bins=30, edgecolor = "black")
    axes[0,0].set_title("Age Distribution")
    axes[0,0].set_xlabel("Age")
    axes[0,0].set_ylabel("Count")

    # [0,1] Survival rate by Sex (bar)
    sex_rates = survival_rate_by(df,"Sex")
    axes[0,1].bar(sex_rates.index.astype(str), sex_rates.values)
    axes[0,1].set_title("Survival Rate by Sex")
    axes[0,1].set_xlabel("Sex")
    axes[0,1].set_ylabel("Survival Rate (%)")
    axes[0,1].set_ylim(0,100)

    # [1,0] Survival rate by Pclass (bar)
    pclass_rates = survival_rate_by(df,"Pclass")
    axes[1,0].bar(pclass_rates.index.astype(str), pclass_rates.values)
    axes[1,0].set_title("Survival Rate by Passenger Class(Pclass)")
    axes[1,0].set_xlabel("Passenger Class")
    axes[1,0].set_ylabel("Survival Rate(%)")
    axes[1,0].set_ylim(0,100)

    # [1,1] Fare box plot by Pclass
    sns.boxplot(data=df, x="Pclass", y="Fare",ax=axes[1,1])
    axes[1,1].set_title("Fare by Passenger Class")
    axes[1,1].set_xlabel("Passenger Class")
    axes[1,1].set_ylabel("Fare")

    fig.suptitle("Titanic Exploratory Data Analysis Dashboard", fontsize=14)
    fig.tight_layout()
    save_fig(fig,save_path)
    return fig


if __name__ == "__main__":
    titanic = load_titanic()
    print(survival_rate_by(titanic, "Sex"))
    print(survival_rate_by(titanic, "Pclass"))
    print(survival_rate_by(add_age_group(titanic), "AgeGroup"))

    OUTPUT_DIR.mkdir(exist_ok=True)
    plot_age_distribution(titanic, OUTPUT_DIR / "age_distribution.png")
    plot_survival_by_class(titanic, OUTPUT_DIR / "survival_by_class.png")
    plot_fare_by_class(titanic, OUTPUT_DIR / "fare_by_class.png")
    plot_age_vs_fare(titanic, OUTPUT_DIR / "age_vs_fare.png")
    plot_correlation_heatmap(titanic, OUTPUT_DIR / "correlation_heatmap.png")
    create_dashboard(titanic)
    plt.close("all")
    print("Charts saved to", OUTPUT_DIR)
