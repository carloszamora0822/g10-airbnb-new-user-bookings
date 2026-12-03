"""shared stuff every script uses: paths, loading + cleaning, the kaggle metric, and plot style.
keeping it all here means a rule (like how we clean age) only lives in one place"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "out"
FIGS, TABLES = OUT / "figs", OUT / "tables"
for d in (FIGS, TABLES):
    d.mkdir(parents=True, exist_ok=True)

SEED = 41403  # our course number :) keeps every random step repeatable
CLASSES = ["NDF", "US", "other", "FR", "IT", "GB", "ES", "CA", "DE", "NL", "AU", "PT"]
VALID_START = "2014-04-01"   # newest 3 months of training users = our "fake test set"
SESSION_ERA = "2014-01-01"   # click logs only exist for people who signed up from here on
AGE_MIN, AGE_MAX = 18, 90    # airbnb is 18+, and past 90 is mostly junk

# ---------- loading + cleaning ----------
def load_users():
    """train + test users in one frame (test rows have country_destination = NaN)"""
    tr = pd.read_csv(DATA / "train_users_2.csv")
    te = pd.read_csv(DATA / "test_users.csv")
    tr["split"], te["split"] = "train", "test"
    u = pd.concat([tr, te], ignore_index=True)
    u["date_account_created"] = pd.to_datetime(u["date_account_created"])
    u["first_active"] = pd.to_datetime(u["timestamp_first_active"].astype(str), format="%Y%m%d%H%M%S")
    u["date_first_booking"] = pd.to_datetime(u["date_first_booking"])
    u["age_clean"] = clean_age(u["age"])
    u["booked"] = (u["country_destination"] != "NDF").astype(float).where(u["split"] == "train")
    return u


def clean_age(age: pd.Series) -> pd.Series:
    """airbnb requires 18+, and ages above 90 are mostly placeholders (105, 110)
    or someone typing a year into the box (yes, 2014!). anything outside 18 to 90 becomes missing"""
    return age.where(age.between(AGE_MIN, AGE_MAX))


def age_band(age: pd.Series) -> pd.Series:
    bins = [17, 24, 34, 44, 54, 64, 90]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    return pd.cut(age, bins=bins, labels=labels).cat.add_categories("missing").fillna("missing").astype(str)


def load_sessions():
    return pd.read_csv(
        DATA / "sessions.csv", engine="pyarrow",
        dtype={c: "category" for c in ["action", "action_type", "action_detail", "device_type"]},
    )

# ---------- the kaggle metric ----------
def ndcg_at_5(y_true, proba, classes=CLASSES):
    """ndcg@5 with one right answer per user: 1 point if our 1st guess is right,
    1/log2(3)=0.63 if 2nd, 0.5 if 3rd, 0.43 if 4th, 0.39 if 5th, otherwise 0"""
    top5 = np.argsort(-proba, axis=1)[:, :5]
    hits = np.asarray(classes)[top5] == np.asarray(y_true)[:, None]
    return float((hits / np.log2(np.arange(2, 7))).sum(axis=1).mean())


def top1_accuracy(y_true, proba, classes=CLASSES):
    return float((np.asarray(classes)[proba.argmax(axis=1)] == np.asarray(y_true)).mean())

# ---------- saving results (all the numbers end up in out/facts.json) ----------
def save_facts(name: str, facts: dict):
    path = OUT / f"facts_{name}.json"
    path.write_text(json.dumps(facts, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    merged = {}
    for f in sorted(OUT.glob("facts_*.json")):
        merged[f.stem.removeprefix("facts_")] = json.loads(f.read_text())
    (OUT / "facts.json").write_text(json.dumps(merged, indent=2))


def save_table(df: pd.DataFrame, name: str, index=False):
    df.to_csv(TABLES / f"{name}.csv", index=index)
    return df

# ---------- plot style (same colors on every chart) ----------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GRAY = "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def new_ax(w=7, h=3.6, grid_axis="y"):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    return fig, ax


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    plt.close(fig)
