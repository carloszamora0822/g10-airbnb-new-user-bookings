"""step 2: turn the raw tables into one row per user (that's what every model needs).
users table -> profile/signup/marketing columns. 10.6M click rows -> counts per user.
outputs: out/features.parquet, out/tables/features_catalog.csv, out/feature_groups.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403

u = load_users()
is_tr = (u.split == "train").values
X = pd.DataFrame({"id": u.id, "split": u.split, "date_account_created": u.date_account_created,
                  "country_destination": u.country_destination, "booked": u.booked})
groups, cols = {}, {}  # feature -> group name (used later to see which groups matter)

def add(name, values, group):
    cols[name] = np.asarray(values, dtype=np.float32)
    groups[name] = group

# ---- numeric user columns ----
add("age", u.age_clean.fillna(-1), "Profile")              # -1 = missing (trees can split on it)
add("age_missing", u.age_clean.isna().astype(int), "Profile")
add("signup_weekday", u.date_account_created.dt.day_of_week, "Signup")
add("first_active_hour", u.first_active.dt.hour, "Signup")
add("days_active_before_signup",
    (u.date_account_created - u.first_active.dt.normalize()).dt.days.clip(lower=0, upper=365), "Signup")
# no month/year columns on purpose: test users signed up jul to sep 2014, months our click-era training data never sees

# ---- categorical columns -> one-hot, same as the practice project (super rare values get pooled into "rare") ----
CATS = {"gender": "Profile", "signup_method": "Signup", "signup_flow": "Signup", "language": "Signup",
        "signup_app": "Signup", "first_device_type": "Signup", "first_browser": "Signup",
        "affiliate_channel": "Marketing", "affiliate_provider": "Marketing", "first_affiliate_tracked": "Marketing"}
min_count = int(0.001 * is_tr.sum())
for col, grp in CATS.items():
    v = u[col].astype(str).replace({"nan": "missing"}).fillna("missing")
    counts = v[is_tr].value_counts()
    v = v.where(v.isin(counts[counts >= min_count].index), "rare")
    for level in sorted(v.unique()):
        add(f"{col}={level}", (v == level).astype(np.int8).values, grp)

# ---- click logs -> counts per user. log1p so one power user with 2000 clicks doesn't drown everyone out ----
s = load_sessions()
s["action_type"] = s.action_type.cat.add_categories(["none"]).fillna("none")
DEVICE = {"Mac Desktop": "desktop", "Windows Desktop": "desktop", "Linux Desktop": "desktop", "Chromebook": "desktop",
          "iPhone": "phone", "Android Phone": "phone", "iPodtouch": "phone", "Windows Phone": "phone",
          "Blackberry": "phone", "Opera Phone": "phone", "iPad Tablet": "tablet/app", "Tablet": "tablet/app",
          "Android App Unknown Phone/Tablet": "tablet/app"}
s["device_group"] = s.device_type.astype(str).map(DEVICE).fillna("unknown")

g = s.groupby("user_id", observed=True)
vol = g.agg(events=("action_type", "size"), unique_actions=("action", "nunique"),
            unique_details=("action_detail", "nunique"), secs_total=("secs_elapsed", "sum"),
            secs_median=("secs_elapsed", "median"), secs_max=("secs_elapsed", "max"))
vol["hours_total"] = vol.pop("secs_total") / 3600

def count_table(col, keep=None, prefix=None):
    sub = s if keep is None else s[s[col].isin(keep)]
    t = sub.groupby(["user_id", col], observed=True).size().unstack(fill_value=0)
    t.columns = [f"{prefix or col}={c}" for c in t.columns]
    return t

TOP_ACTIONS, TOP_DETAILS = 60, 40
top_a = s.action.value_counts().head(TOP_ACTIONS).index
top_d = s.action_detail.value_counts().head(TOP_DETAILS).index
blocks = {
    "Clicks: volume": vol,
    "Clicks: action type": count_table("action_type", prefix="type"),
    "Clicks: top actions": count_table("action", keep=top_a, prefix="act"),
    "Clicks: top details": count_table("action_detail", keep=top_d, prefix="detail"),
    "Clicks: device": count_table("device_group", prefix="device"),
}
add("has_sessions", u.id.isin(vol.index).astype(int).values, "Clicks: volume")
for grp, t in blocks.items():
    t = np.log1p(t.reindex(u.id).fillna(0)).reset_index(drop=True)
    for c in t.columns:
        add(f"log_{c}" if grp == "Clicks: volume" else c, t[c].values, grp)

coverage = float(s.action.isin(top_a).mean())
X = pd.concat([X, pd.DataFrame(cols)], axis=1)
X.to_parquet(OUT / "features.parquet", index=False)
(OUT / "feature_groups.json").write_text(json.dumps(groups, indent=1))

cat = pd.Series(groups).rename("group").reset_index().rename(columns={"index": "feature"})
examples = cat.groupby("group").feature.apply(lambda f: ", ".join(f.head(3)))
catalog = cat.groupby("group").size().rename("features").to_frame().join(examples.rename("examples"))
catalog = catalog.reindex(["Profile", "Signup", "Marketing", "Clicks: volume", "Clicks: action type",
                           "Clicks: top actions", "Clicks: top details", "Clicks: device"]).reset_index()
save_table(catalog, "features_catalog")
save_facts("features", {"n_features": len(groups), "n_click_rows": len(s), "n_users_rows": len(u),
                        "n_user_features": int(sum(not v.startswith("Clicks") for v in groups.values())),
                        "n_click_features": int(sum(v.startswith("Clicks") for v in groups.values())),
                        "top_actions_kept": TOP_ACTIONS, "top_details_kept": TOP_DETAILS,
                        "pct_click_rows_covered_by_top_actions": round(100 * coverage, 1),
                        "n_distinct_actions": int(s.action.nunique())})
print(catalog.to_string(), "\nfeatures:", len(groups), "| top-60 actions cover", round(100 * coverage, 1), "% of clicks")
