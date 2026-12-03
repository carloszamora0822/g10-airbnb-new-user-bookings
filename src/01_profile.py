"""step 1: look at the data first. what does it look like, and where are the traps?
outputs: out/tables/profile_*.csv, out/figs/profile_*.png, out/facts_profile.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403

u = load_users()
tr, te = u[u.split == "train"], u[u.split == "test"]
s_users = set(load_sessions().user_id.dropna().unique())
u["has_sessions"] = u.id.isin(s_users)
tr, te = u[u.split == "train"], u[u.split == "test"]
bookers = tr[tr.booked == 1]
F = {}

# --- how big is it, and who has click logs? ---
F.update(n_train=len(tr), n_test=len(te), n_users_total=len(u),
         train_dates=[str(tr.date_account_created.min().date()), str(tr.date_account_created.max().date())],
         test_dates=[str(te.date_account_created.min().date()), str(te.date_account_created.max().date())],
         last_booking_date=str(tr.date_first_booking.max().date()),
         pct_train_with_sessions=round(100 * tr.has_sessions.mean(), 1),
         pct_test_with_sessions=round(100 * te.has_sessions.mean(), 1),
         n_train_with_sessions=int(tr.has_sessions.sum()), n_test_with_sessions=int(te.has_sessions.sum()),
         first_session_signup=str(tr[tr.has_sessions].date_account_created.min().date()))

# --- target: where do people go? ---
cd = tr.country_destination.value_counts().reindex(CLASSES)
cls = save_table(pd.DataFrame({"destination": cd.index, "users": cd.values,
                               "pct": (100 * cd / cd.sum()).round(2).values}), "profile_class_dist")
F.update(pct_ndf=float(cls.pct[0]), pct_us=float(cls.pct[1]),
         pct_ndf_plus_us=round(float(cls.pct[0] + cls.pct[1]), 1),
         pct_rest_10_countries=round(float(cls.pct[2:].sum()), 1),
         pct_us_among_bookers=round(100 * (bookers.country_destination == "US").mean(), 1))

# --- trap: date_first_booking is basically the answer in disguise! ---
F.update(pct_test_dfb_filled=round(100 * te.date_first_booking.notna().mean(), 1),
         dfb_missing_equals_ndf=bool(((tr.date_first_booking.isna()) == (tr.country_destination == "NDF")).all()))
lag = (bookers.date_first_booking - bookers.date_account_created).dt.days
F.update(median_days_signup_to_booking=float(lag.median()),
         pct_book_within_week=round(100 * lag.between(0, 7).mean(), 1))

# --- trap: age is a mess ---
a = tr.age
junk = pd.Series({
    "missing": a.isna().sum(), "under 18": (a < 18).sum(), "kept 18 to 90": a.between(18, 90).sum(),
    "91 to 104": a.between(90.5, 104.5).sum(), "105": (a == 105).sum(), "106 to 1899": a.between(105.5, 1899).sum(),
    "a birth year (1900 to 2000)": a.between(1900, 2000).sum(), "a recent year (2001+)": (a > 2000).sum()})
save_table(pd.DataFrame({"age_value": junk.index, "users": junk.values,
                         "pct": (100 * junk / len(tr)).round(2).values}), "profile_age_quality")
F.update(pct_age_missing_train=round(100 * a.isna().mean(), 1), pct_age_missing_test=round(100 * te.age.isna().mean(), 1),
         n_age_105=int((a == 105).sum()), n_age_2014=int((a == 2014).sum()),
         pct_age_junk=round(100 * (a.notna() & ~a.between(18, 90)).mean(), 1),
         pct_gender_unknown=round(100 * (tr.gender == "-unknown-").mean(), 1),
         median_age=float(tr.age_clean.median()))
hist = tr.age_clean.dropna().astype(int).value_counts().sort_index()
save_table(pd.DataFrame({"age": hist.index, "users": hist.values}), "profile_age_hist")

# --- over time: signups grow fast, and the share who never book creeps up ---
m = u.assign(month=u.date_account_created.dt.to_period("M").astype(str)).groupby(["month", "split"]).agg(
    signups=("id", "size"), ndf_rate=("country_destination", lambda s: (s == "NDF").mean() if s.notna().any() else np.nan))
m = m.reset_index()
m["ndf_rate"] = (100 * m.ndf_rate).round(1)
save_table(m, "profile_monthly")
yr = tr.groupby(tr.date_account_created.dt.year).country_destination.apply(lambda s: round(100 * (s == "NDF").mean(), 1))
F.update(ndf_rate_by_year={int(k): float(v) for k, v in yr.items()},
         signups_2014_h1=int(len(tr[tr.date_account_created >= "2014-01-01"])),
         signups_2013_h1=int(len(tr[(tr.date_account_created >= "2013-01-01") & (tr.date_account_created < "2013-07-01")])))

# --- who books? (booking rate by user trait) ---
def rate_by(col, top=None, order=None):
    g = tr.groupby(col).agg(users=("id", "size"), booking_rate=("booked", "mean"),
                            pct_us_of_bookers=("country_destination", lambda s: (s[s != "NDF"] == "US").mean()))
    g = g[g.users >= 200]
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    else:
        g = g.sort_values("users", ascending=False)
    if top:
        g = g.head(top)
    g["booking_rate"] = (100 * g.booking_rate).round(1)
    g["pct_us_of_bookers"] = (100 * g.pct_us_of_bookers).round(1)
    return save_table(g.reset_index(), f"profile_rate_by_{col}")

tr = tr.assign(age_band=age_band(tr.age_clean))
bands = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+", "missing"]
rb_age = rate_by("age_band", order=bands)
rb_gender = rate_by("gender")
rb_app = rate_by("signup_app")
rb_dev = rate_by("first_device_type")
rb_lang = rate_by("language", top=8)
rb_aff = rate_by("affiliate_channel")
rb_method = rate_by("signup_method")
F.update(booking_rate_overall=round(100 * tr.booked.mean(), 1),
         booking_rate_age_missing=float(rb_age.set_index("age_band").booking_rate["missing"]),
         booking_rate_age_known=round(100 * tr[tr.age_clean.notna()].booked.mean(), 1),
         booking_rate_gender_unknown=float(rb_gender.set_index("gender").booking_rate["-unknown-"]),
         booking_rate_by_app={r.signup_app: r.booking_rate for r in rb_app.itertuples()},
         pct_us_of_bookers_en=float(rb_lang.set_index("language").pct_us_of_bookers["en"]),
         pct_us_of_bookers_non_en=round(100 * (bookers[bookers.language != "en"].country_destination == "US").mean(), 1))

# --- where do bookers go, by age band? ---
bk = tr[tr.booked == 1]
ct = pd.crosstab(bk.age_band, bk.country_destination, normalize="index").reindex(index=bands, columns=CLASSES[1:])
save_table((100 * ct).round(1).reset_index(), "profile_dest_by_ageband")
F.update(pct_us_bookers_18_24=float(round(100 * ct.loc["18-24", "US"], 1)),
         pct_us_bookers_65p=float(round(100 * ct.loc["65+", "US"], 1)))

# --- missing values table ---
miss = pd.DataFrame({
    "column": ["age", "gender (unknown)", "first_affiliate_tracked", "date_first_booking", "click logs (sessions)"],
    "train_pct_missing": [100 * tr.age.isna().mean(), 100 * (tr.gender == "-unknown-").mean(),
                          100 * tr.first_affiliate_tracked.isna().mean(), 100 * tr.date_first_booking.isna().mean(),
                          100 * (1 - tr.has_sessions.mean())],
    "test_pct_missing": [100 * te.age.isna().mean(), 100 * (te.gender == "-unknown-").mean(),
                         100 * te.first_affiliate_tracked.isna().mean(), 100 * te.date_first_booking.isna().mean(),
                         100 * (1 - te.has_sessions.mean())]}).round(1)
save_table(miss, "profile_missing")
save_facts("profile", F)

# ---------- charts ----------
fig, ax = new_ax(7, 3.4, grid_axis="x")
colors = [SERIES[0] if c in ("NDF", "US") else GRAY for c in cls.destination]
ax.barh(cls.destination[::-1], cls.pct[::-1], color=colors[::-1], height=0.6)
for y, v in enumerate(cls.pct[::-1]):
    ax.text(v + 0.6, y, f"{v:.1f}%", va="center", color=INK2, fontsize=8)
ax.set_title("Where new users go first (train, n=213,451)", loc="left"); ax.set_xlabel("% of users")
save_fig(fig, "profile_class_dist")

fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 5), sharex=True)
mt = m[m.split == "train"]; ms = m[m.split == "test"]
a1.plot(mt.month, mt.signups, color=SERIES[0], lw=2); a1.plot(ms.month, ms.signups, color=SERIES[1], lw=2)
a1.set_title("New accounts per month (blue = train, orange = test period)", loc="left")
a2.plot(mt.month, mt.ndf_rate, color=SERIES[0], lw=2); a2.set_title("% who never book, by signup month", loc="left")
a2.set_xticks(range(0, len(m.month.unique()), 6)); a2.tick_params(axis="x", rotation=45)
for ax in (a1, a2):
    ax.grid(axis="x", visible=False)
save_fig(fig, "profile_monthly")

fig, ax = new_ax(7, 3.2)
ax.bar(hist.index, hist.values, color=SERIES[0], width=0.8)
ax.set_title(f"Ages we kept (18 to 90). {F['pct_age_missing_train']}% left it blank", loc="left"); ax.set_xlabel("age")
save_fig(fig, "profile_age_hist")

fig, ax = new_ax(7, 3.2)
cols = [SERIES[0]] * 6 + [SERIES[1]]
ax.bar(rb_age.age_band, rb_age.booking_rate, color=cols, width=0.55)
for x, v in enumerate(rb_age.booking_rate):
    ax.text(x, v + 1, f"{v:.0f}%", ha="center", color=INK2, fontsize=8)
ax.set_title("Booking rate by age band", loc="left"); ax.set_ylabel("% who booked")
save_fig(fig, "profile_rate_by_age")
print(json.dumps(F, indent=1))
