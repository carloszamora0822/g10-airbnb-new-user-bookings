"""step 3: patterns, no model and no labels used to build them.
 (a) association rules {did action} -> {booked}, scored by support, confidence and lift (ch6)
 (b) k-means user groups from click behavior (ch10), drawn in 2d with pca (ch3)
outputs: out/tables/patterns_*.csv, out/figs/patterns_*.png, out/facts_patterns.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

u = load_users()
tr = u[u.split == "train"].set_index("id")
s = load_sessions()
s = s[s.user_id.isin(tr.index)]
pop = s.user_id.unique()
booked = tr.booked.loc[pop]
P_BOOK = float(booked.mean())
F = {"n_session_users": len(pop), "p_book_session_users": round(100 * P_BOOK, 1)}

# ===================== (a) association rules =====================
MIN_SUPPORT = 0.02  # an action needs >= 2% of users to count, otherwise one-off actions top the list
# heads up: some actions ARE the booking (or its paperwork). they get high lift for free, so we label them
BOOKING_FLOW = {"requested", "pending", "at_checkpoint", "agree_terms_check", "complete_status",
                "complete_redirect", "travel_plans_current", "itinerary", "receipt", "change_trip_characteristics"}
VERIFICATION = {"verify", "jumio_redirect", "jumio_token", "kba", "kba_update", "identity", "edit_verification",
                "request_new_confirm_email", "confirm_email", "phone_verification_success", "phone_number_widget"}
users_by_action = s.groupby("action", observed=True).user_id.unique()
dominant_type = s.groupby("action", observed=True).action_type.agg(
    lambda x: x.value_counts().index[0] if x.notna().any() else "none")
rows = []
for action, users in users_by_action.items():
    support = len(users) / len(pop)
    if support < MIN_SUPPORT:
        continue
    confidence = float(booked.loc[users].mean())
    kind = ("booking itself" if action in BOOKING_FLOW or dominant_type.get(action) in ("booking_request", "booking_response")
            else "ID / paperwork" if action in VERIFICATION else "browsing signal")
    rows.append({"action": action, "kind": kind, "support_pct": round(100 * support, 1),
                 "rule_support_pct": round(100 * support * confidence, 1),
                 "confidence_pct": round(100 * confidence, 1), "lift": round(confidence / P_BOOK, 2)})
rules = save_table(pd.DataFrame(rows).sort_values("lift", ascending=False), "patterns_action_rules")
sig = rules[rules.kind == "browsing signal"]
F.update(n_actions_tested=len(rules), min_support_pct=100 * MIN_SUPPORT,
         top_signal=sig.iloc[0].to_dict(), lowest_signal=sig.iloc[-1].to_dict(),
         n_lift_above_1_5=int((sig.lift >= 1.5).sum()), n_lift_below_1=int((sig.lift < 1).sum()),
         booking_itself_top=rules[rules.kind == "booking itself"].iloc[0].to_dict())
chart = pd.concat([sig.head(8), sig.tail(5)])
save_table(chart, "patterns_rules_chart")

# ===================== (b) k-means segments =====================
X = pd.read_parquet(OUT / "features.parquet")
X = X[(X.split == "train") & (X.has_sessions == 1)].reset_index(drop=True)
raw = lambda c: np.expm1(X[c])  # undo log1p to get counts back
events = raw("log_events")
B = pd.DataFrame({
    "activity (log events)": X["log_events"], "time span (log hours between clicks)": X["log_hours_total"],
    "variety (log unique actions)": X["log_unique_actions"],
    # behavior mix as shares of a user's clicks (booking_request clicks left out so the groups aren't circular)
    "share view": raw("type=view") / events, "share click": raw("type=click") / events,
    "share data": raw("type=data") / events, "share submit": raw("type=submit") / events,
    "share message": raw("type=message_post") / events,
    "share phone": raw("device=phone") / events, "share tablet/app": raw("device=tablet/app") / events,
}).fillna(0)
Z = StandardScaler().fit_transform(B)

sweep = []
sample = np.random.default_rng(SEED).choice(len(Z), 12000, replace=False)
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    sweep.append({"k": k, "inertia": round(km.inertia_), "silhouette": round(silhouette_score(Z[sample], km.labels_[sample]), 3)})
sweep = save_table(pd.DataFrame(sweep), "patterns_kmeans_sweep")
# pick k with the best silhouette from 3 to 6 (k=2 just splits active vs not, and more than 6 is too many to explain)
K = int(sweep[sweep.k.between(3, 6)].sort_values("silhouette", ascending=False).k.iloc[0])
km = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(Z)
X["segment"] = km.labels_
B["segment"] = km.labels_

# describe each group in plain units, numeric AND categorical this time (the TA asked for both on our practice report!)
meta = tr.loc[X.id, ["signup_app", "first_device_type", "gender", "age_clean"]].reset_index(drop=True)
prof = pd.DataFrame({
    "users": X.groupby("segment").size(),
    "pct_of_users": (100 * X.groupby("segment").size() / len(X)).round(1),
    "booking_rate": (100 * X.groupby("segment").booked.mean()).round(1),
    "median_events": X.groupby("segment").log_events.apply(lambda v: np.expm1(v).median()).round(0),
    "median_hours_span": X.groupby("segment").log_hours_total.apply(lambda v: np.expm1(v).median()).round(1),
    "pct_clicks_phone": (100 * B.groupby("segment")["share phone"].mean()).round(1),
    "pct_clicks_tablet_app": (100 * B.groupby("segment")["share tablet/app"].mean()).round(1),
    "pct_clicks_message": (100 * B.groupby("segment")["share message"].mean()).round(2),
    "pct_age_missing": (100 * meta.age_clean.isna().groupby(X.segment).mean()).round(1),
    "median_age": meta.age_clean.groupby(X.segment).median(),
    "top_signup_app": meta.signup_app.groupby(X.segment).agg(lambda v: v.value_counts().index[0]),
    "top_first_device": meta.first_device_type.groupby(X.segment).agg(lambda v: v.value_counts().index[0]),
    "pct_us_of_bookers": X.groupby("segment").country_destination.apply(lambda v: round(100 * (v[v != "NDF"] == "US").mean(), 1)),
})
centroids = pd.DataFrame(km.cluster_centers_, columns=B.columns[:-1]).round(2)  # in z-score units
print(prof.to_string()); print(centroids.to_string()); print(sweep.to_string())

# name each group after its standout trait (simple rules, so the names stay the same every run)
def name_segment(r):
    if r.pct_clicks_message > 30:
        return "Message first"
    if r.pct_clicks_phone > 50:
        return "Phone browsers"
    if r.pct_clicks_tablet_app > 50:
        return "Tablet and app users"
    if r.median_events < 20:
        return "Quick visitors"
    return "Desktop planners"
prof["name"] = [name_segment(r) for r in prof.itertuples()]
dups = prof.name.duplicated(keep=False)
prof.loc[dups, "name"] = prof.loc[dups, "name"] + " " + (prof[dups].groupby("name").cumcount() + 1).astype(str)
prof = prof.sort_values("booking_rate", ascending=False)
save_table(prof.reset_index(), "patterns_segments")
save_table(centroids.assign(name=prof.name.reindex(centroids.index).values), "patterns_centroids_z")

pca = PCA(n_components=2, random_state=SEED).fit(Z)
pts = pca.transform(Z)
idx = np.random.default_rng(SEED).choice(len(Z), 1500, replace=False)
save_table(pd.DataFrame({"pc1": pts[idx, 0].round(3), "pc2": pts[idx, 1].round(3),
                         "segment": prof.name.reindex(X.segment.values[idx]).values}), "patterns_pca_points")
F.update(k=K, silhouette=float(sweep.set_index("k").silhouette[K]),
         pca_var_explained_pct=round(100 * float(pca.explained_variance_ratio_.sum()), 1),
         segments={r.name: {"pct_of_users": r.pct_of_users, "booking_rate": r.booking_rate} for r in prof.itertuples()},
         best_segment=prof.name.iloc[0], worst_segment=prof.name.iloc[-1],
         booking_rate_gap_pts=round(float(prof.booking_rate.iloc[0] - prof.booking_rate.iloc[-1]), 1))
save_facts("patterns", F)

# ---------- charts ----------
fig, ax = new_ax(7.5, 4.2, grid_axis="x")
c = chart.iloc[::-1]
colors = [SERIES[0] if v >= 1 else SERIES[7] for v in c.lift]
ax.barh(c.action, c.lift - 1, left=1, color=colors, height=0.6)
ax.axvline(1, color=AXIS, lw=1)
ax.set_title("Lift of {did action} -> {booked}  (1.0 = no better than average)", loc="left"); ax.set_xlabel("lift")
save_fig(fig, "patterns_lift")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
a1.plot(sweep.k, sweep.inertia, marker="o", color=SERIES[0], lw=2); a1.set_title("Elbow: inertia vs k", loc="left")
a2.plot(sweep.k, sweep.silhouette, marker="o", color=SERIES[0], lw=2); a2.set_title("Silhouette vs k", loc="left")
a2.axvline(K, color=SERIES[1], lw=1)
save_fig(fig, "patterns_k_choice")

fig, ax = new_ax(7, 4.5)
for i, (name, grp) in enumerate(pd.DataFrame({"x": pts[idx, 0], "y": pts[idx, 1], "n": prof.name.reindex(X.segment.values[idx]).values}).groupby("n")):
    ax.scatter(grp.x, grp.y, s=8, color=SERIES[i], alpha=0.6, label=name, linewidths=0)
ax.legend(loc="upper right", fontsize=8); ax.set_title(f"User segments (k={K}) projected with PCA", loc="left")
save_fig(fig, "patterns_segments_pca")
