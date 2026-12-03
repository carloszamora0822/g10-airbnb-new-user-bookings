"""step 4: prediction! every model trains on older users and gets scored on the newest 3 months
(apr to jun 2014), which stand in for kaggle's hidden test users.
 e1  which training set? all 170k older users vs only the 33k recent users who have click logs
 e2  model comparison on the winning setup (baseline, tree, naive bayes, logistic regression, knn, forest, boosting)
 e3  two steps: will they book? then where?
 e4  which feature groups matter (shuffle one group, see how much the score drops)
 final: refit the winner on all labeled data and predict kaggle's test users -> out/submission.csv
outputs: out/tables/models_*.csv, out/figs/models_*.png, out/facts_models.json, out/submission.csv"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa: E402,F403
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

X = pd.read_parquet(OUT / "features.parquet")
GROUPS = json.loads((OUT / "feature_groups.json").read_text())
FEAT_ALL = list(GROUPS)
FEAT_USER = [f for f in FEAT_ALL if not GROUPS[f].startswith("Clicks")]
L = X[X.split == "train"]
VA = L[L.date_account_created >= VALID_START]
TR_ALL = L[L.date_account_created < VALID_START]
TR_ERA = TR_ALL[TR_ALL.date_account_created >= SESSION_ERA]
y_va = VA.country_destination.to_numpy(dtype=object)  # plain numpy array (pandas 3 gives back an arrow array otherwise)
F, log = {}, []


def proba(model, D, feats, classes=CLASSES):
    """predicted probabilities with columns in a fixed class order (missing classes -> 0)"""
    p = pd.DataFrame(model.predict_proba(D[feats]), columns=model.classes_)
    return p.reindex(columns=classes, fill_value=0).values


def boosted(**kw):  # gradient boosted trees (ensembles, ch8): lots of small trees, each one fixing the last one's mistakes
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=30, random_state=SEED, **kw)


class MeanBinarizedNB:
    """bernoulli naive bayes on 0/1 features: 1 if above the training mean (same rule as the practice project).
    gaussian nb fell apart on 0/1 one-hot data in our practice report, so we use the bernoulli one (laplace alpha=1)"""
    def fit(self, D, y):
        self.mu = D.mean().values
        self.nb = BernoulliNB(alpha=1.0).fit((D.values > self.mu).astype(np.int8), y)
        self.classes_ = self.nb.classes_
        return self

    def predict_proba(self, D):
        return self.nb.predict_proba((D.values > self.mu).astype(np.int8))


def run(name, model, train, feats, extra=None):
    t0 = time.time()
    model.fit(train[feats], train.country_destination.to_numpy(dtype=object))
    p = proba(model, VA, feats)
    row = {"experiment": extra or "", "model": name, "features": "user + clicks" if feats is FEAT_ALL else "user only",
           "train_rows": len(train), "ndcg5": round(ndcg_at_5(y_va, p), 4), "top1_acc": round(top1_accuracy(y_va, p), 4),
           "fit_seconds": round(time.time() - t0, 1)}
    log.append(row)
    print(row, flush=True)
    return model, p


# ---------- e0 baseline: same top 5 for everyone (the most common answers). every model has to beat this! ----------
freq = TR_ALL.country_destination.value_counts(normalize=True).reindex(CLASSES).fillna(0).values
p_base = np.tile(freq, (len(VA), 1))
F["baseline_order"] = [CLASSES[i] for i in np.argsort(-freq)[:5]]
F["baseline_ndcg5"] = round(ndcg_at_5(y_va, p_base), 4)
F["baseline_top1"] = round(top1_accuracy(y_va, p_base), 4)
log.append({"experiment": "E0", "model": "Popularity baseline", "features": "none", "train_rows": len(TR_ALL),
            "ndcg5": F["baseline_ndcg5"], "top1_acc": F["baseline_top1"], "fit_seconds": 0})
F.update(n_valid=len(VA), n_train_all=len(TR_ALL), n_train_era=len(TR_ERA),
         valid_ndf_pct=round(100 * (y_va == "NDF").mean(), 1))

# ---------- e1 which training set? (same boosted model each time) ----------
setups = {"All older users, user columns only": (TR_ALL, FEAT_USER),
          "All older users, user + click columns": (TR_ALL, FEAT_ALL),
          "Only click-era users (Jan to Mar 2014), user + click columns": (TR_ERA, FEAT_ALL)}
e1 = {}
for label, (train, feats) in setups.items():
    _, p = run("Boosted trees", boosted(), train, feats, extra="E1")
    e1[label] = log[-1]["ndcg5"]
save_table(pd.DataFrame([{"setup": k, "train_rows": len(setups[k][0]), "ndcg5": v} for k, v in e1.items()]),
           "models_training_sets")
WIN = max(e1, key=e1.get)
TRAIN, FEATS = setups[WIN]
F.update(training_set_results=e1, training_set_winner=WIN)

# ---------- e2 model comparison on the winning setup ----------
depth_rows = []
for d in [2, 4, 6, 8, 10, 12, 16, 20]:  # try a bunch of depths: deeper trees overfit (the ch8 pruning idea)
    dt = DecisionTreeClassifier(max_depth=d, min_samples_leaf=20, random_state=SEED).fit(TRAIN[FEATS], TRAIN.country_destination)
    depth_rows.append({"max_depth": d, "train_ndcg5": round(ndcg_at_5(TRAIN.country_destination.values, proba(dt, TRAIN, FEATS)), 4),
                       "valid_ndcg5": round(ndcg_at_5(y_va, proba(dt, VA, FEATS)), 4)})
depth = save_table(pd.DataFrame(depth_rows), "models_tree_depth")
BEST_DEPTH = int(depth.sort_values("valid_ndcg5", ascending=False).max_depth.iloc[0])
F.update(tree_best_depth=BEST_DEPTH)

shoot = {
    f"Decision tree (depth {BEST_DEPTH})": DecisionTreeClassifier(max_depth=BEST_DEPTH, min_samples_leaf=20, random_state=SEED),
    "Naive Bayes": MeanBinarizedNB(),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
    "kNN (k = 50)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=50, n_jobs=-1)),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=SEED),
    "Boosted trees": boosted(),
}
preds, models = {}, {}
for name, m in shoot.items():
    models[name], preds[name] = run(name, m, TRAIN, FEATS, extra="E2")
e2 = [r for r in log if r["experiment"] == "E2"]
best = max(e2, key=lambda r: r["ndcg5"])
BEST, p_best = best["model"], preds[best["model"]]
shoot_tbl = save_table(pd.DataFrame([log[0]] + e2)[["model", "ndcg5", "top1_acc", "fit_seconds"]], "models_shootout")
F.update(best_model=BEST, best_ndcg5=best["ndcg5"], best_top1=best["top1_acc"],
         gain_over_baseline=round(best["ndcg5"] - F["baseline_ndcg5"], 4))

# ---------- e3 two steps: will they book? then where? ----------
yb_tr = (TRAIN.country_destination != "NDF").astype(int)
yb_va = (VA.country_destination != "NDF").astype(int).values
s1 = boosted().fit(TRAIN[FEATS], yb_tr)
p_book = s1.predict_proba(VA[FEATS])[:, 1]
bk_tr = TRAIN[TRAIN.country_destination != "NDF"]
s2 = boosted().fit(bk_tr[FEATS], bk_tr.country_destination)
q = proba(s2, VA, FEATS, classes=CLASSES[1:])
p_two = np.column_stack([1 - p_book, p_book[:, None] * q])
is_bk = yb_va == 1
us_share_tr = (bk_tr.country_destination == "US").mean()
F.update(stage1_auc=round(roc_auc_score(yb_va, p_book), 4),
         stage1_accuracy=round(accuracy_score(yb_va, p_book > 0.5), 4),
         stage1_majority_accuracy=round(max(yb_va.mean(), 1 - yb_va.mean()), 4),
         stage2_top1_among_bookers=round(top1_accuracy(y_va[is_bk], q[is_bk], CLASSES[1:]), 4),
         stage2_always_us_accuracy=round(float((y_va[is_bk] == "US").mean()), 4),
         stage2_hit5_among_bookers=round(float((np.asarray(CLASSES[1:])[np.argsort(-q[is_bk], 1)[:, :5]] == y_va[is_bk][:, None]).any(1).mean()), 4),
         two_stage_ndcg5=round(ndcg_at_5(y_va, p_two), 4))
save_table(pd.DataFrame([
    {"step": "1. Will they book?", "metric": "AUC", "model": F["stage1_auc"], "naive": 0.5},
    {"step": "1. Will they book?", "metric": "accuracy", "model": F["stage1_accuracy"], "naive": F["stage1_majority_accuracy"]},
    {"step": "2. Where? (bookers only)", "metric": "top guess right", "model": F["stage2_top1_among_bookers"], "naive": F["stage2_always_us_accuracy"]},
    {"step": "Combined", "metric": "NDCG@5", "model": F["two_stage_ndcg5"], "naive": F["baseline_ndcg5"]}]), "models_two_stage")
# quick sanity check on step 1: bucket users by predicted chance and compare with what really happened
cal = pd.DataFrame({"p": p_book, "y": yb_va})
cal["bucket"] = pd.cut(cal.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
cal = cal.groupby("bucket", observed=True).agg(users=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).reset_index()
cal["bucket"] = cal.bucket.astype(str)
save_table(cal.round(3), "models_stage1_calibration")

# ---------- e4 which feature groups matter? (shuffle one group at a time) ----------
best_model = models[BEST]
rng = np.random.default_rng(SEED)
samp = VA.sample(8000, random_state=SEED)
base_score = ndcg_at_5(samp.country_destination.values, proba(best_model, samp, FEATS))
imp = []
for grp in dict.fromkeys(GROUPS[f] for f in FEATS):
    cols = [f for f in FEATS if GROUPS[f] == grp]
    drops = []
    for _ in range(3):
        D = samp.copy()
        D[cols] = D[cols].values[rng.permutation(len(D))]
        drops.append(base_score - ndcg_at_5(samp.country_destination.values, proba(best_model, D, FEATS)))
    imp.append({"feature_group": grp, "n_features": len(cols), "ndcg_drop": round(float(np.mean(drops)), 4)})
imp = save_table(pd.DataFrame(imp).sort_values("ndcg_drop", ascending=False), "models_feature_groups")
F["top_feature_group"] = imp.feature_group.iloc[0]

# ---------- where does the best model win and lose? ----------
top5 = np.asarray(CLASSES)[np.argsort(-p_best, 1)[:, :5]]
base5 = F["baseline_order"]
per = pd.DataFrame({"true": y_va, "in_top5": (top5 == y_va[:, None]).any(1), "top1": top5[:, 0] == y_va})
pc = per.groupby("true").agg(users=("true", "size"), pct_in_top5=("in_top5", "mean"), pct_top1=("top1", "mean")).reindex(CLASSES)
pc[["pct_in_top5", "pct_top1"]] = (100 * pc[["pct_in_top5", "pct_top1"]]).round(1)
save_table(pc.reset_index(), "models_per_class")
first_guess = pd.Series(top5[:, 0]).value_counts(normalize=True).mul(100).round(1)
F.update(pct_same_top5_set_as_baseline=round(100 * float(np.mean([set(r) == set(base5) for r in top5])), 1),
         pct_first_guess=first_guess.to_dict(),
         pct_us_ranked_first=float(first_guess.get("US", 0)),
         pct_in_top5_overall=round(100 * float(per.in_top5.mean()), 1))

# ---------- final: refit on all labeled users from the winning setup, then predict kaggle's test users ----------
final_train = L[L.date_account_created >= SESSION_ERA] if TRAIN is TR_ERA else L
TE = X[X.split == "test"]
use_two = F["two_stage_ndcg5"] > best["ndcg5"]  # submit whichever approach scored higher on validation
if use_two:
    f1 = boosted().fit(final_train[FEATS], (final_train.country_destination != "NDF").astype(int))
    fb = final_train[final_train.country_destination != "NDF"]
    f2 = boosted().fit(fb[FEATS], fb.country_destination)
    pb = f1.predict_proba(TE[FEATS])[:, 1]
    pt = np.column_stack([1 - pb, pb[:, None] * proba(f2, TE, FEATS, classes=CLASSES[1:])])
else:
    from sklearn.base import clone
    final = clone(shoot[BEST]) if hasattr(shoot[BEST], "get_params") else MeanBinarizedNB()
    final.fit(final_train[FEATS], final_train.country_destination.to_numpy(dtype=object))
    pt = proba(final, TE, FEATS)
F["submission_model"] = "Two step (book? then where?)" if use_two else BEST
top5_te = np.asarray(CLASSES)[np.argsort(-pt, 1)[:, :5]]
sub = pd.DataFrame({"id": np.repeat(TE.id.values, 5), "country": top5_te.ravel()})
sub.to_csv(OUT / "submission.csv", index=False)
F.update(final_train_rows=len(final_train), n_test_predicted=len(TE),
         test_first_guess=pd.Series(top5_te[:, 0]).value_counts(normalize=True).mul(100).round(1).to_dict())
save_table(pd.DataFrame(log), "models_all_runs")
save_facts("models", F)

# ---------- charts ----------
fig, ax = new_ax(7.5, 3.6, grid_axis="x")
st = shoot_tbl.sort_values("ndcg5")
ax.barh(st.model, st.ndcg5, color=[SERIES[1] if m == BEST else (GRAY if "baseline" in m else SERIES[0]) for m in st.model], height=0.6)
ax.set_xlim(st.ndcg5.min() - 0.02, st.ndcg5.max() + 0.01)
for yv, v in enumerate(st.ndcg5):
    ax.text(v + 0.001, yv, f"{v:.4f}", va="center", fontsize=8, color=INK2)
ax.set_title("Validation NDCG@5 (Apr to Jun 2014 users)", loc="left")
save_fig(fig, "models_shootout")

fig, ax = new_ax(6.5, 3.4)
ax.plot(depth.max_depth, depth.train_ndcg5, marker="o", color=SERIES[0], lw=2, label="training users")
ax.plot(depth.max_depth, depth.valid_ndcg5, marker="o", color=SERIES[1], lw=2, label="newest users (validation)")
ax.legend(); ax.set_xlabel("max tree depth"); ax.set_title("Deeper trees memorize: train keeps rising, validation peaks", loc="left")
save_fig(fig, "models_tree_depth")

fig, ax = new_ax(7, 3.4, grid_axis="x")
im = imp.iloc[::-1]
ax.barh(im.feature_group, im.ndcg_drop, color=SERIES[0], height=0.6)
ax.set_title("Score lost when a feature group is scrambled", loc="left"); ax.set_xlabel("NDCG@5 drop")
save_fig(fig, "models_feature_groups")
print(json.dumps(F, indent=1))
