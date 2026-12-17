# splitting considering hurdle then random forest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold, LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, recall_score, precision_score


df = pd.read_csv("data/model_table.csv", parse_dates=['set_date', 'col_date'])

print(df.dtypes)

# make collection date julian day 
df["dayofyear"] = df["col_date"].dt.dayofyear


# all features
all_features = [
    'state',
    'site_abbr',
    'set_date',
    'col_date',
    'thrips_count',
    'card_direction',
    'prev_week_count',
    'month',
    'Insecticide_3km',
    'class',
    'cdl_0',
    'radius',
    'Area_m2',
    'Barren',
    'Corn',
    'Cotton',
    'Developed',
    'FallowIdleCropland',
    'Forest',
    'Grain',
    'NoData',
    'Oilseeds',
    'Orchard',
    'PastureHay',
    'Soybeans',
    'VegetablesSmallFruit',
    'WaterWetlands',
    'pr',
    'tmax',
    'tmin', 
    'present'
]


# select features
features = [
    #'state',
    #'site_abbr',
    #'set_date',
    #'col_date',
    #'card_direction',
    'dayofyear',
    #'prev_week_count',
    'month',
    'Insecticide_3km',
    #'class',
    #'cdl_0',
    #'radius',
    'Area_m2',
    'Barren',
    'Corn',
    'Cotton',
    'Developed',
    'FallowIdleCropland',
    'Forest',
    'Grain',
    'NoData',
    'Oilseeds',
    'Orchard',
    'PastureHay',
    'Soybeans',
    'VegetablesSmallFruit',
    'WaterWetlands',
    'pr',
    'tmax',
    'tmin'
]

# target feature pt 2 hurdle
target_feature = ['thrips_count']


# goal to predict at new sites
# randomly select which sites used for training and testing
rng = np.random.default_rng(42)
sites_unique = df["ID"].unique()
test_sites = rng.choice(sites_unique, size=int(0.3 * len(sites_unique)), replace=False)

test_df  = df[df["ID"].isin(test_sites)]
train_df = df[~df["ID"].isin(test_sites)]

# reset the indices
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# put cross-validation folds into training set
X = train_df[features]
y_count = train_df[target_feature].to_numpy().ravel()
y_present = (y_count > 0).astype(int)
groups = train_df["ID"].to_numpy()

# check correct dims
assert y_count.ndim == 1 and y_present.ndim == 1 and groups.ndim == 1
assert len(y_count) == len(X)

cross_val = StratifiedGroupKFold(n_splits = 5, shuffle=True, random_state=42)
splits = list(cross_val.split(X, y_present, groups))

# step 2 hurdle dataset only positive counts
positive_mask = y_count > 0
positive_index = np.flatnonzero(positive_mask)
y_positive = y_count[positive_index]
positive_lookup = np.full(len(train_df), -1)
positive_lookup[positive_index] = np.arange(len(positive_index))

splits_positive = []
for tr, va in splits:
    tr_positive = positive_lookup[tr[positive_mask[tr]]]
    va_positive = positive_lookup[va[positive_mask[va]]]
    splits_positive.append((tr_positive, va_positive))

X_positive = X.iloc[positive_index].reset_index(drop=True)

# double check folds before continuing
# claude made this function
for i, (tr, va) in enumerate(splits):
    assert set(groups[tr]).isdisjoint(groups[va]), f"site leakage in fold {i}"
    print(i, "val positives:", y_present[va].sum(), "train positives:", y_present[tr].sum())

# check distribution
# plot check provided by claude
# look at distribution
train_df['thrips_count'].hist(bins=50)
plt.show()

print(pd.Series(y_count).describe())
print("fraction zeros:", (y_count == 0).mean())
print("max / 99th percentile:", y_count.max(), np.percentile(y_count, 99))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(y_count, bins=50);                          ax[0].set_title("All counts")
ax[1].hist(y_count[y_count > 0], bins=50);             ax[1].set_title("Positive counts only")
ax[2].hist(np.log(y_count[y_count > 0]), bins=50);     ax[2].set_title("log(positive counts)")
plt.tight_layout(); plt.show()

print(pd.Series(y_present).value_counts())
print(pd.Series(y_present).value_counts(normalize=True))


site_summary = (
    train_df.assign(present=y_present)
    .groupby("ID")
    .agg(n_rows=("present", "size"),
         pos_rate=("present", "mean"),
         mean_count=(target_feature[0], "mean"))
)
print(site_summary.describe())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
site_summary["n_rows"].hist(bins=30, ax=ax[0]);     ax[0].set_title("Rows per site")
site_summary["pos_rate"].hist(bins=30, ax=ax[1]);   ax[1].set_title("Presence rate per site")
site_summary["mean_count"].hist(bins=30, ax=ax[2]); ax[2].set_title("Mean count per site")
plt.tight_layout(); plt.show()

# pt 1 hurdle model tuning
classifier_search = GridSearchCV(
    RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    param_grid={"min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]},
    cv=splits, scoring="neg_log_loss", refit=False
).fit(X, y_present)
print(classifier_search.best_params_)
# {'max_features': 0.5, 'min_samples_leaf': 5}

# hurdle pt 2 model tuning
regressor_search = GridSearchCV(
    RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    param_grid={"criterion": ["poisson"], "min_samples_leaf": [1, 2,3, 5, 20], "max_features": [0.33, 0.5, 1.0]},
    cv=splits_positive, scoring="neg_mean_absolute_error", refit=False
).fit(X_positive, y_positive)
print(regressor_search.best_params_)
# {'criterion': 'poisson', 'max_features': 1.0, 'min_samples_leaf': 3}


# check out of fold(oof) hurdle 
from sklearn.metrics import roc_auc_score, mean_absolute_error

oof_p = np.zeros(len(X))
oof_cond = np.zeros(len(X))

for tr, va in splits:
    pos = tr[y_count[tr] > 0]
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                 **classifier_search.best_params_).fit(X.iloc[tr], y_present[tr])
    reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1,
                                **regressor_search.best_params_).fit(X.iloc[pos], y_count[pos])
    oof_p[va] = clf.predict_proba(X.iloc[va])[:, 1]
    oof_cond[va] = reg.predict(X.iloc[va])

oof_pred = oof_p * oof_cond
m = y_count > 0

print("Classifier AUC:        ", roc_auc_score(y_present, oof_p))
print("Regressor MAE (pos.):  ", mean_absolute_error(y_count[m], oof_cond[m]))
print("Combined MAE:          ", mean_absolute_error(y_count, oof_pred))
print("Baseline MAE (mean):   ", mean_absolute_error(y_count, np.full(len(y_count), y_count.mean())))
# median baseline
print("Median baseline MAE:", mean_absolute_error(y_count, np.full(len(y_count), np.median(y_count))))

print("Mean positive count:", y_count[m].mean(), " Baseline MAE (pos.):",
      mean_absolute_error(y_count[m], np.full(m.sum(), y_count[m].mean())))


# month-mean baseline, computed within folds
month = train_df["month"].to_numpy()
base_month = np.zeros(len(y_count))
for tr, va in splits:
    mm = pd.Series(y_count[tr]).groupby(month[tr]).mean()
    base_month[va] = pd.Series(month[va]).map(mm).fillna(y_count[tr].mean()).to_numpy()
print("Month-mean baseline MAE:", mean_absolute_error(y_count, base_month))

# month-median baseline
base_month_med = np.zeros(len(y_count))
for tr, va in splits:
    mm = pd.Series(y_count[tr]).groupby(month[tr]).median()
    base_month_med[va] = pd.Series(month[va]).map(mm).fillna(np.median(y_count[tr])).to_numpy()
print("Month-median baseline MAE:", mean_absolute_error(y_count, base_month_med))

rf_pred = np.zeros(len(y_count))
for tr, va in splits:
    rf_pred[va] = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1
                  ).fit(X.iloc[tr], y_count[tr]).predict(X.iloc[va])
print("Single RF MAE:", mean_absolute_error(y_count, rf_pred))


import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

# 1. Calibration curve (classifier)
frac_present, mean_predicted = calibration_curve(y_present, oof_p, n_bins=10)
ax[0].plot(mean_predicted, frac_present, "o-")
ax[0].plot([0, 1], [0, 1], "--", color="gray")
ax[0].set_xlabel("Predicted P(present)")
ax[0].set_ylabel("Observed fraction present")
ax[0].set_title("Calibration")

# 2. Observed vs predicted (regressor, positive rows only)
ax[1].scatter(y_count[m], oof_cond[m], alpha=0.3)
lim = max(y_count[m].max(), oof_cond[m].max())
ax[1].plot([0, lim], [0, lim], "--", color="gray")
ax[1].set_xlabel("Observed count")
ax[1].set_ylabel("Predicted count")
ax[1].set_title("Observed vs predicted (positives)")

plt.tight_layout()
plt.show()

from sklearn.metrics import r2_score

print("Hurdle R²:   ", r2_score(y_count, oof_pred))
print("Single RF R²:", r2_score(y_count, rf_pred))
print("Regressor R² (positives only):", r2_score(y_count[m], oof_cond[m]))

# hurdle is better than many baselines on MAE
# most of the value is coming from the first part of the mdel
# sample size is small, so performance is not very dependable
# also, weather data is from 2024 as a placeholder
# so the actual weather data may be a much better predictor and improve performance
# more sites over more years with accurate weather data will help

# r2 also shows hurdle model as better than baselines, though only a little
# the hurdle model is ecologically and biologically accurate for the questions
# so it makes since for me to use it over baselines

# I'm interpreting this performance with caution since the data isnt from the same year.
# this mainly serves as a pipeline for when I have the accurate data

# try model on test set
X_test = test_df[features]
y_test = test_df[target_feature].to_numpy().ravel()

clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                             **classifier_search.best_params_).fit(X, y_present)
pos = y_count > 0
reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1,
                            **regressor_search.best_params_).fit(X[pos], y_count[pos])

p_test = clf.predict_proba(X_test)[:, 1]
pred_test = p_test * reg.predict(X_test)

print("Test AUC:        ", roc_auc_score((y_test > 0).astype(int), p_test))
print("Test hurdle MAE: ", mean_absolute_error(y_test, pred_test))
print("Test median MAE: ", mean_absolute_error(y_test, np.full(len(y_test), np.median(y_count))))

# Test-set scores
print("Test R²:  ", r2_score(y_test, pred_test))
print("Test MAE: ", mean_absolute_error(y_test, pred_test))
print("Test AUC: ", roc_auc_score((y_test > 0).astype(int), p_test))

# test performance
# Test AUC:         0.814625850340136
# Test hurdle MAE:  1.758004491853523
# Test median MAE:  2.306122448979592
# Test R²:   0.3873914100485504
# Test MAE:  1.758004491853523
# Test AUC:  0.814625850340136

# plots

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, mean_absolute_error
from sklearn.calibration import calibration_curve

present_test = (y_test > 0).astype(int)
median_pred = np.full(len(y_test), np.median(y_count))   # training median baseline

fig, ax = plt.subplots(2, 2, figsize=(11, 9))

# 1. Observed vs predicted counts (all test rows)
ax[0, 0].scatter(y_test, pred_test, alpha=0.3)
lim = max(y_test.max(), pred_test.max())
ax[0, 0].plot([0, lim], [0, lim], "--", color="gray")
ax[0, 0].set_xlabel("Observed count"); ax[0, 0].set_ylabel("Predicted count")
ax[0, 0].set_title("Observed vs predicted (test sites)")

# 2. ROC curve (presence stage)
fpr, tpr, _ = roc_curve(present_test, p_test)
ax[0, 1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(present_test, p_test):.2f}")
ax[0, 1].plot([0, 1], [0, 1], "--", color="gray")
ax[0, 1].set_xlabel("False positive rate"); ax[0, 1].set_ylabel("True positive rate")
ax[0, 1].set_title("Presence classifier"); ax[0, 1].legend()

# 3. Calibration (few, equal-sized bins since the test set is small)
frac, pred = calibration_curve(present_test, p_test, n_bins=5, strategy="quantile")
ax[1, 0].plot(pred, frac, "o-")
ax[1, 0].plot([0, 1], [0, 1], "--", color="gray")
ax[1, 0].set_xlabel("Predicted P(present)"); ax[1, 0].set_ylabel("Observed fraction present")
ax[1, 0].set_title("Calibration (n=35, 5 bins)")

# 4. Model vs baseline error
maes = [mean_absolute_error(y_test, median_pred), mean_absolute_error(y_test, pred_test)]
ax[1, 1].bar(["Median baseline", "Hurdle RF"], maes)
ax[1, 1].set_ylabel("MAE (lower is better)")
ax[1, 1].set_title("Error vs baseline")

plt.tight_layout()
plt.savefig("test_results.png", dpi=200)
plt.show()

# importance classifier
importance = pd.Series(clf.feature_importances_, index=features).sort_values()
print(importance.round(2))
importance.plot.barh()
plt.show()

# importance regressor
importance = pd.Series(reg.feature_importances_, index=features).sort_values()
print(importance.round(2))
importance.plot.barh()
plt.show()


from sklearn.metrics import precision_score, recall_score, f1_score

# --- Cross-validation (out-of-fold, training sites) ---
pred_present_oof = (oof_p >= 0.5).astype(int)

print("Cross validation (training sites)")
print(f"Precision: {precision_score(y_present, pred_present_oof, zero_division=0):.2f}")
print(f"Recall:    {recall_score(y_present, pred_present_oof, zero_division=0):.2f}")
print(f"F1:        {f1_score(y_present, pred_present_oof, zero_division=0):.2f}")

# --- Test set (held-out sites) ---
present_test = (y_test > 0).astype(int)
pred_present_test = (p_test >= 0.5).astype(int)

print("\nTest (new sites)")
print(f"Precision: {precision_score(present_test, pred_present_test, zero_division=0):.2f}")
print(f"Recall:    {recall_score(present_test, pred_present_test, zero_division=0):.2f}")
print(f"F1:        {f1_score(present_test, pred_present_test, zero_division=0):.2f}")