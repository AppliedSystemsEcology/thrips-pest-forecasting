# splitting considering hurdle then random forest
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, recall_score, precision_score
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# read in tidy data
df = pd.read_csv("data/model_table.csv", parse_dates=['set_date', 'col_date'])

print(df.dtypes)

# make collection date julian day 
df["dayofyear"] = df["col_date"].dt.day_of_year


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
    'prev_week_count',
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

# split
# split rest and test
folds = StratifiedGroupKFold(n_splits=4).split(df, y=df['thrips_count'], groups=df['ID'])
rest_rows, test_rows = next(folds)
rest, test = df.iloc[rest_rows], df.iloc[test_rows]
# split rest into train and val
folds = StratifiedGroupKFold(n_splits=4).split(rest, y=rest['thrips_count'], groups=rest['ID'])
train_rows, val_rows = next(folds)
train, val = rest.iloc[train_rows], rest.iloc[val_rows]


## dummy hurdle
from sklearn.dummy import DummyClassifier
dummyclf = DummyClassifier(strategy='most_frequent')
dummyclf.fit(train[features], train['thrips_count'] > 0)
present = train[train['thrips_count'] > 0]
dummyclf_pred = dummyclf.predict(val[features])

from sklearn.dummy import DummyRegressor
dummyreg = DummyRegressor(strategy='mean')
dummyreg.fit(present[features], present['thrips_count'])
dummyreg_pred = dummyreg.predict(val[features])
dummyreg_pred[dummyclf_pred == False] = 0

# random forest hurdle model
presence = RandomForestClassifier(min_samples_leaf=4, random_state=42)
abundance = RandomForestRegressor(min_samples_leaf=4, random_state=42)

presence.fit(train[features], train['thrips_count'] > 0)
present = train[train['thrips_count'] > 0]
abundance.fit(present[features], present['thrips_count'])
says_yes = presence.predict(val[features])
two_parts = abundance.predict(val[features])
two_parts[says_yes == False] = 0

print(round(recall_score(val['thrips_count'] > 0, says_yes), 2), round(precision_score(val['thrips_count'] > 0, says_yes), 2))
# prints: 0.41 0.78
val_present = val[val['thrips_count'] > 0]
print(round(mean_absolute_error(val_present['thrips_count'], abundance.predict(val_present[features])), 1))
# prints: 1.9 
print(round(mean_absolute_error(val['thrips_count'], two_parts), 1))
# prints: 1.6

importanceclf = pd.Series(presence.feature_importances_, index=features).sort_values()
print(importanceclf.round(2))
importanceclf.plot.barh()
plt.show()
# prints
# Cotton                  0.00
# Area_m2                 0.00
# NoData                  0.00
# FallowIdleCropland      0.00
# Oilseeds                0.00
# Corn                    0.01
# WaterWetlands           0.02
# Developed               0.02
# Forest                  0.03
# Soybeans                0.03
# PastureHay              0.03
# Barren                  0.03
# Grain                   0.03
# VegetablesSmallFruit    0.03
# Insecticide_3km         0.03
# Orchard                 0.04
# pr                      0.07
# tmin                    0.07
# month                   0.09
# tmax                    0.14
# dayofyear               0.16
# prev_week_count         0.17
# dtype: float64

importancereg = pd.Series(abundance.feature_importances_, index=features).sort_values()
print(importancereg.round(2))
importancereg.plot.barh()
plt.show()
# prints
# Cotton                  0.00
# Area_m2                 0.00
# NoData                  0.00
# Oilseeds                0.00
# FallowIdleCropland      0.00
# Insecticide_3km         0.00
# VegetablesSmallFruit    0.00
# Grain                   0.00
# WaterWetlands           0.00
# Barren                  0.00
# Soybeans                0.01
# Corn                    0.01
# Orchard                 0.01
# Forest                  0.01
# Developed               0.01
# PastureHay              0.01
# pr                      0.03
# month                   0.03
# tmin                    0.07
# tmax                    0.08
# dayofyear               0.23
# prev_week_count         0.50
# dtype: float64


# confusion matrix for classifier
ConfusionMatrixDisplay.from_estimator(presence, val[features], says_yes)
plt.show()

# test set 
says_yes = presence.predict(test[features])
two_parts = abundance.predict(test[features])
two_parts[says_yes == False] = 0

test_count = test['thrips_count']
test_pos = test_count > 0

print("Presence recall:", round(recall_score(test_pos, says_yes), 2))
print("Presence precision:", round(precision_score(test_pos, says_yes), 2))
print("MAE for thrips presence:", round(mean_absolute_error(test_count[test_pos], abundance.predict(test[test_pos][features])), 1))
print("MAE overall (hurdle):", round(mean_absolute_error(test_count, two_parts), 1))
# prints
# Presence recall: 0.64
# Presence precision: 0.69
# MAE for thrips presence: 2.9 -- model is off by about 2.9 thrips per estimate
# MAE overall (hurdle): 2.2  --  hurdle is off by about 2.2 thrips per estimate

###
# this is my best attempt at a random forest hurdle using the 
# cheat sheet and my fried end of semester brain. 
# I included the previous week counts this time and
# it seems to be an important predictor for both
# presence and abundance. Additionally, landscape seems to matter
# more for predicting thrips presence but not always abundance.
# The performance on the model still is not great, likely due to the
# data mismatch and low sample sizes. 
# The MAE of 2-3 thrips is not terrible in terms of population estimations,
# so I'm curious to see how the model performs with 
# a larger dataset and year-accurate data. 
# The test performance is worse than the training,
# meaning that the sites are quite different in counts.
# Ideally, adding more sites will help with this.
