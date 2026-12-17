import pandas as pd
import matplotlib.pyplot as plt

# change working directory to main project folder path
import os
os.chdir(r"PATH/TO/PROJECT/FOLDER")


# load data
# Load data file
df = pd.read_excel("PROJECT/thrips-pest-forecasting/data/StickyCardCounts_2026_NJ.xlsx") 

# strip spaces from column names
df.columns = df.columns.str.strip()

# remove undesired columns
df = df.drop(columns=['Orius', 'Notes', 'Initials', 'Counted_Date', 'Unnamed: 11', 'Unnamed: 12', 'Key'])
print(df.columns)

# make grower column from end of location column
df['site_abbr'] = df['Location'].str.split(r'[-_]').str[1]

# make card direction
df['card_direction'] = df['CardID'].str.split(r'[-_]').str[0]

# print df
print(df)

# print unique values for cardID
print(df['CardID'].unique())

# subset desired columns
df_subset = df.drop(columns=['Location', 'Position'])

# inspect data qualities and types
print(df.dtypes)    # types are appropriate for data

# # check for duplicated rows
print(df.duplicated().sum())    # no duplicates

# rename column names
df_subset = df_subset.rename(columns={'SetDate': 'set_date', 'CollectionDate': 'col_date','CardID' : 'card_id', 'Thrips' : 'thrips_count'})

print(df_subset)

# audit the file
print(df_subset.dtypes)
print(df_subset.isna().sum())
print(df_subset.duplicated().sum())
print(df_subset.describe())
print(df_subset['thrips_count'].value_counts())

# print row with nan value in thrips count
# Print rows where column 'A' has a NaN value
print(df_subset[df_subset['thrips_count'].isna()])
# drop row with nan value
df_subset.dropna(inplace=True)
# check to make sure row was dropped
print(df_subset.iloc[34:37])

# selected growers included only
select_growers = ['BM', 'BS', 'MS', 'SS']

df_filtered = df_subset[df_subset['site_abbr'].isin(select_growers)]

print(df_filtered['site_abbr'].unique())
print(df_filtered['card_direction'].unique())

print(df_filtered)

# sort by grower and date in order
print(df_filtered.sort_values(by=['site_abbr', 'set_date']))

# make month column
df_filtered['month'] = df_filtered['col_date'].dt.strftime('%m')

print(df_filtered)

# 1. Ensure col_date is datetime and sort chronologically
df = df_filtered.sort_values(['state', 'site_abbr', 'card_direction', 'col_date']).copy()

# 2. Grab the previous collection's count per group and fill the first week with 0
df['prev_week_count'] = (
    df.groupby(['state', 'site_abbr', 'card_direction'])['thrips_count']
    .shift(1)
    .fillna(0)
)

print(df)

# sort by col_date
df = df.sort_values(by='col_date')
print(df)

# Load data files (from 2024)
df_cld = pd.read_csv("data/cdlsummary.csv")
df_weather = pd.read_csv("data/weather.csv")
df_insecticide = pd.read_csv("data/insecticidesummary.csv")

select_radius_scale = ['3km']
df_insecticide = df_insecticide
df_cld = df_cld[df_cld['radius'].isin(select_radius_scale)]

# grower data from 2026
df_grower = df

print(df_cld.columns)
print(df_weather.columns)
print(df_insecticide.columns)

# merge climate, insecticide, and weather data with cleaned grower data
# make sure month is int
df_weather['month']=df_weather['month'].astype(int)
df_grower['month']=df_grower['month'].astype(int)

df_merge_all = (
    df_grower
    .merge(df_insecticide, on=['state', 'site_abbr'], how='left', validate='many_to_one')
    .merge(df_cld, on=['state', 'site_abbr'], how='left', validate='many_to_one')
    .merge(df_weather, on=['state', 'site_abbr', 'month'], how='left', validate='many_to_one')
)

# clean up data for only relevant columns
select_columns = ['state', 'site_abbr', 'set_date', 'col_date', 'month',
                  'thrips_count', 'card_direction', 'prev_week_count',
                  'Insecticide_3km',
                  'class', 'cdl_0', 'radius', 'Area_m2', 'Barren', 'Corn', 'Cotton',
                  'Developed', 'FallowIdleCropland', 'Forest', 'Grain', 'NoData',
                  'Oilseeds', 'Orchard', 'PastureHay', 'Soybeans', 'VegetablesSmallFruit', 'WaterWetlands',
                  'pr', 'tmax', 'tmin'
                  ]

df_merge_all_tidy = df_merge_all[select_columns]

print(df_merge_all_tidy.columns)

print(df_merge_all_tidy)

df_merge_all_tidy['ID']= df_merge_all_tidy['state'] + '_' + df_merge_all_tidy['site_abbr'] + '_' + df_merge_all_tidy['card_direction']


# save tidied data and write to csv
df_merge_all_tidy.to_csv('data/model_table.csv', index=False)
print('wrote data/model_table.csv', df.shape)