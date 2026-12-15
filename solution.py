import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

# Load the datasets
train = pd.read_csv('train.csv', parse_dates=['date'])
test = pd.read_csv('test.csv', parse_dates=['date'])

def fts(df, anchors=None):
    df = df.copy()
    
    # Calculate log-moneyness and its square 
    df['log_m'] = np.log(df['moneyness'])
    df['log_m2'] = df['log_m'] ** 2
    
    # Flag OTM
    df['is_otm'] = ((df['option_type'] == 'put') & (df['moneyness'] < 1)) | \
                   ((df['option_type'] == 'call') & (df['moneyness'] > 1))
    
    # Distance from ATM to help the model find the center of the curve
    df['atm_dist'] = np.abs(df['log_m'])
    
    # Time features
    df['sqrt_tau'] = np.sqrt(df['tau'])
    df['total_var_proxy'] = df['log_m2'] / (df['tau'] + 0.1) 
    
    # Use daily median IV as a baseline
    if anchors is not None:
        daily_regime = anchors.groupby('date')['iv_observed'].median().rename('daily_iv_anchor')
        df = df.merge(daily_regime, on='date', how='left')
        df['daily_iv_anchor'] = df['daily_iv_anchor'].fillna(df['iv_observed'].median())
    
    # Convert text columns to numbers
    le = LabelEncoder()
    df['opt_type_code'] = le.fit_transform(df['option_type'])
    mat_map = {'1M': 1, '2M': 2, '3M': 3, '6M': 6}
    df['mat_rank'] = df['maturity_label'].map(mat_map)
    
    # Get day of week and week of year from the date
    df['dow'] = df['date'].dt.dayofweek
    df['woy'] = df['date'].dt.isocalendar().week.astype(int)
    
    return df

# Combine all available IVs
all_known_ivs = pd.concat([train.dropna(subset=['iv_observed']), 
                           test.dropna(subset=['iv_observed'])])

# Modelling
train_feat = fts(train, anchors=all_known_ivs)
test_feat = fts(test, anchors=all_known_ivs)

train_data = train_feat.dropna(subset=['iv_observed'])

features = ['log_m', 'log_m2', 'atm_dist', 'tau', 'sqrt_tau', 
            'total_var_proxy', 'daily_iv_anchor', 'opt_type_code', 
            'mat_rank', 'is_otm', 'dow', 'woy']

X_train = train_data[features]
y_train = train_data['iv_observed']

model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, 
                                  max_depth=6, subsample=0.8, random_state=42)
model.fit(X_train, y_train)

# Predict IV for the missing rows in test
test_target = test_feat[test_feat['iv_observed'].isna()].copy()
test_target['iv_predicted'] = model.predict(test_target[features])

# 5.0 floor
test_target['iv_predicted'] = test_target['iv_predicted'].clip(lower=5.0)

# Matching submission format
sample_sub = pd.read_csv('sample_submission.csv')

final_submission = sample_sub[['row_id']].merge(
    test_target[['row_id', 'iv_predicted']], 
    on='row_id', 
    how='left'
)

final_submission.to_csv('submission.csv', index=False)