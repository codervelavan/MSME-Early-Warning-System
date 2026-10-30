# Feature extraction, clustering, sector benchmarks, rolling train utilities
import pandas as pd, numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

def compute_time_features(df, window_months=36):
    feat_rows = []
    for msme, g in df.groupby('msme_id'):
        g = g.sort_values('month').tail(window_months)
        vals = g['consumption_kwh'].values.astype(float)
        if len(vals) < 6:
            continue
        X = np.arange(len(vals)).reshape(-1,1)
        lr = LinearRegression().fit(X, vals)
        slope = float(lr.coef_[0])
        pct_change_3m = float((vals[-3:].mean() - vals[-12:-9].mean()) / (vals[-12:-9].mean() + 1e-9)) if len(vals) >= 12 else 0.0
        pct_drop_6m = float((vals[-6:].mean() - vals[-12:-6].mean()) / (vals[-12:-6].mean() + 1e-9)) if len(vals) >= 12 else 0.0
        std_last6 = float(vals[-6:].std())
        mean_all = float(vals.mean())
        meta = g.iloc[-1].to_dict()
        feat_rows.append({
            'msme_id': msme, 'slope': slope, 'pct_change_3m': pct_change_3m,
            'pct_drop_6m': pct_drop_6m, 'std_last6': std_last6, 'mean_all': mean_all,
            'sector': meta.get('sector'), 'district': meta.get('district'),
            'lat': meta.get('lat'), 'lon': meta.get('lon'), 'month': meta.get('month')
        })
    feats = pd.DataFrame(feat_rows).set_index('msme_id')
    return feats

def compute_sector_benchmarks(feats):
    benchmarks = {}
    for sector, g in feats.groupby('sector'):
        benchmarks[sector] = {
            'median_mean': float(g['mean_all'].median()),
            'median_slope': float(g['slope'].median()),
            'median_drop': float(g['pct_drop_6m'].median()),
            'std_drop': float(g['pct_drop_6m'].std() + 1e-9),
            'n': int(len(g))
        }
    return benchmarks

def sector_adjusted_score(feat_row, benchmarks):
    sector = feat_row.get('sector')
    bench = benchmarks.get(sector)
    drop = feat_row.get('pct_drop_6m', 0.0)
    slope = feat_row.get('slope', 0.0)
    if bench is None:
        score = max(0.0, min(1.0, -0.5*drop + (-0.0001*slope)))
        return score
    z_drop = (drop - bench['median_drop']) / (bench['std_drop'] + 1e-9)
    slope_effect = -slope / (bench['median_mean'] + 1e-9)
    raw = 0.65 * max(0.0, -z_drop) + 0.35 * max(0.0, slope_effect)
    return float(max(0.0, min(1.0, raw)))

def cluster_msmes(feats, n_clusters=4):
    cols = ['slope','pct_drop_6m','std_last6','mean_all']
    X = feats[cols].fillna(0.0).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(Xs)
    feats['cluster'] = kmeans.labels_
    return feats, kmeans, scaler

def rolling_train(df, months_window=24, n_estimators=120):
    feats = compute_time_features(df, window_months=months_window)
    def label_fn(r):
        d = r['pct_drop_6m']
        if d < -0.30: return 'High'
        if d < -0.15: return 'Medium'
        return 'Low'
    feats['label'] = feats.apply(label_fn, axis=1)
    X = feats[['slope','pct_change_3m','pct_drop_6m','std_last6','mean_all']].values
    y = feats['label'].map({'Low':0,'Medium':1,'High':2}).values
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    clf.fit(X, y)
    joblib.dump({'model':clf,'features':['slope','pct_change_3m','pct_drop_6m','std_last6','mean_all']}, 'risk_model.pkl')
    return clf, feats

# Run initial compute
df = pd.read_csv('msme_consumption.csv', parse_dates=['month'])
feats = compute_time_features(df)
bench = compute_sector_benchmarks(feats)
feats, kmeans, scaler = cluster_msmes(feats)
clf, feats_tr = rolling_train(df, months_window=36)
print('Computed features, benchmarks, clusters and trained initial model.')