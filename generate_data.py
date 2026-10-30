# Generate synthetic MSME dataset with Udyam metadata and geo-coordinates
import pandas as pd, numpy as np
from datetime import datetime, timedelta
np.random.seed(42)

n_msmes = 80
months = pd.date_range(end=pd.Timestamp('2026-10-01'), periods=36, freq='ME')
sectors = ['Textiles','Manufacturing','Agro','Food','Services']
districts = [f"District_{i}" for i in range(1,11)]
district_coords = {f"District_{i}": (20 + i*0.8, 72 + i*0.6) for i in range(1,11)}

rows = []
meta_rows = []
for i in range(1, n_msmes+1):
    msme_id = f"MSME_{i:03d}"
    msme_name = f"Company_{i:03d} Pvt Ltd"
    udyam_id = f"UDY{i:06d}"
    udyam_class = np.random.choice(['Micro','Small','Medium'], p=[0.6,0.3,0.1])
    sector = np.random.choice(sectors)
    district = np.random.choice(districts)
    lat, lon = district_coords[district]
    base = np.random.uniform(200, 4000)
    seasonality = 80 * np.sin(np.linspace(0, 3*np.pi, len(months)))
    noise = np.random.normal(0, base*0.06, size=len(months))
    trend = np.linspace(0, np.random.uniform(-0.6, 0.3)*base, len(months))
    consumption = base + seasonality + trend + noise
    if np.random.rand() < 0.25:
        drop_start = np.random.randint(10, 28)
        for j in range(drop_start, len(months)):
            factor = np.random.uniform(0.35, 0.85) if (sector=='Agro' and np.random.rand()<0.6) else np.random.uniform(0.5,0.9)
            consumption[j] *= factor
    for d, c in zip(months, consumption):
        rows.append({
            "msme_id": msme_id,
            "msme_name": msme_name,
            "udyam_id": udyam_id,
            "udyam_class": udyam_class,
            "sector": sector,
            "district": district,
            "month": d.strftime('%Y-%m-01'),
            "consumption_kwh": max(1.0, float(c)),
            "lat": lat + np.random.normal(0,0.02),
            "lon": lon + np.random.normal(0,0.02)
        })
    meta_rows.append({
        "msme_id": msme_id,
        "msme_name": msme_name,
        "udyam_id": udyam_id,
        "udyam_class": udyam_class,
        "sector": sector,
        "district": district,
        "lat": lat,
        "lon": lon,
        "registration_date": (pd.Timestamp('2026-10-01') - pd.Timedelta(days=int(np.random.uniform(365,3650)))).strftime('%Y-%m-%d')
    })

df = pd.DataFrame(rows)
meta_df = pd.DataFrame(meta_rows).drop_duplicates(subset=['msme_id']).reset_index(drop=True)
df.to_csv('msme_consumption.csv', index=False)
meta_df.to_csv('udyam_registry.csv', index=False)
print('Saved msme_consumption.csv and udyam_registry.csv:')
print(df.shape, meta_df.shape)