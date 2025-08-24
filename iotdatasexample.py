import pandas as pd
import numpy as np

np.random.seed(7)

# 7 günlük, 3 sensörlü veri
time = pd.date_range('2025-08-01', periods=7*24, freq='h')
df = pd.DataFrame({
    'time': time,
    'sensor_id': np.random.choice(['s1','s2','s3'], len(time)),
    'temp': np.random.normal(25, 3, len(time)).round(2),
    'hum': np.random.randint(35, 75, len(time))
})

# Index & time-series
df = df.set_index('time').sort_index().asfreq('h')

print("First 5 rows of the DataFrame:")
print(df.head())

# Günlük ortalama (tüm sensörler)
daily_temp_avg = df['temp'].resample('D').mean()
print("\nDaily average temperature:")
print(daily_temp_avg)

# Günlük ortalama (sensör bazında)  ✅ Doğru MultiIndex kalıbı
daily_sensor_temp_avg = (
    df.groupby(['sensor_id', pd.Grouper(freq='D')])['temp']
      .mean()
      .unstack('sensor_id')
)
print("\nDaily average temperature per sensor:")
print(daily_sensor_temp_avg)

# 6 saatlik hareketli ortalama (sensör bazında)
rolling6 = (
    df.groupby('sensor_id')['temp']
      .rolling(window=6, min_periods=1)
      .mean()
      .reset_index(level=0, drop=True)
)
df['rolling_6h_avg_temp'] = rolling6

print("\nDataFrame with 6-hour rolling average temperature:")
print(df.head(20))

# Çoklu istatistik
stats = df.groupby('sensor_id').agg(
    temp_mean=('temp', 'mean'),
    temp_std =('temp', 'std'),
    hum_p90 =('hum',  lambda x: x.quantile(0.9))
)

# Z-score (sensör bazında)
df['temp_z'] = df.groupby('sensor_id')['temp'].transform(
    lambda x: (x - x.mean()) / x.std(ddof=0)
)

print("\nStatistics for temperature and humidity per sensor:")
print(stats)
print("\nDataFrame with z-score normalized temperature:")
print(df.head(20))

# Meta tablo
meta_table = pd.DataFrame({
    'sensor_id': ['s1','s2','s3'],       # explicit sırayla yaz
    'zone': ['north', 'south', 'east'],
    'calib_offset': [0.5, -0.2, 0.1]
})

# Merge
df2 = (
    df.reset_index()
      .merge(meta_table, on='sensor_id', how='left')
      .set_index('time')
      .sort_index()
)
print("\nMerged DataFrame with meta table:")
print(df2.head(20))

# Kalibrasyon
df2['calibrated_temp'] = df2['temp'] + df2['calib_offset']
print("\nDataFrame with calibrated temperature:")
print(df2[['sensor_id','temp','calib_offset','calibrated_temp']].head(20))

# Pivot (ortalama; tekil zaten saatlik kayıt)
wide = df2.reset_index().pivot_table(
    index='time',
    columns='sensor_id',
    values='calibrated_temp',
    aggfunc='mean'
)
print("\nPivot table for average calibrated temperature per sensor:")
print(wide.head(20))

# Melt
melted = wide.reset_index().melt(
    id_vars='time', var_name='sensor_id', value_name='calibrated_temp'
)
print("\nMelted DataFrame from pivot table:")
print(melted.head(20))

# Eksik değer doldurma → sensör bazında ffill ✅
df2['hum'] = (
    df2.groupby('sensor_id')['hum']
       .ffill()
)

# IQR ile aykırı tespit (global; istersen sensör bazında da yapabiliriz)
q1 = df2['temp'].quantile(0.25)
q3 = df2['temp'].quantile(0.75)
iqr = q3 - q1
lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
df2['temp_outlier'] = (df2['temp'] < lo) | (df2['temp'] > hi)

print("\nDataFrame with outlier detection for temperature:")
print(df2[['sensor_id','temp', 'temp_outlier']].head(20))

# Kategorikler
df2['sensor_id'] = df2['sensor_id'].astype('category')
df2['zone'] = df2['zone'].astype('category')

# Günlük max/min → sensör bazında ✅ MultiIndex + unstack
daily_max_temp = (
    df2.groupby([pd.Grouper(freq='D'), 'sensor_id'])['temp']
       .max()
       .unstack('sensor_id')
)
print("\nDaily maximum temperature per sensor:")
print(daily_max_temp)

daily_min_temp = (
    df2.groupby([pd.Grouper(freq='D'), 'sensor_id'])['temp']
       .min()
       .unstack('sensor_id')
)
print("\nDaily minimum temperature per sensor:")
print(daily_min_temp)

daily_max_hum = (
    df2.groupby([pd.Grouper(freq='D'), 'sensor_id'])['hum']
       .max()
       .unstack('sensor_id')
)
print("\nDaily maximum humidity per sensor:")
print(daily_max_hum)

daily_min_hum = (
    df2.groupby([pd.Grouper(freq='D'), 'sensor_id'])['hum']
       .min()
       .unstack('sensor_id')
)
print("\nDaily minimum humidity per sensor:")
print(daily_min_hum)

# Çıktılar
daily_max_temp.to_csv('daily_max_temp.csv')
daily_min_hum.to_csv('daily_min_hum.csv')
print("\nData processing and analysis completed successfully.")
print("Data saved to 'daily_max_temp.csv' and 'daily_min_hum.csv'.")

