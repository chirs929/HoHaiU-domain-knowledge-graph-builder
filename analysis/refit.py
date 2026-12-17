"""Refit the two archived partitions with the fixed parameters, without an API."""
from pathlib import Path
import csv
import numpy as np
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from statistics import mean
root = Path(__file__).resolve().parents[1]
cols = ['time_min','ns_g','op_g','wb']
out = root/'results'
out.mkdir(exist_ok=True)
for name in ('ys','pv'):
    with (root/'data/ml'/f'{name}.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r['split']=='training']
    test = [r for r in rows if r['split']=='test']
    assert (len(train),len(test))==(81,27)
    def matrix(part):
        return np.array([[float(r[k]) for k in cols] for r in part])
    scaler = StandardScaler().fit(matrix(train))
    def scaled(part):
        return scaler.transform(matrix(part)).astype('float32')
    y = np.array([r['measured'] for r in train],dtype='float32')
    model = XGBRegressor(booster='gbtree',learning_rate=0.01,max_depth=4,
                         n_estimators=600,random_state=12,colsample_bytree=1,
                         subsample=1,objective='reg:squarederror',n_jobs=1)
    model.fit(scaled(train),y)
    predicted = model.predict(scaled(test)).astype(float)
    old = np.array([float(r['archived_prediction']) for r in test])
    truth = np.array([float(r['measured']) for r in test])
    print(name, 'test RMSE',np.sqrt(np.mean((predicted-truth)**2)),
          'max absolute difference from archived predictions',abs(predicted-old).max())
    with (out/f'{name}_refit.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['row','observed','refit','archived'])
        writer.writerows(zip(range(1,len(test)+1),truth,predicted,old))
