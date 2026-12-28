"""Recompute APR reference baselines from the verified prepared panel, without fitting neural models."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import warnings

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL_SHA256 = '5c129ee133fdc22db58d56ebb190a57ea934287c532e039615352013df5a2043'
TRAIN_STOP, TEST_START = 244 * 24, 305 * 24
COEFF = dict(NO2=0.5281391341360357, CO=44.89407299215276,
             SO2=0.753843573252152, O3_1h=0.04054613030911189)


def panel(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != PANEL_SHA256:
            raise ValueError('Panel digest differs. Use scripts/prepare_inputs.py first.')
    fields = ['Code','Time','Lat','Lon']
    for c in ['PM2p5', *COEFF]:
        fields.extend([c, c+'_observed_mask'])
    df = pd.read_csv(path, usecols=fields, encoding='utf-8-sig', parse_dates=['Time'])
    df = df.sort_values(['Time','Code'])
    meta = json.loads((ROOT/'data/masks/test_masks_metadata.json').read_text())
    codes = meta['codes']
    grid = pd.MultiIndex.from_product([pd.date_range('2024-01-01', periods=8784, freq='h'), codes])
    if not df.set_index(['Time','Code']).index.equals(grid):
        raise ValueError('Panel rows do not align with the frozen masks.')
    def selected(name):
        return df[name].where(df[name+'_observed_mask'].eq(1)).to_numpy().reshape(8784,95)
    coords = df.iloc[:95][['Lat','Lon']].to_numpy(dtype=float).T
    return selected('PM2p5').astype('f'), coords, {c:selected(c) for c in COEFF}


def average_directions(left, right):
    # No later context exists for the final test hour.
    y = (left.astype(float)+right.astype(float))/2
    y[-1] = left[-1]
    return y


def regression(other):
    # Frozen coefficients from 534,105 complete training station-hours.
    y = np.full((2,1464,95), -17.48699438394837)
    for c, slope in COEFF.items():
        x = other[c]
        fallback = np.nanmedian(x[:TRAIN_STOP],axis=0)
        df = pd.DataFrame(x)
        for direction, aligned in enumerate((df.ffill(limit=24),df.bfill(limit=24))):
            obs = aligned.to_numpy()[TEST_START:]
            y[direction] += slope*np.where(np.isfinite(obs),obs,fallback)
    return average_directions(*y)


def geographic_weights(coords):
    lat,lon = np.radians(coords)
    a = np.sin((lat[:,None]-lat)/2)**2
    a += np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2
    km = 2*6371.0088*np.arcsin(np.sqrt(a))
    np.fill_diagonal(km,np.inf)
    return km**-2


def kriging(coords, obs, mask, fallback):
    from pykrige.ok import OrdinaryKriging
    lat, lon = coords
    x = (lon-lon.mean())*111.320*np.cos(np.radians(lat.mean()))
    y = (lat-lat.mean())*110.574
    result = np.full(obs.shape, np.nan, dtype='f')
    n_fallback = 0
    for h in np.flatnonzero(mask.any(axis=1)):
        take = mask[h]
        avail = np.isfinite(obs[h])
        if avail.sum() >= 3:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    model = OrdinaryKriging(x[avail], y[avail], obs[h,avail], variogram_model='linear')
                    p,_ = model.execute('points', x[take], y[take])
                if np.isfinite(p).all():
                    result[h,take] = p
                    continue
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
                pass
        n_fallback += 1
        if not avail.any():
            result[h,take] = fallback[take]
        else:
            dist = np.hypot(x[take,None]-x[avail],y[take,None]-y[avail])
            weights = np.maximum(1e-6,dist)**-2
            result[h,take] = (weights @ obs[h,avail])/weights.sum(axis=1)
    return result,n_fallback


def estimates(raw, mask, reg, W, coords, mode):
    med = np.nanmedian(raw[:TRAIN_STOP],axis=0)
    x = raw.copy()
    x[TEST_START:][mask] = np.nan
    context = x[TEST_START:]
    if mode != 'fast':
        values, n = kriging(coords, context, mask, med)
        yield 'kriging',values,n
    if mode == 'kriging':
        return
    yield 'mean_fill', np.nanmean(x[:TRAIN_STOP], axis=0, dtype=float),0
    yield 'LR',reg,0
    yield 'neighbor_mean',np.nanmean(context, axis=1, dtype=float)[:,None],0
    den = np.isfinite(context) @ W.T
    weighted = np.nan_to_num(context) @ W.T
    idw = np.divide(weighted, den, out=np.broadcast_to(med,den.shape).astype(float), where=den>1e-12)
    yield 'idw',idw.astype('f'),0
    series = pd.DataFrame(x)
    l = series.ffill(limit=24).to_numpy()[TEST_START:]
    r = series.bfill(limit=24).to_numpy()[TEST_START:]
    left = np.where(np.isfinite(l),l,med)
    right = np.where(np.isfinite(r),r,med)
    both = np.isfinite(l)&np.isfinite(r)
    yield 'LOCF',average_directions(left,right),0
    yield 'available',np.where(both,(l+r)/2,np.where(np.isfinite(l),l,right)),0
    t = np.arange(len(x))[:,None]
    dl = (t - np.maximum.accumulate(np.where(np.isfinite(x),t,-25),axis=0))[TEST_START:]
    dr = (np.minimum.accumulate(np.where(np.isfinite(x),t,len(x)+25)[::-1],axis=0)[::-1]-t)[TEST_START:]
    yield 'linear24',np.where(both,(l*dr+r*dl)/np.maximum(dl+dr,1),med),0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/observations.csv')
    parser.add_argument('--mode',choices=['fast','kriging','all'],default='fast')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    output = args.out or ROOT/'results'/('classical_'+args.mode+'.csv')
    if output.exists() or output.is_symlink():
        parser.error('Select a new --out path. Existing files are never overwritten.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/'frozen/main14.csv').open() as src:
        expected = {(r['key'],r['method']):r for r in csv.DictReader(src)}
    raw,coords,aux = panel(args.data)
    y = raw[TEST_START:]
    reg = regression(aux)
    weights = geographic_weights(coords)
    nrows = 0
    maxdiff = 0.
    with np.load(ROOT/'data/masks/test_masks_pm25.npz',allow_pickle=False) as masks, output.open('x',newline='') as dest:
        writer = csv.writer(dest)
        writer.writerow(['key','method','n','mae','rmse','fallback_hours','max_abs_difference'])
        for k in masks.files:
            mask = masks[k]
            valid = mask & np.isfinite(y)
            for name,p,n in estimates(raw,mask,reg,weights,coords,args.mode):
                e = np.broadcast_to(p,y.shape)[valid].astype(float) - y[valid]
                mae,rmse = abs(e).mean(),np.sqrt(np.square(e).mean())
                ref = expected[k,name]
                delta = max(abs(mae-float(ref['mae'])),abs(rmse-float(ref['rmse'])))
                if len(e)!=int(ref['n']) or not np.isfinite(delta):
                    raise ValueError(f'Invalid support or prediction for {k}, {name}')
                writer.writerow([k,name,len(e),mae,rmse,n,delta])
                nrows += 1
                maxdiff = max(maxdiff,delta)
            print(k, 'max absolute deviation so far', maxdiff,flush=True)
    if nrows != {'fast':98,'all':112,'kriging':14}[args.mode] or maxdiff>1e-5:
        raise SystemExit('Result differs from the frozen reference. Check versions and input files.')
    print(f'PASS: {nrows} baseline-scenario rows, MAE and RMSE, max difference {maxdiff:.3g}')


if __name__=='__main__':
    main()
