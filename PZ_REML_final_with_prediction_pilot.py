#!/usr/bin/env python3
"""
Python port of PZ_REML_final_with_prediction_pilot.R

MANUSCRIPT PZ-REML + prediction comparison; optional reference/mtry sensitivity pilot.
Frozen estimator: Q_PZ = Q_REML + 2*(-log(.30)/log(3))*||z||.
NO isotropy screening. Training data only. Nested, spatially balanced subsets.
The reported estimate is exp(||z_hat||), NOT a bias-corrected estimate.

Final mode (default): 1000 replications/scenario, n=1000, REML m=400,600.
Pilot mode: --study pilot, defaults to 10 replications/scenario; compares
--pilot-anchors 25,50,100 and --pilot-mtry-modes fixed2,sqrt (or oob).
Fixed: rho in [0.02,2], eta in [1e-4,10], ||z|| <= log(10), maxit=120.
Six starts: isotropic REML, directional residual semivariogram, axial 0/45/90/135.
Selection: minimum objective among FEASIBLE CONVERGED starts, NO fallback.

Usage (same options as the R script, plus --jobs):
    python PZ_REML_final_with_prediction_pilot.py
    python PZ_REML_final_with_prediction_pilot.py --replications 2 --output-dir pz_pilot_2
    python PZ_REML_final_with_prediction_pilot.py --study pilot
    python PZ_REML_final_with_prediction_pilot.py --resume
IMPORTANT: Never resume using a different configuration.

Implementation notes (R -> Python mapping)
  * ranger            -> sklearn RandomForestRegressor (200 trees, bootstrap with
                         replacement, full sample, min.node.size=5 <=> min_samples_split=6)
  * optim L-BFGS-B    -> scipy L-BFGS-B with R's own numerical gradient
                         (central differences, ndeps=1e-3, bound-clipped), factr=1e7, pgtol=0
  * set.seed / RNG    -> numpy Generator seeded with the same data-seed formula.
                         The R and numpy random streams differ, so individual replications
                         are not bit-identical to R; the design and statistics are.
"""
import argparse
import math
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor

# ----------------------------------------------------------------------------
# Command line (names identical to the R script)
# ----------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--study', default='final')
    p.add_argument('--replications', default=None)
    p.add_argument('--n', default='1000')
    p.add_argument('--m-values', default='400,600')
    p.add_argument('--r-values', default='1,1.25,1.5,2,3,5')
    p.add_argument('--noise-values', default='0.25,0.5,1')
    p.add_argument('--phi', default='30')
    p.add_argument('--seed', default='20260909')
    p.add_argument('--maxit', default='120')
    p.add_argument('--output-dir', default=None)
    p.add_argument('--trees', default='200')
    p.add_argument('--anchors', default='25')
    p.add_argument('--mtry-mode', default='fixed2')
    p.add_argument('--pilot-anchors', default='25,50,100')
    p.add_argument('--pilot-mtry-modes', default='fixed2,sqrt')
    p.add_argument('--no-oracle', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--jobs', type=int, default=os.cpu_count() or 1,
                   help='parallel worker processes over replications (default: all cores)')
    return p.parse_args(argv)


def numvec(text, name):
    try:
        out = [float(v) for v in text.split(',')]
    except ValueError:
        raise SystemExit(f'Invalid --{name}')
    if not out or any(not math.isfinite(v) for v in out):
        raise SystemExit(f'Invalid --{name}')
    return out


# ----------------------------------------------------------------------------
# Fixed constants
# ----------------------------------------------------------------------------
COEF = 2 * (-math.log(.30) / math.log(3))  # 2.19180654: FULL coefficient of ||z||
KMAX = math.log(10)
LOWER = np.array([math.log(.02), math.log(1e-4), -KMAX, -KMAX])
UPPER = np.array([math.log(2), math.log(10), KMAX, KMAX])
FACTR_FTOL = 1e7 * np.finfo(float).eps  # R: factr * machine eps

MODEL_ORDER_BASE = ['RF', 'RF-XY', 'RFsp']


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def z_of(r, phi_deg):
    a = phi_deg * math.pi / 180
    return math.log(r) * np.array([math.cos(2 * a), math.sin(2 * a)])


def phi_of_z(z):
    if math.sqrt(float(z[0] * z[0] + z[1] * z[1])) < 1e-10:
        return float('nan')
    return float((math.atan2(z[1], z[0]) * 90 / math.pi) % 180)


def axial_err(x, y):
    if not math.isfinite(x):
        return float('nan')
    d = abs((x % 180) - (y % 180))
    return min(d, 180 - d)


def H_of_z(z):
    k = math.sqrt(float(z[0] ** 2 + z[1] ** 2))
    b = 1 + k ** 2 / 6 + k ** 4 / 120 if k < 1e-5 else math.sinh(k) / k
    return (math.cosh(k) - b * z[0], -b * z[1], math.cosh(k) + b * z[0])  # H11, H12, H22


# ----------------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------------
def make_data(rng, n, r, phi_deg, noise_sd):
    loc = rng.random(2 * n).reshape(n, 2, order='F')  # R: matrix(runif(2n), n, 2)
    x = np.column_stack([rng.standard_normal(n), rng.standard_normal(n)])
    dx = loc[:, 0][:, None] - loc[:, 0][None, :]
    dy = loc[:, 1][:, None] - loc[:, 1][None, :]
    a = phi_deg * math.pi / 180
    u = math.cos(a) * dx + math.sin(a) * dy
    v = -math.sin(a) * dx + math.cos(a) * dy
    d = np.sqrt(np.maximum(u ** 2 / r + r * v ** 2, 0))
    K = np.exp(-d / .25)
    K[np.diag_indices(n)] += 1e-9
    L = np.linalg.cholesky(K)
    w = L @ rng.standard_normal(n)
    y = x[:, 0] + .5 * x[:, 1] + w + rng.normal(0.0, noise_sd, n)
    return {'loc': loc, 'x': x, 'y': y}


def ordered_training(rng, loc):
    """Round-robin through 5x5 spatial cells (training points only); nested prefixes."""
    train = np.where(~((loc[:, 0] >= .5) & (loc[:, 1] >= .5)))[0]
    L = loc[train]
    cell = np.minimum(4, np.floor(L[:, 0] * 5).astype(int)) + 5 * np.minimum(4, np.floor(L[:, 1] * 5).astype(int))
    groups = []
    for c in np.unique(cell):  # R split(): groups in ascending cell order
        ids = train[cell == c]
        groups.append(ids[rng.permutation(len(ids))])
    cursor = [0] * len(groups)
    ordered = []
    while True:
        changed = False
        for j, g in enumerate(groups):
            if cursor[j] < len(g):
                ordered.append(g[cursor[j]])
                cursor[j] += 1
                changed = True
        if not changed:
            break
    return np.array(ordered, dtype=int)


# ----------------------------------------------------------------------------
# PZ-REML
# ----------------------------------------------------------------------------
def prepare(loc, y, X):
    dx = loc[:, 0][:, None] - loc[:, 0][None, :]
    dy = loc[:, 1][:, None] - loc[:, 1][None, :]
    m = len(y)
    iu = np.triu_indices(m, 1)  # only the upper triangle of V is ever needed (chol, lower=False)
    Du = np.ascontiguousarray(np.vstack([(dx * dx)[iu], (dx * dy)[iu], (dy * dy)[iu]]))
    return {'Du': Du, 'iu': iu, 'V': np.zeros((m, m)), 'diag': np.diag_indices(m),
            'y': np.asarray(y, float), 'X': X, 'df': m - X.shape[1]}


def objective(theta, dat, penalty=COEF):
    """Profiled REML negative twice-log-likelihood; theta=(log rho, log eta, z1, z2)."""
    if not np.all(np.isfinite(theta)):
        return 1e12
    z = theta[2:4]
    k = math.sqrt(float(z[0] * z[0] + z[1] * z[1]))
    if k > KMAX + 1e-9:
        return 1e10 + 1e8 * (k - KMAX) ** 2
    rho = math.exp(theta[0])
    eta = math.exp(theta[1])
    h11, h12, h22 = H_of_z(z)
    try:
        # Same maths as exp(-sqrt(max(d2,0))/rho) with diag += eta+1e-9, but computed on
        # the upper triangle only, in place (less memory traffic; identical values).
        d2 = np.array([h11, 2 * h12, h22]) @ dat['Du']
        np.maximum(d2, 0, out=d2)
        np.sqrt(d2, out=d2)
        d2 /= -rho
        np.exp(d2, out=d2)
        V = dat['V']
        V[dat['iu']] = d2
        V[dat['diag']] = 1.0 + (eta + 1e-9)
        c = cho_factor(V, lower=False, overwrite_a=True, check_finite=False)
        U = c[0]
        X = dat['X']
        p = X.shape[1]
        sol = cho_solve(c, np.column_stack([X, dat['y']]), check_finite=False)
        ViX, Viy = sol[:, :p], sol[:, p]
        XtViX = X.T @ ViX
        cx = cho_factor(XtViX, lower=False, check_finite=False)
        beta = cho_solve(cx, X.T @ Viy, check_finite=False)
        resid = dat['y'] - X @ beta
        Vi_resid = cho_solve(c, resid, check_finite=False)
        q = float(resid @ Vi_resid)
        if not math.isfinite(q) or q <= 0 or dat['df'] <= 0:
            return 1e12
        val = (dat['df'] * math.log(q / dat['df']) + 2 * float(np.sum(np.log(np.diag(U))))
               + 2 * float(np.sum(np.log(np.diag(cx[0])))) + penalty * k)
        return val if math.isfinite(val) else 1e12
    except (LinAlgError, ValueError, FloatingPointError):
        return 1e12


def _fg(fun, lower, upper, ndeps=1e-3):
    """Function + R-style numerical gradient (optim: central diff, ndeps, bound-clipped)."""
    def fg(x):
        f0 = fun(x)
        g = np.empty(len(x))
        for i in range(len(x)):
            hi = x.copy()
            lo = x.copy()
            eps_up = ndeps
            tmp = x[i] + ndeps
            if tmp > upper[i]:
                tmp = upper[i]
                eps_up = tmp - x[i]
            hi[i] = tmp
            v1 = fun(hi)
            eps_dn = ndeps
            tmp = x[i] - ndeps
            if tmp < lower[i]:
                tmp = lower[i]
                eps_dn = x[i] - tmp
            lo[i] = tmp
            v2 = fun(lo)
            g[i] = (v1 - v2) / (eps_up + eps_dn)
        return f0, g
    return fg


def lbfgsb(fun, x0, lower, upper, maxit):
    """Equivalent of optim(method='L-BFGS-B', control=list(maxit, factr=1e7)); None on error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = minimize(_fg(fun, lower, upper), np.asarray(x0, float), jac=True,
                           method='L-BFGS-B', bounds=list(zip(lower, upper)),
                           options={'maxiter': maxit, 'ftol': FACTR_FTOL, 'gtol': 0.0,
                                    'maxfun': 10 ** 7, 'maxls': 20})
        return {'par': np.asarray(res.x, float), 'value': float(res.fun),
                'convergence': 0 if res.status == 0 else 1,
                'message': str(res.message)}
    except Exception:
        return None


def iso_start(dat):
    init = np.log([.25, .25])
    op = lbfgsb(lambda v: objective(np.array([v[0], v[1], 0.0, 0.0]), dat, 0.0),
                init, LOWER[:2], UPPER[:2], 100)
    if op is not None and op['convergence'] == 0 and math.isfinite(op['value']) and op['value'] < 1e9:
        init = op['par']
    return np.array([init[0], init[1], 0.0, 0.0])


def geometry_start(loc, y, X):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    i, j = np.triu_indices(len(loc), 1)
    dx = loc[j, 0] - loc[i, 0]
    dy = loc[j, 1] - loc[i, 1]
    d = np.sqrt(dx ** 2 + dy ** 2)
    keep = (d > 1e-10) & (d <= np.median(d[d > 1e-10]))
    if keep.sum() < 20:
        return np.array([0.0, 0.0])
    angle = (np.arctan2(dy[keep], dx[keep]) * 180 / math.pi) % 180
    gamma = .5 * (e[j[keep]] - e[i[keep]]) ** 2
    centers = np.arange(0, 166, 15)
    scores = np.empty(len(centers))
    for ci, c0 in enumerate(centers):
        dd = np.abs(((angle - c0 + 90) % 180) - 90)
        sel = dd <= 15
        scores[ci] = np.median(gamma[sel]) if sel.sum() >= 5 else np.nan
    if not np.any(np.isfinite(scores)):
        return np.array([0.0, 0.0])
    best = int(np.argmin(np.where(np.isfinite(scores), scores, np.inf)))
    contrast = np.nanmax(scores) / max(np.nanmin(scores), 1e-12)
    return z_of(min(2.5, max(1.1, math.sqrt(max(1.0, contrast)))), float(centers[best]))


def fd_max(f, x):
    """Descriptive central-difference gradient magnitude (not a pass/fail test)."""
    ans = np.full(len(x), np.nan)
    for j in range(len(x)):
        h = 1e-5 * max(1.0, abs(x[j]))
        aa = x.copy()
        bb = x.copy()
        aa[j] = min(UPPER[j], x[j] + h)
        bb[j] = max(LOWER[j], x[j] - h)
        if aa[j] == bb[j]:
            continue
        ans[j] = (f(aa) - f(bb)) / (aa[j] - bb[j])
    fin = np.isfinite(ans)
    return float(np.max(np.abs(ans[fin]))) if fin.any() else float('nan')


def fit_pz(dat, loc, maxit):
    iso = iso_start(dat)
    zg = geometry_start(loc, dat['y'], dat['X'])
    starts = {'iso': iso, 'geometry': np.concatenate([iso[:2], zg])}
    for ph in (0, 45, 90, 135):
        starts[f'angle_{ph}'] = np.concatenate([iso[:2], z_of(1.35, ph)])

    def f(par):
        return objective(np.asarray(par, float), dat, COEF)

    audit, sols = [], []
    for name, s0 in starts.items():
        op = lbfgsb(f, s0, LOWER, UPPER, maxit)
        feasible = (op is not None and math.isfinite(op['value']) and op['value'] < 1e9
                    and bool(np.all(np.isfinite(op['par'])))
                    and math.sqrt(float(op['par'][2] ** 2 + op['par'][3] ** 2)) <= KMAX + 1e-7)
        converged = bool(feasible and op['convergence'] == 0)
        audit.append({
            'start': name, 'converged': converged, 'feasible': bool(feasible),
            'objective': op['value'] if feasible else np.nan,
            'grad_max': fd_max(f, op['par']) if feasible else np.nan,
            'r_at_max': (math.sqrt(float(op['par'][2] ** 2 + op['par'][3] ** 2)) >= KMAX - 1e-4) if feasible else np.nan,
            'message': 'optim error' if op is None else op['message']})
        if feasible:
            sols.append({'op': op, 'converged': converged, 'start': name})
    choices = [s for s in sols if s['converged']]
    chosen = min(choices, key=lambda s: s['op']['value']) if choices else None
    return chosen, audit


# ----------------------------------------------------------------------------
# Predictive models
# ----------------------------------------------------------------------------
def distance_features(loc, anchors, r=1.0, phi_deg=0.0):
    dx = loc[:, 0][:, None] - anchors[:, 0][None, :]
    dy = loc[:, 1][:, None] - anchors[:, 1][None, :]
    a = phi_deg * math.pi / 180
    u = math.cos(a) * dx + math.sin(a) * dy
    v = -math.sin(a) * dx + math.cos(a) * dy
    return np.sqrt(np.maximum(u * u / r + r * v * v, 0))


def forest_features(data, idx, anchors, kind, r=1.0, phi=0.0):
    x = data['x'][idx]
    if kind == 'RF':
        return x
    if kind == 'RF-XY':
        return np.column_stack([x, data['loc'][idx]])
    if kind == 'RFsp':
        return np.column_stack([x, distance_features(data['loc'][idx], anchors)])
    if kind in ('PZ-D-RFsp', 'Oracle-D-RFsp'):
        return np.column_stack([x, distance_features(data['loc'][idx], anchors, r, phi)])
    raise ValueError(f'Unknown model: {kind}')


def make_rf(cfg, mtry, seed, oob=False):
    # ranger: min.node.size=5 (nodes of size <=5 are not split), replace=TRUE, sample.fraction=1
    return RandomForestRegressor(n_estimators=cfg['trees'], max_features=int(mtry),
                                 min_samples_split=6, min_samples_leaf=1, bootstrap=True,
                                 oob_score=oob, random_state=int(seed), n_jobs=1)


def choose_mtry(cfg, tr, y, seed, mode):
    p = tr.shape[1]
    if mode == 'fixed2':
        return min(2, p)
    if mode == 'sqrt':
        return max(1, int(math.floor(math.sqrt(p))))
    cand = sorted({max(1, min(p, int(c))) for c in (2, math.sqrt(p), p / 3, p / 2, p)})
    errs = []
    for k in cand:
        try:
            f = make_rf(cfg, k, seed, oob=True).fit(tr, y)
            e = float(np.nanmean((y - f.oob_prediction_) ** 2))  # ranger prediction.error = OOB MSE
            errs.append(e if math.isfinite(e) else np.inf)
        except Exception:
            errs.append(np.inf)
    if not np.any(np.isfinite(errs)):
        raise RuntimeError('All OOB mtry candidates failed')
    return cand[int(np.argmin(errs))]


def fit_predict(cfg, model, data, train, test, anchors, r, phi, seed, mode):
    tr = forest_features(data, train, anchors, model, r, phi)
    te = forest_features(data, test, anchors, model, r, phi)
    y = data['y'][train]
    mt = choose_mtry(cfg, tr, y, seed, mode)
    fit = make_rf(cfg, mt, seed).fit(tr, y)
    return fit.predict(te), mt


def metrics(actual, pred):
    e = pred - actual
    ss = float(np.sum((actual - actual.mean()) ** 2))
    return np.array([math.sqrt(float(np.mean(e ** 2))), float(np.mean(np.abs(e))),
                     1 - float(np.sum(e ** 2)) / ss if ss > 0 else np.nan])


# ----------------------------------------------------------------------------
# Row validity helpers (as in R)
# ----------------------------------------------------------------------------
def as_bool(v):
    if isinstance(v, str):
        return v.strip().upper() == 'TRUE'
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    return bool(v)


def fin(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def valid_est(row):
    if row is None or not as_bool(row['success']):
        return False
    if not all(fin(row[k]) for k in ('r_hat', 'rho_hat', 'eta_hat', 'kappa_hat', 'z1_hat', 'z2_hat')):
        return False
    return fin(row['phi_hat']) or float(row['kappa_hat']) < 1e-10


def valid_pred(row):
    return row is not None and all(fin(row[k]) for k in ('rmse', 'mae', 'r2'))


# ----------------------------------------------------------------------------
# One generated dataset (all m values, all models, optional sensitivity)
# ----------------------------------------------------------------------------
def process_unit(cfg, r0, noise, rep, cached_est, cached_pred, sens_done):
    if cfg['jobs'] > 1:
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except Exception:
            pass
    n, phi0, maxit = cfg['n'], cfg['phi0'], cfg['maxit']
    req_m = cfg['requested_m']
    dataseed = int((cfg['seed0'] + int(round(r0 * 10000)) + int(round(noise * 100000)) + rep * 12347) % 2147483646)
    rng = np.random.default_rng(dataseed)
    data = make_data(rng, n, r0, phi0, noise)
    order = ordered_training(rng, data['loc'])
    train = order
    test = np.where((data['loc'][:, 0] >= .5) & (data['loc'][:, 1] >= .5))[0]
    if len(test) < 1 or len(train) < max(req_m):
        raise RuntimeError('Not enough train/test observations for requested subset sizes')
    anchors = data['loc'][train[:min(cfg['anchors_n'], len(train))]]

    new_est, new_aud, new_pred, new_sens = [], [], [], []
    fitted = {}
    # ---- PZ-REML on both nested subsets ----
    for m_req in req_m:
        cached = cached_est.get(m_req)
        if valid_est(cached):
            fitted[m_req] = cached
            continue
        idx = order[:m_req]
        m_actual = len(idx)
        L = data['loc'][idx]
        X = np.column_stack([np.ones(m_actual), data['x'][idx]])
        dat = prepare(L, data['y'][idx], X)
        chosen, audit = fit_pz(dat, L, maxit)
        truth = np.concatenate([[math.log(.25), math.log(noise ** 2)], z_of(r0, phi0)])
        obj_truth = objective(truth, dat, COEF)
        for a in audit:
            a.update(r0=r0, noise_sd=noise, rep=rep, m_requested=m_req, m_actual=m_actual)
        new_aud.extend(audit)
        base = {'r0': r0, 'noise_sd': noise, 'phi0': phi0, 'rep': rep, 'm_requested': m_req,
                'm_actual': m_actual, 'seed': dataseed}
        if chosen is None:
            row = {**base, 'success': False, 'chosen_start': np.nan, 'r_hat': np.nan, 'phi_hat': np.nan,
                   'phi_abs_error': np.nan, 'kappa_hat': np.nan, 'z1_hat': np.nan, 'z2_hat': np.nan,
                   'rho_hat': np.nan, 'eta_hat': np.nan, 'objective': np.nan,
                   'objective_true': obj_truth, 'objective_excess': np.nan,
                   'bound_hit': np.nan, 'selected_gradient': np.nan}
        else:
            op = chosen['op']
            z = op['par'][2:4]
            k = math.sqrt(float(z[0] * z[0] + z[1] * z[1]))
            ph = phi_of_z(z)
            grad = next(a['grad_max'] for a in audit if a['start'] == chosen['start'])
            row = {**base, 'success': chosen['converged'], 'chosen_start': chosen['start'],
                   'r_hat': math.exp(k), 'phi_hat': ph,
                   'phi_abs_error': np.nan if r0 == 1 else axial_err(ph, phi0),
                   'kappa_hat': k, 'z1_hat': float(z[0]), 'z2_hat': float(z[1]),
                   'rho_hat': math.exp(op['par'][0]), 'eta_hat': math.exp(op['par'][1]),
                   'objective': op['value'], 'objective_true': obj_truth,
                   'objective_excess': op['value'] - obj_truth,
                   'bound_hit': bool(k >= KMAX - 1e-4), 'selected_gradient': grad}
        new_est.append(row)
        fitted[m_req] = row

    # ---- common baselines, fitted once per dataset ----
    forest_seed = int((dataseed + 13579) % 2147483646)
    include_oracle = cfg['include_oracle']
    for model in MODEL_ORDER_BASE + (['Oracle-D-RFsp'] if include_oracle else []):
        pending = [not valid_pred(cached_pred.get((mm, model))) for mm in req_m]
        if not any(pending):
            continue
        try:
            pr, _ = fit_predict(cfg, model, data, train, test, anchors, r0, phi0, forest_seed, cfg['mtry_mode'])
            result = metrics(data['y'][test], pr)
        except Exception as ex:
            warnings.warn(f'Forest {model} failed: {ex}')
            result = np.full(3, np.nan)
        for mm in req_m:
            if valid_pred(cached_pred.get((mm, model))):
                continue
            new_pred.append({'r0': r0, 'noise_sd': noise, 'phi0': phi0, 'rep': rep, 'm_requested': mm,
                             'model': model, 'rmse': result[0], 'mae': result[1], 'r2': result[2],
                             'r_used': r0 if model == 'Oracle-D-RFsp' else np.nan,
                             'phi_used': phi0 if model == 'Oracle-D-RFsp' else np.nan,
                             'n_train': len(train), 'n_test': len(test)})
    # ---- PZ-D-RFsp for each m ----
    for mm in req_m:
        if valid_pred(cached_pred.get((mm, 'PZ-D-RFsp'))):
            continue
        row = fitted.get(mm)
        if (row is not None and as_bool(row['success']) and fin(row['r_hat'])
                and (fin(row['phi_hat']) or (fin(row['kappa_hat']) and float(row['kappa_hat']) < 1e-10))):
            phi_d = float(row['phi_hat']) if fin(row['phi_hat']) else 0.0
            try:
                pr, _ = fit_predict(cfg, 'PZ-D-RFsp', data, train, test, anchors,
                                    float(row['r_hat']), phi_d, forest_seed, cfg['mtry_mode'])
                result = metrics(data['y'][test], pr)
            except Exception as ex:
                warnings.warn(str(ex))
                result = np.full(3, np.nan)
        else:
            result = np.full(3, np.nan)
        new_pred.append({'r0': r0, 'noise_sd': noise, 'phi0': phi0, 'rep': rep, 'm_requested': mm,
                         'model': 'PZ-D-RFsp', 'rmse': result[0], 'mae': result[1], 'r2': result[2],
                         'r_used': row['r_hat'] if row is not None else np.nan,
                         'phi_used': row['phi_hat'] if row is not None else np.nan,
                         'n_train': len(train), 'n_test': len(test)})

    # ---- pilot-mode prediction-only sensitivity (no extra PZ-REML fits) ----
    if cfg['study'] == 'pilot':
        mm = max(req_m)
        estimate = fitted[mm]
        all_models = MODEL_ORDER_BASE[:] + ['PZ-D-RFsp'] + (['Oracle-D-RFsp'] if include_oracle else [])
        # R: all_models <- c('RF','RF-XY','RFsp','PZ-D-RFsp', oracle)
        for a_n in cfg['pilot_anchors']:
            for mode in cfg['pilot_mtry']:
                aa = data['loc'][train[:min(a_n, len(train))]]
                for model in all_models:
                    if (mm, a_n, mode, model) in sens_done:
                        continue
                    rr = r0 if model == 'Oracle-D-RFsp' else 1.0
                    pp = phi0 if model == 'Oracle-D-RFsp' else 0.0
                    fit_valid = True
                    if model == 'PZ-D-RFsp':
                        fit_valid = valid_est(estimate)
                        if fit_valid:
                            rr = float(estimate['r_hat'])
                            pp = float(estimate['phi_hat']) if fin(estimate['phi_hat']) else 0.0
                    mval, out, errtxt = np.nan, np.full(3, np.nan), ''
                    if fit_valid:
                        try:
                            pr, mt = fit_predict(cfg, model, data, train, test, aa, rr, pp, forest_seed, mode)
                            out = metrics(data['y'][test], pr)
                            mval = mt
                        except Exception as ex:
                            out, errtxt = np.full(3, np.nan), str(ex)
                    else:
                        errtxt = 'PZ-REML fit unavailable'
                    new_sens.append({'r0': r0, 'noise_sd': noise, 'rep': rep, 'm_requested': mm,
                                     'anchors': a_n, 'mtry_mode': mode, 'model': model,
                                     'selected_mtry': mval, 'rmse': out[0], 'mae': out[1], 'r2': out[2],
                                     'error': errtxt})
    return new_est, new_aud, new_pred, new_sens


# ----------------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------------
EST_COLS = ['r0', 'noise_sd', 'phi0', 'rep', 'm_requested', 'm_actual', 'seed', 'success', 'chosen_start',
            'r_hat', 'phi_hat', 'phi_abs_error', 'kappa_hat', 'z1_hat', 'z2_hat', 'rho_hat', 'eta_hat',
            'objective', 'objective_true', 'objective_excess', 'bound_hit', 'selected_gradient']
AUD_COLS = ['start', 'converged', 'feasible', 'objective', 'grad_max', 'r_at_max', 'message',
            'r0', 'noise_sd', 'rep', 'm_requested', 'm_actual']
PRED_COLS = ['r0', 'noise_sd', 'phi0', 'rep', 'm_requested', 'model', 'rmse', 'mae', 'r2',
             'r_used', 'phi_used', 'n_train', 'n_test']
SENS_COLS = ['r0', 'noise_sd', 'rep', 'm_requested', 'anchors', 'mtry_mode', 'model', 'selected_mtry',
             'rmse', 'mae', 'r2', 'error']


def append_rows(rows, path, cols):
    if not rows:
        return
    df = pd.DataFrame(rows)[cols]
    exists = os.path.exists(path)
    df.to_csv(path, mode='a' if exists else 'w', header=not exists, index=False, na_rep='')


def read_existing(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def latest_records(df, fields):
    if not len(df):
        return df
    return df.drop_duplicates(subset=fields, keep='last')


def num_mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def num_sd(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if len(x) >= 2 else np.nan


def num_rmse(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(math.sqrt(np.mean(x ** 2))) if len(x) else np.nan


def to01(series):
    """R as.numeric(logical) with NA preserved."""
    return np.array([np.nan if (v is None or (isinstance(v, float) and math.isnan(v))) else float(as_bool(v))
                     for v in series], float)


def sel(df, r0=None, noise=None, mm=None):
    m = np.ones(len(df), bool)
    if r0 is not None:
        m &= np.abs(df['r0'].values - r0) < 1e-8
    if noise is not None:
        m &= np.abs(df['noise_sd'].values - noise) < 1e-8
    if mm is not None:
        m &= df['m_requested'].values == mm
    return df[m]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    args = parse_args()
    study = args.study
    if study not in ('final', 'pilot'):
        raise SystemExit('Invalid --study; use final or pilot')
    B = int(args.replications if args.replications is not None else ('10' if study == 'pilot' else '1000'))
    n = int(args.n)
    requested_m = sorted({int(v) for v in numvec(args.m_values, 'm-values')})
    true_rs = numvec(args.r_values, 'r-values')
    noises = numvec(args.noise_values, 'noise-values')
    phi0 = float(args.phi)
    seed0 = int(args.seed)
    maxit = int(args.maxit)
    outdir = args.output_dir or ('pz_prediction_sensitivity_pilot' if study == 'pilot' else 'pz_exact_manuscript_1000')
    trees = int(args.trees)
    anchors_n = int(args.anchors)
    mtry_mode = args.mtry_mode
    pilot_anchors = sorted({int(v) for v in numvec(args.pilot_anchors, 'pilot-anchors')})
    pilot_mtry = args.pilot_mtry_modes.split(',')
    if any(m not in ('fixed2', 'sqrt', 'oob') for m in pilot_mtry) or any(a < 2 for a in pilot_anchors):
        raise SystemExit('Invalid pilot settings')
    include_oracle = not args.no_oracle
    if trees < 1 or anchors_n < 2 or mtry_mode not in ('fixed2', 'sqrt', 'oob'):
        raise SystemExit('Invalid --trees, --anchors or --mtry-mode')
    resume = args.resume
    if (B < 1 or n < 80 or len(requested_m) < 1 or any(m < 30 for m in requested_m) or
            any(r < 1 for r in true_rs) or any(r > 10 for r in true_rs) or any(v <= 0 for v in noises) or
            not math.isfinite(phi0) or maxit < 1):
        raise SystemExit('Invalid simulation settings')
    os.makedirs(outdir, exist_ok=True)

    estfile = os.path.join(outdir, 'replication_estimates.csv')
    audfile = os.path.join(outdir, 'optimizer_starts.csv')
    predfile = os.path.join(outdir, 'prediction_metrics.csv')
    sumfile = os.path.join(outdir, 'summary.csv')
    poolsfile = os.path.join(outdir, 'pooled_summary.csv')
    predsumfile = os.path.join(outdir, 'prediction_summary.csv')
    sensfile = os.path.join(outdir, 'prediction_sensitivity.csv')
    senssumfile = os.path.join(outdir, 'prediction_sensitivity_summary.csv')
    configfile = os.path.join(outdir, 'configuration.txt')
    g = lambda v: f'{v:g}'
    config = [
        f"study={study}; n={n}; B={B}; requested_m={','.join(map(str, requested_m))}; "
        f"r0={','.join(map(g, true_rs))}; noise_sd={','.join(map(g, noises))}; phi0={g(phi0)}",
        f'coefficient c = {COEF:.12f} (Q_R + c*||z||); no screening',
        'Training = all except upper-right quadrant; nested spatially balanced subsets.',
        'Simulation fixed domain [0,1]^2; covariance exp(-d/.25); spatial variance=1.',
        'Optimization: six starts, L-BFGS-B, circular r<=10 via objective barrier.',
        f"Prediction: RF RF-XY RFsp PZ-D-RFsp; oracle={str(include_oracle).upper()}; trees={trees}; anchors={anchors_n}",
        f'RF mtry_mode={mtry_mode}; min.node.size=5; anchors from first training locations.',
        f"Pilot anchors={','.join(map(str, pilot_anchors))}; pilot mtry modes={','.join(pilot_mtry)}; "
        'pilot uses largest requested m only.',
        'Exact manuscript v3: only converged feasible candidates; last record wins; failed fits/predictions retried.',
        f'Seed={seed0}; Python version={platform.python_version()}',
    ]
    if not resume:
        if any(os.path.exists(p) for p in (estfile, audfile, predfile, sensfile)):
            raise SystemExit('Existing outputs found. Use --resume or select a new --output-dir.')
        with open(configfile, 'w') as fh:
            fh.write('\n'.join(config) + '\n')
    else:
        if not os.path.exists(configfile):
            raise SystemExit('Cannot resume: configuration.txt missing')
        with open(configfile) as fh:
            if fh.read().splitlines() != config:
                raise SystemExit('Resume configuration mismatch. Use original options or new output directory.')

    cfg = dict(study=study, n=n, phi0=phi0, seed0=seed0, maxit=maxit, requested_m=requested_m,
               trees=trees, anchors_n=anchors_n, mtry_mode=mtry_mode, pilot_anchors=pilot_anchors,
               pilot_mtry=pilot_mtry, include_oracle=include_oracle, jobs=max(1, args.jobs))
    all_models = ['RF', 'RF-XY', 'RFsp', 'PZ-D-RFsp'] + (['Oracle-D-RFsp'] if include_oracle else [])

    # ---- caches from previous output (latest record wins) ----
    old_est, old_pred, sens_completed = {}, {}, set()
    for r in latest_records(read_existing(estfile), ['r0', 'noise_sd', 'rep', 'm_requested']).to_dict('records'):
        old_est[(float(r['r0']), float(r['noise_sd']), int(r['rep']), int(r['m_requested']))] = r
    for r in latest_records(read_existing(predfile), ['r0', 'noise_sd', 'rep', 'm_requested', 'model']).to_dict('records'):
        old_pred[(float(r['r0']), float(r['noise_sd']), int(r['rep']), int(r['m_requested']), r['model'])] = r
    if study == 'pilot':
        os_ = latest_records(read_existing(sensfile),
                             ['r0', 'noise_sd', 'rep', 'm_requested', 'anchors', 'mtry_mode', 'model'])
        for r in os_.to_dict('records'):
            if fin(r['rmse']) and fin(r['mae']):
                sens_completed.add((float(r['r0']), float(r['noise_sd']), int(r['rep']), int(r['m_requested']),
                                    int(r['anchors']), r['mtry_mode'], r['model']))

    def unit_args(r0, noise, rep):
        ce = {m: old_est[(r0, noise, rep, m)] for m in requested_m if (r0, noise, rep, m) in old_est}
        cp = {(m, mod): old_pred[(r0, noise, rep, m, mod)]
              for m in requested_m for mod in all_models if (r0, noise, rep, m, mod) in old_pred}
        sd = {(m, a, mo, mod) for (r_, n_, rp, m, a, mo, mod) in sens_completed
              if r_ == r0 and n_ == noise and rp == rep} if sens_completed else set()
        return cfg, r0, noise, rep, ce, cp, sd

    def write_unit(res):
        est, aud, pred, sens = res
        append_rows(aud, audfile, AUD_COLS)
        append_rows(est, estfile, EST_COLS)
        append_rows(pred, predfile, PRED_COLS)
        append_rows(sens, sensfile, SENS_COLS)

    print(f"Joint validation: B={B}, n={n}, REML m={','.join(map(str, requested_m))}, forests={trees} trees, "
          f"jobs={cfg['jobs']}", flush=True)
    t0 = time.time()
    for r0 in true_rs:
        for noise in noises:
            print(f'Scenario: r0={r0:g}, noise SD={noise:g}', flush=True)
            reps = list(range(1, B + 1))
            if cfg['jobs'] == 1:
                results = (process_unit(*unit_args(r0, noise, rp)) for rp in reps)
            else:
                results = Parallel(n_jobs=cfg['jobs'], return_as='generator')(
                    delayed(process_unit)(*unit_args(r0, noise, rp)) for rp in reps)
            for rp, res in zip(reps, results):
                write_unit(res)
                if rp % 5 == 0 or rp == B:
                    print(f'  Completed {rp}/{B} replications  [{(time.time() - t0) / 60:.1f} min elapsed]',
                          flush=True)

    # ------------------------------- Summaries ---------------------------------
    allr = latest_records(pd.read_csv(estfile), ['r0', 'noise_sd', 'rep', 'm_requested'])
    res = []
    for r0 in true_rs:
        for noise in noises:
            for mm in requested_m:
                df = sel(allr, r0, noise, mm)
                rh = df['r_hat'].values.astype(float)
                kh = df['kappa_hat'].values.astype(float)
                pe = df['phi_abs_error'].values.astype(float)
                oe = df['objective_excess'].values.astype(float)
                exc = np.where(np.isfinite(oe), (oe > 1e-5).astype(float), np.nan)
                res.append({
                    'r0': r0, 'noise_sd': noise, 'm_requested': mm, 'B_complete': len(df),
                    'm_actual_mean': num_mean(df['m_actual']),
                    'fit_convergence_rate': num_mean(to01(df['success'])),
                    'mean_r': num_mean(rh),
                    'median_r': float(np.median(rh[np.isfinite(rh)])) if np.isfinite(rh).any() else np.nan,
                    'bias_r': num_mean(rh - r0), 'sd_r': num_sd(rh), 'rmse_r': num_rmse(rh - r0),
                    'phi_mae': np.nan if r0 == 1 else num_mean(pe),
                    'phi_rmse': np.nan if r0 == 1 else num_rmse(pe),
                    'mean_rho': num_mean(df['rho_hat']), 'mean_eta': num_mean(df['eta_hat']),
                    'mean_kappa': num_mean(kh), 'bias_kappa': num_mean(kh - math.log(r0)),
                    'rmse_kappa': num_rmse(kh - math.log(r0)),
                    'r_max_hit_rate': num_mean(to01(df['bound_hit'])),
                    'objective_excess_positive_rate': num_mean(exc)})
    pd.DataFrame(res).to_csv(sumfile, index=False, na_rep='')

    pooled = []
    for mm in requested_m:
        for nn in [np.nan] + list(noises):
            dd = allr[allr['m_requested'] == mm]
            if math.isfinite(nn):
                dd = dd[np.abs(dd['noise_sd'].values - nn) < 1e-8]
            rh = dd['r_hat'].values.astype(float)
            kh = dd['kappa_hat'].values.astype(float)
            r0v = dd['r0'].values.astype(float)
            pooled.append({
                'm_requested': mm, 'noise_sd': nn, 'n_estimates': int(np.isfinite(rh).sum()),
                'pooled_rmse_r': num_rmse(rh - r0v), 'pooled_rmse_kappa': num_rmse(kh - np.log(r0v)),
                'pooled_mean_absolute_error_r': num_mean(np.abs(rh - r0v)),
                'selected_convergence_rate': num_mean(to01(dd['success'])),
                'r_upper_bound_rate': num_mean(to01(dd['bound_hit']))})
    pd.DataFrame(pooled).to_csv(poolsfile, index=False, na_rep='')

    pred = latest_records(pd.read_csv(predfile), ['r0', 'noise_sd', 'rep', 'm_requested', 'model'])
    keys = ['r0', 'noise_sd', 'rep', 'm_requested']
    base = pred.loc[pred['model'] == 'RFsp', keys + ['rmse', 'mae']].rename(
        columns={'rmse': 'rfsp_rmse', 'mae': 'rfsp_mae'})
    pred = pred.merge(base, on=keys, how='left', sort=False)
    pred['delta_rmse'] = pred['rmse'] - pred['rfsp_rmse']  # negative means better than RFsp
    pred['delta_mae'] = pred['mae'] - pred['rfsp_mae']
    pred['beats_rfsp'] = np.where(np.isfinite(pred['delta_rmse']), (pred['delta_rmse'] < 0).astype(float), np.nan)
    pred.to_csv(os.path.join(outdir, 'prediction_paired_differences.csv'), index=False, na_rep='')
    ps = []
    for r0 in true_rs:
        for noise in noises:
            for mm in requested_m:
                for model in all_models:
                    df = sel(pred, r0, noise, mm)
                    df = df[df['model'] == model]
                    ps.append({
                        'r0': r0, 'noise_sd': noise, 'm_requested': mm, 'model': model,
                        'B_complete': len(df), 'B_valid': int(np.isfinite(df['rmse'].values.astype(float)).sum()),
                        'mean_RMSE': num_mean(df['rmse']), 'sd_RMSE': num_sd(df['rmse']),
                        'mean_MAE': num_mean(df['mae']), 'mean_R2': num_mean(df['r2']),
                        'mean_delta_RMSE_vs_RFsp': num_mean(df['delta_rmse']),
                        'win_rate_vs_RFsp': num_mean(df['beats_rfsp']),
                        'sd_delta_RMSE': num_sd(df['delta_rmse'])})
    pd.DataFrame(ps).to_csv(predsumfile, index=False, na_rep='')
    print('FINISHED.\nParameter summary: ', sumfile, '\nPrediction summary: ', predsumfile,
          '\nIndividual estimates: ', estfile, '\nPrediction metrics: ', predfile,
          '\nOptimizer starts: ', audfile, flush=True)

    if study == 'pilot' and os.path.exists(sensfile):
        sens = latest_records(pd.read_csv(sensfile),
                              ['r0', 'noise_sd', 'rep', 'm_requested', 'anchors', 'mtry_mode', 'model'])
        k6 = ['r0', 'noise_sd', 'rep', 'm_requested', 'anchors', 'mtry_mode']
        rfsp = sens.loc[sens['model'] == 'RFsp', k6 + ['rmse']].rename(columns={'rmse': 'rfsp_rmse'})
        sens = sens.merge(rfsp, on=k6, how='left', sort=False)
        sens['delta_rmse'] = sens['rmse'] - sens['rfsp_rmse']
        sens.to_csv(os.path.join(outdir, 'prediction_sensitivity_paired.csv'), index=False, na_rep='')
        rows = []
        for a_n, mode, model in sens[['anchors', 'mtry_mode', 'model']].drop_duplicates().itertuples(index=False, name=None):
            x = sens[(sens['anchors'] == a_n) & (sens['mtry_mode'] == mode) & (sens['model'] == model)]
            dr = x['delta_rmse'].values.astype(float)
            rows.append({'anchors': a_n, 'mtry_mode': mode, 'model': model,
                         'n_attempted': len(x), 'n_valid': int(np.isfinite(x['rmse'].values.astype(float)).sum()),
                         'mean_rmse': num_mean(x['rmse']), 'mean_mae': num_mean(x['mae']),
                         'mean_r2': num_mean(x['r2']), 'mean_delta_rmse_vs_rfsp': num_mean(dr),
                         'rfsp_win_fraction': num_mean(np.where(np.isfinite(dr), (dr < 0).astype(float), np.nan))})
        pd.DataFrame(rows).to_csv(senssumfile, index=False, na_rep='')
        print('Pilot sensitivity summary: ', senssumfile)


if __name__ == '__main__':
    main()
