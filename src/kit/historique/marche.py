"""Variables de marché du panel, recalculées avec les définitions du jeu JKP (code `bkelly-lab/ReplicationCrisis`).

Le code SAS d'origine est recopié dans `docs/historique/jkp/` (market_chars.sas, char_macros.sas, main.sas).
Fenêtres de JKP : « 21d » = le mois civil (au moins 15 séances), « 126d » = 6 mois (60), « 252d » = 12 mois (120),
« 1260d » = 60 mois (750) ; régressions mensuelles sur 60 mois (36) et 36 mois (24).

Écarts connus à la recette d'origine, faute de données :
- facteurs : Fama-French (site de K. French) et q-factors (global-q.org) au lieu des facteurs que JKP construit
  sur sa propre base ;
- volume, plus haut et plus bas : Yahoo (consolidé), donc absents pour les titres que Yahoo ne garde pas ;
- actions en circulation : couverture des dépôts 10-K/10-Q (XBRL, telles que déposées), ajustées des splits ;
- un titre commence à la première date de nos sources (2004 au plus tôt) : les comptes de mois (`count`) sont
  tronqués, ce qui ne change rien à partir de 2010 pour les fenêtres de 60 mois au plus.
Chaque variable est validée contre le panel officiel sur 2015-2016 avant d'être gardée (`validation.py`).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .quotidien import Quotidien, facteurs_mensuels

warnings.filterwarnings("ignore", category=RuntimeWarning, module=__name__)

VARIABLES_MARCHE = [
    "market_equity", "prc", "age",
    "ret_1_0", "ret_3_1", "ret_6_1", "ret_9_1", "ret_12_1", "ret_12_7", "ret_60_12",
    "seas_1_1an", "seas_1_1na", "seas_2_5an", "seas_2_5na",
    "chcsho_12m", "eqnpo_12m", "div12m_me",
    "beta_60m", "resff3_12_1", "resff3_6_1",
    "rvol_21d", "rmax1_21d", "rmax5_21d", "rskew_21d", "rmax5_rvol_21d",
    "ivol_capm_21d", "iskew_capm_21d", "coskew_21d", "ivol_ff3_21d", "iskew_ff3_21d",
    "ivol_hxz4_21d", "iskew_hxz4_21d", "beta_dimson_21d", "zero_trades_21d", "bidaskhl_21d",
    "zero_trades_126d", "turnover_126d", "turnover_var_126d", "dolvol_126d", "dolvol_var_126d", "ami_126d",
    "ivol_capm_252d", "betadown_252d", "zero_trades_252d", "prc_highprc_252d",
    "corr_1260d", "betabab_1260d",
]


# --- Statistiques élémentaires sur des matrices à trous (séances x titres) --------------------------------------

def _n(x):
    return np.sum(~np.isnan(x), axis=0)


def _std(x):
    """Écart-type d'échantillon (n - 1), colonne par colonne."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanstd(x, axis=0, ddof=1)


def _skew_sas(x):
    """Asymétrie de PROC MEANS : n / ((n-1)(n-2)) * somme(((x - m) / s)^3)."""
    n = _n(x).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.nanmean(x, axis=0)
        s = np.nanstd(x, axis=0, ddof=1)
        z = ((x - m) / s) ** 3
        out = n / ((n - 1) * (n - 2)) * np.nansum(z, axis=0)
    out[(n < 3) | ~(s > 0)] = np.nan
    return out


def _regression(y, X, n_min):
    """MCO colonne par colonne avec constante. y : T x N à trous ; X : T x k (sans trou).

    Rend (coefficients N x (k+1), résidus T x N, n). SSE / (edf + 1) donne la variance d'ivol de JKP.
    """
    T, N = y.shape
    Z = np.column_stack([np.ones(T), X])                 # T x (k+1)
    m = ~np.isnan(y)
    yz = np.where(m, y, 0.0)
    mf = m.astype(float)
    ZZ = np.einsum("tn,ti,tj->nij", mf, Z, Z)
    Zy = np.einsum("ti,tn->ni", Z, yz)
    n = mf.sum(axis=0)
    ok = n >= max(n_min, Z.shape[1] + 1)
    b = np.full((N, Z.shape[1]), np.nan)
    if ok.any():
        try:
            b[ok] = np.linalg.solve(ZZ[ok], Zy[ok][..., None])[..., 0]
        except np.linalg.LinAlgError:
            for j in np.where(ok)[0]:
                try:
                    b[j] = np.linalg.solve(ZZ[j], Zy[j])
                except np.linalg.LinAlgError:
                    pass
    res = y - Z @ b.T
    res[~m] = np.nan
    res[:, ~ok] = np.nan
    return b, res, n


def _ivol(res, n, k):
    """sqrt(SSE / (edf + 1)) avec edf = n - k - 1 (k régresseurs hors constante)."""
    sse = np.nansum(res ** 2, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(sse / (n - k))
    out[np.isnan(res).all(axis=0)] = np.nan
    return out


# --- Variables quotidiennes ------------------------------------------------------------------------------------

def _mois(dates: pd.DatetimeIndex) -> np.ndarray:
    return (dates.year * 12 + dates.month - 1).to_numpy()


def _rangs_fractionnaires_desc(v):
    """Rang décroissant fractionnaire (1/n pour le plus grand), égalités au rang moyen, NaN ignorés."""
    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    if ok.sum() == 0:
        return out
    s = pd.Series(-v[ok]).rank(method="average").to_numpy()
    out[ok] = s / ok.sum()
    return out


def _corwin_schultz(q: Quotidien, i0: int, i1: int, j_all: np.ndarray) -> np.ndarray:
    """bidaskhl_21d : écart de Corwin-Schultz moyen du mois (plus de 10 valeurs), recette `bidask_hl` de JKP."""
    sl = slice(max(i0 - 1, 0), i1)
    a = q.ajust[sl]
    # prix ajustés des splits, comme JKP (prc / adjfct)
    H, L, P, V = q.high[sl] / a, q.low[sl] / a, q.prc[sl] / a, q.vol[sl]
    bad = (L >= H) | (L <= 0) | (H <= 0) | (V == 0) | np.isnan(H) | np.isnan(L)
    H[bad], L[bad] = np.nan, np.nan
    # remplacement des jours manquants par la plage de la veille (règle de JKP)
    for t in range(1, H.shape[0]):
        m = np.isnan(H[t]) & ~np.isnan(H[t - 1]) & ~np.isnan(P[t])
        if not m.any():
            continue
        lo, hi, p = L[t - 1, m], H[t - 1, m], P[t, m]
        nl, nh = lo.copy(), hi.copy()
        sous, dessus = p < lo, p > hi
        nl[sous], nh[sous] = p[sous], hi[sous] - (lo[sous] - p[sous])
        nl[dessus], nh[dessus] = lo[dessus] + (p[dessus] - hi[dessus]), p[dessus]
        L[t, m], H[t, m] = nl, nh
    trop = (L != 0) & (H / L > 8)
    H[trop], L[trop] = np.nan, np.nan
    Pl = np.vstack([np.full((1, P.shape[1]), np.nan), P[:-1]])
    Hl = np.vstack([np.full((1, H.shape[1]), np.nan), H[:-1]])
    Ll = np.vstack([np.full((1, L.shape[1]), np.nan), L[:-1]])
    Ht, Lt = H.copy(), L.copy()
    c1 = (Pl < L) & (Pl > 0)
    Ht[c1], Lt[c1] = H[c1] - (L[c1] - Pl[c1]), Pl[c1]
    c2 = (Pl > H) & (Pl > 0)
    Ht[c2], Lt[c2] = Pl[c2], L[c2] + (Pl[c2] - H[c2])
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.log(Ht / Lt) ** 2 + np.log(Hl / Ll) ** 2
        gamma = np.log(np.fmax(Ht, Hl) / np.fmin(Lt, Ll)) ** 2
        const = 3 - 2 * np.sqrt(2)
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / const - np.sqrt(gamma / const)
        spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    spread0 = np.where(np.isnan(spread), np.nan, np.maximum(spread, 0))
    spread0 = spread0[1:] if i0 > 0 else spread0
    n = _n(spread0)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(spread0, axis=0)
    out[n <= 10] = np.nan
    return out


def variables_quotidiennes(q: Quotidien, mois_calcul: list[pd.Timestamp], actions: np.ndarray) -> dict[str, np.ndarray]:
    """Variables tirées des séances, pour chaque fin de mois demandée. `actions` : T x N, en millions."""
    fac = q.facteurs
    mkt = fac["mktrf"].to_numpy()
    rf = fac["rf"].to_numpy()
    ff3 = fac[["mktrf", "smb_ff", "hml"]].to_numpy()
    hxz = fac[["mktrf", "smb_hxz", "roe", "inv"]].to_numpy()
    mo = _mois(q.dates)
    T, N = q.ret.shape
    ret = q.ret.copy()
    ret_exc = ret - rf[:, None]
    # mois avec 10 rendements nuls ou plus : exclus des statistiques de rendement (`zero_obs < 10`)
    zero = (ret == 0).astype(float)
    zero_mois = np.zeros((T, N))
    for m in np.unique(mo):
        r = mo == m
        zero_mois[r] = zero[r].sum(axis=0)
    ecran = ~np.isnan(ret_exc) & (zero_mois < 10)
    re_s = np.where(ecran, ret_exc, np.nan)
    r_s = np.where(ecran, ret, np.nan)
    dolvol = q.prc * q.vol
    turnover = q.vol / (actions * 1e6)
    # lead / lag du marché pour le bêta de Dimson : le lead ne traverse pas la fin de mois
    mkt_lg = np.r_[np.nan, mkt[:-1]]
    mkt_ld = np.r_[mkt[1:], np.nan]
    mkt_ld[np.r_[mo[1:] != mo[:-1], True]] = np.nan
    # sommes glissantes sur 3 séances, par titre, sur ses propres lignes (lag de SAS)
    re3 = np.full((T, N), np.nan)
    mk3 = np.full((T, N), np.nan)
    for j in range(N):
        idx = np.where(~np.isnan(ret_exc[:, j]))[0]
        if len(idx) < 3:
            continue
        v = ret_exc[idx, j]
        mv = mkt[idx]
        re3[idx[2:], j] = v[2:] + v[1:-1] + v[:-2]
        mk3[idx[2:], j] = mv[2:] + mv[1:-1] + mv[:-2]
    ecran3 = ~np.isnan(re3) & (zero_mois < 10)
    re3 = np.where(ecran3, re3, np.nan)
    mk3 = np.where(ecran3, mk3, np.nan)

    noms = ["rvol_21d", "rmax1_21d", "rmax5_21d", "rskew_21d", "ivol_capm_21d", "iskew_capm_21d", "coskew_21d",
            "ivol_ff3_21d", "iskew_ff3_21d", "ivol_hxz4_21d", "iskew_hxz4_21d", "beta_dimson_21d",
            "zero_trades_21d", "bidaskhl_21d", "zero_trades_126d", "turnover_126d", "turnover_var_126d",
            "dolvol_126d", "dolvol_var_126d", "ami_126d", "rvol_252d", "ivol_capm_252d", "betadown_252d",
            "zero_trades_252d", "prc_highprc_252d", "mktvol_252d", "corr_1260d", "dolvol"]
    out = {k: np.full((len(mois_calcul), N), np.nan) for k in noms}

    def fenetre(eom: pd.Timestamp, n_mois: int):
        m1 = eom.year * 12 + eom.month - 1
        rows = np.where((mo > m1 - n_mois) & (mo <= m1))[0]
        return (rows[0], rows[-1] + 1) if len(rows) else (0, 0)

    def zero_trades(i0, i1, n_min):
        v, t = q.vol[i0:i1], turnover[i0:i1]
        n = _n(v)
        with np.errstate(invalid="ignore"):
            zt = np.nanmean(np.where(np.isnan(v), np.nan, (v == 0).astype(float)), axis=0) * 21
            tu = np.nanmean(t, axis=0)
        zt[n < n_min] = np.nan
        tu[(n < n_min) | np.isnan(zt)] = np.nan
        rk = _rangs_fractionnaires_desc(tu)
        return zt + rk / 100

    for k, eom in enumerate(mois_calcul):
        # --- 21d : le mois civil, 15 séances au moins
        i0, i1 = fenetre(eom, 1)
        if i1 > i0:
            y, r = re_s[i0:i1], r_s[i0:i1]
            n = _n(y)
            ok = n >= 15
            with np.errstate(invalid="ignore"):
                out["rvol_21d"][k] = np.where(ok, _std(y), np.nan)
                srt = -np.sort(-np.where(np.isnan(r), -np.inf, r), axis=0)
                top = np.where(np.isinf(srt[:5]), np.nan, srt[:5])
                out["rmax1_21d"][k] = np.where(ok, top[0], np.nan)
                out["rmax5_21d"][k] = np.where(ok, np.nanmean(top, axis=0), np.nan)
            out["rskew_21d"][k] = np.where(ok, _skew_sas(y), np.nan)
            b, res, nn = _regression(y, mkt[i0:i1, None], 15)
            out["ivol_capm_21d"][k] = _ivol(res, nn, 1)
            out["iskew_capm_21d"][k] = np.where(nn >= 15, _skew_sas(res), np.nan)
            mres = ~np.isnan(res)
            mk = np.where(mres, mkt[i0:i1, None], np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                mdm = mk - np.nanmean(mk, axis=0)
                cs = np.nanmean(res * mdm ** 2, axis=0) / (np.sqrt(np.nanmean(res ** 2, axis=0)) * np.nanmean(mdm ** 2, axis=0))
            out["coskew_21d"][k] = np.where(nn >= 15, cs, np.nan)
            _, res3, n3 = _regression(y, ff3[i0:i1], 15)
            out["ivol_ff3_21d"][k] = _ivol(res3, n3, 3)
            out["iskew_ff3_21d"][k] = np.where(n3 >= 15, _skew_sas(res3), np.nan)
            hx = hxz[i0:i1]
            if not np.isnan(hx).any():
                _, res4, n4 = _regression(y, hx, 15)
                out["ivol_hxz4_21d"][k] = _ivol(res4, n4, 4)
                out["iskew_hxz4_21d"][k] = np.where(n4 >= 15, _skew_sas(res4), np.nan)
            Xd = np.column_stack([mkt[i0:i1], mkt_lg[i0:i1], mkt_ld[i0:i1]])
            okd = ~np.isnan(Xd).any(axis=1)
            bd, _, nd = _regression(y[okd], Xd[okd], 14)
            out["beta_dimson_21d"][k] = bd[:, 1:].sum(axis=1)
            out["zero_trades_21d"][k] = zero_trades(i0, i1, 15)
            out["bidaskhl_21d"][k] = _corwin_schultz(q, i0, i1, np.arange(N))
            with np.errstate(invalid="ignore"):
                out["dolvol"][k] = np.nansum(dolvol[i0:i1], axis=0)
            out["dolvol"][k][_n(dolvol[i0:i1]) == 0] = np.nan
        # --- 126d : 6 mois, 60 séances
        i0, i1 = fenetre(eom, 6)
        if i1 > i0:
            out["zero_trades_126d"][k] = zero_trades(i0, i1, 60)
            t = turnover[i0:i1]
            nt = _n(t)
            with np.errstate(invalid="ignore", divide="ignore"):
                tm = np.nanmean(t, axis=0)
                out["turnover_126d"][k] = np.where(nt >= 60, tm, np.nan)
                out["turnover_var_126d"][k] = np.where(nt >= 60, _std(t) / tm, np.nan)
                d = dolvol[i0:i1]
                nd_ = _n(d)
                dm = np.nanmean(d, axis=0)
                out["dolvol_126d"][k] = np.where(nd_ >= 60, dm, np.nan)
                out["dolvol_var_126d"][k] = np.where(nd_ >= 60, _std(d) / dm, np.nan)
                ds = np.where(ecran[i0:i1], d, np.nan)
                ds = np.where(ds > 0, ds, np.nan)
                am = np.abs(r_s[i0:i1]) / ds
                na = _n(np.where(np.isnan(re_s[i0:i1]), np.nan, d))
                out["ami_126d"][k] = np.where(na >= 60, np.nanmean(am, axis=0) * 1e6, np.nan)
        # --- 252d : 12 mois, 120 séances
        i0, i1 = fenetre(eom, 12)
        if i1 > i0:
            y = re_s[i0:i1]
            n = _n(y)
            ok = n >= 120
            out["rvol_252d"][k] = np.where(ok, _std(y), np.nan)
            _, res, nn = _regression(y, mkt[i0:i1, None], 120)
            out["ivol_capm_252d"][k] = _ivol(res, nn, 1)
            neg = mkt[i0:i1] < 0
            bdn, _, ndn = _regression(y[neg], mkt[i0:i1][neg, None], 60)
            out["betadown_252d"][k] = bdn[:, 1]
            out["zero_trades_252d"][k] = zero_trades(i0, i1, 120)
            pa = np.where(ecran[i0:i1], q.prc_adj[i0:i1], np.nan)
            npa = _n(pa)
            with np.errstate(invalid="ignore", divide="ignore"):
                dernier = np.array([pa[np.where(~np.isnan(pa[:, j]))[0][-1], j] if npa[j] else np.nan for j in range(N)])
                out["prc_highprc_252d"][k] = np.where(npa >= 120, dernier / np.nanmax(np.where(np.isnan(pa), -np.inf, pa), axis=0), np.nan)
                mkm = np.where(np.isnan(y), np.nan, mkt[i0:i1, None])
                out["mktvol_252d"][k] = np.where(ok, _std(mkm), np.nan)
        # --- 1260d : 60 mois, 750 séances, corrélation des sommes sur 3 séances
        i0, i1 = fenetre(eom, 60)
        if i1 > i0:
            a, b = re3[i0:i1], mk3[i0:i1]
            m = ~np.isnan(a) & ~np.isnan(b)
            n = m.sum(axis=0)
            a0, b0 = np.where(m, a, 0.0), np.where(m, b, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                ma, mb = a0.sum(0) / n, b0.sum(0) / n
                cov = (np.where(m, (a - ma) * (b - mb), 0.0)).sum(0)
                va = (np.where(m, (a - ma) ** 2, 0.0)).sum(0)
                vb = (np.where(m, (b - mb) ** 2, 0.0)).sum(0)
                out["corr_1260d"][k] = np.where(n >= 750, cov / np.sqrt(va * vb), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["betabab_1260d"] = out["corr_1260d"] * out["rvol_252d"] / out["mktvol_252d"]
        out["rmax5_rvol_21d"] = out["rmax5_21d"] / out["rvol_252d"]
    return out


# --- Variables mensuelles --------------------------------------------------------------------------------------

@dataclass
class Mensuel:
    """Matrices mois x permnos, du premier au dernier mois des sources."""
    mois: pd.DatetimeIndex
    permnos: np.ndarray
    ret: np.ndarray
    prc: np.ndarray
    shares: np.ndarray
    me: np.ndarray
    div: np.ndarray
    ajust: np.ndarray       # facteur d'ajustement du dernier jour du mois (actions ajustées = actions x ajust)
    date: np.ndarray
    present: np.ndarray     # mois entre la première et la dernière observation du titre
    cnt: np.ndarray         # rang du mois dans la vie du titre (1 au premier mois), `count` de JKP


def mensuel(q: Quotidien, actions: np.ndarray) -> Mensuel:
    """Agrège les séances au mois : rendement composé, dernier prix, actions, dividendes, cumul des splits."""
    mo = _mois(q.dates)
    um = np.unique(mo)
    M, N = len(um), q.ret.shape[1]
    out = {k: np.full((M, N), np.nan) for k in ("ret", "prc", "shares", "div", "ajust")}
    date = np.full((M, N), np.datetime64("NaT"), dtype="datetime64[ns]")
    j = np.arange(N)
    for k, m in enumerate(um):
        r = np.where(mo == m)[0]
        R = q.ret[r]
        n = _n(R)
        with np.errstate(invalid="ignore"):
            out["ret"][k] = np.where(n > 0, np.nanprod(1 + R, axis=0) - 1, np.nan)
        P = q.prc[r]
        ok = ~np.isnan(P)
        has = ok.any(axis=0)
        last = ok.shape[0] - 1 - np.argmax(ok[::-1], axis=0)
        out["prc"][k] = np.where(has, P[last, j], np.nan)
        out["shares"][k] = np.where(has, actions[r][last, j], np.nan)
        date[k] = np.where(has, q.dates.to_numpy()[r][last], np.datetime64("NaT"))
        d = q.div[r]
        connu = (~np.isnan(d)).any(axis=0)
        out["div"][k] = np.where(has & connu, np.nansum(d, axis=0), np.nan)
        out["ajust"][k] = np.where(has, q.ajust[r][last, j], np.nan)
        out["ret"][k][~has & (n == 0)] = np.nan
    obs = ~np.isnan(out["ret"]) | ~np.isnan(out["prc"])
    premier = np.where(obs.any(axis=0), np.argmax(obs, axis=0), M)
    dernier = np.where(obs.any(axis=0), M - 1 - np.argmax(obs[::-1], axis=0), -1)
    ligne = np.arange(M)[:, None]
    present = (ligne >= premier) & (ligne <= dernier)
    cnt = np.where(present, ligne - premier + 1, 0)
    mois = pd.DatetimeIndex([pd.Timestamp(year=m // 12, month=m % 12 + 1, day=1) + pd.offsets.MonthEnd(0) for m in um])
    me = out["prc"] * out["shares"]
    return Mensuel(mois=mois, permnos=q.permnos, me=me, date=date, present=present, cnt=cnt, **out)


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return x
    return np.vstack([np.full((k, x.shape[1]), np.nan), x[:-k]])


def _winsor_coupe(x: np.ndarray, bas: float = 0.001, haut: float = 0.999) -> np.ndarray:
    """Écrête chaque mois (ligne) aux quantiles 0,1 % et 99,9 % de la coupe."""
    with np.errstate(invalid="ignore"):
        lo = np.nanquantile(x, bas, axis=1, keepdims=True)
        hi = np.nanquantile(x, haut, axis=1, keepdims=True)
    return np.clip(x, lo, hi)


def variables_mensuelles(m: Mensuel) -> dict[str, np.ndarray]:
    """Momentum, retournement, saisonnalité, émissions, dividendes, bêta 60 mois, momentum résiduel FF3."""
    fm = facteurs_mensuels().reindex(m.mois)
    rx = np.where(m.present, m.ret, np.nan)
    ri = np.cumprod(1 + np.nan_to_num(rx), axis=0)
    cnt = m.cnt
    v = {"market_equity": m.me.copy(), "prc": m.prc.copy()}
    for a, b in [(1, 0), (3, 1), (6, 1), (9, 1), (12, 1), (12, 7), (60, 12)]:
        with np.errstate(invalid="ignore", divide="ignore"):
            x = _lag(ri, b) / _lag(ri, a) - 1
        x[(cnt <= a) | np.isnan(_lag(rx, b))] = np.nan
        v[f"ret_{a}_{b}"] = x
    for s, e in [(1, 1), (2, 5)]:
        tous = list(range((s - 1) * 12, e * 12))
        an = [i * 12 - 1 for i in range(s, e + 1)]
        tot = sum(_lag(rx, i) for i in tous)
        a_ = sum(_lag(rx, i) for i in an)
        x_an, x_na = a_ / len(an), (tot - a_) / (len(tous) - len(an))
        x_an[cnt < e * 12] = np.nan
        x_na[cnt < e * 12] = np.nan
        v[f"seas_{s}_{e}an"], v[f"seas_{s}_{e}na"] = x_an, x_na
    with np.errstate(invalid="ignore", divide="ignore"):
        sa = m.shares * m.ajust
        x = sa / _lag(sa, 12) - 1
        x[cnt <= 12] = np.nan
        v["chcsho_12m"] = x
        x = np.log(ri / _lag(ri, 12)) - np.log(m.me / _lag(m.me, 12))
        x[cnt <= 12] = np.nan
        v["eqnpo_12m"] = x
        dsh = m.div * m.shares
        s12 = sum(np.nan_to_num(_lag(dsh, i)) for i in range(12))
        x = s12 / m.me
        x[(cnt < 12) | np.isnan(m.div)] = np.nan          # dividendes inconnus (titre non apparié à Yahoo)
        v["div12m_me"] = x
    # bêta 60 mois et momentum résiduel : rendement excédentaire écrêté par mois, mois à rendement nul exclus
    rf = fm["rf"].to_numpy()[:, None]
    re = np.where(rx == 0, np.nan, rx - rf)
    re = _winsor_coupe(re)
    X1 = fm[["mktrf"]].to_numpy()
    X3 = fm[["mktrf", "smb_ff", "hml"]].to_numpy()
    M, N = re.shape
    for nom in ("beta_60m", "resff3_12_1", "resff3_6_1"):
        v[nom] = np.full((M, N), np.nan)
    for t in range(M):
        t0 = max(0, t - 59)
        if not np.isnan(X1[t0:t + 1]).any():
            b, _, n = _regression(re[t0:t + 1], X1[t0:t + 1], 36)
            v["beta_60m"][t] = b[:, 1]
        t0 = max(0, t - 35)
        if not np.isnan(X3[t0:t + 1]).any():
            _, res, n = _regression(re[t0:t + 1], X3[t0:t + 1], 24)
            L = res.shape[0]
            for inc, nom in [(12, "resff3_12_1"), (6, "resff3_6_1")]:
                sel = res[max(0, L - inc):L - 1]           # mois t-inc+1 à t-1
                with np.errstate(invalid="ignore", divide="ignore"):
                    mu, sd = np.nanmean(sel, axis=0), np.nanstd(sel, axis=0, ddof=1)
                    v[nom][t] = np.where(n >= 24, mu / sd, np.nan)
    return v
