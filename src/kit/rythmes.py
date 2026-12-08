"""Rythmes de rééquilibrage dans la construction F03 (règle du 24/10, 16:03, dans JOURNAL.md, commit 33491e5).

    PYTHONPATH=src uv run python -m kit.rythmes controles   # modèles, variables recalculées, point dans le temps, moteur
    PYTHONPATH=src uv run python -m kit.rythmes scores      # scores rafraîchis de 2017-2018 et 2019-2020 (cache)
    PYTHONPATH=src uv run python -m kit.rythmes valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.rythmes test        # refuse sans choix.json committé ; une seule lecture

Le signal et la construction sont ceux de F03 ; seul le moment des échanges change. Score rafraîchi à la séance t :
26 variables de marché recalculées à t depuis les rendements quotidiens (définitions de historique/marche.py, fenêtres
glissantes de séances), les autres prises dans le panel du dernier mois connu, rangs du kit sur cette coupe, puis le
Ridge de l'année de la séance d'exécution. Une décision en t ne lit rien d'après la clôture de t et s'exécute en t+1.
Les étapes `controles`, `scores` et `valider` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import attribution as AT
from . import backtest as B
from . import bande_poids as BP
from . import config as C
from . import controles as K
from . import couts as CO
from . import donnees as D
from . import modele as M
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from .historique import marche as HM

SORTIE = C.SORTIES / "rythmes"
CACHE = C.CACHE / "rythmes"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"), "v1920": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
VALIDATION = ("v1718", "v1920")
REGLE = "JOURNAL.md, rythmes de rééquilibrage, 24/10 16:03 (commit 33491e5), règles de 14:35, 14:38, 15:32 et 13:50"
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
PART_FRAIS = 0.5
SEUIL_VARIABLE = 0.90
TOL_SOUPLE = 0.02            # expositions tolérées après un échange partiel, avant correction
TOL_PROJECTION = 1e-4
FRACTION = 0.5               # échange partiel de F03
SIGMAS = 3.0
HEURE_CLOTURE = pd.Timedelta(hours=16)
FORMES_8K = ("8-K", "8-K/A")
BLOC = 21

RECALCULEES = ["market_equity", "prc", "ret_1_0", "ret_3_1", "ret_6_1", "ret_9_1", "ret_12_1", "ret_12_7",
               "seas_1_1an", "seas_1_1na", "rvol_21d", "rmax1_21d", "rmax5_21d", "rskew_21d", "rmax5_rvol_21d",
               "ivol_capm_21d", "iskew_capm_21d", "coskew_21d", "ivol_ff3_21d", "iskew_ff3_21d", "ivol_hxz4_21d",
               "iskew_hxz4_21d", "beta_dimson_21d", "ivol_capm_252d", "betadown_252d", "prc_highprc_252d"]
GARDEES = ["zero_trades_21d", "zero_trades_126d", "zero_trades_252d", "turnover_126d", "turnover_var_126d",
           "dolvol_126d", "dolvol_var_126d", "ami_126d", "bidaskhl_21d", "div12m_me", "chcsho_12m", "eqnpo_12m",
           "ret_60_12", "seas_2_5an", "seas_2_5na", "beta_60m", "resff3_12_1", "resff3_6_1", "corr_1260d",
           "betabab_1260d", "age"]

# ligne -> (famille, paramètre)
LIGNES = {REFERENCE: ("f03", None), "f-040_hebdo": ("A", "hebdo"), "f-041_bihebdo": ("A", "bihebdo"),
          "f-042_mimois": ("A", "mimois"), "f-043_bande25": ("B", 0.25), "f-043_bande50": ("B", 0.50),
          "f-043_bande100": ("B", 1.00), "f-044_evenements": ("C", None), "f-045_deux_demi": ("D", None)}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def ecrire_json(chemin, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


def ecrire_pickle(obj, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_bytes(pickle.dumps(obj))
    os.replace(tmp, chemin)


def lire_pickle(chemin):
    return pickle.loads(chemin.read_bytes())


# --- 1. Données de base ----------------------------------------------------------------------------------------------

def facteurs_alignes(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Facteurs quotidiens de French et de global-q alignés sur les séances (NaN si absents)."""
    from .historique.quotidien import facteurs_quotidiens
    f = facteurs_quotidiens().set_index("date")
    return f.reindex(dates)


def calendrier_mois(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pour chaque séance : mois civil (période), vrai si c'est la dernière séance du mois, mois connu à sa clôture.

    Le panel du mois m est connu à la clôture de la dernière séance de m (section 7) ; avant, c'est m - 1.
    """
    per = dates.to_period("M")
    dern = np.r_[per[1:] != per[:-1], True]
    connu = np.where(dern, per.asi8, per.asi8 - 1)
    return per.asi8, dern, connu


def base(R_override: np.ndarray | None = None, depots_override: pd.DataFrame | None = None) -> dict:
    """Tout ce que lisent les scores, les déclencheurs et les contextes ; R et dépôts remplaçables (tests)."""
    dates, permnos, R, derniere = D.matrice_quotidienne()
    if R_override is not None:
        R = R_override
    bm = D.benchmark(dates)
    fac = facteurs_alignes(dates)
    p = D.panel()
    caracs = D.liste_caracs()
    j_de = {int(x): i for i, x in enumerate(permnos)}
    mois, dernier, connu = calendrier_mois(dates)
    derniere_seance = {int(m): int(np.flatnonzero(mois == m)[-1]) for m in np.unique(mois)}
    premier = np.full(R.shape[1], R.shape[0], dtype=np.int64)
    ok = ~np.isnan(R)
    a = ok.any(axis=0)
    premier[a] = np.argmax(ok[:, a], axis=0)
    return {"dates": dates, "permnos": permnos, "R": R, "derniere": derniere, "bm": bm, "fac": fac, "panel": p,
            "caracs": caracs, "j_de": j_de, "mois": mois, "mois_connu": connu, "derniere_seance": derniere_seance,
            "premier": premier, "depots": depots_override}


def eom_de(mois_code: int) -> pd.Timestamp:
    return pd.Period(ordinal=int(mois_code), freq="M").to_timestamp(how="end").normalize()


# --- 2. Modèles de l'année ------------------------------------------------------------------------------------------

def modele_kit(cles: pd.DataFrame, X: np.ndarray, annee: int, alpha: float) -> dict:
    """Ridge du kit pour une année de test (walk_forward : mois cibles 2015-02 à (annee-3)-12, pénalité donnée)."""
    mois_cible = (cles["eom"] + pd.offsets.MonthEnd(1))
    cible = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    d = C.decoupage(annee)
    tr = ((mois_cible >= d["train_debut"]) & (mois_cible <= d["train_fin"]) & ~np.isnan(cible)).to_numpy()
    return ajuster(X, cible, tr, alpha, annee)


def modele_1718(cles: pd.DataFrame, X: np.ndarray, annee: int, alpha: float) -> dict:
    """Ridge de 14:38 : mois cibles 2015-02 à (annee-1)-12, pénalité de 2021."""
    mois_cible = (cles["eom"] + pd.offsets.MonthEnd(1)).to_numpy()
    cible = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    tr = ((mois_cible >= np.datetime64(C.PREMIER_MOIS_CIBLE)) & (mois_cible <= np.datetime64(f"{annee - 1}-12-31"))
          & ~np.isnan(cible))
    return ajuster(X, cible, tr, alpha, annee)


def ajuster(X: np.ndarray, cible: np.ndarray, tr: np.ndarray, alpha: float, annee: int) -> dict:
    mu = X[tr].mean(axis=0, dtype=np.float64)
    sd = X[tr].std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xtr = ((X[tr] - mu) / sd).astype(np.float32)
    ytr = cible[tr]
    ymoy = ytr.mean()
    G, Xy = M._gram(Xtr, ytr - ymoy)
    vp, V = np.linalg.eigh(G)
    b = V @ ((V.T @ Xy) / (vp + alpha))
    return {"annee": annee, "alpha": float(alpha), "mu": mu, "sd": sd, "b": b, "ymoy": float(ymoy),
            "n_train": int(tr.sum())}


def prevoir(Xr: np.ndarray, mod: dict) -> np.ndarray:
    """Prévision du kit : rangs standardisés en float32, coefficients en float32, plus la moyenne de la cible."""
    Xs = ((Xr - mod["mu"]) / mod["sd"]).astype(np.float32)
    return Xs @ mod["b"].astype(np.float32) + mod["ymoy"]


def modeles(annees) -> dict:
    """Modèle utilisé pour chaque année d'exécution : 2017-2018 (14:38), 2019-2020 (kit 2021), 2021-2026 (kit)."""
    f = CACHE / "modeles.pkl"
    deja = lire_pickle(f) if f.exists() else {}
    manque = [a for a in annees if a not in deja]
    if manque:
        cles, X, _ = M.rangs_mensuels()
        journal = json.loads((C.SORTIES / "modele_journal.json").read_text(encoding="utf-8"))
        alpha = {int(x["annee_test"]): float(x["alpha_ridge"]) for x in journal}
        for a in manque:
            if a in (2017, 2018):
                deja[a] = modele_1718(cles, X, a, alpha[2021])
            elif a in (2019, 2020):
                deja[a] = {**modele_kit(cles, X, 2021, alpha[2021]), "annee": a}
            else:
                deja[a] = modele_kit(cles, X, a, alpha[a])
        ecrire_pickle(deja, f)
    return {a: deja[a] for a in annees}


def predictions_kit(periode: str) -> pd.DataFrame:
    """Prévisions mensuelles de F03 pour une période : kit (2019-2026), Ridge de 14:38 recalculé (2017-2018)."""
    if periode == "v1920":
        return pd.read_parquet(C.SORTIES / "predictions_validation.parquet")[["permno", "eom", "ridge"]]
    if periode == "test":
        return pd.read_parquet(C.SORTIES / "predictions.parquet")[["permno", "eom", "ridge"]]
    f = CACHE / "predictions_2017_2018.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from . import validation_2017_2018 as V
    cles, X, _ = M.rangs_mensuels()
    alpha = V.penalite()
    p = pd.concat([V.ridge_annee(cles, X, a, alpha)[0] for a in (2017, 2018)], ignore_index=True)
    p = p[["permno", "eom", "ridge"]]
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    p.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    return p


def controle_modeles(periode: str) -> dict:
    """Contrôle : les coefficients recalculés redonnent les prévisions mensuelles du kit (corrélation de rang par mois)."""
    cles, X, _ = M.rangs_mensuels()
    kit = predictions_kit(periode)
    debut, fin = PERIODES[periode]
    annees = range(pd.Timestamp(debut).year, pd.Timestamp(fin).year + 1)
    mods = modeles(list(annees))
    pires, ecart = [], 0.0
    for eom, g in kit.groupby("eom"):
        annee = (pd.Timestamp(eom) + pd.offsets.MonthEnd(1)).year
        sel = (cles["eom"] == eom).to_numpy()
        mien = pd.DataFrame({"permno": cles.loc[sel, "permno"].to_numpy(), "mien": prevoir(X[sel], mods[annee])})
        j = g.merge(mien, on="permno")
        pires.append(j["ridge"].rank().corr(j["mien"].rank()))
        ecart = max(ecart, float(np.abs(j["ridge"] - j["mien"]).max()))
    return {"periode": periode, "correlation_rang_min": float(np.min(pires)), "ecart_absolu_max": ecart,
            "mois": len(pires), "ok": bool(np.min(pires) >= 0.999999)}


# --- 3. Variables recalculées à la séance t -------------------------------------------------------------------------

def _blocs(r: np.ndarray, nb: int) -> np.ndarray:
    """Rendement composé de chaque bloc de 21 séances, le bloc 0 finissant à la dernière ligne ; NaN sans rendement."""
    T = r.shape[0]
    out = np.full((nb, r.shape[1]), np.nan)
    for k in range(nb):
        a, b = T - BLOC * (k + 1), T - BLOC * k
        if a < 0:
            break
        x = r[a:b]
        n = HM._n(x)
        with np.errstate(invalid="ignore"):
            out[k] = np.where(n > 0, np.nanprod(1 + x, axis=0) - 1, np.nan)
    return out


def variables_a(bs: dict, t: int, J: np.ndarray, m_code: int) -> dict[str, np.ndarray]:
    """Les 26 variables recalculées à la clôture de t pour les colonnes J (définitions de historique/marche.py)."""
    R, fac = bs["R"], bs["fac"]
    W = 252
    a0 = t - W + 1
    if a0 < 0:
        raise ValueError("fenêtre de 252 séances avant le début du fichier")
    r = R[a0:t + 1][:, J].astype(np.float64)
    f = fac.iloc[a0:t + 1]
    rf, mkt = f["rf"].to_numpy(), f["mktrf"].to_numpy()
    ff3 = f[["mktrf", "smb_ff", "hml"]].to_numpy()
    hxz = f[["mktrf", "smb_hxz", "roe", "inv"]].to_numpy()
    re = r - rf[:, None]
    # écran des blocs de 21 séances à 10 rendements nuls ou plus (zero_obs < 10 de JKP, par bloc au lieu du mois)
    zero = (r == 0).astype(float)
    zero_bloc = np.zeros_like(r)
    for k in range(W // BLOC):
        a, b = W - BLOC * (k + 1), W - BLOC * k
        zero_bloc[a:b] = zero[a:b].sum(axis=0)
    ecran = ~np.isnan(re) & (zero_bloc < 10)
    re_s = np.where(ecran, re, np.nan)
    r_s = np.where(ecran, r, np.nan)
    out = {}
    # --- rendements par blocs de 21 séances (ret_a_b, seas_1_1) ; l'âge compte les blocs depuis la première séance
    blocs = _blocs(r, 12)
    age_blocs = (t - bs["premier"][J]) // BLOC + 1
    ri = np.nan_to_num(blocs)
    for a, b in [(1, 0), (3, 1), (6, 1), (9, 1), (12, 1), (12, 7)]:
        x = np.prod(1 + ri[b:a], axis=0) - 1
        x[(age_blocs <= a) | np.isnan(blocs[b])] = np.nan
        out[f"ret_{a}_{b}"] = x
    an = blocs[11].copy()
    na = blocs[0:11].sum(axis=0) / 11
    an[age_blocs < 12] = np.nan
    na[age_blocs < 12] = np.nan
    out["seas_1_1an"], out["seas_1_1na"] = an, na
    # --- 21 dernières séances, au moins 15 rendements
    i0 = W - BLOC
    y, rr = re_s[i0:], r_s[i0:]
    n = HM._n(y)
    ok = n >= 15
    with np.errstate(invalid="ignore"):
        out["rvol_21d"] = np.where(ok, HM._std(y), np.nan)
        srt = -np.sort(-np.where(np.isnan(rr), -np.inf, rr), axis=0)
        top = np.where(np.isinf(srt[:5]), np.nan, srt[:5])
        out["rmax1_21d"] = np.where(ok, top[0], np.nan)
        out["rmax5_21d"] = np.where(ok, np.nanmean(top, axis=0), np.nan)
    out["rskew_21d"] = np.where(ok, HM._skew_sas(y), np.nan)
    m21 = mkt[i0:]
    if not np.isnan(m21).any():
        _, res, nn = HM._regression(y, m21[:, None], 15)
        out["ivol_capm_21d"] = HM._ivol(res, nn, 1)
        out["iskew_capm_21d"] = np.where(nn >= 15, HM._skew_sas(res), np.nan)
        mres = ~np.isnan(res)
        mk = np.where(mres, m21[:, None], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            mdm = mk - np.nanmean(mk, axis=0)
            cs = np.nanmean(res * mdm ** 2, axis=0) / (np.sqrt(np.nanmean(res ** 2, axis=0)) * np.nanmean(mdm ** 2, axis=0))
        out["coskew_21d"] = np.where(nn >= 15, cs, np.nan)
    for nom_iv, nom_is, X, k in (("ivol_ff3_21d", "iskew_ff3_21d", ff3[i0:], 3),
                                 ("ivol_hxz4_21d", "iskew_hxz4_21d", hxz[i0:], 4)):
        if not np.isnan(X).any():
            _, res, nn = HM._regression(y, X, 15)
            out[nom_iv] = HM._ivol(res, nn, k)
            out[nom_is] = np.where(nn >= 15, HM._skew_sas(res), np.nan)
    # bêta de Dimson : marché, retard et avance ; l'avance de la séance t (t+1) est inconnue, la ligne t est écartée
    mlag = np.r_[fac["mktrf"].iloc[a0 - 1] if a0 > 0 else np.nan, mkt[:-1]]
    mlead = np.r_[mkt[1:], np.nan]
    Xd = np.column_stack([m21, mlag[i0:], mlead[i0:]])
    okd = ~np.isnan(Xd).any(axis=1)
    bd, _, _ = HM._regression(y[okd], Xd[okd], 14)
    out["beta_dimson_21d"] = bd[:, 1:].sum(axis=1)
    # --- 252 séances, au moins 120 rendements
    n252 = HM._n(re_s)
    rvol_252 = np.where(n252 >= 120, HM._std(re_s), np.nan)
    if not np.isnan(mkt).any():
        _, res, nn = HM._regression(re_s, mkt[:, None], 120)
        out["ivol_capm_252d"] = HM._ivol(res, nn, 1)
        neg = mkt < 0
        bdn, _, _ = HM._regression(re_s[neg], mkt[neg, None], 60)
        out["betadown_252d"] = bdn[:, 1]
    indice = np.cumprod(1 + np.nan_to_num(r), axis=0)
    pa = np.where(ecran, indice, np.nan)
    npa = HM._n(pa)
    with np.errstate(invalid="ignore", divide="ignore"):
        idx_dernier = pa.shape[0] - 1 - np.argmax(~np.isnan(pa[::-1]), axis=0)
        dernier = pa[idx_dernier, np.arange(pa.shape[1])]
        haut = np.nanmax(np.where(np.isnan(pa), -np.inf, pa), axis=0)
        out["prc_highprc_252d"] = np.where(npa >= 120, dernier / haut, np.nan)
        out["rmax5_rvol_21d"] = out["rmax5_21d"] / rvol_252
    # --- capitalisation et prix : valeur de fin du mois connu, rendements composés depuis sa dernière séance
    L = bs["derniere_seance"][int(m_code)]
    mult = np.prod(1 + np.nan_to_num(R[L + 1:t + 1][:, J].astype(np.float64)), axis=0) if t > L else np.ones(len(J))
    out["_mult"] = mult
    return out


def coupe(bs: dict, m_code: int) -> pd.DataFrame:
    """Lignes du panel du mois m (toutes, comme les rangs du kit)."""
    p = bs["panel"]
    return p[p["eom"] == eom_de(m_code)]


def rangs_coupe(bloc: np.ndarray) -> np.ndarray:
    """Transformation de modele.rangs_mensuels sur une coupe : médiane, rang dense ramené à [-1, 1]."""
    med = np.nanmedian(np.where(np.isnan(bloc).all(0), 0.0, bloc), axis=0) if len(bloc) else 0
    bloc = np.where(np.isnan(bloc), med, bloc)
    r = rankdata(bloc, method="dense", axis=0) - 1.0
    mx = r.max(axis=0)
    return np.where(mx > 0, r / np.where(mx > 0, mx, 1) * 2 - 1, 0.0).astype(np.float32)


def matrice_rafraichie(bs: dict, t: int, acceptees: list[str] | None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Coupe du dernier mois connu à la clôture de t, 147 variables dont les recalculées acceptées ; (coupe, brut, idx)."""
    m_code = int(bs["mois_connu"][t])
    g = coupe(bs, m_code)
    brut = g[bs["caracs"]].to_numpy(dtype=np.float64).copy()
    dans = g["permno"].map(bs["j_de"])
    a_j = dans.notna().to_numpy()
    J = dans[a_j].astype(np.int64).to_numpy()
    if acceptees is None:
        return g, brut, J
    v = variables_a(bs, t, J, m_code)
    col = {c: i for i, c in enumerate(bs["caracs"])}
    for nom in acceptees:
        if nom in ("market_equity", "prc"):
            x = g[nom].to_numpy(dtype=np.float64)[a_j] * v["_mult"]
        else:
            x = v.get(nom)
            if x is None:
                continue
        ancien = brut[a_j, col[nom]]
        brut[a_j, col[nom]] = np.where(np.isnan(x), ancien, x)
    return g, brut, J


def score_a(bs: dict, t: int, mod: dict, acceptees: list[str]) -> np.ndarray:
    """Score rafraîchi à la clôture de t, aligné sur les titres de la matrice quotidienne (NaN hors coupe)."""
    g, brut, _ = matrice_rafraichie(bs, t, acceptees)
    s = prevoir(rangs_coupe(brut), mod)
    out = np.full(len(bs["permnos"]), np.nan, dtype=np.float32)
    dans = g["permno"].map(bs["j_de"])
    ok = dans.notna().to_numpy()
    out[dans[ok].astype(np.int64).to_numpy()] = s[ok]
    return out


def annee_execution(bs: dict, t: int) -> int:
    """Année de la séance d'exécution t+1 (celle dont le Ridge sert)."""
    return int(bs["dates"][min(t + 1, len(bs["dates"]) - 1)].year)


# --- 4. Validation des variables recalculées (2017-2018, fins de mois) ----------------------------------------------

def valider_variables(bs: dict) -> pd.DataFrame:
    """Corrélation de rang moyenne recalculée contre panel aux 24 dernières séances de mois de 2017-2018 ; seuil 0,90."""
    lignes = []
    col = {c: i for i, c in enumerate(bs["caracs"])}
    for t in np.flatnonzero(np.r_[bs["mois"][1:] != bs["mois"][:-1], True]):
        d = bs["dates"][t]
        if not (pd.Timestamp("2017-01-01") <= d <= pd.Timestamp("2018-12-31")):
            continue
        m_code = int(bs["mois_connu"][t])
        assert m_code == int(bs["mois"][t])
        g = coupe(bs, m_code)
        dans = g["permno"].map(bs["j_de"])
        a_j = dans.notna().to_numpy()
        J = dans[a_j].astype(np.int64).to_numpy()
        v = variables_a(bs, t, J, m_code)
        for nom in RECALCULEES:
            off = g[nom].to_numpy(dtype=np.float64)[a_j]
            x = off * v["_mult"] if nom in ("market_equity", "prc") else v.get(nom, np.full(len(J), np.nan))
            ok = np.isfinite(off) & np.isfinite(x)
            rho = pd.Series(off[ok]).rank().corr(pd.Series(x[ok]).rank()) if ok.sum() >= 30 else np.nan
            lignes.append({"variable": nom, "eom": eom_de(m_code), "rho": rho, "n_commun": int(ok.sum()),
                           "n_officiel": int(np.isfinite(off).sum())})
    c = pd.DataFrame(lignes)
    r = c.groupby("variable").agg(rho_moyen=("rho", "mean"), rho_min=("rho", "min"), mois=("rho", "count"),
                                  n_commun_moyen=("n_commun", "mean")).reset_index()
    r["acceptee"] = r["rho_moyen"] >= SEUIL_VARIABLE
    _ = col
    return r.sort_values("rho_moyen", ascending=False)


def acceptees() -> list[str]:
    f = SORTIE / "variables_recalculees.csv"
    if not f.exists():
        raise SystemExit("variables_recalculees.csv absent : lancer l'étape controles")
    r = pd.read_csv(f)
    return r.loc[r["acceptee"], "variable"].tolist()


# --- 5. Déclencheurs : dépôts 8-K et mouvements de prix ------------------------------------------------------------

def depots_8k() -> pd.DataFrame:
    """8-K et 8-K/A d'EDGAR reliés à un permno par le lien CIK du mois de l'acceptation."""
    f = CACHE / "depots_8k.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d = pd.read_parquet(C.EXTERNES / "edgar" / "derives" / "depots.parquet",
                        columns=["cik", "accession", "form", "acceptation"])
    d = d[d["form"].isin(FORMES_8K)].dropna(subset=["acceptation"]).copy()
    d["acceptation"] = pd.to_datetime(d["acceptation"])
    d["eom"] = d["acceptation"].dt.to_period("M").dt.to_timestamp(how="end").dt.normalize()
    lien = pd.read_parquet(C.EXTERNES / "edgar" / "derives" / "lien_mensuel.parquet", columns=["permno", "eom", "cik"])
    lien["eom"] = pd.to_datetime(lien["eom"])
    d = d.merge(lien, on=["cik", "eom"], how="inner")[["permno", "accession", "acceptation"]]
    d = d.drop_duplicates(["permno", "accession"]).reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    d.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    return d


def seance_connue(acceptation: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Première séance dont la clôture (16:00) suit l'acceptation : connue à la clôture de cette séance."""
    jour = acceptation.dt.normalize().to_numpy()
    apres = (acceptation - acceptation.dt.normalize()) > HEURE_CLOTURE
    i = np.searchsorted(dates.values, jour, side="left")             # première séance au jour ou après
    meme = (i < len(dates)) & (dates.values[np.minimum(i, len(dates) - 1)] == jour)
    return np.where(meme & apres.to_numpy(), i + 1, i)


def touches_8k(bs: dict, t: int) -> np.ndarray:
    """Titres dont un 8-K devient connu à la clôture de t (accepté après la clôture de t-1, au plus tard à celle de t)."""
    d = bs["depots"] if bs["depots"] is not None else depots_8k()
    if "seance" not in d.columns:
        d = d.assign(seance=seance_connue(d["acceptation"], bs["dates"]))
        bs["depots"] = d
    g = d[d["seance"] == t]
    out = np.zeros(len(bs["permnos"]), dtype=bool)
    j = g["permno"].map(bs["j_de"]).dropna().astype(np.int64).to_numpy()
    out[j] = True
    return out


def touches_prix(bs: dict, t: int) -> np.ndarray:
    """|r_t| au-delà de trois écarts types des 252 séances t-252 à t-1 (au moins 120 rendements)."""
    R = bs["R"]
    h = R[max(0, t - 252):t].astype(np.float64)
    n = HM._n(h)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(h, axis=0, ddof=1)
        rt = R[t].astype(np.float64)
        return (n >= 120) & np.isfinite(rt) & (np.abs(rt) > SIGMAS * sd)


def touches(bs: dict, t: int) -> np.ndarray:
    return touches_8k(bs, t) | touches_prix(bs, t)


# --- 6. Calendriers --------------------------------------------------------------------------------------------------

def bornes(dates: pd.DatetimeIndex, periode: str) -> tuple[int, int]:
    debut, fin = PERIODES[periode]
    return int(np.searchsorted(dates, pd.Timestamp(debut))), int(np.searchsorted(dates, pd.Timestamp(fin), side="right")) - 1


def calendrier(dates: pd.DatetimeIndex, s0: int, s1: int, rythme: str) -> list[int]:
    """Séances d'exécution d'un rythme entre s0 et s1 ; la première séance de la période en fait toujours partie."""
    f = np.arange(s0, s1 + 1)
    d = dates[f]
    prec = dates[f - 1]
    if rythme == "quotidien":
        garde = np.ones(len(f), dtype=bool)
    elif rythme in ("hebdo", "bihebdo"):
        sem = d.isocalendar()
        semp = prec.isocalendar()
        nouvelle = ((sem["year"].to_numpy() != semp["year"].to_numpy()) | (sem["week"].to_numpy() != semp["week"].to_numpy()))
        garde = nouvelle.copy()
        if rythme == "bihebdo":
            rang = np.cumsum(np.r_[False, nouvelle[1:]])     # 0 pour la semaine de s0, puis 1, 2...
            garde = nouvelle & (rang % 2 == 0)
    elif rythme == "mimois":
        garde = (d.day > 15) & (prec.day <= 15) & (d.month == prec.month)
    elif rythme == "mensuel":
        garde = d.month != prec.month
    else:
        raise ValueError(rythme)
    garde = np.asarray(garde)
    garde[0] = True
    return f[garde].tolist()


# --- 7. Contextes et règles -----------------------------------------------------------------------------------------

def contexte(bs: dict, f: int, signal: np.ndarray) -> dict:
    """Contexte d'exécution en f, comme backtest.preparer : panel du mois connu à f-1, construction lue à la clôture de f."""
    dates, R = bs["dates"], bs["R"]
    nJ = len(bs["permnos"])
    m_code = int(bs["mois_connu"][f - 1])
    pg = coupe(bs, m_code)
    pg = pg[pg["permno"].isin(bs["j_de"])].copy()
    pg["j"] = pg["permno"].map(bs["j_de"]).astype(np.int64)
    K.verifier_information(pg["date"], dates[f], f"panel {eom_de(m_code):%Y-%m}")
    ctx = {k: np.full(nJ, np.nan) for k in ["me_eom", "adv", "vol"]}
    ctx["signal"] = np.asarray(signal, dtype=np.float64).copy()
    ctx["groupe"] = np.full(nJ, 4, dtype=np.int8)
    j = pg["j"].values
    ctx["me_eom"][j] = pg["me"].values
    ctx["adv"][j] = pg["dolvol_126d"].values
    ctx["vol"][j] = pg["rvol_21d"].values
    ctx["groupe"][j] = CO.code_groupe(pg["size_grp"].values)
    ctx["secteur"] = np.zeros(nJ, dtype=np.int16)
    ctx["secteur"][j] = PF.code_secteur(pg["gics"].values)
    r_f = R[f].astype(np.float64)
    ctx["cote"] = ~np.isnan(r_f)
    L = bs["derniere_seance"][m_code]
    ctx["me_formation"] = ctx["me_eom"] * np.prod(1.0 + np.nan_to_num(R[L + 1:f + 1].astype(np.float64)), axis=0)
    ctx["beta_ex_ante"] = B.betas_ex_ante(R, bs["bm"]["spx"].to_numpy(), f)
    med_vol = np.nanmedian(ctx["vol"])
    ctx["vol"] = np.where(np.isnan(ctx["vol"]), med_vol, ctx["vol"])
    ctx["univers"] = ~np.isnan(ctx["signal"]) & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    ctx["styles"] = AT.scores_style(AT.brut_style(pg, ctx["me_formation"], nJ), ctx["univers"])
    ctx["fin_info"] = f - 1
    return ctx


def plafond_de(ctx: dict, nav: float, pp, m=C.MANDAT) -> np.ndarray:
    p = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    return np.where(np.isnan(p), m.poids_max, p)


def corriger_souple(wb: np.ndarray, echange: np.ndarray, ctx: dict, w_actuel: np.ndarray, nav: float,
                    pp) -> tuple[np.ndarray, int]:
    """Correction souple de la règle : rien si bêta et styles dans ±0,02 ; sinon projection (passe 1, 2), sinon F03."""
    A = BP.expositions(ctx, "facteurs")
    if np.abs(A @ wb).max(initial=0.0) <= TOL_SOUPLE:
        return wb, 0
    plafond = plafond_de(ctx, nav, pp)
    S = np.flatnonzero(wb)
    sens, x0, A_S = np.sign(wb[S]), wb[S], A[:, S]
    haut_abs = np.maximum(plafond[S], np.abs(x0))
    bas = np.where(sens > 0, BP.PLANCHER * np.abs(x0), -haut_abs)
    haut = np.where(sens > 0, haut_abs, -BP.PLANCHER * np.abs(x0))
    jambes = np.array([x0[sens > 0].sum(), -x0[sens < 0].sum()])
    # un short que le plancher interdirait de vendre ce jour (capitalisation sous 500 M$) ne bouge pas : l'échanger
    # serait une nouvelle formation, refusée par le contrôle du mandat (correction du 24/10, après le premier passage)
    m = C.MANDAT
    vendable = (ctx["me_formation"][S] >= m.plancher_short_me) & (ctx["me_eom"][S] >= m.plancher_short_me)
    mobile = (sens > 0) | vendable
    for passe, libres in ((1, echange[S] & mobile), (2, mobile)):
        if not libres.any():
            continue
        F = ~libres
        cible_A = -A_S[:, F] @ x0[F]
        cible_j = jambes - np.array([x0[F & (sens > 0)].sum(), -x0[F & (sens < 0)].sum()])
        x, ecart = BP.projeter(x0[libres], A_S[:, libres], cible_A, sens[libres], cible_j, bas[libres], haut[libres])
        if ecart <= TOL_PROJECTION:
            w = np.zeros_like(wb)
            w[S] = x0
            w[S[libres]] = x
            return w, passe
    return PF.cibles(ctx, w_actuel, nav, pp)[0], 3


def regle_f03(ctx, w, nav, pp):
    cible, info = PF.cibles(ctx, w, nav, pp)
    return cible, {**info, "complete": True}


def echanges_limites(w: np.ndarray, cible: np.ndarray, plafond: np.ndarray, seuil: float | None,
                     touches: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Livre après échanges limités : B, ligne continue échangée si |w* - w| > seuil |w*| ; C, lignes touchées.

    Une ligne continue échangée fait la moitié du chemin (échange partiel de F03) ; une entrée prend sa cible, une
    sortie tombe à zéro (en B toujours, en C seulement si le titre est touché). Rend (poids, masque des échanges).
    """
    continues = (w != 0) & (np.sign(w) == np.sign(cible)) & (np.abs(w) <= plafond)
    if seuil is None:
        libres = touches
    else:
        libres = ~continues | (np.abs(cible - w) > seuil * np.abs(cible))
    wb = w.copy()
    bouge = libres & continues
    wb[bouge] = w[bouge] + FRACTION * (cible[bouge] - w[bouge])
    entier = libres & ~continues
    wb[entier] = cible[entier]
    return wb, np.abs(wb - w) > 1e-12


def regle_partielle(ctx, w, nav, pp, seuil: float | None):
    """B (seuil x) ou C (seuil None, lignes touchées) : cible de F03 sans échange partiel, échanges limités, correction."""
    cible, _ = PF.cibles(ctx, w, nav, replace(pp, bande=""))
    wb, echange = echanges_limites(w, cible, plafond_de(ctx, nav, pp), seuil, ctx.get("touches"))
    if not echange.any():
        return w, {"execution": False}
    wc, passe = corriger_souple(wb, echange, ctx, w, nav, pp)
    complete = passe == 3
    return wc, {"execution": True, "partielle": not complete, "complete": complete, "passe": passe,
                "lignes_echangees": int(echange.sum()), "lignes_tenues": int((w != 0).sum())}


class Calendrier:
    """Calendrier paresseux {séance: contexte} : le contexte n'est construit qu'à sa séance (mémoire)."""

    def __init__(self, seances, construire):
        self.seances = set(int(x) for x in seances)
        self.construire = construire

    def __contains__(self, t):
        return int(t) in self.seances

    def __getitem__(self, t):
        return self.construire(int(t))


# --- 8. Scores d'une période ----------------------------------------------------------------------------------------

def chemin_scores(periode: str):
    return CACHE / f"scores_{periode}.pkl"


def scores_periode(periode: str, bs: dict | None = None, ouvriers: int = 6) -> dict:
    """Score rafraîchi à chaque séance de décision de la période (de la veille de la première séance à l'avant-dernière)."""
    f = chemin_scores(periode)
    if f.exists():
        return lire_pickle(f)
    bs = bs or base()
    s0, s1 = bornes(bs["dates"], periode)
    ts = list(range(s0 - 1, s1))
    acc = acceptees()
    t0 = time.time()
    morceaux = np.array_split(np.array(ts), ouvriers)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with ProcessPoolExecutor(max_workers=ouvriers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(_scores_morceau, [list(map(int, mx)) for mx in morceaux], [acc] * ouvriers))
    out = {}
    for d in res:
        out.update(d)
    ecrire_pickle(out, f)
    trace(f"scores {periode} : {len(out)} séances en {time.time() - t0:.0f} s")
    return out


def _scores_morceau(ts: list[int], acc: list[str]) -> dict:
    bs = base()
    annees = sorted({annee_execution(bs, t) for t in ts})
    mods = modeles(annees)
    return {t: score_a(bs, t, mods[annee_execution(bs, t)], acc) for t in ts}


# --- 9. Une ligne ---------------------------------------------------------------------------------------------------

def preparer_periode(periode: str, bs: dict) -> dict:
    """Préparation de F03 sur la période (backtest.preparer), dont le calendrier mensuel et les sorties de cote."""
    return B.preparer(predictions_kit(periode), "ridge", debut=PERIODES[periode][0])


def poches_ligne(ligne: str, periode: str, bs: dict, prep: dict, scores: dict | None) -> list[dict]:
    fam, par = LIGNES[ligne]
    dates = bs["dates"]
    s0, s1 = bornes(dates, periode)
    mensuel = prep["formations"]
    for f, ctx in mensuel.items():
        ctx["fin_info"] = f - 1
    if fam == "f03":
        return [{"part": 1.0, "calendrier": mensuel, "regle": regle_f03}]
    rafr = lambda f: contexte(bs, f, scores[f - 1])
    if fam == "A":
        return [{"part": 1.0, "calendrier": Calendrier(calendrier(dates, s0, s1, par), rafr), "regle": regle_f03}]
    if fam == "B":
        return [{"part": 1.0, "calendrier": Calendrier(calendrier(dates, s0, s1, "quotidien"), rafr),
                 "regle": lambda c, w, nav, pp, _x=par: regle_partielle(c, w, nav, pp, _x)}]
    if fam == "C":
        signal_kit = {}

        def evenement(f):
            m_code = int(bs["mois_connu"][f - 1])
            if m_code not in signal_kit:
                fm = min(k for k in mensuel if int(bs["mois_connu"][k - 1]) == m_code) if any(
                    int(bs["mois_connu"][k - 1]) == m_code for k in mensuel) else None
                signal_kit[m_code] = mensuel[fm]["signal"] if fm is not None else None
            base_sig = signal_kit[m_code]
            tc = touches(bs, f - 1)
            sc = scores[f - 1].astype(np.float64)
            sig = np.where(tc & ~np.isnan(sc), sc, base_sig)
            ctx = contexte(bs, f, sig)
            ctx["touches"] = tc
            return ctx

        def construire(f):
            return mensuel[f] if f in mensuel else evenement(f)

        def regle(c, w, nav, pp):
            return regle_f03(c, w, nav, pp) if "touches" not in c else regle_partielle(c, w, nav, pp, None)

        jours = calendrier(dates, s0, s1, "quotidien")
        return [{"part": 1.0, "calendrier": Calendrier(jours, construire), "regle": regle}]
    if fam == "D":
        return [{"part": 0.5, "calendrier": mensuel, "regle": regle_f03},
                {"part": 0.5, "calendrier": Calendrier(calendrier(dates, s0, s1, "mimois"), rafr), "regle": regle_f03}]
    raise ValueError(ligne)


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def mesurer(res: dict) -> dict:
    """Mesures de VR.mesurer, plus exécutions par an, rendement avant frais, part des frais, relevé des passes."""
    from .variantes_ridge import mesurer as mesurer_vr
    out = mesurer_vr(res)
    j = res["jour"]
    ans = len(j) / 252
    out["executions_par_an"] = out["formations"] / ans
    out["rendement_avant_frais_%/an"] = 100 * float((j["r_brut"] - j["rf"]).mean() * 252)
    ra, fr = out["rendement_avant_frais_%/an"], out["cout_trading_%VL/an"]
    out["part_frais"] = fr / ra if ra > 0 else np.nan
    fo = pd.DataFrame(res["formations"])
    for c in [c for c in fo.columns if re.fullmatch(r"p\d+_passe", c)]:
        for p in range(4):
            out[f"passe{p}"] = int(out.get(f"passe{p}", 0) + (fo[c] == p).sum())
    ech = [c for c in fo.columns if c.endswith("_lignes_echangees")]
    if ech:
        tenues = fo[[c.replace("echangees", "tenues") for c in ech]].sum(axis=1).replace(0, np.nan)
        out["part_lignes_echangees"] = float((fo[ech].sum(axis=1) / tenues).mean())
    out["garde_apres"] = int(fo["garde_apres"].sum()) if "garde_apres" in fo else 0
    return out


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : préparation, simulation, mesures, séries gardées."""
    t0 = time.time()
    bs = base()
    prep = preparer_periode(periode, bs)
    scores = lire_pickle(chemin_scores(periode)) if LIGNES[ligne][0] != "f03" else None
    poches = poches_ligne(ligne, periode, bs, prep, scores)
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        res = MR.simuler(prep, poches, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1])
        out.update(mesurer(res), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 5) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/rythmes/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    if a_faire:
        # les lignes quotidiennes d'abord : ce sont les plus longues
        a_faire.sort(key=lambda x: LIGNES[x[1]][0] not in ("B", "C"))
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = {ex.submit(executer_ligne, p, n): (p, n) for p, n in a_faire}
            from concurrent.futures import as_completed
            for fu in as_completed(futurs):
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


# --- 10. Contrôles avant la validation ------------------------------------------------------------------------------

def controle_moteur(periode: str) -> dict:
    """Une poche de part 1 au calendrier de F03 redonne backtest.simuler (VL) ; IR net de F03 contre 14:43.

    En rendement de prix, comme à 14:43 : la correction des dividendes (branche `dividendes`) change l'IR de F03.
    """
    bs = base()
    prep = preparer_periode(periode, bs)
    pp, pc = O.params_f03(), C.ParamsCouts()
    ref = B.simuler(prep, pp, pc, fin=PERIODES[periode][1], rendement_total=False)
    poches = poches_ligne(REFERENCE, periode, bs, prep, None)
    res = MR.simuler(prep, poches, pp, pc, fin=PERIODES[periode][1], rendement_total=False)
    ecart = float(np.max(np.abs(res["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    ir = mesurer(res)["IR_net"]
    ir_1438 = float(pd.read_csv(C.SORTIES / "validation_2017_2018" / f"{periode}.csv").set_index("ligne")
                    .loc[REFERENCE, "IR_net"])
    return {"periode": periode, "ecart_relatif_VL_max": ecart, "IR_net": ir, "IR_net_1443": ir_1438,
            "ok": bool(ecart <= 1e-9 and abs(ir - ir_1438) <= 0.005)}


def controle_contextes(bs: dict, periode: str) -> dict:
    """contexte() redonne, aux séances de F03, le contexte de backtest.preparer (mêmes tableaux)."""
    prep = preparer_periode(periode, bs)
    pires = 0.0
    for f in list(prep["formations"])[:4]:
        a, b = prep["formations"][f], contexte(bs, f, prep["formations"][f]["signal"])
        for k in ("signal", "me_eom", "adv", "vol", "me_formation", "beta_ex_ante", "styles"):
            x, y = np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float)
            assert np.array_equal(np.isnan(x), np.isnan(y)), (f, k)
            pires = max(pires, float(np.nanmax(np.abs(x - y))))
        for k in ("cote", "univers", "groupe", "secteur"):
            assert np.array_equal(a[k], b[k]), (f, k)
    return {"ecart_max": pires, "ok": bool(pires <= 1e-9)}


def perturber(bs: dict, t: int, graine: int = 0) -> dict:
    """Base où tout ce qui suit la clôture de t est changé : rendements de t+1 à la fin, dépôts acceptés après."""
    rng = np.random.default_rng(graine)
    R2 = bs["R"].copy()
    bruit = rng.normal(0, 0.05, size=R2[t + 1:].shape).astype(np.float32)
    R2[t + 1:] = np.where(np.isnan(R2[t + 1:]), bruit, -R2[t + 1:] + bruit)
    d = depots_8k().copy()
    d["seance"] = seance_connue(d["acceptation"], bs["dates"])
    futur = d["seance"] > t
    d.loc[futur, "permno"] = rng.permutation(d.loc[futur, "permno"].to_numpy())
    bs2 = {**bs, "R": R2, "depots": d}
    bs2["premier"] = bs["premier"]           # première séance : connue dès qu'elle est passée, rien de futur
    return bs2


def controle_point_dans_le_temps(bs: dict) -> dict:
    """Vraies données, trois décisions de 2017-2018 par rythme : rien d'après la clôture de t ne change la décision."""
    acc = acceptees()
    s0, s1 = bornes(bs["dates"], "v1718")
    out = {}
    d = depots_8k().copy()
    d["seance"] = seance_connue(d["acceptation"], bs["dates"])
    bs = {**bs, "depots": d}
    mods = modeles([2017, 2018])
    for rythme in ("hebdo", "bihebdo", "mimois", "quotidien", "evenements", "deux_demi"):
        cal = calendrier(bs["dates"], s0, s1, "quotidien" if rythme == "evenements" else
                         "mimois" if rythme == "deux_demi" else rythme)
        choix = [cal[len(cal) // 5], cal[len(cal) // 2], cal[4 * len(cal) // 5]]
        for f in choix:
            t = f - 1
            bs2 = perturber(bs, t, graine=f)
            mod = mods[annee_execution(bs, t)]
            a, b = score_a(bs, t, mod, acc), score_a(bs2, t, mod, acc)
            assert np.array_equal(a, b, equal_nan=True), (rythme, f, "score")
            assert np.array_equal(touches(bs, t), touches(bs2, t)), (rythme, f, "déclencheur")
            assert calendrier(bs["dates"], s0, f, "hebdo") == calendrier(bs2["dates"], s0, f, "hebdo")
            # le livre formé en f ne lit rien d'après f
            bs3 = perturber(bs, f, graine=f + 1)
            c1, c3 = contexte(bs, f, a), contexte(bs3, f, a)
            for k in ("me_formation", "beta_ex_ante", "styles", "cote", "univers"):
                assert np.array_equal(np.asarray(c1[k]), np.asarray(c3[k]), equal_nan=True), (rythme, f, k)
        out[rythme] = [str(bs["dates"][f].date()) for f in choix]
    return {"decisions_verifiees": out, "ok": True}


def controles() -> dict:
    """Étape 1 : variables recalculées (seuil 0,90), modèles, contextes, point dans le temps, moteur."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    bs = base()
    trace("validation des variables recalculées, fins de mois 2017-2018")
    v = valider_variables(bs)
    O.ecrire_atomique(v, SORTIE / "variables_recalculees.csv")
    trace("\n" + v.round(3).to_string(index=False))
    res = {"variables_acceptees": v.loc[v["acceptee"], "variable"].tolist(),
           "variables_refusees": v.loc[~v["acceptee"], "variable"].tolist()}
    for p in VALIDATION:
        res[f"modeles_{p}"] = controle_modeles(p)
        trace(f"modèles {p} : {res[f'modeles_{p}']}")
    res["contextes"] = controle_contextes(bs, "v1920")
    trace(f"contextes : {res['contextes']}")
    res["point_dans_le_temps"] = controle_point_dans_le_temps(bs)
    trace(f"point dans le temps : {res['point_dans_le_temps']}")
    for p in VALIDATION:
        res[f"moteur_{p}"] = controle_moteur(p)
        trace(f"moteur {p} : {res[f'moteur_{p}']}")
    res["information_score_contre_kit"] = information_score_kit(bs)
    res["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "controles.json", res)
    echecs = [k for k, x in res.items() if isinstance(x, dict) and x.get("ok") is False]
    if echecs:
        raise SystemExit(f"contrôles échoués : {echecs}")
    return res


def information_score_kit(bs: dict) -> dict:
    """Pour information : corrélation de rang entre score rafraîchi et prévision du kit aux fins de mois de 2017-2018."""
    acc = acceptees()
    kit = predictions_kit("v1718")
    mods = modeles([2017, 2018, 2019])
    rhos = []
    for t in np.flatnonzero(np.r_[bs["mois"][1:] != bs["mois"][:-1], True]):
        d = bs["dates"][t]
        if not (pd.Timestamp("2016-12-01") <= d <= pd.Timestamp("2018-11-30")):
            continue
        s = score_a(bs, t, mods[annee_execution(bs, t)], acc)
        g = kit[kit["eom"] == eom_de(int(bs["mois"][t]))]
        j = g["permno"].map(bs["j_de"])
        ok = j.notna()
        x = s[j[ok].astype(np.int64).to_numpy()]
        y = g.loc[ok, "ridge"].to_numpy()
        m = ~np.isnan(x)
        rhos.append(pd.Series(x[m]).rank().corr(pd.Series(y[m]).rank()))
    return {"correlation_rang_moyenne": float(np.mean(rhos)), "min": float(np.min(rhos)), "mois": len(rhos)}


# --- 11. Regroupement, différence mensuelle, choix -------------------------------------------------------------------

def lire_series(periode: str, ligne: str) -> dict:
    return lire_pickle(chemin_series(periode, ligne))


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    from .reaction_resultats import t_difference
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    ref = t.set_index("ligne").loc[REFERENCE] if (t["ligne"] == REFERENCE).any() else None
    if ref is not None:
        t["supplement_frais_%/an"] = t["cout_trading_%VL/an"] - ref["cout_trading_%VL/an"]
        t["supplement_avant_frais_%/an"] = t["rendement_avant_frais_%/an"] - ref["rendement_avant_frais_%/an"]
        t["filtre_frais_ecart"] = (t["supplement_frais_%/an"] <= 0) | (
            (t["supplement_avant_frais_%/an"] > 0) & (t["supplement_frais_%/an"] <= PART_FRAIS * t["supplement_avant_frais_%/an"]))
        t["filtre_frais_niveau"] = (t["rendement_avant_frais_%/an"] > 0) & (
            t["cout_trading_%VL/an"] <= PART_FRAIS * t["rendement_avant_frais_%/an"])
    return t


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    from .validation_2017_2018 import regrouper_series
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    res = regrouper_series(*(lire_series(p, ligne) for p in VALIDATION))
    out.update(mesurer(res), note="")
    return out, res


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 16:03 : refus, bêtas, marge de 0,10, t >= 1,5, filtre des frais (écart à F03) ; meilleur IR net."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "t_diff",
                                                     "diff_mensuelle_%", "supplement_frais_%/an",
                                                     "supplement_avant_frais_%/an", "rotation_9.3_%/an")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["frais"] = bool(r.get("filtre_frais_ecart", False))
        dc["frais_niveau_information"] = bool(r.get("filtre_frais_niveau", False))
        dc["eligible"] = (not refuse) and dc["betas"] and dc["marge"] and dc["t_suffisant"] and dc["frais"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert ctl["point_dans_le_temps"]["ok"] and ctl["moteur_v1718"]["ok"] and ctl["moteur_v1920"]["ok"]
    for p in VALIDATION:
        scores_periode(p)
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    lignes, jours = [], {}
    for n in LIGNES:
        d, res = regrouper(n, notes[n])
        lignes.append(d)
        jours[n] = None if res is None else res["jour"]
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tables[p] = ajouter_t(tables[p], jp)
        O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni score ni simulation avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    return ch


def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : scores, simulations, t, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        ecrire_json(f_h, h)
    scores_periode("test")
    lancer([("test", n) for n in LIGNES], ouvriers=5)
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "scores", "valider", "test"])
    e = a.parse_args().etape
    if e == "controles":
        controles()
    elif e == "scores":
        for p in VALIDATION:
            scores_periode(p)
    elif e == "valider":
        valider()
    else:
        test()
