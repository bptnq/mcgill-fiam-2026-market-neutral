"""Tâche 3 ter du TODO : cible résiduelle, shorts appris sur l'univers vendable, modèle non linéaire.

La règle de choix est dans JOURNAL.md (entrée du 23/10), écrite avant tout calcul, validation comprise.
Quatre étapes, dans cet ordre ; chacune reprend là où elle s'est arrêtée (caches dans cache/modele_pistes/,
une ligne de CSV par simulation) :

    OMP_NUM_THREADS=2 PYTHONPATH=src nice -n 10 uv run python -m kit.modele_pistes previsions
    PYTHONPATH=src uv run python -m kit.modele_pistes validation   # 7 candidats x 6 tampons, 2019-2020 seulement
    PYTHONPATH=src uv run python -m kit.modele_pistes choisir      # règle du journal -> sorties/modele_pistes/choix.json
    PYTHONPATH=src uv run python -m kit.modele_pistes test         # refuse sans choix.json ; tous les candidats ensemble
    PYTHONPATH=src uv run python -m kit.modele_pistes information  # hors règle : choisi et actuelle dans la retenue de main

`previsions --partie etape1` et `previsions --partie modeles` peuvent tourner dans deux processus séparés.

Seul le signal change d'un candidat à l'autre. La construction est la retenue (sorties/retenue.json :
neutralité facteurs, 150 longs et 150 shorts, 0,25 jour de volume), les coûts sont ceux du kit, et chaque
candidat reçoit son tampon par la règle de la retenue.
- actuelle : Ridge du kit sur le rendement brut (sorties/predictions*.parquet, colonne ridge) ;
- p1_residuelle, p1_residuelle_secteur : le même Ridge, entraîné sur la cible résiduelle, sans ou avec secteur ;
- p2_shorts_vendables : longs de l'actuelle, shorts classés par un Ridge appris sur les seuls titres d'au moins
  500 M$ en fin de mois ;
- p3_lightgbm, p3_lightgbm_residuelle : LightGBM, cible brute ou résiduelle, réglage choisi une fois sur l'IC de
  2019-2020 puis figé, entraîné sur les mêmes fenêtres que le Ridge ;
- p3_etape1 : prévision de l'étape 1 (etape1/MAIN.py, boosting et 8-K), passée telle quelle.

La cible résiduelle n'est qu'une étiquette d'entraînement. Pour le mois t, c'est le résidu de la régression en
coupe du rendement du mois t+1, écrêté aux centiles 1 et 99 du mois, sur des expositions connues en fin de mois t :
constante, bêta sur les 252 séances jusqu'à la fin du mois t contre le SPY (rendements quotidiens écrêtés à
±30 %, rétréci vers 1 comme dans le moteur, 1 quand il est inconnu) et les quatre scores de style du moteur,
classés sur les titres du mois qui ont une cible. La variante secteur remplace la constante par une indicatrice
par secteur GICS à 2 chiffres. Aucune prévision ne lit cette étiquette.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import time
from dataclasses import replace
from datetime import datetime
from unittest import mock

import numpy as np
import pandas as pd

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import modele as M
from . import portefeuille as PF

SORTIE = C.SORTIES / "modele_pistes"
CACHE = C.CACHE / "modele_pistes"
CANDIDATS = ["actuelle", "p1_residuelle", "p1_residuelle_secteur", "p2_shorts_vendables",
             "p3_lightgbm", "p3_lightgbm_residuelle", "p3_etape1"]
COURT = "p2_court"                         # signal de la jambe courte de la piste 2
TAMPONS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
TAMPON_SANS_SOLUTION = 4.0
BORNE_BETA = 0.10
GRILLE_LGBM = ((15, 100), (15, 300), (63, 100), (63, 300))
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}
ANNEES_VALIDATION = (2019, 2020)
ECRETAGE_QUOTIDIEN = 0.30
CENTILES_CIBLE = (1, 99)
ALPHAS_RIDGE = (10.0 ** np.arange(-1, 8.1, 0.1)) * 0.5     # grille de modele.walk_forward
FILS = 2
_CIBLES_KIT = PF.cibles


def trace(msg: str) -> None:
    """Message horodaté avec la mémoire maximale du processus."""
    go = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9      # octets sur macOS
    print(f"[{datetime.now():%H:%M:%S}] {msg} (mémoire max {go:.1f} Go)", flush=True)


# --- 1. Étiquettes : cible brute et cibles résiduelles ------------------------------------------------
def ecreter_mois(y: np.ndarray, centiles=CENTILES_CIBLE) -> np.ndarray:
    """Rendements d'un mois écrêtés à ses centiles 1 et 99 ; un manquant reste manquant."""
    ok = ~np.isnan(y)
    if ok.sum() < 2:
        return y.copy()
    bas, haut = np.percentile(y[ok], centiles)
    return np.clip(y, bas, haut)


def residu_mensuel(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Résidu des moindres carrés de y sur X, lignes où y est connu ; NaN ailleurs."""
    ok = ~np.isnan(y)
    out = np.full(len(y), np.nan)
    if ok.sum() > X.shape[1]:
        coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
        out[ok] = y[ok] - X[ok] @ coef
    return out


def beta_fin_de_mois(R_ecrete: np.ndarray, spx_ecrete: np.ndarray, dates: pd.DatetimeIndex, eom) -> np.ndarray:
    """Bêta du moteur (252 séances, rétréci vers 1) sur les séances jusqu'à la fin du mois `eom` incluse."""
    fin = int(np.searchsorted(dates, pd.Timestamp(eom), side="right")) - 1
    if fin < 0 or dates[fin] > pd.Timestamp(eom):
        raise K.Violation(f"bêta du mois {pd.Timestamp(eom):%Y-%m} : séance après la fin du mois")
    return B.betas_ex_ante(R_ecrete, spx_ecrete, fin)


def expositions_mois(pg: pd.DataFrame, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matrices de la régression en coupe d'un mois : [1, bêta, 4 styles] et [bêta, 4 styles, secteurs]."""
    n = len(pg)
    a_cible = ~np.isnan(pg["ret_exc_lead1m"].to_numpy(dtype=np.float64))
    z = AT.scores_style(AT.brut_style(pg.assign(j=np.arange(n)), pg["me"].to_numpy(dtype=np.float64), n), a_cible)
    b = np.nan_to_num(beta, nan=1.0)
    secteurs = PF.indicatrices_secteur(PF.code_secteur(pg["gics"].to_numpy()))
    return np.column_stack([np.ones(n), b, z]), np.column_stack([b, z, secteurs])


def etiquettes(force: bool = False) -> pd.DataFrame:
    """Une ligne par ligne du panel (ordre de cache/rangs_cles.parquet) : cibles brute et résiduelles, me de fin de mois."""
    f = CACHE / "etiquettes.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    cles, _, _ = rangs()
    p = D.panel()[["permno", "eom", "date", "me", "gics", "ret_exc_lead1m", *AT.VARIABLES_STYLE]]
    if not (p["permno"].to_numpy() == cles["permno"].to_numpy()).all() or not (p["eom"] == cles["eom"]).all():
        raise ValueError("panel et rangs_cles ne sont pas dans le même ordre")
    dates, permnos, R, _ = D.matrice_quotidienne()
    spx = D.benchmark(dates)["spx"].to_numpy()
    R_e = np.clip(R, -ECRETAGE_QUOTIDIEN, ECRETAGE_QUOTIDIEN)
    spx_e = np.clip(spx, -ECRETAGE_QUOTIDIEN, ECRETAGE_QUOTIDIEN)
    j_de = {int(x): i for i, x in enumerate(permnos)}
    y_brut = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    resid, resid_s, beta_252 = (np.full(len(p), np.nan) for _ in range(3))
    for eom, idx in p.groupby("eom").indices.items():
        pg = p.iloc[idx]
        K.verifier_information(pg["date"], pd.Timestamp(eom) + pd.Timedelta(days=1), f"étiquette {eom:%Y-%m}")
        jj = pg["permno"].map(j_de)
        b_tous = beta_fin_de_mois(R_e, spx_e, dates, eom)
        b = np.full(len(pg), np.nan)
        b[jj.notna().to_numpy()] = b_tous[jj.dropna().astype(int).to_numpy()]
        beta_252[idx] = b
        y = y_brut[idx]
        if np.isnan(y).all():
            continue
        X, Xs = expositions_mois(pg, b)
        yc = ecreter_mois(y)
        resid[idx] = residu_mensuel(yc, X)
        resid_s[idx] = residu_mensuel(yc, Xs)
    out = pd.DataFrame({"permno": cles["permno"].to_numpy(), "eom": cles["eom"].astype("datetime64[ns]").to_numpy(),
                        "me": p["me"].to_numpy(),
                        "y_brut": y_brut, "y_resid": resid, "y_resid_secteur": resid_s, "beta_252": beta_252})
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f, index=False)
    return out


# --- 2. Modèles walk-forward sur les 147 caractéristiques en rangs ------------------------------------
_RANGS: dict = {}


def rangs():
    """Clés et caractéristiques en rangs du kit (modele.rangs_mensuels), chargées une fois par processus."""
    if not _RANGS:
        _RANGS["v"] = M.rangs_mensuels()
    return _RANGS["v"]


def fenetres(cles: pd.DataFrame, annee: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Lignes d'entraînement, de validation et de test d'une année (mois cibles, config.decoupage)."""
    d = C.decoupage(annee)
    mois_cible = cles["eom"] + pd.offsets.MonthEnd(1)
    tr = ((mois_cible >= d["train_debut"]) & (mois_cible <= d["train_fin"])).to_numpy()
    va = ((mois_cible >= d["val_debut"]) & (mois_cible <= d["val_fin"])).to_numpy()
    te = ((mois_cible >= d["test_debut"]) & (mois_cible <= d["test_fin"])
          & (cles["eom"] <= pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1))).to_numpy()
    return tr, va, te, d


def ic_mensuel(eom, signal, cible) -> pd.Series:
    """Corrélation de rang entre signal et cible, mois par mois, sur les lignes où les deux existent."""
    d = pd.DataFrame({"eom": np.asarray(eom), "s": np.asarray(signal, dtype=np.float64),
                      "y": np.asarray(cible, dtype=np.float64)}).dropna()
    r = d.groupby("eom")[["s", "y"]].rank()
    r["eom"] = d["eom"].to_numpy()
    return r.groupby("eom")[["s", "y"]].apply(lambda g: g["s"].corr(g["y"]))


def ridge_walk_forward(y: np.ndarray, masque: np.ndarray | None = None, nom: str = "") -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Ridge du kit (modele.walk_forward) sur une autre cible ou un sous-univers d'entraînement.

    Pénalité choisie chaque année par l'erreur quadratique de validation contre la même cible. Prévisions sur
    toutes les lignes de l'année de test, et sur toute la validation 2019-2020 avec les coefficients de 2021.
    """
    cles, X, _ = rangs()
    connu = ~np.isnan(y) & (np.ones(len(y), dtype=bool) if masque is None else np.asarray(masque, dtype=bool))
    val, tests, journal = None, [], []
    for annee in C.ANNEES_TEST:
        f_tr, f_va, te, d = fenetres(cles, annee)
        tr, va = f_tr & connu, f_va & connu
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        ytr, yva = y[tr], y[va]
        ymoy = ytr.mean()
        G, Xy = M._gram(Xtr, ytr - ymoy)
        vp, V = np.linalg.eigh(G)
        Vxy = V.T @ Xy
        coefs = [V @ (Vxy / (vp + a)) for a in ALPHAS_RIDGE]
        mse = [np.mean((yva - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in coefs]
        k = int(np.argmin(mse))
        coef = coefs[k].astype(np.float32)

        def prevoir(lignes):
            return ((X[lignes] - mu) / sd).astype(np.float32) @ coef + ymoy

        tests.append(pd.DataFrame({"permno": cles.loc[te, "permno"].to_numpy(), "eom": cles.loc[te, "eom"].to_numpy(),
                                   "signal": prevoir(te)}))
        if annee == C.ANNEES_TEST[0]:
            val = pd.DataFrame({"permno": cles.loc[f_va, "permno"].to_numpy(), "eom": cles.loc[f_va, "eom"].to_numpy(),
                                "signal": prevoir(f_va)})
        journal.append({"modele": nom, "annee_test": annee, "alpha": float(ALPHAS_RIDGE[k]),
                        "mse_val": float(mse[k]), "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())})
    return val, pd.concat(tests, ignore_index=True), journal


def modele_lgbm(feuilles: int, arbres: int):
    """LightGBM de la règle : pas 0,05, au moins 500 lignes par feuille, 2 fils, déterministe."""
    import lightgbm as lgb
    return lgb.LGBMRegressor(objective="regression", num_leaves=feuilles, n_estimators=arbres, learning_rate=0.05,
                             min_child_samples=500, n_jobs=FILS, random_state=0, deterministic=True,
                             force_row_wise=True, verbose=-1)


def lightgbm_walk_forward(y: np.ndarray, nom: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Réglage choisi une fois sur l'IC de 2019-2020 contre sa cible, puis figé ; une estimation par année de test.

    Fenêtres du Ridge : entraînement seul, sans la validation. Chaque modèle va en cache dès qu'il est estimé.
    """
    cles, X, _ = rangs()
    connu = ~np.isnan(y)
    f_tr, f_va, te21, d = fenetres(cles, C.ANNEES_TEST[0])
    tr, va = f_tr & connu, f_va & connu
    K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te21], d)
    grille = []
    for feuilles, arbres in GRILLE_LGBM:
        f = CACHE / f"lgbm_{nom}_reglage_{feuilles}_{arbres}.parquet"
        if not f.exists():
            t0 = time.time()
            m = modele_lgbm(feuilles, arbres).fit(X[tr], y[tr])
            lignes = f_va | te21
            pd.DataFrame({"permno": cles.loc[lignes, "permno"].to_numpy(), "eom": cles.loc[lignes, "eom"].to_numpy(),
                          "signal": m.predict(X[lignes])}).to_parquet(f, index=False)
            trace(f"LightGBM {nom} {feuilles} feuilles {arbres} arbres : {time.time() - t0:.0f} s")
        p = pd.read_parquet(f)
        pv = p.set_index(["permno", "eom"])["signal"]
        cle_va = pd.MultiIndex.from_arrays([cles.loc[va, "permno"].to_numpy(), cles.loc[va, "eom"].to_numpy()])
        ic = ic_mensuel(cles.loc[va, "eom"], pv.reindex(cle_va).to_numpy(), y[va])
        grille.append({"modele": nom, "feuilles": feuilles, "arbres": arbres, "ic_validation": float(ic.mean()),
                       "ic_validation_t": float(ic.mean() / ic.std() * np.sqrt(len(ic)))})
    grille = pd.DataFrame(grille)
    meilleur = grille.loc[grille["ic_validation"].idxmax()]
    feuilles, arbres = int(meilleur["feuilles"]), int(meilleur["arbres"])
    p21 = pd.read_parquet(CACHE / f"lgbm_{nom}_reglage_{feuilles}_{arbres}.parquet")
    mois_cible = p21["eom"] + pd.offsets.MonthEnd(1)
    val = p21[mois_cible <= pd.Timestamp(d["val_fin"])].reset_index(drop=True)
    tests = [p21[mois_cible >= pd.Timestamp(d["test_debut"])]]
    for annee in C.ANNEES_TEST[1:]:
        f = CACHE / f"lgbm_{nom}_{feuilles}_{arbres}_{annee}.parquet"
        if not f.exists():
            t0 = time.time()
            f_tr, f_va, te, d_a = fenetres(cles, annee)
            tr_a = f_tr & connu
            K.verifier_decoupage(cles["eom"][tr_a], cles["eom"][f_va & connu], cles["eom"][te], d_a)
            m = modele_lgbm(feuilles, arbres).fit(X[tr_a], y[tr_a])
            pd.DataFrame({"permno": cles.loc[te, "permno"].to_numpy(), "eom": cles.loc[te, "eom"].to_numpy(),
                          "signal": m.predict(X[te])}).to_parquet(f, index=False)
            trace(f"LightGBM {nom} année {annee} : {tr_a.sum():,} lignes, {time.time() - t0:.0f} s")
        tests.append(pd.read_parquet(f))
    return val, pd.concat(tests, ignore_index=True), grille


def charger_main_etape1():
    """etape1/MAIN.py importé comme module, sans modification."""
    spec = importlib.util.spec_from_file_location("MAIN_etape1", C.KIT / "etape1" / "MAIN.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def etape1_validation() -> pd.DataFrame:
    """Prévision de l'étape 1 pour les mois cibles 2019-2020, par sa propre chaîne walk-forward.

    Mêmes appels que etape1/sur_la_finale.py (previsions), années de test 2019 et 2020 au lieu de 2021-2026 :
    pour 2019, entraînement 02/2015-12/2016 et validation 2017-2018 ; pour 2020, un an de plus. Un modèle par
    décalage des dates de dépôt des 8-K, chacun en cache, prévisions moyennées en rangs.
    """
    f = CACHE / "etape1_validation.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from fiam.paths import DATA_DIR
    E = charger_main_etape1()
    features = E.load_feature_names(DATA_DIR)
    panel = E.load_panel(DATA_DIR, features)
    panel = panel[panel["size_grp"] != E.EXCLUDED_SIZE].reset_index(drop=True)
    table = pd.concat([panel[["permno", "eom", "target_month", E.TARGET]], E.rank_by_month(panel, features)], axis=1)
    table["y"] = E.centred_target(table)
    keys = panel[["permno", "eom"]].copy()
    del panel
    features_8k = E.filing_feature_names()
    filings = E.load_filings(DATA_DIR)
    trace("étape 1 : table prête")
    parts, diag = [], []
    for lag in E.FILING_LAGS:
        fl = CACHE / f"etape1_validation_decalage_{lag}.parquet"
        if not fl.exists():
            rang8 = E.rank_by_month(pd.concat([keys[["eom"]], E.filing_features(keys, filings, lag_days=lag)], axis=1),
                                    features_8k)
            p, dg = E.predict_by_year(pd.concat([table, rang8], axis=1), features + features_8k, "y", ANNEES_VALIDATION)
            p = p.assign(target_month=p["target_month"].dt.to_timestamp())
            p.to_parquet(fl, index=False)
            dg.assign(filing_lag_days=lag).to_csv(CACHE / f"etape1_validation_decalage_{lag}.csv", index=False)
            trace(f"étape 1 : décalage {lag} jour(s) fait")
        p = pd.read_parquet(fl)
        p["target_month"] = pd.to_datetime(p["target_month"]).dt.to_period("M")
        parts.append(p)
        diag.append(pd.read_csv(CACHE / f"etape1_validation_decalage_{lag}.csv"))
    preds = E.rank_average(parts)
    out = pd.DataFrame({"permno": preds["permno"].astype(np.int64), "eom": pd.to_datetime(preds["eom"]).astype("datetime64[ns]"),
                        "signal": preds["pred"].to_numpy()})
    out.to_parquet(f, index=False)
    SORTIE.mkdir(parents=True, exist_ok=True)
    pd.concat(diag, ignore_index=True).to_csv(SORTIE / "etape1_reglages_validation.csv", index=False)
    return out


def etape1_test() -> pd.DataFrame:
    """Prévision de l'étape 1 sur 2021-2026, telle qu'en cache (etape1/sur_la_finale.py)."""
    p = pd.read_parquet(C.CACHE / "etape1" / "previsions.parquet")
    return pd.DataFrame({"permno": p["permno"].astype(np.int64), "eom": pd.to_datetime(p["eom"]).astype("datetime64[ns]"),
                         "signal": p["pred"].to_numpy()})


def _a_la_colonne(base: pd.DataFrame, p: pd.DataFrame, nom: str) -> pd.DataFrame:
    """Ajoute à `base` la colonne `nom` tirée de p (permno, eom, signal)."""
    p = p.assign(eom=pd.to_datetime(p["eom"]).astype("datetime64[ns]")).rename(columns={"signal": nom})
    return base.merge(p[["permno", "eom", nom]], on=["permno", "eom"], how="left", validate="one_to_one")


def previsions(partie: str = "tout") -> None:
    """Étiquettes, Ridge, LightGBM et étape 1 en validation, puis les deux tables de signaux (validation, test)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(FILS):
        if partie in ("tout", "etape1"):
            trace("étape 1 sur la validation 2019-2020")
            etape1_validation()
        if partie == "etape1":
            return
        trace("étiquettes")
        e = etiquettes()
        f_ridge = CACHE / "ridge.parquet"
        if not f_ridge.exists():
            sorties, journal = [], []
            vend = (e["me"] >= C.MANDAT.plancher_short_me).to_numpy()
            for nom, y, masque in [("brut_controle", e["y_brut"].to_numpy(), None),
                                   ("p1_residuelle", e["y_resid"].to_numpy(), None),
                                   ("p1_residuelle_secteur", e["y_resid_secteur"].to_numpy(), None),
                                   (COURT, e["y_brut"].to_numpy(), vend)]:
                v, t, jr = ridge_walk_forward(y, masque, nom)
                sorties += [v.assign(modele=nom, periode="validation"), t.assign(modele=nom, periode="test")]
                journal += jr
                trace(f"Ridge {nom}")
            pd.concat(sorties, ignore_index=True).to_parquet(f_ridge, index=False)
            pd.DataFrame(journal).to_csv(SORTIE / "ridge_penalites.csv", index=False, float_format="%.6g")
        ridge = pd.read_parquet(f_ridge)
        controle_ridge(ridge[ridge["modele"] == "brut_controle"])
        lgbm, grilles = {}, []
        for nom, col in [("p3_lightgbm", "y_brut"), ("p3_lightgbm_residuelle", "y_resid")]:
            trace(f"LightGBM {nom}")
            v, t, g = lightgbm_walk_forward(e[col].to_numpy(), nom)
            lgbm[nom] = (v, t)
            grilles.append(g)
        pd.concat(grilles, ignore_index=True).to_csv(SORTIE / "reglage_lightgbm.csv", index=False, float_format="%.5f")
        if partie == "modeles":
            return
        e1 = {"validation": etape1_validation(), "test": etape1_test()}
        for periode, source in [("validation", "predictions_validation.parquet"), ("test", "predictions.parquet")]:
            base = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]].rename(columns={"ridge": "actuelle"})
            base["eom"] = pd.to_datetime(base["eom"]).astype("datetime64[ns]")
            for nom in ["p1_residuelle", "p1_residuelle_secteur", COURT]:
                base = _a_la_colonne(base, ridge[(ridge["modele"] == nom) & (ridge["periode"] == periode)], nom)
            base["p2_shorts_vendables"] = base["actuelle"]          # les longs de la piste 2 sont ceux de l'actuelle
            for nom, (v, t) in lgbm.items():
                base = _a_la_colonne(base, v if periode == "validation" else t, nom)
            base = _a_la_colonne(base, e1[periode], "p3_etape1")
            manque = base[[c for c in CANDIDATS + [COURT] if c != "p3_etape1"]].isna().sum()
            if manque.any():
                raise ValueError(f"prévisions manquantes ({periode}) : {manque[manque > 0].to_dict()}")
            base.to_parquet(CACHE / f"signaux_{periode}.parquet", index=False)
            trace(f"signaux {periode} : {len(base):,} lignes, étape 1 sur {base['p3_etape1'].notna().mean():.0%}")


def controle_ridge(r: pd.DataFrame) -> dict:
    """Le Ridge réécrit ici, sur la cible brute, redonne les prévisions du kit (sorties/predictions*.parquet)."""
    out = {}
    for periode, source in [("validation", "predictions_validation.parquet"), ("test", "predictions.parquet")]:
        kit = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]]
        kit["eom"] = pd.to_datetime(kit["eom"]).astype("datetime64[ns]")
        ici = r[r["periode"] == periode].assign(eom=lambda x: pd.to_datetime(x["eom"]).astype("datetime64[ns]"))
        m = kit.merge(ici, on=["permno", "eom"], how="outer", indicator=True)
        out[periode] = {"lignes_kit": int(len(kit)), "lignes_ici": int(len(ici)),
                        "lignes_communes": int((m["_merge"] == "both").sum()),
                        "ecart_max": float((m["ridge"] - m["signal"]).abs().max())}
    (SORTIE / "ridge_controle.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for periode, x in out.items():
        if x["lignes_communes"] != x["lignes_kit"] or x["lignes_ici"] != x["lignes_kit"] or x["ecart_max"] > 1e-5:
            raise ValueError(f"le Ridge réécrit ne redonne pas celui du kit ({periode}) : {x}")
    trace(f"Ridge réécrit = Ridge du kit (écart max {max(x['ecart_max'] for x in out.values()):.1e})")
    return out


# --- 3. Construction et simulation ----------------------------------------------------------------------
def cibles_deux_signaux(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT):
    """portefeuille.cibles, mais la jambe courte est classée par ctx["signal_court"] quand il existe (piste 2).

    Même univers, mêmes filtres (capacité, plancher de 500 M$), même tampon, même neutralité : chaque signal
    est neutralisé de son côté, les longs sont choisis sur le premier, les shorts sur le second.
    """
    if "signal_court" not in ctx:
        return _CIBLES_KIT(ctx, w_actuel, nav, pp, m)
    if getattr(pp, "neutre_secteur", False) or getattr(pp, "taille_risque", False):
        raise ValueError("piste 2 : options secteur et taille au risque non prévues")
    if pp.neutralite not in C.NEUTRALITES:
        raise ValueError(f"neutralité inconnue : {pp.neutralite}")
    facteurs = pp.neutralite == "facteurs"
    s_l = PF.neutraliser_signal(ctx["signal"], ctx) if facteurs else ctx["signal"]
    s_s = PF.neutraliser_signal(ctx["signal_court"], ctx) if facteurs else ctx["signal_court"]
    marche = ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    pos_long = pp.brut_cible / 2 / pp.n_long * nav
    pos_short = pp.brut_cible / 2 / pp.n_short * nav
    plancher = (ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me)
    elig_long = ~np.isnan(s_l) & marche & (ctx["adv"] * pp.max_jours_adv >= pos_long)
    elig_short = ~np.isnan(s_s) & marche & (ctx["adv"] * pp.max_jours_adv >= pos_short) & plancher
    longs = PF.choisir_jambe(s_l, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = PF.choisir_jambe(s_s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    borne_net = min(m.net_max, -m.net_min) - 0.05
    un = np.ones(len(s_l))
    w = np.zeros(len(s_l))
    if pp.neutralite == "beta" and len(longs) and len(shorts):
        w[longs], ws = PF.jambes_beta(longs, shorts, b, plafond, pp.brut_cible, borne_net,
                                      base_l=un[longs], base_s=un[shorts])
        w[shorts] = -ws
    else:
        if len(longs):
            w[longs] = PF.plafonner(un[longs], plafond[longs], pp.brut_cible / 2)
        if len(shorts):
            w[shorts] = -PF.plafonner(un[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    if facteurs and len(longs) and len(shorts):
        A = np.vstack([b[tenus], ctx["styles"][tenus].T])
        w[tenus] = PF.ajuster_facteurs(w[tenus], A, plafond[tenus], float(np.abs(w[tenus]).sum()))
    info = {"n_elig_long": int(elig_long.sum()), "n_elig_short": int(elig_short.sum()),
            "n_long": int(len(longs)), "n_short": int(len(shorts)),
            "jambe_long": float(w[w > 0].sum()), "jambe_short": float(-w[w < 0].sum()),
            "beta_ex_ante_livre": float(w @ b), "secteurs_d_un_seul_cote": 0}
    return w, info


def params_retenue() -> C.ParamsPortefeuille:
    """Construction écrite dans la règle du 23/10 : facteurs, 150 + 150, 0,25 jour de volume, poids égaux.

    Posée ici en dur, pas lue dans sorties/retenue.json : la retenue de main a changé après la règle
    (271 lignes, taille au risque, tampon 5), et c'est la construction de la règle qui fait foi pour le choix.
    Le tampon est remplacé candidat par candidat par la règle de la retenue.
    """
    return replace(C.ParamsPortefeuille(), neutralite="facteurs", n_long=150, n_short=150, tampon=2.5,
                   max_jours_adv=0.25, brut_cible=1.90, brut_garde=1.99, neutre_secteur=False, taille_risque=False)


def preparer_candidat(sig: pd.DataFrame, candidat: str, periode: str) -> dict:
    """Contexte des formations du moteur pour un candidat ; la piste 2 reçoit en plus son signal court."""
    prep = B.preparer(sig[["permno", "eom", candidat]], candidat, debut=PERIODES[periode][0])
    if candidat == "p2_shorts_vendables":
        j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
        nJ = len(prep["permnos"])
        for eom, g in sig.groupby("eom"):
            f = int(np.searchsorted(prep["dates"], eom, side="right"))
            if f not in prep["formations"]:
                continue
            ctx = prep["formations"][f]
            g = g[g["permno"].isin(j_de)]
            ctx["signal_court"] = np.full(nJ, np.nan)
            ctx["signal_court"][g["permno"].map(j_de).to_numpy()] = g[COURT].to_numpy()
            if not (np.isnan(ctx["signal_court"]) == np.isnan(ctx["signal"])).all():
                raise ValueError(f"piste 2 : signaux long et court sur des univers différents ({eom:%Y-%m})")
    return prep


def simuler_candidat(prep: dict, pp: C.ParamsPortefeuille, candidat: str, fin: str) -> dict:
    """Moteur du kit ; pour la piste 2, la construction lit le signal court."""
    if candidat == "p2_shorts_vendables":
        with mock.patch.object(PF, "cibles", cibles_deux_signaux):
            return B.simuler(prep, pp, C.ParamsCouts(), nom=candidat, fin=fin)
    return B.simuler(prep, pp, C.ParamsCouts(), nom=candidat, fin=fin)


def mesurer(res: dict, prep: dict) -> dict:
    """IR, bêtas, rotation 9.3 (hors construction initiale), coûts, et longs et shorts contre l'univers."""
    from . import rapport as RP
    j, rb = res["jour"], res["rebal"].iloc[1:]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    sel = AT.attribuer(res, prep)["selection"]

    def an_t(x):
        return 100 * 252 * x.mean(), x.mean() / x.std() * np.sqrt(len(x))

    lo, lo_t = an_t(sel["selection_long"])
    sh, sh_t = an_t(sel["selection_short"])
    me_short = np.concatenate([np.array(f["me_short"]) for f in res["formations"]])
    return {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
            "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
            "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
            "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
            "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
            "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
            "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
            "longs_contre_univers_%/an": lo, "longs_t": lo_t,
            "shorts_contre_univers_%/an": sh, "shorts_t": sh_t,
            "me_mediane_short_M$": float(np.median(me_short)) if len(me_short) else np.nan,
            "lignes_min": int(j["n"].min())}


def colonne_ic(candidat: str) -> str:
    """Signal dont on mesure l'IC : pour la piste 2, le Ridge court (ses longs sont ceux de l'actuelle)."""
    return COURT if candidat == "p2_shorts_vendables" else candidat


def ic_candidat(sig: pd.DataFrame, candidat: str, etiq: pd.DataFrame) -> dict:
    """IC de rang moyen contre le rendement brut et résiduel, sur tout l'univers et sur l'univers vendable."""
    col = colonne_ic(candidat)
    sig = sig.assign(eom=pd.to_datetime(sig["eom"]).astype("datetime64[ns]"))
    etiq = etiq.assign(eom=pd.to_datetime(etiq["eom"]).astype("datetime64[ns]"))
    d = sig[["permno", "eom", col]].merge(etiq[["permno", "eom", "me", "y_brut", "y_resid"]],
                                         on=["permno", "eom"], how="left", validate="one_to_one")
    out = {"signal_de_l_ic": col}
    for univers, m in [("tout", np.ones(len(d), dtype=bool)), ("vendable", (d["me"] >= C.MANDAT.plancher_short_me).to_numpy())]:
        for cible in ["brut", "resid"]:
            ic = ic_mensuel(d.loc[m, "eom"], d.loc[m, col], d.loc[m, f"y_{cible}"])
            out[f"IC_{cible}_{univers}"] = float(ic.mean())
            out[f"IC_{cible}_{univers}_t"] = float(ic.mean() / ic.std() * np.sqrt(len(ic)))
    return out


# --- 4. Validation, choix, test --------------------------------------------------------------------------
def ajouter_ligne(chemin, ligne: dict) -> None:
    """Ajoute une ligne au CSV, colonnes alignées par leur nom (une ligne refusée en a moins), écriture atomique."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([ligne])
    if chemin.exists() and chemin.stat().st_size > 0:
        table = pd.concat([pd.read_csv(chemin), table], ignore_index=True)
    tmp = chemin.with_suffix(".tmp")
    table.to_csv(tmp, index=False, float_format="%.6g")
    os.replace(tmp, chemin)


def tampon_par_regle(lignes: pd.DataFrame) -> float:
    """Le plus étroit des tampons dont la rotation 9.3 de validation passe sous le seuil du kit, sinon 4."""
    ok = lignes[lignes["rotation_9.3_%/an"].notna() & (lignes["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)]
    return float(ok["tampon"].min()) if len(ok) else TAMPON_SANS_SOLUTION


def choisir(v: pd.DataFrame, borne_beta: float = BORNE_BETA) -> str:
    """Règle du JOURNAL : bêtas quotidien et mensuel dans ±0,10, puis le meilleur IR net ; sinon l'actuelle."""
    ok = v[(v["beta_quotidien"].abs() <= borne_beta) & (v["beta_mensuel"].abs() <= borne_beta) & v["IR_net"].notna()]
    if ok.empty:
        return "actuelle"
    return str(ok.loc[ok["IR_net"].idxmax(), "candidat"])


def lancer_validation() -> pd.DataFrame:
    """Les sept candidats sur 2019-2020 à chaque tampon de la grille, puis une ligne par candidat à son tampon."""
    sig = pd.read_parquet(CACHE / "signaux_validation.parquet")
    etiq = etiquettes()
    chemin = SORTIE / "validation_tampons.csv"
    faits = set()
    if chemin.exists():
        x = pd.read_csv(chemin)
        faits = set(zip(x["candidat"], x["tampon"].astype(float)))
    pp0 = params_retenue()
    fin = PERIODES["validation"][1]
    for candidat in CANDIDATS:
        manque = [t for t in TAMPONS if (candidat, t) not in faits]
        if not manque:
            continue
        prep = preparer_candidat(sig, candidat, "validation")
        for tampon in manque:
            ligne = {"candidat": candidat, "tampon": tampon}
            try:
                ligne.update(mesurer(simuler_candidat(prep, replace(pp0, tampon=tampon), candidat, fin), prep), note="")
            except K.Violation as e:
                ligne["note"] = f"refusé par les contrôles : {e}"
            ajouter_ligne(chemin, ligne)
            trace(f"validation {candidat} tampon {tampon} : IR net {ligne.get('IR_net', np.nan):.3f}, "
                  f"rotation {ligne.get('rotation_9.3_%/an', np.nan):.0f} %")
    tout = pd.read_csv(chemin)
    lignes = []
    for candidat in CANDIDATS:
        t = tampon_par_regle(tout[tout["candidat"] == candidat])
        ligne = tout[(tout["candidat"] == candidat) & (tout["tampon"] == t)].iloc[0].to_dict()
        ligne.update(ic_candidat(sig, candidat, etiq))
        lignes.append(ligne)
    v = pd.DataFrame(lignes)
    v.to_csv(SORTIE / "validation.csv", index=False, float_format="%.6g")
    return v


def empreinte(chemin) -> str:
    """SHA-256 d'un fichier."""
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def ecrire_choix() -> dict:
    """Applique la règle à validation.csv et l'écrit dans choix.json ; refusé une fois le test lu."""
    if (SORTIE / "test.json").exists():
        raise RuntimeError("le test a déjà été lu : le choix ne se refait pas")
    v = pd.read_csv(SORTIE / "validation.csv")
    dans = v[(v["beta_quotidien"].abs() <= BORNE_BETA) & (v["beta_mensuel"].abs() <= BORNE_BETA)]["candidat"].tolist()
    choix = {"candidat": choisir(v), "tampons": dict(zip(v["candidat"], v["tampon"].astype(float))),
             "candidats_dans_les_bornes_de_beta": dans,
             "regle": "bêtas quotidien et mensuel de validation 2019-2020 dans ±0,10, puis le meilleur IR net ; "
                      "sinon l'actuelle (JOURNAL.md, 23/10)",
             "ecrit_le": datetime.now().isoformat(timespec="seconds"),
             "empreinte_validation": empreinte(SORTIE / "validation.csv")}
    (SORTIE / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False), encoding="utf-8")
    return choix


def lancer_test() -> pd.DataFrame:
    """Le test 01/2021-08/2026, lu une fois pour tous les candidats ensemble, chacun à son tampon de validation."""
    f_choix = SORTIE / "choix.json"
    if not f_choix.exists():
        raise RuntimeError("choix.json absent : la règle s'applique sur la validation avant toute simulation de test")
    choix = json.loads(f_choix.read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise RuntimeError("validation.csv a changé depuis l'écriture du choix")
    f_meta = SORTIE / "test.json"
    if not f_meta.exists():
        f_meta.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                      "choix_ecrit_le": choix["ecrit_le"], "candidat_choisi": choix["candidat"]},
                                     indent=1, ensure_ascii=False), encoding="utf-8")
    sig = pd.read_parquet(CACHE / "signaux_test.parquet")
    etiq = etiquettes()
    chemin = SORTIE / "test.csv"
    faits = set(pd.read_csv(chemin)["candidat"]) if chemin.exists() else set()
    pp0 = params_retenue()
    for candidat in CANDIDATS:
        if candidat in faits:
            continue
        prep = preparer_candidat(sig, candidat, "test")
        tampon = float(choix["tampons"][candidat])
        ligne = {"candidat": candidat, "tampon": tampon, "choisi": candidat == choix["candidat"]}
        try:
            ligne.update(mesurer(simuler_candidat(prep, replace(pp0, tampon=tampon), candidat, C.FIN_OOS), prep), note="")
        except K.Violation as e:
            ligne["note"] = f"refusé par les contrôles : {e}"
        ligne.update(ic_candidat(sig, candidat, etiq))
        ajouter_ligne(chemin, ligne)
        trace(f"test {candidat} : IR net {ligne.get('IR_net', np.nan):.3f}")
    return pd.read_csv(chemin)


def information_nouvelle_retenue() -> pd.DataFrame:
    """Pour information, hors règle : le choisi et l'actuelle dans la retenue de main (sorties/retenue.json).

    Demandé après la règle, quand la retenue est passée à 136 + 135 lignes en taille au risque, tampon 5.
    Ne part qu'une fois le choix écrit et le test lu ; ne change pas le choix. Validation, puis test.
    """
    from . import secteur_risque as SR
    if not (SORTIE / "test.json").exists():
        raise RuntimeError("information hors règle : seulement après le choix et la lecture du test")
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    pp = SR.params_retenue()
    chemin = SORTIE / "information_nouvelle_retenue.csv"
    faits = set(zip(*[pd.read_csv(chemin)[c] for c in ("periode", "candidat")])) if chemin.exists() else set()
    for periode in ("validation", "test"):
        sig = pd.read_parquet(CACHE / f"signaux_{periode}.parquet")
        for candidat in dict.fromkeys(["actuelle", choix["candidat"]]):
            if (periode, candidat) in faits:
                continue
            prep = preparer_candidat(sig, candidat, periode)
            ligne = {"information": "hors règle, retenue de main", "periode": periode, "candidat": candidat,
                     "n_long": pp.n_long, "n_short": pp.n_short, "tampon": pp.tampon, "taille_risque": pp.taille_risque}
            try:
                ligne.update(mesurer(simuler_candidat(prep, pp, candidat, PERIODES[periode][1]), prep), note="")
            except K.Violation as e:
                ligne["note"] = f"refusé par les contrôles : {e}"
            ajouter_ligne(chemin, ligne)
            trace(f"information {periode} {candidat} : IR net {ligne.get('IR_net', np.nan):.3f}")
    return pd.read_csv(chemin)


def verifier_choix() -> dict:
    """Le choix écrit suit la règle recalculée sur la validation, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    v = pd.read_csv(SORTIE / "validation.csv")
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    if choisir(v) != choix["candidat"]:
        raise AssertionError(f"la règle donne {choisir(v)}, choix.json dit {choix['candidat']}")
    grille = pd.read_csv(SORTIE / "validation_tampons.csv")
    for candidat, t in choix["tampons"].items():
        if tampon_par_regle(grille[grille["candidat"] == candidat]) != t:
            raise AssertionError(f"tampon de {candidat} : la règle ne redonne pas {t}")
    f_meta = SORTIE / "test.json"
    if f_meta.exists():
        meta = json.loads(f_meta.read_text(encoding="utf-8"))
        if not meta["lu_le"] >= choix["ecrit_le"] or meta["choix_ecrit_le"] != choix["ecrit_le"]:
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["previsions", "validation", "choisir", "test", "information"])
    ap.add_argument("--partie", choices=["tout", "etape1", "modeles"], default="tout")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.etape == "previsions":
        previsions(a.partie)
    elif a.etape == "validation":
        print(lancer_validation().round(3).to_string(index=False))
    elif a.etape == "choisir":
        print(json.dumps(ecrire_choix(), indent=1, ensure_ascii=False))
    elif a.etape == "information":
        print(information_nouvelle_retenue().round(3).to_string(index=False))
    else:
        print(lancer_test().round(3).to_string(index=False))
