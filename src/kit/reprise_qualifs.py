"""Reprise des pistes des qualifications dans la retenue actuelle (règle du 24/10 dans JOURNAL.md).

Inventaire et verdicts dans docs/reprise-qualifs.md. Seul le signal change d'une ligne à l'autre : la construction est
la retenue de sorties/retenue.json (facteurs, 136 + 135 lignes, taille au risque, tampon 5, bande partielle à 0,5).
Étapes, chacune reprend là où elle s'est arrêtée (caches dans cache/reprise_qualifs/) :

    PYTHONPATH=src uv run python -m kit.reprise_qualifs previsions --partie etape1    # boosting de l'étape 1, 2019-2020
    PYTHONPATH=src uv run python -m kit.reprise_qualifs previsions --partie lgbm      # aussi : foret, reseau, ridge
    PYTHONPATH=src uv run python -m kit.reprise_qualifs signaux       # tables des signaux et IC, validation et test
    PYTHONPATH=src uv run python -m kit.reprise_qualifs validation    # 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.reprise_qualifs test          # refuse sans choix.json ; une seule lecture
    PYTHONPATH=src uv run python -m kit.reprise_qualifs glissante     # information hors règle, après le test

Lignes : la retenue (Ridge du kit) et huit candidats.
- melange_e1_25, melange_e1_50 : rangs du Ridge et du signal de l'étape 1 (nettoyé comme MAIN.selection_scores) ;
- lgbm_8k : LightGBM sur les 147 rangs du kit et les 31 variables 8-K de l'étape 1, un modèle par décalage des dates
  de dépôt, cible centrée, nettoyé de la présence dans le corpus 8-K et du retournement ;
- lgbm_8k_lisse3 : moyenne des rangs de lgbm_8k sur les trois dernières formations ;
- ridge_lgbm_50 : moitié rang du Ridge, moitié rang de lgbm_8k ;
- foret_8k, reseau_8k : forêt aléatoire et réseau des lots 19 et 27, même cadre que lgbm_8k ;
- ridge_horizon3 : le Ridge du kit sur le rendement composé des trois mois qui suivent (piste inspirée en partie par
  l'examen, déclarée).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import modele as M
from . import modele_pistes as MP

SORTIE = C.SORTIES / "reprise_qualifs"
CACHE = C.CACHE / "reprise_qualifs"
REFERENCE = "retenue"
CANDIDATS = ("melange_e1_25", "melange_e1_50", "lgbm_8k", "lgbm_8k_lisse3", "ridge_lgbm_50", "foret_8k", "reseau_8k",
             "ridge_horizon3")
LIGNES = (REFERENCE,) + CANDIDATS
MODELES_8K = ("lgbm_8k", "foret_8k", "reseau_8k")
DECALAGES = (0, 1, 2, 3)
DECALAGE_COUVERTURE = 1
PERIODES = MP.PERIODES
BORNE_BETA = 0.10
MARGE_IR = 0.10
HORIZON = 3
FILS = int(os.environ.get("FILS", "4"))
BUDGET_RESEAU_S = 3 * 3600


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Entrées des modèles 8-K ---------------------------------------------------------------------------------

def rang_centile(eom: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Rang centile (0, 1] de x dans son mois, parmi les valeurs présentes ; NaN reste NaN."""
    s = pd.Series(np.asarray(x, dtype=np.float64))
    return s.groupby(np.asarray(eom)).rank(pct=True).to_numpy()


def variables_8k(force: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """31 variables 8-K de l'étape 1 en rangs mensuels [-1, 1], une matrice par décalage, et k8_covered (décalage 1).

    Alignées ligne à ligne sur cache/rangs_cles.parquet. Les fonctions sont celles de etape1/MAIN.py, inchangées.
    """
    f = CACHE / "variables_8k.npz"
    E = MP.charger_main_etape1()
    noms = E.filing_feature_names()
    if f.exists() and not force:
        z = np.load(f)
        return z["X8"], z["couvert"], noms
    from fiam.paths import DATA_DIR
    cles, _, _ = M.rangs_mensuels()
    keys = cles[["permno", "eom"]].reset_index(drop=True)
    filings = E.load_filings(DATA_DIR)
    X8 = np.empty((len(DECALAGES), len(keys), len(noms)), dtype=np.float32)
    couvert = None
    for i, lag in enumerate(DECALAGES):
        brut = E.filing_features(keys, filings, lag_days=lag)
        if lag == DECALAGE_COUVERTURE:
            couvert = ((brut["k8_months_since_202"] < 12) | (brut["k8_n_3m"] > 0)).to_numpy(dtype=np.float64)
        X8[i] = E.rank_by_month(pd.concat([keys[["eom"]], brut], axis=1), noms).to_numpy(dtype=np.float32)
        trace(f"variables 8-K, décalage {lag} jour(s)")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, X8=X8, couvert=couvert)
    return X8, couvert, noms


def colonne_panel(nom: str) -> np.ndarray:
    """Une colonne du panel, dans l'ordre de cache/rangs_cles.parquet (vérifié)."""
    from . import donnees as D
    cles, _, _ = M.rangs_mensuels()
    p = D.panel()
    if not (p["permno"].to_numpy() == cles["permno"].to_numpy()).all() or not (p["eom"] == cles["eom"]).all():
        raise ValueError("panel et rangs_cles ne sont pas dans le même ordre")
    return p[nom].to_numpy()


def cible_centree(y: np.ndarray, eom: np.ndarray, entrainable: np.ndarray) -> np.ndarray:
    """Rendement moins sa moyenne du mois parmi les lignes entraînables ; NaN hors de ces lignes."""
    y = np.where(entrainable, y, np.nan)
    moy = pd.Series(y).groupby(np.asarray(eom)).transform("mean").to_numpy()
    return y - moy


def nettoyer(eom: np.ndarray, signal: np.ndarray, expositions: np.ndarray) -> np.ndarray:
    """Résidu mensuel du signal sur une constante et les expositions, lignes où le signal existe."""
    out = np.full(len(signal), np.nan)
    for _, idx in pd.Series(np.arange(len(signal))).groupby(np.asarray(eom)).groups.items():
        idx = np.asarray(idx)
        ok = idx[~np.isnan(signal[idx])]
        if len(ok) <= expositions.shape[1] + 1:
            continue
        X = np.column_stack([np.ones(len(ok)), expositions[ok]])
        coef, *_ = np.linalg.lstsq(X, signal[ok], rcond=None)
        out[ok] = signal[ok] - X @ coef
    return out


# --- 2. Modèles non linéaires walk-forward -------------------------------------------------------------------------

def fabrique(famille: str, reglage: tuple):
    """Estimateur d'une famille pour un réglage de sa grille (règle du 24/10)."""
    if famille == "lgbm_8k":
        import lightgbm as lgb
        feuilles, arbres = reglage
        return lgb.LGBMRegressor(objective="regression", num_leaves=feuilles, n_estimators=arbres, learning_rate=0.05,
                                 min_child_samples=500, n_jobs=FILS, random_state=0, deterministic=True,
                                 force_row_wise=True, verbose=-1)
    if famille == "foret_8k":
        import lightgbm as lgb
        (feuille,) = reglage
        return lgb.LGBMRegressor(boosting_type="rf", objective="regression", n_estimators=100, num_leaves=4095,
                                 min_child_samples=feuille, bagging_fraction=0.5, bagging_freq=1,
                                 feature_fraction_bynode=0.25, n_jobs=FILS, random_state=0, deterministic=True,
                                 force_row_wise=True, verbose=-1)
    if famille == "reseau_8k":
        from sklearn.neural_network import MLPRegressor
        return MLPRegressor(hidden_layer_sizes=reglage, activation="relu", solver="adam", alpha=1e-4, batch_size=512,
                            learning_rate_init=1e-3, max_iter=200, early_stopping=True, validation_fraction=0.15,
                            n_iter_no_change=10, random_state=0)
    raise ValueError(famille)


GRILLES = {"lgbm_8k": ((15, 100), (15, 300), (63, 100), (63, 300)),
           "foret_8k": ((300,), (1000,)),
           "reseau_8k": ((32, 16), (32, 16, 8))}


def nom_reglage(reglage: tuple) -> str:
    return "_".join(str(x) for x in reglage)


def moyenne_des_rangs(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Moyenne, titre par titre, des rangs centiles mensuels de plusieurs prévisions (MAIN.rank_average)."""
    base = parts[0][["permno", "eom"]].copy()
    r = np.column_stack([rang_centile(p["eom"].to_numpy(), p["signal"].to_numpy()) for p in parts])
    base["signal"] = r.mean(axis=1)
    return base


def walk_forward_8k(famille: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Réglage choisi une fois sur l'IC de 2019-2020 (modèles de 2021), puis figé ; une estimation par année de test.

    Fenêtres du Ridge (entraînement seul, sans la validation), lignes hors nano à cible connue ; prévision sur toutes
    les lignes. Un modèle par décalage des dates de dépôt, chacun en cache dès qu'il est estimé.
    """
    cles, X, _ = M.rangs_mensuels()
    X8, _, _ = variables_8k()
    eom = cles["eom"].to_numpy()
    y_brut = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    entrainable = ~np.isnan(y_brut) & (colonne_panel("size_grp") != "nano")
    y = cible_centree(y_brut, eom, entrainable)
    d = CACHE / famille
    d.mkdir(parents=True, exist_ok=True)
    debut = time.time()

    def estimer(annee, reglage, lag, lignes_pred, nom):
        f = d / f"{nom}.parquet"
        if f.exists():
            return pd.read_parquet(f)
        f_tr, f_va, te, dec = MP.fenetres(cles, annee)
        tr = f_tr & entrainable
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][f_va & entrainable], cles["eom"][te], dec)
        Xl = np.hstack([X, X8[DECALAGES.index(lag)]])
        t0 = time.time()
        m = fabrique(famille, reglage).fit(Xl[tr], y[tr])
        out = pd.DataFrame({"permno": cles.loc[lignes_pred, "permno"].to_numpy(),
                            "eom": cles.loc[lignes_pred, "eom"].to_numpy(),
                            "signal": m.predict(Xl[lignes_pred]).astype(np.float64)})
        out.to_parquet(f, index=False)
        trace(f"{famille} {nom} : {tr.sum():,} lignes, {time.time() - t0:.0f} s")
        return out

    f_tr, f_va, te21, _ = MP.fenetres(cles, C.ANNEES_TEST[0])
    lignes21 = f_va | te21
    grille = []
    for reglage in GRILLES[famille]:
        parts = [estimer(2021, reglage, lag, lignes21, f"2021_{nom_reglage(reglage)}_d{lag}") for lag in DECALAGES]
        p = moyenne_des_rangs(parts)
        cle = pd.MultiIndex.from_arrays([p["permno"], p["eom"]])
        pv = pd.Series(p["signal"].to_numpy(), index=cle)
        va = f_va & entrainable
        cle_va = pd.MultiIndex.from_arrays([cles.loc[va, "permno"].to_numpy(), cles.loc[va, "eom"].to_numpy()])
        ic = MP.ic_mensuel(cles.loc[va, "eom"], pv.reindex(cle_va).to_numpy(), y[va])
        grille.append({"famille": famille, "reglage": nom_reglage(reglage), "ic_validation": float(ic.mean()),
                       "ic_validation_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))), "mois": int(len(ic))})
        if famille == "reseau_8k" and time.time() - debut > BUDGET_RESEAU_S * 8 / 28:
            raise RuntimeError("réseau : les estimations de 2021 laissent prévoir plus de trois heures de calcul")
    grille = pd.DataFrame(grille)
    k = int(grille["ic_validation"].idxmax())
    reglage = GRILLES[famille][k]
    parts = [estimer(2021, reglage, lag, lignes21, f"2021_{nom_reglage(reglage)}_d{lag}") for lag in DECALAGES]
    p21 = moyenne_des_rangs(parts)
    mc = p21["eom"] + pd.offsets.MonthEnd(1)
    val = p21[mc <= pd.Timestamp(f"{C.ANNEES_TEST[0] - 1}-12-31")].reset_index(drop=True)
    tests = [p21[mc >= pd.Timestamp(f"{C.ANNEES_TEST[0]}-01-01")]]
    for annee in C.ANNEES_TEST[1:]:
        _, _, te, _ = MP.fenetres(cles, annee)
        parts = [estimer(annee, reglage, lag, te, f"{annee}_{nom_reglage(reglage)}_d{lag}") for lag in DECALAGES]
        tests.append(moyenne_des_rangs(parts))
    grille["choisi"] = grille.index == k
    return val, pd.concat(tests, ignore_index=True), grille


# --- 3. Ridge sur trois mois --------------------------------------------------------------------------------------

def rendement_compose(cles: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    """(1 + r_t+1) ... (1 + r_t+h) - 1, sur h lignes consécutives du même titre ; sinon NaN."""
    large = cles.pivot_table(index="eom", columns="permno", values="ret_exc_lead1m", aggfunc="first")
    mois = pd.date_range(large.index.min(), large.index.max(), freq="ME")
    fac = 1.0 + large.reindex(mois)
    prod = fac.copy()
    for k in range(1, horizon):
        prod = prod * fac.shift(-k)
    i = prod.index.get_indexer(cles["eom"])
    j = prod.columns.get_indexer(cles["permno"])
    return prod.to_numpy()[i, j] - 1.0


def masque_horizon(mois_cible: pd.Series, fin: str, horizon: int = HORIZON) -> np.ndarray:
    """Vrai si le dernier mois de la cible (mois cible + h - 1) tombe au plus tard à `fin`."""
    dernier = mois_cible + pd.offsets.MonthEnd(horizon - 1)
    return (dernier <= pd.Timestamp(fin)).to_numpy()


def ridge_horizon() -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Ridge du kit (grille et choix par l'erreur de validation) sur la cible composée ; prévisions comme le kit."""
    cles, X, _ = M.rangs_mensuels()
    y = rendement_compose(cles)
    val, tests, journal = None, [], []
    for annee in C.ANNEES_TEST:
        f_tr, f_va, te, d = MP.fenetres(cles, annee)
        mc = cles["eom"] + pd.offsets.MonthEnd(1)
        tr = f_tr & ~np.isnan(y) & masque_horizon(mc, d["train_fin"])
        va = f_va & ~np.isnan(y) & masque_horizon(mc, d["val_fin"])
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        ymoy = y[tr].mean()
        G, Xy = M._gram(Xtr, y[tr] - ymoy)
        vp, V = np.linalg.eigh(G)
        Vxy = V.T @ Xy
        coefs = [V @ (Vxy / (vp + a)) for a in MP.ALPHAS_RIDGE]
        mse = [np.mean((y[va] - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in coefs]
        k = int(np.argmin(mse))
        coef = coefs[k].astype(np.float32)

        def prevoir(lignes):
            return pd.DataFrame({"permno": cles.loc[lignes, "permno"].to_numpy(), "eom": cles.loc[lignes, "eom"].to_numpy(),
                                 "signal": ((X[lignes] - mu) / sd).astype(np.float32) @ coef + ymoy})

        tests.append(prevoir(te))
        if annee == C.ANNEES_TEST[0]:
            val = prevoir(f_va)
        journal.append({"modele": "ridge_horizon3", "annee_test": annee, "alpha": float(MP.ALPHAS_RIDGE[k]),
                        "mse_val": float(mse[k]), "n_train": int(tr.sum()), "n_val": int(va.sum())})
    return val, pd.concat(tests, ignore_index=True), journal


# --- 4. Signal de l'étape 1 ------------------------------------------------------------------------------------------

def etape1_validation() -> pd.DataFrame:
    """Prévision brute de l'étape 1 pour les mois cibles 2019-2020 (même chaîne que modele_pistes, cache à part)."""
    f = CACHE / "etape1_validation.parquet"
    if f.exists():
        return pd.read_parquet(f)
    ancien = (MP.CACHE, MP.SORTIE)
    MP.CACHE, MP.SORTIE = CACHE / "etape1", SORTIE / "etape1"
    try:
        MP.CACHE.mkdir(parents=True, exist_ok=True)
        out = MP.etape1_validation()
    finally:
        MP.CACHE, MP.SORTIE = ancien
    out.to_parquet(f, index=False)
    return out


def etape1_nettoye(brut: pd.DataFrame) -> pd.DataFrame:
    """Le signal tel que l'étape 1 le lisait : MAIN.selection_scores (bêta, taille, volatilité, k8_covered, ret_1_0, be_me)."""
    E = MP.charger_main_etape1()
    info = pd.read_parquet(C.CACHE / "etape1" / "table.parquet",
                           columns=["permno", "target_month", "sector", "beta_raw", *E.STYLE_EXPOSURES])
    info["target_month"] = pd.to_datetime(info["target_month"]).dt.to_period("M")
    p = brut.rename(columns={"signal": "pred"}).copy()
    p["target_month"] = (pd.to_datetime(p["eom"]).dt.to_period("M") + 1)
    s = E.selection_scores(p, info)
    return pd.DataFrame({"permno": s["permno"].astype(np.int64), "eom": pd.to_datetime(s["eom"]).astype("datetime64[ns]"),
                         "signal": s["pred"].to_numpy()})


# --- 5. Tables des signaux --------------------------------------------------------------------------------------------

def _joindre(base: pd.DataFrame, p: pd.DataFrame, nom: str) -> pd.DataFrame:
    p = p.assign(eom=pd.to_datetime(p["eom"]).astype("datetime64[ns]"))[["permno", "eom", "signal"]]
    return base.merge(p.rename(columns={"signal": nom}), on=["permno", "eom"], how="left", validate="one_to_one")


def melanger(r_a: np.ndarray, r_b: np.ndarray, poids_a: float) -> np.ndarray:
    """poids_a r_a + (1 - poids_a) r_b ; r_a seul là où r_b manque."""
    return np.where(np.isnan(r_b), r_a, poids_a * r_a + (1 - poids_a) * r_b)


def lisser(eom: np.ndarray, permno: np.ndarray, rang: np.ndarray, mois: int = HORIZON) -> np.ndarray:
    """Moyenne des rangs des `mois` dernières formations du titre (t, t-1, ...), sur celles qui existent."""
    d = pd.DataFrame({"permno": permno, "eom": pd.to_datetime(eom), "r": rang})
    large = d.pivot_table(index="eom", columns="permno", values="r", aggfunc="first")
    tous = pd.date_range(large.index.min(), large.index.max(), freq="ME")
    large = large.reindex(tous)
    moy = large.rolling(mois, min_periods=1).mean()
    i = moy.index.get_indexer(d["eom"])
    j = moy.columns.get_indexer(d["permno"])
    out = moy.to_numpy()[i, j]
    return np.where(np.isnan(rang), np.nan, out)


def charger_previsions(nom: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_v, f_t = CACHE / f"prev_{nom}_validation.parquet", CACHE / f"prev_{nom}_test.parquet"
    return pd.read_parquet(f_v), pd.read_parquet(f_t)


def ecrire_previsions(nom: str, val: pd.DataFrame, test: pd.DataFrame) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    val.to_parquet(CACHE / f"prev_{nom}_validation.parquet", index=False)
    test.to_parquet(CACHE / f"prev_{nom}_test.parquet", index=False)


def nettoyer_8k(p: pd.DataFrame) -> pd.DataFrame:
    """Résidu mensuel d'une prévision 8-K sur k8_covered (décalage 1) et le rang de ret_1_0."""
    cles, X, noms = M.rangs_mensuels()
    _, couvert, _ = variables_8k()
    expo = pd.DataFrame({"permno": cles["permno"].to_numpy(), "eom": cles["eom"].to_numpy(),
                         "couvert": couvert, "r10": X[:, noms.index("ret_1_0")]})
    d = p.merge(expo, on=["permno", "eom"], how="left", validate="one_to_one")
    if d[["couvert", "r10"]].isna().any().any():
        raise ValueError("expositions de nettoyage manquantes")
    sig = nettoyer(d["eom"].to_numpy(), d["signal"].to_numpy(), d[["couvert", "r10"]].to_numpy())
    return d[["permno", "eom"]].assign(signal=sig)


def signaux() -> dict:
    """Les deux tables (validation, test) : une colonne par ligne, toutes les lignes du Ridge du kit."""
    e1 = {"validation": etape1_nettoye(etape1_validation()), "test": etape1_nettoye(MP.etape1_test())}
    nl = {}
    for nom in MODELES_8K + ("ridge_horizon3",):
        f = CACHE / f"prev_{nom}_validation.parquet"
        if f.exists():
            v, t = charger_previsions(nom)
            nl[nom] = {"validation": v, "test": t} if nom == "ridge_horizon3" else \
                {"validation": nettoyer_8k(v), "test": nettoyer_8k(t)}
    if "lgbm_8k" not in nl:
        raise RuntimeError("prévisions lgbm_8k absentes")
    # série continue des rangs de lgbm_8k, pour le lissage du test (validation puis test)
    serie = pd.concat([nl["lgbm_8k"]["validation"], nl["lgbm_8k"]["test"]], ignore_index=True)
    serie["r"] = rang_centile(serie["eom"].to_numpy(), serie["signal"].to_numpy())
    serie["lisse"] = lisser(serie["eom"].to_numpy(), serie["permno"].to_numpy(), serie["r"].to_numpy())
    serie_v = nl["lgbm_8k"]["validation"].copy()
    serie_v["r"] = rang_centile(serie_v["eom"].to_numpy(), serie_v["signal"].to_numpy())
    serie_v["lisse"] = lisser(serie_v["eom"].to_numpy(), serie_v["permno"].to_numpy(), serie_v["r"].to_numpy())
    out = {}
    for periode, source in [("validation", "predictions_validation.parquet"), ("test", "predictions.parquet")]:
        base = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]].rename(columns={"ridge": REFERENCE})
        base["eom"] = pd.to_datetime(base["eom"]).astype("datetime64[ns]")
        eom = base["eom"].to_numpy()
        r_ridge = rang_centile(eom, base[REFERENCE].to_numpy())
        b = _joindre(base, e1[periode], "_e1")
        r_e1 = rang_centile(eom, b["_e1"].to_numpy())
        base["melange_e1_25"] = melanger(r_ridge, r_e1, 0.75)
        base["melange_e1_50"] = melanger(r_ridge, r_e1, 0.50)
        for nom in MODELES_8K + ("ridge_horizon3",):
            if nom in nl:
                base = _joindre(base, nl[nom][periode], nom)
        r_lgbm = rang_centile(eom, base["lgbm_8k"].to_numpy())
        base["ridge_lgbm_50"] = melanger(r_ridge, r_lgbm, 0.50)
        s = (serie_v if periode == "validation" else serie)[["permno", "eom", "lisse"]].rename(columns={"lisse": "signal"})
        base = _joindre(base, s, "lgbm_8k_lisse3")
        base.attrs["couverture_etape1"] = float(np.mean(~np.isnan(r_e1)))
        out[periode] = base
        CACHE.mkdir(parents=True, exist_ok=True)
        base.to_parquet(CACHE / f"signaux_{periode}.parquet", index=False)
        trace(f"signaux {periode} : {len(base):,} lignes, étape 1 sur {np.mean(~np.isnan(r_e1)):.0%}, "
              f"colonnes {[c for c in LIGNES if c in base]}")
    return out


def ic_lignes(sig: pd.DataFrame, periode: str) -> pd.DataFrame:
    """IC de rang moyen mensuel de chaque signal contre ret_exc_lead1m, tout l'univers et vendable (≥ 500 M$)."""
    cles, _, _ = M.rangs_mensuels()
    ref = cles[["permno", "eom", "ret_exc_lead1m"]].assign(me=colonne_panel("me"))
    d = sig.merge(ref, on=["permno", "eom"], how="left", validate="one_to_one")
    lignes = []
    for nom in LIGNES:
        if nom not in d:
            continue
        ligne = {"periode": periode, "ligne": nom}
        for univers, m in [("tout", np.ones(len(d), dtype=bool)), ("vendable", (d["me"] >= C.MANDAT.plancher_short_me).to_numpy())]:
            ic = MP.ic_mensuel(d.loc[m, "eom"], d.loc[m, nom], d.loc[m, "ret_exc_lead1m"])
            ligne[f"IC_{univers}"] = float(ic.mean())
            ligne[f"IC_{univers}_t"] = float(ic.mean() / ic.std() * np.sqrt(len(ic)))
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# --- 6. Simulations ------------------------------------------------------------------------------------------------

def params():
    from .secteur_risque import params_retenue
    return params_retenue()


def mesurer(res: dict) -> dict:
    from .shorts_resultats import resume
    return resume(res)


def garder_series(res: dict, periode: str, ligne: str) -> None:
    """Séries quotidiennes, rééquilibrages et livres de janvier, pour la validation glissante (cache, hors git)."""
    d = CACHE / "series"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"][["r_net", "r_brut", "rf", "bench", "spx", "cout_trading", "emprunt", "nav"]].to_parquet(
        d / f"jour_{periode}_{ligne}.parquet")
    res["rebal"].to_parquet(d / f"rebal_{periode}_{ligne}.parquet", index=False)
    pos = res["positions"]
    pos[pd.to_datetime(pos["date"]).dt.month == 1].to_parquet(d / f"janvier_{periode}_{ligne}.parquet", index=False)


def ecrire_atomique(t: pd.DataFrame, chemin) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


def lancer(periode: str) -> pd.DataFrame:
    """Toutes les lignes d'une période ; chaque ligne est écrite dès qu'elle finit ; un refus des contrôles est noté."""
    chemin = SORTIE / f"{periode}.csv"
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=["periode", "ligne"])
    sig = pd.read_parquet(CACHE / f"signaux_{periode}.parquet")
    debut, fin = PERIODES[periode]
    pp = params()
    for nom in LIGNES:
        if (t["ligne"] == nom).any():
            continue
        ligne = {"periode": periode, "ligne": nom, "statut": "référence" if nom == REFERENCE else "candidat"}
        if nom not in sig or sig[nom].isna().all():
            ligne["note"] = "absent : prévisions non calculées"
        else:
            t0 = time.time()
            prep = B.preparer(sig[["permno", "eom", nom]], nom, debut=debut)
            try:
                res = B.simuler(prep, pp, C.ParamsCouts(), nom=nom, fin=fin)
                ligne.update(mesurer(res), note="")
                garder_series(res, periode, nom)
            except K.Violation as e:
                ligne["note"] = f"refusé par les contrôles : {e}"
            ligne["secondes"] = round(time.time() - t0)
        t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
        ecrire_atomique(t, chemin)
        print(t.iloc[[-1]].reindex(columns=["ligne", "IR_net", "IR_avant_couts", "beta_quotidien", "beta_mensuel",
                                            "rotation_9.3_%/an", "cout_trading_%VL/an", "note"]).round(3)
              .to_string(index=False), flush=True)
    return t


def choisir(v: pd.DataFrame, borne_beta: float = BORNE_BETA, marge_ir: float = MARGE_IR) -> dict:
    """Règle du 24/10 : bêtas dans ±borne, rotation 9.3 sous le seuil, pas de refus ; le meilleur IR net remplace la
    retenue s'il la bat d'au moins `marge_ir`."""
    t = v.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_retenue": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index or pd.isna(t.loc[c].get("IR_net", np.nan)):
            choix["candidats"][c] = {"passe": False, "note": str(t.loc[c, "note"]) if c in t.index else "absent"}
            continue
        r = t.loc[c]
        dc = {"IR_net": float(r["IR_net"]), "beta_quotidien": float(r["beta_quotidien"]),
              "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"])}
        dc["passe"] = bool(abs(dc["beta_quotidien"]) <= borne_beta and abs(dc["beta_mensuel"]) <= borne_beta
                           and dc["rotation"] < 100 * C.ROTATION_MAX_ANNUELLE)
        choix["candidats"][c] = dc
        if dc["passe"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["ligne"] = meilleur
    return choix


def empreinte(chemin) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def validation() -> dict:
    """Validation 2019-2020, IC, puis choix.json avant toute simulation de test."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    t = lancer("validation")
    ic_lignes(pd.read_parquet(CACHE / "signaux_validation.parquet"), "validation").to_csv(
        SORTIE / "ic_validation.csv", index=False, float_format="%.5f")
    choix = choisir(t)
    choix.update(regle="JOURNAL.md, reprise des pistes des qualifications, 24/10",
                 periode_de_choix="validation 2019-01 à 2020-12",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def verifier_choix() -> dict:
    """choix.json suit la règle recalculée sur validation.csv, qui n'a pas changé, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    recalcule = choisir(pd.read_csv(SORTIE / "validation.csv"))
    if recalcule["ligne"] != choix["ligne"]:
        raise AssertionError(f"la règle donne {recalcule['ligne']}, choix.json dit {choix['ligne']}")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
        if not (h["lu_le"] >= choix["ecrit_le"] and h["choix_ecrit_le"] == choix["ecrit_le"]):
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


def verifier_8k_sans_futur(eom: str = "2022-06-30") -> int:
    """Les variables 8-K d'un mois ne changent pas quand on retire tous les dépôts postérieurs à sa fin, aucun décalage."""
    from fiam.paths import DATA_DIR
    E = MP.charger_main_etape1()
    cles, _, _ = M.rangs_mensuels()
    keys = cles.loc[cles["eom"] == pd.Timestamp(eom), ["permno", "eom"]].reset_index(drop=True)
    filings = E.load_filings(DATA_DIR)
    passes = filings[filings["filing_date"] <= pd.Timestamp(eom)]
    for lag in DECALAGES:
        a = E.filing_features(keys, filings, lag_days=lag)
        b = E.filing_features(keys, passes, lag_days=lag)
        if not np.allclose(a.to_numpy(), b.to_numpy()):
            raise AssertionError(f"variables 8-K de {eom} : un dépôt postérieur change le décalage {lag}")
    return len(keys)


def test() -> pd.DataFrame:
    """Le test, lu une fois pour toutes les lignes ensemble, après choix.json."""
    f_choix = SORTIE / "choix.json"
    if not f_choix.exists():
        raise SystemExit("choix.json absent : la validation d'abord")
    choix = json.loads(f_choix.read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise SystemExit("validation.csv a changé depuis le choix")
    f_h = SORTIE / "test_horodatage.json"
    if not f_h.exists():
        f_h.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                   "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    t = lancer("test")
    ic_lignes(pd.read_parquet(CACHE / "signaux_test.parquet"), "test").to_csv(
        SORTIE / "ic_test.csv", index=False, float_format="%.5f")
    return t


def resume() -> pd.DataFrame:
    """Une table par période et par ligne : IC, IR net et avant coûts, bêtas, rotation, coûts (sorties/…/resume.csv)."""
    morceaux = []
    for periode in ("validation", "test"):
        f, fi = SORTIE / f"{periode}.csv", SORTIE / f"ic_{periode}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        if fi.exists():
            t = t.merge(pd.read_csv(fi), on=["periode", "ligne"], how="left")
        morceaux.append(t)
    r = pd.concat(morceaux, ignore_index=True)
    cols = ["periode", "ligne", "statut", "IC_tout", "IC_tout_t", "IC_vendable", "IC_vendable_t", "IR_net",
            "IR_avant_couts", "beta_quotidien", "beta_quotidien_se", "beta_mensuel", "beta_mensuel_se",
            "rotation_9.3_%/an", "cout_trading_%VL/an", "emprunt_%VL/an", "vol_livre_%", "pire_baisse_%", "note"]
    r = r.reindex(columns=cols)
    ecrire_atomique(r, SORTIE / "resume.csv")
    return r


# --- 7. Validation glissante (information, après le test) --------------------------------------------------------

def stats_fenetre(jour: pd.DataFrame, rebal: pd.DataFrame) -> dict:
    """IR net, bêtas et rotation 9.3 d'un morceau de série quotidienne (mêmes définitions que le moteur)."""
    from . import rapport as RP
    s = RP.stats_serie(jour["r_net"], jour)
    ans = len(jour) / 252
    return {"IR_net": s["ir"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
            "rotation_9.3_%/an": 100 * rebal["rotation"].sum() / ans}


def series(ligne: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Série quotidienne et rééquilibrages de validation puis de test recollés (la construction initiale du test exclue)."""
    d = CACHE / "series"
    jv, jt = (pd.read_parquet(d / f"jour_{p}_{ligne}.parquet") for p in ("validation", "test"))
    rv, rt = (pd.read_parquet(d / f"rebal_{p}_{ligne}.parquet") for p in ("validation", "test"))
    return pd.concat([jv, jt]), pd.concat([rv.iloc[1:], rt.iloc[1:]], ignore_index=True)


def glissante() -> dict:
    """Chaque année de test choisit, par la règle, sur ses deux années précédentes ; information hors règle."""
    if not (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("information hors règle : seulement après la lecture du test")
    tv = pd.read_csv(SORTIE / "test.csv")
    lignes = [l for l in LIGNES if l in set(tv.loc[tv["IR_net"].notna(), "ligne"])]
    S = {l: series(l) for l in lignes}
    annees, morceaux, cout_changement, fenetres = [], [], 0.0, []
    precedent = None
    for annee in range(2021, 2027):
        fen = []
        for l in lignes:
            j, rb = S[l]
            jj = j[(j.index.year >= annee - 2) & (j.index.year <= annee - 1)]
            rr = rb[(pd.to_datetime(rb["date"]).dt.year >= annee - 2) & (pd.to_datetime(rb["date"]).dt.year <= annee - 1)]
            fen.append({"ligne": l, **stats_fenetre(jj, rr), "note": ""})
        v = pd.DataFrame(fen)
        ch = choisir(v)
        c = ch["ligne"]
        fenetres.append(v.assign(annee=annee, passe=v["ligne"].map(
            lambda l: ch["candidats"].get(l, {}).get("passe", l == REFERENCE)), choisie=v["ligne"] == c))
        j = S[c][0]
        morceaux.append(j[j.index.year == annee])
        # coût estimé du changement de livre à la formation de janvier
        cout = 0.0
        if precedent is not None and precedent != c:
            pa = pd.read_parquet(CACHE / "series" / f"janvier_test_{precedent}.parquet")
            pb = pd.read_parquet(CACHE / "series" / f"janvier_test_{c}.parquet")
            da = pd.to_datetime(pa["date"])
            db = pd.to_datetime(pb["date"])
            wa = pa[da.dt.year == annee].set_index("permno")["poids"]
            wb = pb[db.dt.year == annee].set_index("permno")["poids"]
            rot = 0.5 * wa.sub(wb, fill_value=0.0).abs().sum()
            rb_c = S[c][1]
            cout_unitaire = float(S[c][0]["cout_trading"].sum() / rb_c["rotation"].sum())
            cout = rot * cout_unitaire
            cout_changement += cout
        annees.append({"annee": annee, "ligne_choisie": c, "IR_net_fenetre": float(v.set_index("ligne").loc[c, "IR_net"]),
                       "cout_changement_estime_%VL": 100 * cout})
        precedent = c
    j = pd.concat(morceaux)
    from . import rapport as RP
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    out = {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"], "beta_quotidien": s_net["beta_j"],
           "beta_mensuel": s_net["beta_m"], "cout_changements_estime_%VL": 100 * cout_changement,
           "annees": annees, "note": "information hors règle ; le changement de livre au 1er janvier n'est pas simulé"}
    (SORTIE / "glissante.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(annees).to_csv(SORTIE / "glissante_annees.csv", index=False, float_format="%.4f")
    pd.concat(fenetres, ignore_index=True).to_csv(SORTIE / "glissante_fenetres.csv", index=False, float_format="%.4f")
    return out


# --- 8. Prévisions ---------------------------------------------------------------------------------------------------

def previsions(partie: str) -> None:
    from threadpoolctl import threadpool_limits
    SORTIE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(FILS):
        if partie == "etape1":
            etape1_validation()
            trace("étape 1, validation 2019-2020 : faite")
            return
        if partie == "ridge":
            v, t, j = ridge_horizon()
            ecrire_previsions("ridge_horizon3", v, t)
            pd.DataFrame(j).to_csv(SORTIE / "ridge_horizon3_penalites.csv", index=False, float_format="%.6g")
            trace("ridge_horizon3 : fait")
            return
        if partie == "8k":
            variables_8k()
            return
        famille = {"lgbm": "lgbm_8k", "foret": "foret_8k", "reseau": "reseau_8k"}[partie]
        variables_8k()
        v, t, g = walk_forward_8k(famille)
        ecrire_previsions(famille, v, t)
        g.to_csv(SORTIE / f"reglage_{famille}.csv", index=False, float_format="%.5f")
        trace(f"{famille} : réglage {g.loc[g['choisi'], 'reglage'].iloc[0]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["previsions", "signaux", "validation", "test", "glissante", "resume"])
    ap.add_argument("--partie", choices=["etape1", "8k", "lgbm", "foret", "reseau", "ridge"], default="lgbm")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.etape == "previsions":
        previsions(a.partie)
    elif a.etape == "signaux":
        signaux()
    elif a.etape == "validation":
        validation()
    elif a.etape == "test":
        print(test().round(3).to_string(index=False))
    elif a.etape == "resume":
        print(resume().round(3).to_string(index=False))
    else:
        print(json.dumps(glissante(), ensure_ascii=False, indent=1))
