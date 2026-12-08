"""Modèle d'exemple (penalized_linear_hackathon.py) adapté au panel de la finale.

Ce qui reste identique au script des organisateurs :
- transformation de chaque variable, chaque mois, en rang dans [-1, 1], trous
  comblés par la médiane du mois (coupe transversale, aucune statistique
  calculée sur tout l'échantillon) ;
- standardisation ajustée sur l'entraînement seul ;
- OLS, Lasso, Ridge, Elastic Net sans constante sur une cible dé-moyennée,
  pénalité choisie sur la validation par l'erreur quadratique ;
- R² hors échantillon par rapport à zéro.

Ce qui change :
- découpage par mois CIBLE, dates écrites dans config.decoupage ;
- le script d'exemple jette les lignes dont la cible est vide AVANT de
  prédire, c'est-à-dire les titres qui disparaissent le mois suivant : c'est
  une information future. Ici la cible ne filtre que l'entraînement et la
  validation ; la prédiction couvre tous les titres présents au mois t ;
- les chemins de régularisation sont calculés sur la matrice de Gram, ce qui
  prend quelques secondes au lieu de plusieurs minutes.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import enet_path, lasso_path

from . import config as C
from . import controles as K
from . import donnees as D

MODELES = ["ols", "lasso", "ridge", "en"]


def rangs_mensuels(force: bool = False) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Caractéristiques en rang [-1, 1] par mois. Renvoie (clés, X float32, noms)."""
    caracs = D.liste_caracs()
    f = C.CACHE / "rangs.npz"
    fk = C.CACHE / "rangs_cles.parquet"
    if f.exists() and fk.exists() and not force:
        return pd.read_parquet(fk), np.load(f)["X"], caracs
    p = D.panel()
    cles = p[["permno", "eom", "date", "ret_exc_lead1m"]].copy()
    X = np.empty((len(p), len(caracs)), dtype=np.float32)
    brut = p[caracs].to_numpy(dtype=np.float64)
    for eom, idx in p.groupby("eom").indices.items():
        bloc = brut[idx]
        med = np.nanmedian(np.where(np.isnan(bloc).all(0), 0.0, bloc), axis=0) if len(idx) else 0
        bloc = np.where(np.isnan(bloc), med, bloc)
        r = rankdata(bloc, method="dense", axis=0) - 1.0
        mx = r.max(axis=0)
        sortie = np.where(mx > 0, r / np.where(mx > 0, mx, 1) * 2 - 1, 0.0)
        X[idx] = sortie.astype(np.float32)
    np.savez(f, X=X)
    cles.to_parquet(fk, index=False)
    return cles, X, caracs


def _gram(X: np.ndarray, y: np.ndarray, taille: int = 50_000):
    p = X.shape[1]
    G = np.zeros((p, p))
    Xy = np.zeros(p)
    for i in range(0, len(X), taille):
        b = X[i:i + taille].astype(np.float64)
        G += b.T @ b
        Xy += b.T @ y[i:i + taille]
    return G, Xy


def walk_forward(force: bool = False) -> pd.DataFrame:
    """Estimation annuelle à fenêtre croissante ; prédictions 2021-2026."""
    sortie = C.SORTIES / "predictions.parquet"
    if sortie.exists() and not force:
        return pd.read_parquet(sortie)
    cles, X, caracs = rangs_mensuels()
    mois_cible = (cles["eom"] + pd.offsets.MonthEnd(1))
    cible = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    journal = []
    preds = []
    for annee in C.ANNEES_TEST:
        t0 = time.time()
        d = C.decoupage(annee)
        tr = ((mois_cible >= d["train_debut"]) & (mois_cible <= d["train_fin"]) & ~np.isnan(cible)).to_numpy()
        va = ((mois_cible >= d["val_debut"]) & (mois_cible <= d["val_fin"]) & ~np.isnan(cible)).to_numpy()
        # Test : TOUTES les lignes dont le mois cible tombe dans l'année, cible connue ou non.
        te = ((mois_cible >= d["test_debut"]) & (mois_cible <= d["test_fin"])
              & (cles["eom"] <= pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1))).to_numpy()
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)

        # Standardisation ajustée sur l'entraînement seul
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        Xte = ((X[te] - mu) / sd).astype(np.float32)
        ytr, yva = cible[tr], cible[va]
        ymoy = ytr.mean()
        ytr_dm = ytr - ymoy
        G, Xy = _gram(Xtr, ytr_dm)
        n = len(ytr)
        res = {}
        info = {"annee_test": annee, **d, "n_train": int(n), "n_val": int(va.sum()), "n_test": int(te.sum())}

        # OLS
        b_ols = np.linalg.solve(G, Xy)
        res["ols"] = b_ols

        def choisir(coefs, alphas):
            mse = [np.mean((yva - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in coefs]
            k = int(np.argmin(mse))
            return coefs[k], float(alphas[k]), float(mse[k])

        # Ridge : objectif ||y - Xb||² + alpha ||b||², grille du script d'exemple
        alphas_r = (10.0 ** np.arange(-1, 8.1, 0.1)) * 0.5
        vp, V = np.linalg.eigh(G)
        Vxy = V.T @ Xy
        coefs_r = [V @ (Vxy / (vp + a)) for a in alphas_r]
        res["ridge"], info["alpha_ridge"], info["mse_val_ridge"] = choisir(coefs_r, alphas_r)

        # Lasso et Elastic Net : objectif sklearn (1/2n)||y - Xb||² + alpha * pénalité
        alphas_l = np.sort(10.0 ** np.arange(-4, 4.1, 0.1))[::-1]
        _, cl, _ = lasso_path(Xtr, ytr_dm, alphas=alphas_l, precompute=G, Xy=Xy, max_iter=100_000)
        res["lasso"], info["alpha_lasso"], info["mse_val_lasso"] = choisir(list(cl.T), alphas_l)
        _, ce, _ = enet_path(Xtr, ytr_dm, l1_ratio=0.5, alphas=alphas_l, precompute=G, Xy=Xy, max_iter=100_000)
        res["en"], info["alpha_en"], info["mse_val_en"] = choisir(list(ce.T), alphas_l)
        info["n_coef_non_nuls_lasso"] = int((np.abs(res["lasso"]) > 0).sum())
        info["n_coef_non_nuls_en"] = int((np.abs(res["en"]) > 0).sum())

        if annee == C.ANNEES_TEST[0]:
            # Prévisions sur la période de validation (2019-2020), avec les coefficients
            # estimés sur 2015-2018 : elles servent à régler la construction du
            # portefeuille sans toucher au test.
            vtous = ((mois_cible >= d["val_debut"]) & (mois_cible <= d["val_fin"])).to_numpy()
            Xv = ((X[vtous] - mu) / sd).astype(np.float32)
            outv = cles.loc[vtous, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
            outv["mois_cible"] = mois_cible[vtous].values
            for m in MODELES:
                outv[m] = Xv @ res[m].astype(np.float32) + ymoy
            C.SORTIES.mkdir(exist_ok=True)
            outv.to_parquet(C.SORTIES / "predictions_validation.parquet", index=False)

        out = cles.loc[te, ["permno", "eom", "date", "ret_exc_lead1m"]].copy()
        out["mois_cible"] = mois_cible[te].values
        for m in MODELES:
            out[m] = Xte @ res[m].astype(np.float32) + ymoy
        preds.append(out)
        info["secondes"] = round(time.time() - t0, 1)
        info["coefs_ridge"] = dict(zip(caracs, np.round(res["ridge"], 6).tolist()))
        journal.append(info)
        print(f"  année {annee} : {info['n_train']:,} lignes d'entraînement, {info['secondes']} s")
    pred = pd.concat(preds, ignore_index=True)
    C.SORTIES.mkdir(exist_ok=True)
    pred.to_parquet(sortie, index=False)
    (C.SORTIES / "modele_journal.json").write_text(json.dumps(journal, indent=1, default=str), encoding="utf-8")
    statistiques(pred).to_csv(C.SORTIES / "modele_r2_ic.csv", float_format="%.5f")
    return pred


def statistiques(pred: pd.DataFrame) -> pd.DataFrame:
    """R² hors échantillon (par rapport à zéro, comme l'exemple) et IC de rang moyen."""
    p = pred.dropna(subset=["ret_exc_lead1m"])
    lignes = {}
    for m in MODELES:
        y, f = p["ret_exc_lead1m"].values, p[m].values
        r2 = 1 - np.sum((y - f) ** 2) / np.sum(y ** 2)
        ic = p.groupby("mois_cible")[[m, "ret_exc_lead1m"]].apply(
            lambda g: g[m].rank().corr(g["ret_exc_lead1m"].rank()))
        lignes[m] = {"r2_oos": r2, "ic_rang_moyen": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic)),
                     "mois": len(ic)}
    return pd.DataFrame(lignes).T


if __name__ == "__main__":
    pr = walk_forward(force=True)
    print(statistiques(pr))
