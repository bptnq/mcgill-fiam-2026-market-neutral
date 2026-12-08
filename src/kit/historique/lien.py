"""Lien permno -> CIK et actions en circulation telles que déposées (EDGAR, lecture seule du cache de main).

Le cache EDGAR est construit par `kit.edgar` dans le dossier de données de la copie de travail principale
(`donnees_externes/edgar/derives/`). On le lit sans le réécrire. Variable d'environnement `HISTORIQUE_EDGAR` pour
le déplacer.

Lien : le CIK du premier mois du panel officiel (janvier 2015 ou plus tard) vaut pour les années d'avant, pour les
titres déjà cotés avant 2015. Un titre radié avant 2015 n'a pas de permno dans nos données au-delà du fichier quotidien
de 2014 : il n'a ni CIK ni actions ici.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C

EDGAR = Path(os.environ.get("HISTORIQUE_EDGAR", C.EXTERNES / "edgar"))
DERIVES = EDGAR / "derives"


def lien_permno_cik() -> pd.DataFrame:
    """Une ligne par (permno, eom) du panel : CIK du mois, et `cik_premier` (CIK du premier mois du permno)."""
    lm = pd.read_parquet(DERIVES / "lien_mensuel.parquet")
    lm = lm.dropna(subset=["cik"]).sort_values(["permno", "eom"])
    premier = lm.groupby("permno").first()["cik"].rename("cik_premier")
    return lm.join(premier, on="permno")


def cik_avant_2015() -> pd.Series:
    """CIK retenu pour les mois d'avant 2015 : celui du premier mois du panel, par permno."""
    return lien_permno_cik().groupby("permno")["cik_premier"].first().astype("int64")


def actions_deposees() -> pd.DataFrame:
    """Couverture des 10-K et 10-Q (dei:EntityCommonStockSharesOutstanding) : cik, fin (date de la couverture),
    valeur (actions), depose (date de dépôt). Une valeur révisée plus tard n'écrase jamais la première."""
    f = pd.read_parquet(DERIVES / "faits.parquet")
    f = f[f["famille"].astype(str) == "actions"][["cik", "fin", "valeur", "depose", "accn"]].copy()
    f = f[f["valeur"] > 0]
    f = f.sort_values(["cik", "depose", "fin"]).drop_duplicates(["cik", "accn"], keep="last")
    f = f[f["valeur"] >= 1e4]
    # Saut de plus de 50 % par rapport à la dernière valeur retenue (erreur d'unité, autre classe d'actions) :
    # point-in-time, on garde l'ancienne valeur tant que le nouveau niveau n'est pas confirmé par un second dépôt
    # (à 10 % près). Seuls les dépôts déjà publiés servent ; un vrai saut entre avec un trimestre de retard.
    gardes = []
    for _, g in f.groupby("cik", sort=False):
        v = g["valeur"].to_numpy()
        ok = np.ones(len(v), dtype=bool)
        ret, attente = v[0], None
        for i in range(1, len(v)):
            if 1 / 1.5 <= v[i] / ret <= 1.5:
                ret, attente = v[i], None
            elif attente is not None and 0.9 <= v[i] / attente <= 1.1:
                ret, attente = v[i], None
            else:
                ok[i], attente = False, v[i]
        gardes.append(g[ok])
    f = pd.concat(gardes)
    return f.reset_index(drop=True)


def matrice_actions(dates: pd.DatetimeIndex, permnos: np.ndarray, ajust: np.ndarray,
                    cik_par_mois: pd.DataFrame | None = None, faits: pd.DataFrame | None = None) -> np.ndarray:
    """Actions en circulation (millions) par séance, point-in-time : dernière couverture déposée au plus tard ce
    jour-là, ajustée des splits survenus entre la date de couverture et la séance (actions x ajust constant).

    Le CIK d'une séance est celui du mois dans le panel quand il existe, sinon celui du premier mois du permno.
    """
    T, N = len(dates), len(permnos)
    out = np.full((T, N), np.nan)
    act = faits if faits is not None else actions_deposees()
    par_cik = {c: g for c, g in act.groupby("cik")}
    lp = cik_par_mois if cik_par_mois is not None else lien_permno_cik()
    premier = lp.groupby("permno")["cik_premier"].first()
    par_permno = {p: g.set_index("eom")["cik"] for p, g in lp.groupby("permno")}
    K = pd.DataFrame(ajust).ffill().bfill().to_numpy()
    dv = dates.to_numpy()
    eoms = (dates + pd.offsets.MonthEnd(0)).to_numpy()
    for j, p in enumerate(permnos):
        if p not in premier.index:
            continue
        ciks = np.full(T, int(premier[p]))
        if p in par_permno:
            s = par_permno[p]
            m = pd.Series(eoms).map(s).to_numpy()
            ok = ~pd.isna(m)
            ciks[ok] = m[ok].astype(np.int64)
        for c in np.unique(ciks):
            g = par_cik.get(int(c))
            if g is None:
                continue
            rows = np.where(ciks == c)[0]
            dep = g["depose"].to_numpy()
            k = np.searchsorted(dep, dv[rows], side="right") - 1
            ok = k >= 0
            if not ok.any():
                continue
            val = g["valeur"].to_numpy()[k[ok]]
            fin = g["fin"].to_numpy()[k[ok]]
            # ajustement des splits entre la date de couverture et la séance
            i_fin = np.clip(np.searchsorted(dv, fin, side="right") - 1, 0, T - 1)
            r = rows[ok]
            adj = K[i_fin, j] / K[r, j]
            out[r, j] = val * adj / 1e6
    return out
