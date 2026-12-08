"""Validation des variables reconstruites contre le panel officiel, 2015-2016, mois par mois.

Règle (écrite avant le premier calcul, rappelée dans JOURNAL.md) : pour chaque variable, corrélation de rang
(Spearman) entre notre valeur et la valeur officielle, chaque mois de 2015-01 à 2016-12, sur les permnos qui ont
les deux. La variable est acceptée si la moyenne des 24 corrélations mensuelles est d'au moins 0,90. On publie aussi
la plus basse, la part des mois au-dessus de 0,90 et la couverture (part des valeurs officielles que l'on reproduit).
Une variable refusée n'entre pas dans l'historique : elle y reste vide.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C

SEUIL = 0.90
DEBUT, FIN = pd.Timestamp("2015-01-31"), pd.Timestamp("2016-12-31")


def correlations(nous: pd.DataFrame, officiel: pd.DataFrame, variables: list[str], min_obs: int = 30) -> pd.DataFrame:
    """Corrélation de rang mensuelle, une ligne par (variable, mois)."""
    a = nous[(nous["eom"] >= DEBUT) & (nous["eom"] <= FIN)]
    b = officiel[(officiel["eom"] >= DEBUT) & (officiel["eom"] <= FIN)]
    j = a[["permno", "eom"] + variables].merge(b[["permno", "eom"] + variables], on=["permno", "eom"],
                                                suffixes=("_n", "_o"), how="right")
    lignes = []
    for v in variables:
        for e, g in j.groupby("eom"):
            o = g[f"{v}_o"]
            n = g[f"{v}_n"]
            ok = o.notna() & n.notna() & np.isfinite(o) & np.isfinite(n)
            rho = o[ok].rank().corr(n[ok].rank()) if ok.sum() >= min_obs else np.nan
            lignes.append({"variable": v, "eom": e, "rho": rho, "n_commun": int(ok.sum()),
                           "n_officiel": int(o.notna().sum())})
    return pd.DataFrame(lignes)


def resume(c: pd.DataFrame) -> pd.DataFrame:
    g = c.groupby("variable")
    r = pd.DataFrame({
        "rho_moyen": g["rho"].mean(),
        "rho_min": g["rho"].min(),
        "part_mois_sup_090": g["rho"].apply(lambda s: float((s >= SEUIL).mean()) if s.notna().any() else np.nan),
        "mois": g["rho"].count(),
        "couverture": g["n_commun"].sum() / g["n_officiel"].sum().replace(0, np.nan),
        "n_commun_moyen": g["n_commun"].mean(),
    })
    r["acceptee"] = r["rho_moyen"] >= SEUIL
    return r.sort_values("rho_moyen", ascending=False)


def valider_marche() -> pd.DataFrame:
    from .construire import TRAVAIL
    from .marche import VARIABLES_MARCHE
    nous = pd.read_parquet(TRAVAIL / "marche_2010_2016.parquet")
    off = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom"] + VARIABLES_MARCHE)
    c = correlations(nous, off, VARIABLES_MARCHE)
    r = resume(c)
    sortie = C.SORTIES / "historique"
    sortie.mkdir(parents=True, exist_ok=True)
    c.to_csv(sortie / "validation_marche_par_mois.csv", index=False)
    r.to_csv(sortie / "validation_marche.csv", float_format="%.4f")
    print(r.to_string(float_format=lambda x: f"{x:.3f}"))
    return r


def valider_comptables() -> pd.DataFrame:
    from .comptables import VARIABLES_COMPTABLES
    from .construire import TRAVAIL
    nous = pd.read_parquet(TRAVAIL / "comptables_2010_2016.parquet")
    vs = [v for v in VARIABLES_COMPTABLES if v in nous.columns]
    off = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom"] + vs)
    c = correlations(nous, off, vs)
    r = resume(c)
    sortie = C.SORTIES / "historique"
    sortie.mkdir(parents=True, exist_ok=True)
    c.to_csv(sortie / "validation_comptables_par_mois.csv", index=False)
    r.to_csv(sortie / "validation_comptables.csv", float_format="%.4f")
    print(r.to_string(float_format=lambda x: f"{x:.3f}"))
    return r
