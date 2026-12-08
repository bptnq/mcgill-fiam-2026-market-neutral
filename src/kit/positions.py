"""Fichier de positions pour la revue économique (section 11) : date, identifiant, poids.

Une ligne par titre tenu et par date de rééquilibrage, poids juste après le
rééquilibrage, en fraction de la valeur liquidative (shorts négatifs). Le
format exact sera donné le 28 octobre avec les consignes Arcana : tout ce qui
peut changer (identifiant, noms de colonnes, unités, format de date,
séparateur) est dans `config.FormatPositions`.

Les identifiants viennent du panel à la fin du mois qui précède la formation,
donc tels qu'ils étaient connus ce jour-là (un ticker peut changer ensuite).

    PYTHONPATH=src uv run python -m kit.positions sorties/<variante>/positions.csv sorties/rendu/positions.csv
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

IDENTIFIANTS = ("permno", "ticker", "gvkey", "gvkey_iid", "company_name")


def identifiants(dates_formation) -> pd.DataFrame:
    """Table (date de formation, permno) -> identifiants connus à la fin du mois précédent."""
    from . import donnees as D
    p = D.panel()[["permno", "eom", "gvkey", "iid", "ticker", "company_name"]]
    f = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates_formation).unique())})
    f["eom"] = (f["date"] - pd.offsets.MonthEnd(1)).dt.normalize()
    ids = f.merge(p, on="eom", how="inner").drop(columns="eom")
    ids["gvkey_iid"] = ids["gvkey"].astype(str) + "_" + ids["iid"].astype(str)
    return ids


def table_positions(positions: pd.DataFrame, fmt: C.FormatPositions = C.FORMAT_POSITIONS,
                    ids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Met les positions du moteur (date, permno, poids) au format demandé."""
    if fmt.identifiant not in IDENTIFIANTS or fmt.repli_identifiant not in IDENTIFIANTS:
        raise ValueError(f"identifiant inconnu : {fmt.identifiant} / {fmt.repli_identifiant}")
    pos = positions[["date", "permno", "poids"]].copy()
    pos["date"] = pd.to_datetime(pos["date"])
    besoin = {fmt.identifiant, fmt.repli_identifiant, *fmt.colonnes_en_plus} - {"permno"}
    if besoin:
        ids = identifiants(pos["date"]) if ids is None else ids
        pos = pos.merge(ids[["date", "permno", *sorted(besoin)]], on=["date", "permno"], how="left",
                        validate="one_to_one")
    ident = pos[fmt.identifiant].astype("string")
    repli = pos[fmt.repli_identifiant].astype("string")
    vide = ident.isna() | (ident.str.strip() == "")
    pos["_id"] = ident.where(~vide, repli)
    if pos["_id"].isna().any():
        raise ValueError(f"{int(pos['_id'].isna().sum())} lignes sans identifiant ni repli")
    if pos.duplicated(["date", "_id"]).any():
        raise ValueError(f"identifiant {fmt.identifiant} non unique à une même date : choisir un autre identifiant")
    # tri sur la vraie date, avant formatage (un format jj/mm/aaaa ne se trie pas comme du texte)
    pos = pos.sort_values(["date", "poids"], ascending=[True, False], kind="stable")
    poids = pos["poids"] * (100.0 if fmt.poids_en_pourcent else 1.0)
    d, i, w = fmt.noms_colonnes
    out = pd.DataFrame({d: pos["date"].dt.strftime(fmt.format_date), i: pos["_id"], w: poids.round(fmt.decimales)})
    for c in fmt.colonnes_en_plus:
        out[c] = pos[c].to_numpy()
    out = out.reset_index(drop=True)
    out.attrs["identifiants_de_repli"] = int(vide.sum())
    return out


def ecrire_positions(positions: pd.DataFrame, chemin, fmt: C.FormatPositions = C.FORMAT_POSITIONS,
                     ids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Écrit le fichier de positions et renvoie la table écrite."""
    t = table_positions(positions, fmt, ids)
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(chemin, index=False, sep=fmt.separateur)
    return t


def relire_positions(chemin, fmt: C.FormatPositions = C.FORMAT_POSITIONS) -> pd.DataFrame:
    """Relit un fichier écrit par ecrire_positions (pour les contrôles)."""
    d, i, _ = fmt.noms_colonnes
    return pd.read_csv(chemin, sep=fmt.separateur, dtype={i: str, d: str})


def controler(t: pd.DataFrame, positions: pd.DataFrame, fmt: C.FormatPositions = C.FORMAT_POSITIONS) -> dict:
    """Le fichier porte les mêmes dates, le même nombre de lignes et les mêmes sommes que le moteur."""
    d, _, w = fmt.noms_colonnes
    echelle = 100.0 if fmt.poids_en_pourcent else 1.0
    src = positions.assign(date=pd.to_datetime(positions["date"]).dt.strftime(fmt.format_date))
    a = t.groupby(d, sort=False)[w].agg(["size", "sum", lambda x: x.abs().sum()])
    src = src.loc[pd.to_datetime(positions["date"]).sort_values(kind="stable").index]
    b = src.groupby("date", sort=False)["poids"].agg(["size", "sum", lambda x: x.abs().sum()]) * [1, echelle, echelle]
    assert list(a.index) == list(b.index), "dates différentes du moteur"
    assert (a.iloc[:, 0].to_numpy() == b.iloc[:, 0].to_numpy()).all(), "nombre de lignes différent"
    tol = len(t) * 10.0 ** -fmt.decimales * echelle + 1e-9
    assert np.allclose(a.iloc[:, 1:].to_numpy(), b.iloc[:, 1:].to_numpy(), atol=tol), "sommes de poids différentes"
    return {"dates": len(a), "lignes": len(t), "identifiants_de_repli": t.attrs.get("identifiants_de_repli", 0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fichier de positions au format de la section 11")
    ap.add_argument("source", help="positions.csv d'une variante (date, permno, poids)")
    ap.add_argument("sortie")
    ap.add_argument("--identifiant", default=C.FORMAT_POSITIONS.identifiant, choices=IDENTIFIANTS)
    ap.add_argument("--pourcent", action="store_true")
    a = ap.parse_args()
    fmt = replace(C.FORMAT_POSITIONS, identifiant=a.identifiant, poids_en_pourcent=a.pourcent)
    src = pd.read_csv(a.source, parse_dates=["date"])
    t = ecrire_positions(src, a.sortie, fmt)
    print(controler(t, src, fmt))
