"""Fichier de positions à rendre au gel (section 11 : « date, identifier, weight » à chaque date de rééquilibrage).

    PYTHONPATH=src uv run python -m kit.positions_finales                       # f-271, format de config.py
    PYTHONPATH=src uv run python -m kit.positions_finales --identifiant ticker --pourcent
    PYTHONPATH=src uv run python -m kit.positions_finales --dates-de sorties/rendu_f271/arcana_upload_f271.csv

La source est `positions_brutes.csv` (date, permno, poids), écrite par `kit.pipeline --modele f-271` : le livre tenu
après chaque tranche exécutée, en fraction de la valeur liquidative. Le format exact de la remise sera donné avec les
consignes Arcana : tout ce qui peut changer passe par `config.FormatPositions`, modifiable ici en ligne de commande sans
toucher à `config.py`. Le fichier écrit est relu puis contrôlé : colonnes, dates, doublons, contraintes du mandat à
chaque date, et égalité avec la source. Aucun rendement n'est lu.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K
from . import positions as PO

DOSSIER = C.SORTIES / "rendu_f271"
SOURCE = DOSSIER / "positions_brutes.csv"
SORTIE = DOSSIER / "positions_finales.csv"


class FichierInvalide(ValueError):
    """Le fichier de positions ne respecte pas le format ou le mandat."""


def lire_source(chemin) -> pd.DataFrame:
    """Positions du moteur : date, permno, poids (fraction de la VL, shorts négatifs)."""
    src = pd.read_csv(chemin, parse_dates=["date"])
    manque = {"date", "permno", "poids"} - set(src.columns)
    if manque:
        raise FichierInvalide(f"colonnes absentes de la source : {sorted(manque)}")
    return src[src["poids"] != 0].reset_index(drop=True)


def dates_de(chemin) -> pd.DatetimeIndex:
    """Dates de rééquilibrage à garder, lues dans la première colonne de date d'un autre fichier."""
    t = pd.read_csv(chemin)
    col = next((c for c in t.columns if c.lower() == "date"), None)
    if col is None:
        raise FichierInvalide(f"aucune colonne date dans {chemin}")
    return pd.DatetimeIndex(pd.to_datetime(t[col]).unique()).sort_values()


def filtrer_dates(src: pd.DataFrame, garder: pd.DatetimeIndex | None) -> pd.DataFrame:
    """Garde seulement les dates demandées, et refuse une date demandée absente de la source."""
    if garder is None:
        return src
    absentes = set(garder) - set(src["date"])
    if absentes:
        raise FichierInvalide(f"{len(absentes)} dates demandées absentes de la source, dont {min(absentes):%Y-%m-%d}")
    return src[src["date"].isin(garder)].reset_index(drop=True)


def verifier_fichier(chemin, fmt: C.FormatPositions, dates_attendues, m=C.MANDAT) -> dict:
    """Relit le fichier écrit et contrôle format, dates et mandat à chaque date. Lève FichierInvalide."""
    d, i, w = fmt.noms_colonnes
    t = PO.relire_positions(chemin, fmt)
    attendu = [d, i, w, *fmt.colonnes_en_plus]
    if list(t.columns) != attendu:
        raise FichierInvalide(f"colonnes {list(t.columns)} au lieu de {attendu}")
    if t[[d, i, w]].isna().any().any():
        raise FichierInvalide("valeur manquante dans date, identifiant ou poids")
    try:
        dates = pd.to_datetime(t[d], format=fmt.format_date)
    except ValueError as e:
        raise FichierInvalide(f"date hors du format {fmt.format_date} : {e}") from e
    if dates.min() < pd.Timestamp(C.DEBUT_OOS) or dates.max() > pd.Timestamp(C.FIN_OOS):
        raise FichierInvalide(f"dates hors de la période de test : {dates.min():%Y-%m-%d} à {dates.max():%Y-%m-%d}")
    if not dates.is_monotonic_increasing:
        raise FichierInvalide("dates non triées")
    if t.duplicated([d, i]).any():
        raise FichierInvalide(f"{int(t.duplicated([d, i]).sum())} identifiants en double à une même date")
    vues = pd.DatetimeIndex(dates.unique())
    if not vues.equals(pd.DatetimeIndex(sorted(set(dates_attendues)))):
        raise FichierInvalide(f"{len(vues)} dates dans le fichier, {len(set(dates_attendues))} attendues")
    poids = t[w].to_numpy(dtype=float) / (100.0 if fmt.poids_en_pourcent else 1.0)
    if not np.isfinite(poids).all() or (poids == 0).any():
        raise FichierInvalide("poids nul ou non fini")
    par_date = []
    for quand, idx in pd.Series(np.arange(len(t))).groupby(dates.to_numpy()):
        wq = poids[idx.to_numpy()]
        try:
            # le plancher des shorts se contrôle dans le moteur, à la capitalisation du jour de formation
            par_date.append(K.verifier_livre(wq, np.full(len(wq), np.inf), quand, m))
        except K.Violation as e:
            raise FichierInvalide(str(e)) from e
    r = pd.DataFrame(par_date)
    return {"lignes": len(t), "dates": len(vues), "premiere_date": f"{vues.min():%Y-%m-%d}",
            "derniere_date": f"{vues.max():%Y-%m-%d}", "titres_min": int(r["n"].min()), "titres_max": int(r["n"].max()),
            "brut_max": float(r["brut"].max()), "net_min": float(r["net"].min()), "net_max": float(r["net"].max()),
            "poids_max": float(r["wmax"].max())}


def produire(source, sortie, fmt: C.FormatPositions = C.FORMAT_POSITIONS, garder=None, ids=None) -> dict:
    """Écrit le fichier au format demandé, le relit, le contrôle et écrit le rapport à côté."""
    src = filtrer_dates(lire_source(source), garder)
    t = PO.ecrire_positions(src, sortie, fmt, ids)
    rapport = {"source": str(source), "sortie": str(sortie), "format": {
        "colonnes": list(fmt.noms_colonnes) + list(fmt.colonnes_en_plus), "identifiant": fmt.identifiant,
        "repli": fmt.repli_identifiant, "format_date": fmt.format_date, "poids_en_pourcent": fmt.poids_en_pourcent,
        "decimales": fmt.decimales, "separateur": fmt.separateur}}
    rapport["egalite_avec_la_source"] = PO.controler(t, src, fmt)
    rapport["controles"] = verifier_fichier(sortie, fmt, src["date"], C.MANDAT)
    Path(sortie).with_suffix(".controles.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=1) + "\n")
    return rapport


def format_depuis(a: argparse.Namespace) -> C.FormatPositions:
    """Format de config.py, avec les changements donnés en ligne de commande."""
    fmt = C.FORMAT_POSITIONS
    changes = {"identifiant": a.identifiant, "poids_en_pourcent": a.pourcent or fmt.poids_en_pourcent,
               "format_date": a.format_date, "separateur": a.separateur}
    if a.colonnes:
        changes["noms_colonnes"] = tuple(a.colonnes.split(","))
    if a.en_plus is not None:
        changes["colonnes_en_plus"] = tuple(c for c in a.en_plus.split(",") if c)
    return replace(fmt, **{k: v for k, v in changes.items() if v is not None})


def main() -> None:
    """Ligne de commande."""
    ap = argparse.ArgumentParser(description="Fichier de positions final, écrit puis contrôlé")
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--sortie", default=SORTIE)
    ap.add_argument("--identifiant", choices=PO.IDENTIFIANTS)
    ap.add_argument("--pourcent", action="store_true", help="poids en pourcentage (0,63) au lieu de fraction")
    ap.add_argument("--colonnes", help="noms des trois colonnes, ex. date,ticker,weight")
    ap.add_argument("--en-plus", help="colonnes ajoutées après les trois, ex. ticker,company_name")
    ap.add_argument("--format-date", help="ex. %%Y-%%m-%%d ou %%m/%%d/%%Y")
    ap.add_argument("--separateur")
    ap.add_argument("--dates-de", help="ne garder que les dates de ce fichier (ex. fins de cycle mensuelles)")
    a = ap.parse_args()
    garder = dates_de(a.dates_de) if a.dates_de else None
    rapport = produire(a.source, a.sortie, format_depuis(a), garder)
    print(json.dumps(rapport, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
