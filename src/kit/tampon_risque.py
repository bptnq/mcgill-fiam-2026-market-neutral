"""Tampon propre à la taille au risque (TODO, dernière case de la section 2 bis).

Le tampon de 2,5 a été réglé pour des poids égaux. Ici, chaque variante avec
taille au risque reçoit le sien par la règle de la retenue : le plus étroit de
TAMPONS dont la rotation 9.3 de validation 2019-2020 passe sous
config.ROTATION_MAX_ANNUELLE. Puis la règle de choix du 23/10 (JOURNAL.md), puis
seulement le test, lu une fois. Chaque simulation est écrite dès qu'elle finit :
une reprise saute ce qui est fait.

    PYTHONPATH=src uv run python -m kit.tampon_risque validation
    PYTHONPATH=src uv run python -m kit.tampon_risque test

Les options secteur_neutre_en="beta" et vol_risque (fenêtres de volatilité
plus longues, ajoutées par ajouter_vols) existent dans portefeuille.cibles mais
ne font pas partie de cette règle.
"""
from __future__ import annotations

import json
import sys
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from .balayage import batterie_trop_basse
from .secteur_risque import mesurer, params_retenue

SORTIE = C.SORTIES / "tampon_risque"
TAMPONS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)   # grille de la retenue, prolongée à 5 et 6
VARIANTES = {
    "taille_risque": {"taille_risque": True},
    "secteur_et_taille_risque": {"neutre_secteur": True, "taille_risque": True},
}
FENETRES = (63, 126, 252)                 # en séances, pour vol_risque ; hors de la règle
CLES = ["variante", "tampon"]


def vols_quotidiennes(R: np.ndarray, fin: int, fenetre: int, minimum: int, borne: float = 0.30) -> np.ndarray:
    """Écart type des rendements quotidiens sur les `fenetre` séances jusqu'à `fin` incluse, écrêtés à ±borne.

    L'écrêtage écarte les rendements aberrants du fichier quotidien (JOURNAL, 23/10). Moins de `minimum` séances : NaN.
    """
    r = np.clip(R[max(0, fin - fenetre + 1):fin + 1].astype(np.float64), -borne, borne)
    n = (~np.isnan(r)).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # colonnes vides : NaN, traitées juste après
        v = np.nanstd(r, axis=0)
    v[n < minimum] = np.nan
    return v


def ajouter_vols(prep: dict) -> None:
    """Ajoute vol_63, vol_126, vol_252 à chaque formation ; un titre trop jeune garde rvol_21d."""
    for f, ctx in prep["formations"].items():
        for n in FENETRES:
            v = vols_quotidiennes(prep["R"], f, n, n // 2)
            ctx[f"vol_{n}"] = np.where(np.isnan(v), ctx["vol"], v)


def params(variante: str, tampon: float) -> C.ParamsPortefeuille:
    """La retenue, plus les options de la variante et le tampon."""
    return replace(params_retenue(), tampon=tampon, **VARIANTES.get(variante, {}))


def charger(chemin) -> pd.DataFrame:
    """Résultats déjà écrits, ou une table vide."""
    return pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=CLES)


def mesurer_et_ecrire(prep, variante, tampon, fin, chemin) -> dict:
    """Une simulation, ajoutée aussitôt au CSV ; sautée si elle y est déjà."""
    t = charger(chemin)
    deja = t[(t["variante"] == variante) & (t["tampon"] == tampon)]
    if len(deja):
        return deja.iloc[0].to_dict()
    if batterie_trop_basse():
        print("batterie basse en décharge : arrêt, reprise possible", flush=True)
        sys.exit(3)
    try:
        ligne = {**mesurer(prep, params(variante, tampon), fin, variante), "tampon": tampon, "note": ""}
    except K.Violation as e:                           # refus du mandat : noté, pas contourné
        ligne = {"variante": variante, "tampon": tampon, "note": f"refusé par les contrôles : {e}"}
    t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.4f")
    tmp.replace(chemin)
    print(pd.DataFrame([ligne]).reindex(columns=CLES + ["IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                       "note"]).round(3).to_string(index=False, header=False), flush=True)
    return ligne


def tampon_regle(grille: pd.DataFrame, variante: str) -> float | None:
    """Le plus étroit des tampons calculés dont la rotation 9.3 passe sous le seuil ; None si aucun."""
    g = grille[(grille["variante"] == variante) & (grille["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)]
    return float(g["tampon"].min()) if len(g) else None


def choisir(grille: pd.DataFrame, borne_beta: float = 0.10, marge_ir: float = 0.10) -> dict:
    """Règle du 23/10 (JOURNAL.md), chaque variante prise à son tampon réglé ; la retenue reste par défaut."""
    ret = grille[grille["variante"] == "retenue"].iloc[0]
    choix = {"variante": "retenue", "tampon": float(ret["tampon"]), "IR_net_retenue": float(ret["IR_net"]),
             "variantes": {}}
    meilleur = None
    for v in VARIANTES:
        x = tampon_regle(grille, v)
        d = {"tampon": x, "passe": False}
        if x is not None:
            r = grille[(grille["variante"] == v) & (grille["tampon"] == x)].iloc[0]
            d.update(IR_net=float(r["IR_net"]), beta_quotidien=float(r["beta_quotidien"]),
                     beta_mensuel=float(r["beta_mensuel"]), rotation=float(r["rotation_9.3_%/an"]))
            d["passe"] = abs(d["beta_quotidien"]) <= borne_beta and abs(d["beta_mensuel"]) <= borne_beta
            if d["passe"] and (meilleur is None or d["IR_net"] > choix["variantes"][meilleur]["IR_net"]):
                meilleur = v
        choix["variantes"][v] = d
    if meilleur is not None and choix["variantes"][meilleur]["IR_net"] >= choix["IR_net_retenue"] + marge_ir:
        choix.update(variante=meilleur, tampon=choix["variantes"][meilleur]["tampon"])
    return choix


def preparer(periode: str) -> tuple[dict, str]:
    """Préparation de la période : 'validation' (2019-2020) ou 'test' (01/2021-08/2026)."""
    pp0 = params_retenue()
    if periode == "validation":
        return B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp0.signal,
                          debut="2019-01-01"), "2020-12-31"
    return B.preparer(pd.read_parquet(C.SORTIES / "predictions.parquet"), pp0.signal), C.FIN_OOS


def validation() -> dict:
    """La retenue, toute la grille de tampons de chaque variante, puis le choix écrit dans choix.json."""
    prep, fin = preparer("validation")
    chemin = SORTIE / "validation.csv"
    mesurer_et_ecrire(prep, "retenue", params_retenue().tampon, fin, chemin)
    for v in VARIANTES:
        for x in TAMPONS:
            mesurer_et_ecrire(prep, v, x, fin, chemin)
    choix = choisir(charger(chemin))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def test() -> None:
    """Le test, lu une fois : la retenue et chaque variante à son tampon de validation."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    chemin = SORTIE / "test.csv"
    prep, fin = preparer("test")
    mesurer_et_ecrire(prep, "retenue", params_retenue().tampon, fin, chemin)
    for v, d in choix["variantes"].items():
        if d["tampon"] is not None:
            mesurer_et_ecrire(prep, v, d["tampon"], fin, chemin)


if __name__ == "__main__":
    {"validation": validation, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "validation"]()
