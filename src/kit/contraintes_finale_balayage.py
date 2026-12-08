"""Balayage du plafond sectoriel de 1 % à 20 % (Delta, 28/10). Règle : REGLE.md, section 4, écrite avant le calcul.

    from kit.contraintes_finale_balayage import balayage_plafond
    tableau, retenu = balayage_plafond()                      # grille 1..20, simule ce qui manque, écrit les résultats

    .venv/Scripts/python.exe -m kit.contraintes_finale_balayage
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contraintes_finale as CF
from . import contraintes_finale_resultats as CR
from . import rapport as RP

PERIODES = ("v1718", "v1920", "test")
VALIDATION = ("v1718", "v1920")


def nom(pct: float | None) -> str:
    return "controle" if pct is None else f"L{pct:g}"


def simuler_manquantes(grille, ouvriers: int = 6) -> None:
    """Simule les (période, plafond) absents du cache, en parallèle."""
    lignes = [nom(p) for p in grille]
    for per in PERIODES:
        manque = [n for n in lignes if not CF.chemin(per, n).exists()]
        if manque:
            CF.lancer([per], manque, ouvriers)


def mesures_ligne(pct: int | None, periode: str) -> dict:
    s = CR.charger(periode, nom(pct))
    d = CR.mesures(s)
    return {"IR_net": d["IR net (vs T-bill + 4 %)"], "Sharpe": d["Sharpe vs cash"], "VL_Md$": d["Valeur finale de 1 Md$ (Md$)"],
            "vol_%": d["Volatilité annualisée %"], "pire_baisse_%": d["Pire baisse %"],
            "beta_j": d["Bêta quotidien"], "secteur_max_%": d["Secteur net max (cibles) %"],
            "rotation_%": d["Rotation %/an"], "secteurs_min": d["Secteurs détenus min"]}


def ir_regroupe(pct: int | None, periodes) -> float:
    j = pd.concat([CR.charger(p, nom(pct))["jour"] for p in periodes])
    return float(RP.stats_serie(j["r_net"], j)["ir"])


def evaluer(pcts, ouvriers: int) -> pd.DataFrame:
    simuler_manquantes(pcts, ouvriers)
    rows = []
    for p in pcts:
        if not all(CF.chemin(per, nom(p)).exists() for per in PERIODES):
            # simulation refusée par le moteur (le plafond ne peut pas être tenu avec bêta et styles neutres) : ligne non faisable
            rows.append({"plafond_%": "aucun" if p is None else float(p), "IR_validation_2017-2020": np.nan,
                         "IR_test": np.nan, "respecte_les_contraintes": False})
            continue
        r = {"plafond_%": "aucun" if p is None else float(p), "IR_validation_2017-2020": ir_regroupe(p, VALIDATION)}
        ok = True
        for per in PERIODES:
            m = mesures_ligne(p, per)
            for k, v in m.items():
                r[f"{per}_{k}"] = v
            if per in VALIDATION:
                ok &= m["vol_%"] <= 12.0
            if p is not None:
                ok &= m["secteur_max_%"] <= p + 0.1
        r["IR_test"] = r["test_IR_net"]
        r["respecte_les_contraintes"] = bool(ok)
        rows.append(r)
    return pd.DataFrame(rows)


def meilleur(t: pd.DataFrame) -> pd.Series:
    f = t[(t["respecte_les_contraintes"]) & (t["plafond_%"] != "aucun")]
    return f.loc[f["IR_validation_2017-2020"].idxmax()]


def balayage_plafond(grille=None, ouvriers: int = 6, affiner: bool = True, ecrire: bool = True) -> tuple[pd.DataFrame, dict]:
    """Un plafond L par ligne (en % de la VL) : IR net sur la validation, sur chaque bloc et sur le test.

    1. Grille de 1 à 20 % par pas de 1 point (ou `grille`). 2. Si `affiner` : autour du meilleur, pas de 0,5 puis de 0,1 point.
    Retient le L de plus fort IR net sur la validation 2017-2020 parmi ceux qui respectent : secteur net ≤ L à chaque cible,
    volatilité ≤ 12 % sur chaque bloc. Le test est affiché, jamais utilisé pour choisir.
    """
    grille = list(range(1, 21)) if grille is None else list(grille)
    t = evaluer([None] + grille, ouvriers)
    if affiner:
        for pas in (0.5, 0.1):
            b = float(meilleur(t)["plafond_%"])
            voisins = [round(b + k * pas, 2) for k in range(-9 if pas == 0.1 else -1, 10 if pas == 0.1 else 2)]
            voisins = [v for v in voisins if 0.5 <= v <= 20.0 and v not in set(t["plafond_%"].tolist())]
            if voisins:
                t = pd.concat([t, evaluer(voisins, ouvriers)], ignore_index=True)
    t = t.sort_values("plafond_%", key=lambda c: pd.to_numeric(c, errors="coerce").fillna(99)).reset_index(drop=True)
    best = meilleur(t)

    def ligne(p):
        x = t[t["plafond_%"] == p]
        return x.iloc[0] if len(x) else None
    r10, r0 = ligne(10.0), ligne("aucun")
    retenu = {"plafond_%": float(best["plafond_%"]), "IR_validation": float(best["IR_validation_2017-2020"]),
              "IR_test_non_utilise": float(best["IR_test"]),
              "IR_test_10pct": float(r10["IR_test"]), "IR_validation_10pct": float(r10["IR_validation_2017-2020"]),
              "IR_test_f271": float(r0["IR_test"]), "IR_validation_f271": float(r0["IR_validation_2017-2020"]),
              "note": "maximum de la courbe de validation : une erreur type d'IR vaut environ 0,5, la position exacte du maximum n'est pas significative"}
    if ecrire:
        out = CF.SORTIE / "resultats"
        out.mkdir(parents=True, exist_ok=True)
        t.to_csv(out / "balayage_plafond.csv", index=False, float_format="%.4f")
        (out / "balayage_plafond_retenu.json").write_text(__import__("json").dumps(retenu, ensure_ascii=False, indent=1), encoding="utf-8")
    return t, retenu


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    t, r = balayage_plafond()
    cols = ["plafond_%", "IR_validation_2017-2020", "v1718_IR_net", "v1920_IR_net", "IR_test", "test_Sharpe", "test_VL_Md$",
            "test_vol_%", "test_pire_baisse_%", "test_secteur_max_%", "respecte_les_contraintes"]
    print(t[cols].round(3).to_string(index=False))
    print(r)
