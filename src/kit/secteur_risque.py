"""Section 2 bis du TODO : la retenue, + neutralité secteur, + taille au risque, + les deux.

On lance d'abord la validation 2019-2020, on choisit avec la règle écrite dans
JOURNAL.md, puis seulement le test. Sorties dans sorties/neutralite_secteur/.

    PYTHONPATH=src uv run python -m kit.secteur_risque validation
    PYTHONPATH=src uv run python -m kit.secteur_risque test
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import rapport as RP

SORTIE = C.SORTIES / "neutralite_secteur"
VARIANTES = {
    "retenue": {},
    "secteur": {"neutre_secteur": True},
    "taille_risque": {"taille_risque": True},
    "secteur_et_taille_risque": {"neutre_secteur": True, "taille_risque": True},
}


def params_retenue() -> C.ParamsPortefeuille:
    """La configuration retenue (sorties/retenue.json), indépendante des défauts de config.py."""
    r = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    n_long, n_short = n_longs_shorts(r)
    return replace(C.ParamsPortefeuille(), neutralite=r["neutralite"], n_long=n_long,
                   n_short=n_short, tampon=r["tampon"], max_jours_adv=r["max_jours_adv"],
                   taille_risque=bool(r.get("taille_risque", False)),
                   neutre_secteur=bool(r.get("neutre_secteur", False)),
                   bande=str(r.get("bande", "")), bande_valeur=float(r.get("bande_valeur", 0.0)))


def n_longs_shorts(r: dict) -> tuple[int, int]:
    """(longs, shorts) de retenue.json ; l'ancien format n'avait qu'un n_par_jambe."""
    return int(r.get("n_long", r.get("n_par_jambe"))), int(r.get("n_short", r.get("n_par_jambe")))


def mesurer(prep: dict, pp: C.ParamsPortefeuille, fin: str, nom: str) -> dict:
    """Une ligne du tableau : IR, bêtas, volatilité, pire baisse, rotation 9.3, coûts."""
    r = B.simuler(prep, pp, C.ParamsCouts(), nom=nom, fin=fin)
    j, rb = r["jour"], r["rebal"].iloc[1:]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    return {"variante": nom, "IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
            "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
            "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
            "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
            "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
            "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
            "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
            "lignes_min": int(j["n"].min())}


def lancer(periode: str) -> pd.DataFrame:
    """Les quatre variantes sur une période : 'validation' (2019-2020) ou 'test' (01/2021-08/2026)."""
    pp0 = params_retenue()
    if periode == "validation":
        prep = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp0.signal,
                          debut="2019-01-01")
        fin = "2020-12-31"
    else:
        prep = B.preparer(pd.read_parquet(C.SORTIES / "predictions.parquet"), pp0.signal)
        fin = C.FIN_OOS
    lignes = []
    for nom, opts in VARIANTES.items():
        lignes.append(mesurer(prep, replace(pp0, **opts), fin, nom))
        print(pd.DataFrame(lignes[-1:]).round(3).to_string(index=False), flush=True)
    t = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE / f"{periode}.csv", index=False, float_format="%.4f")
    return t


def choisir(v: pd.DataFrame, borne_beta: float = 0.10, marge_ir: float = 0.10) -> str:
    """Règle écrite dans JOURNAL.md avant le test (voir ce fichier)."""
    ok = v[(v["beta_quotidien"].abs() <= borne_beta) & (v["beta_mensuel"].abs() <= borne_beta)
           & (v["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)]
    ref = v.set_index("variante").loc["retenue", "IR_net"]
    if ok.empty:
        return "retenue"
    meilleur = ok.loc[ok["IR_net"].idxmax()]
    if meilleur["variante"] != "retenue" and meilleur["IR_net"] < ref + marge_ir and "retenue" in ok["variante"].values:
        return "retenue"
    return str(meilleur["variante"])


if __name__ == "__main__":
    periode = sys.argv[1] if len(sys.argv) > 1 else "validation"
    t = lancer(periode)
    if periode == "validation":
        choix = choisir(t)
        (SORTIE / "choix.json").write_text(json.dumps({"variante": choix}, ensure_ascii=False), encoding="utf-8")
        print("choix sur la validation :", choix)
