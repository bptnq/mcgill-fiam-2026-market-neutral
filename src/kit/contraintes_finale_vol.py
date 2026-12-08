"""Cible de volatilité (contrainte 10), mesures et choix de la règle (Delta, 28/10). Règle : REGLE.md.

    .venv/Scripts/python.exe -m kit.contraintes_finale_vol valider       # validation seule, écrit choix.json
    .venv/Scripts/python.exe -m kit.contraintes_finale_vol test           # lecture unique du test, après choix.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import contraintes_finale as CF
from . import rapport as RP
from . import rythmes as RY
from . import skfolio_f132 as SK

SORTIE = CF.SORTIE
CIBLES = [None, 0.06, 0.08, 0.10, 0.12]
FENETRE, FENETRE_COURTE = 63, 126
VAL = ("v1718", "v1920")


def lire(periode: str, nom: str) -> dict:
    return RY.lire_pickle(CF.chemin(periode, nom))


def premieres_tranches(s: dict) -> list[pd.Timestamp]:
    return [pd.Timestamp(f["date"]) for f in s["formations"] if f.get("p0_tranche") == 1]


def superposer(s: dict, cible: float | None) -> tuple[pd.DataFrame, pd.Series]:
    """Série quotidienne avec k = min(1, cible / vol des 63 séances avant chaque formation), tenu jusqu'à la suivante."""
    j = s["jour"].copy()
    if cible is None:
        return j.assign(k=1.0, r_k=j["r_net"]), pd.Series(dtype=float)
    ex = j["r_net"] - j["rf"]
    rb = s["rebal"]
    cout_dollar = float(rb["cout_frac"].sum() / max(rb["rotation"].sum(), 1e-12))
    dates = j.index
    k = pd.Series(np.nan, index=dates)
    ks = {}
    for f in premieres_tranches(s):
        i = dates.get_loc(f)
        h = ex.iloc[max(0, i - FENETRE):i]
        if len(h) < FENETRE:
            h = ex.iloc[max(0, i - FENETRE_COURTE):i]
        sig = h.std() * np.sqrt(252) if len(h) >= 20 else np.nan
        ks[f] = 1.0 if not np.isfinite(sig) or sig <= 0 else min(1.0, cible / sig)
        k.loc[f] = ks[f]
    k = k.ffill().fillna(1.0)
    r = j["rf"] + k * (j["r_net"] - j["rf"])
    brut = j["brut"].shift(1).fillna(j["brut"])
    dk = k.diff().abs().fillna(0.0)
    r = r - dk * brut * cout_dollar
    return j.assign(k=k, r_k=r), pd.Series(ks)


def mesurer(j: pd.DataFrame, s: dict) -> dict:
    st = RP.stats_serie(j["r_k"], j)
    v252 = j["r_k"].rolling(252).std() * np.sqrt(252)
    v63 = j["r_k"].rolling(63).std() * np.sqrt(252)
    sect = s["secteurs_tranches"]
    jc = s["journal_cibles"]
    out = {"IR_net": st["ir"], "VL_finale_Md$": st["fin"], "rendement_%/an": 100 * st["tcac"], "vol_%": 100 * st["vol"],
           "vol_252j_max_%": 100 * float(v252.max()) if v252.notna().any() else np.nan,
           "vol_63j_max_%": 100 * float(v63.max()), "pire_baisse_%": 100 * st["mdd"], "sharpe_cash": st["sharpe"],
           "beta_quotidien": st["beta_j"], "beta_mensuel": st["beta_m"], "k_moyen": float(j["k"].mean()),
           "brut_moyen_%": 100 * float((j["brut"] * j["k"]).mean()),
           "brut_max_%": 100 * float((j["brut"] * j["k"]).max()),
           "secteur_max_tranches_%": 100 * float(sect["secteur_max"].max()) if len(sect) else np.nan,
           "secteur_max_cibles_%": 100 * float(jc["secteur_max_final"].max()) if len(jc) else np.nan,
           "secteur_max_moyen_%": 100 * float(jc["secteur_max_final"].mean()) if len(jc) else np.nan}
    return out


def secteurs_detenus(s: dict, periode: str) -> int:
    """Minimum, sur les exécutions, du nombre de secteurs GICS tenus (longs et shorts), recalculé depuis la cible."""
    jc = s["journal_cibles"]
    return int(jc["secteurs_detenus"].min()) if "secteurs_detenus" in jc else -1


def table(periodes, lignes) -> pd.DataFrame:
    rows = []
    for nom in lignes:
        for c in CIBLES:
            parts, js = [], []
            for p in periodes:
                s = lire(p, nom)
                j, _ = superposer(s, c)
                d = mesurer(j, s)
                parts.append((p, d))
                js.append((j, s))
            row = {"ligne": nom, "cible_vol_%": "aucune" if c is None else int(100 * c)}
            for p, d in parts:
                for kk in ("IR_net", "vol_%", "vol_252j_max_%", "secteur_max_tranches_%", "secteur_max_cibles_%",
                           "secteur_max_moyen_%", "brut_max_%", "k_moyen", "pire_baisse_%", "VL_finale_Md$",
                           "beta_quotidien"):
                    row[f"{p}_{kk}"] = d[kk]
            if len(periodes) == 2:
                jj = pd.concat([js[0][0], js[1][0]])
                row["2017-2020_IR_net"] = RP.stats_serie(jj["r_k"], jj)["ir"]
            rows.append(row)
    return pd.DataFrame(rows)


def faisable(r: pd.Series, nom: str) -> bool:
    L = CF.LIGNES[nom]
    ok = True
    for p in VAL:
        ok &= r[f"{p}_vol_%"] <= 12.0
        v = r[f"{p}_vol_252j_max_%"]
        ok &= (not np.isfinite(v)) or v <= 14.0
        if np.isfinite(L):
            ok &= r[f"{p}_secteur_max_tranches_%"] <= 100 * L + 0.1
            ok &= r[f"{p}_secteur_max_cibles_%"] <= 100 * L + 0.1
    return bool(ok)


def choisir(t: pd.DataFrame) -> dict:
    t = t[t["ligne"] != "controle"].copy()
    t["faisable"] = [faisable(r, r["ligne"]) for _, r in t.iterrows()]
    f = t[t["faisable"]]
    if f.empty:
        return {"ligne": None, "note": "aucun couple faisable"}
    best = f["2017-2020_IR_net"].max()
    proches = f[f["2017-2020_IR_net"] >= best - 0.05].copy()
    proches["L"] = proches["ligne"].map(CF.LIGNES)
    proches["c"] = proches["cible_vol_%"].map(lambda x: 99 if x == "aucune" else x)
    ch = proches.sort_values(["L", "c"]).iloc[0]
    return {"ligne": ch["ligne"], "cible_vol_%": ch["cible_vol_%"], "IR_2017_2020": float(ch["2017-2020_IR_net"]),
            "meilleur_IR": float(best), "horodatage": datetime.now().isoformat(timespec="seconds")}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["valider", "test"])
    x = a.parse_args()
    pd.set_option("display.width", 250)
    if x.etape == "valider":
        t = table(VAL, list(CF.LIGNES))
        t.to_csv(SORTIE / "validation.csv", index=False, float_format="%.4f")
        ch = choisir(t)
        (SORTIE / "choix.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")
        print(t.round(3).to_string())
        print(json.dumps(ch, ensure_ascii=False))
    else:
        if not (SORTIE / "choix.json").exists():
            raise SystemExit("choix.json absent : la validation d'abord")
        t = table(("test",), list(CF.LIGNES))
        t.to_csv(SORTIE / "test.csv", index=False, float_format="%.4f")
        print(t.round(3).to_string())
