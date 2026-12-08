"""Résultats complets de f-271-SB (plafond secteur 10 % + bêta ex ante visé +0,04) face à f-271 et au plafond 10 % seul.

    .venv/Scripts/python.exe -m kit.beta_vise_resultats      # écrit sorties/beta_vise_delta/resultats/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import beta_vise as BV
from . import config as C
from . import contraintes_finale as CF
from . import contraintes_finale_resultats as CR
from . import rapport as RP
from . import rythmes as RY

OUT = BV.SORTIE / "resultats"
B = 0.04
MODELES = {"f-271 (hier)": ("cf", "controle"), "f-271 + plafond 10 % (ce matin)": ("cf", "L10"),
           "f-271-SB : plafond 10 % + bêta visé +0,04": ("bv", B)}
PERIODES = {"test 2021-01 à 2026-08": "test", "validation 2017-2018": "v1718", "validation 2019-2020": "v1920"}


def charger(src, cle, periode):
    return RY.lire_pickle(CF.chemin(periode, cle) if src == "cf" else BV.chemin(periode, cle))


def mesures(s: dict) -> dict:
    j, rb, f = s["jour"], s["rebal"], pd.DataFrame(s["formations"])
    st, sb = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    rg = BV.regression(j)
    r = j["r_net"]
    ans = len(j) / 252
    ex, x = r - j["rf"], j["spx"] - j["rf"]
    alpha = 252 * float(ex.mean() - rg["beta_j"] * x.mean())
    rb252 = [np.polyfit(x.values[i - 252:i], ex.values[i - 252:i], 1)[0] for i in range(252, len(j), 5)]
    jc = s["journal_cibles"]
    mens = (1 + r).resample("ME").prod() - 1
    return {"IR net (vs T-bill + 4 %)": st["ir"], "IR avant coûts": sb["ir"], "Sharpe vs cash": st["sharpe"],
            "Valeur finale de 1 Md$ (Md$)": st["fin"], "Rendement annualisé %": 100 * st["tcac"],
            "Alpha annualisé vs S&P 500 %": 100 * alpha, "Tracking error vs référence %": 100 * st["te"],
            "Volatilité annualisée %": 100 * st["vol"],
            "Vol glissante 63 j max %": 100 * float((r.rolling(63).std() * np.sqrt(252)).max()),
            "Pire baisse %": 100 * st["mdd"], "Pire mois %": 100 * st["pire_mois"], "Pire jour %": 100 * st["pire_jour"],
            "Mois positifs %": 100 * float((mens > 0).mean()),
            "Bêta quotidien": rg["beta_j"], "Erreur type bêta quotidien": rg["se_j"],
            "Bêta mensuel": rg["beta_m"], "Erreur type bêta mensuel": rg["se_m"],
            "Bêta glissant 252 j min": float(min(rb252)), "Bêta glissant 252 j max": float(max(rb252)),
            "Rotation %/an": 100 * rb["rotation"].sum() / ans, "Coûts de trading %VL/an": 100 * rb["cout_frac"].sum() / ans,
            "Coût d'emprunt %VL/an": 100 * j["emprunt"].sum() / ans,
            "Positions min": int(f["n"].min()), "Positions max": int(f["n"].max()),
            "Brut max %": 100 * f["brut"].max(), "Net max abs %": 100 * f["net"].abs().max(),
            "Poids max d'un nom %": 100 * f["wmax"].max(),
            "Capitalisation min d'un short (M$)": float(f["me_min_short"].min()),
            "Secteur net max %": 100 * jc["secteur_max_final"].max(),
            "Secteur net max moyen %": 100 * jc["secteur_max_final"].mean(),
            "Secteurs détenus min": int(jc["secteurs_detenus"].min())}


REGLES = [("Positions entre 200 et 500", lambda d: 200 <= d["Positions min"] and d["Positions max"] <= 500,
           lambda d: f"{d['Positions min']}-{d['Positions max']}"),
          ("Brut ≤ 200 %", lambda d: d["Brut max %"] <= 200.0001, lambda d: f"{d['Brut max %']:.1f} %"),
          ("Net entre -50 % et +50 %", lambda d: d["Net max abs %"] <= 50, lambda d: f"{d['Net max abs %']:.1f} %"),
          ("Un nom ≤ 5 %", lambda d: d["Poids max d'un nom %"] <= 5.0001, lambda d: f"{d['Poids max d\'un nom %']:.2f} %"),
          ("Shorts ≥ 500 M$ de capitalisation", lambda d: d["Capitalisation min d'un short (M$)"] >= 500,
           lambda d: f"{d['Capitalisation min d\'un short (M$)']:.0f} M$"),
          ("≥ 5 secteurs GICS (règle 8)", lambda d: d["Secteurs détenus min"] >= 5, lambda d: str(d["Secteurs détenus min"])),
          ("Secteur net ≤ 20 % (règle 9)", lambda d: d["Secteur net max %"] <= 20.0, lambda d: f"{d['Secteur net max %']:.2f} %"),
          ("Volatilité ≤ 12-14 % (règle 10)", lambda d: d["Volatilité annualisée %"] <= 12, lambda d: f"{d['Volatilité annualisée %']:.2f} %"),
          ("Bêta réalisé dans ]-0,1 ; +0,1[ (critère interne)",
           lambda d: abs(d["Bêta quotidien"]) < 0.1 and abs(d["Bêta mensuel"]) < 0.1,
           lambda d: f"{d['Bêta quotidien']:+.3f} / {d['Bêta mensuel']:+.3f}")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ann = [], []
    for pl, p in PERIODES.items():
        for ml, (src, cle) in MODELES.items():
            s = charger(src, cle, p)
            d = mesures(s)
            rows.append({"période": pl, "modèle": ml, **d})
            r = s["jour"]["r_net"]
            for y, v in ((1 + r).groupby(r.index.year).prod() - 1).items():
                ann.append({"période": pl, "modèle": ml, "année": y, "rendement net %": 100 * v})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "mesures.csv", index=False, float_format="%.4f")
    pd.DataFrame(ann).to_csv(OUT / "annuel.csv", index=False, float_format="%.4f")
    regles = []
    for pl in PERIODES:
        for ml in MODELES:
            d = m[(m["période"] == pl) & (m["modèle"] == ml)].iloc[0].to_dict()
            for nom, ok, val in REGLES:
                regles.append({"période": pl, "modèle": ml, "règle": nom, "valeur": val(d), "respectée": bool(ok(d))})
    rg = pd.DataFrame(regles)
    rg.to_csv(OUT / "regles.csv", index=False)
    noms = list(MODELES)
    L = ["# f-271-SB : plafond sectoriel 10 % et bêta ex ante visé +0,04", "",
         "Delta, 28/10/2026. Règle avant calcul : `../REGLE.md`. Code : `src/kit/beta_vise.py`. Comparaison avec f-271 (hier) "
         "et f-271 + plafond 10 % (ce matin, branche contraintes-finale-delta).", ""]
    for pl in PERIODES:
        sub = m[m["période"] == pl].set_index("modèle")
        L += [f"## {pl}", "", "| | " + " | ".join(noms) + " |", "|---|" + "---:|" * len(noms)]
        for c in [c for c in sub.columns if c != "période"]:
            L.append(f"| {c} | " + " | ".join(f"{sub.loc[n, c]:.3f}" if isinstance(sub.loc[n, c], float) else str(sub.loc[n, c])
                                              for n in noms) + " |")
        L.append("")
    a = pd.DataFrame(ann)
    a = a[a["période"].str.startswith("test")].pivot(index="année", columns="modèle", values="rendement net %")
    L += ["## Rendement net par année (test)", "", "| année | " + " | ".join(noms) + " |", "|---|" + "---:|" * len(noms)]
    L += [f"| {y} | " + " | ".join(f"{r_[n]:.2f} %" for n in noms) + " |" for y, r_ in a.iterrows()]
    L += ["", "## Règles (toutes les périodes)", "", "| période | modèle | règle | valeur | respectée |", "|---|---|---|---:|:---:|"]
    L += [f"| {r_['période']} | {r_['modèle']} | {r_['règle']} | {r_['valeur']} | {'oui' if r_['respectée'] else '**NON**'} |"
          for _, r_ in rg.iterrows()]
    (OUT / "resultats.md").write_text("\n".join(L), encoding="utf-8")
    print(m[m["période"].str.startswith("test")].set_index("modèle").T.to_string())
    print(rg[~rg["respectée"]].to_string())


if __name__ == "__main__":
    main()
