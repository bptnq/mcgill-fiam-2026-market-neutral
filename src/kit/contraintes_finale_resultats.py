"""Résultats complets : f-271 (modèle d'avant) contre f-271 + plafond sectoriel 10 % (Delta, 28/10).

    .venv/Scripts/python.exe -m kit.contraintes_finale_resultats
Écrit sorties/contraintes_finale_delta/resultats/ : mesures.csv, annuel.csv, volatilite_annuelle.csv, secteurs_resume.csv,
secteurs_serie_<ligne>.csv, contraintes.csv, comparaison.md. Lecture seule des séries déjà calculées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import contraintes_finale as CF
from . import rapport as RP
from . import rythmes as RY

OUT = CF.SORTIE / "resultats"
MODELES = {"f-271 (avant)": "controle", "f-271 + plafond secteur 10 %": "L10"}
PERIODES = {"test 2021-01 à 2026-08": "test", "validation 2017-2018": "v1718", "validation 2019-2020": "v1920"}
NOMS = {10: "Energy", 15: "Materials", 20: "Industrials", 25: "Consumer Discretionary", 30: "Consumer Staples",
        35: "Health Care", 40: "Financials", 45: "Information Technology", 50: "Communication Services",
        55: "Utilities", 60: "Real Estate"}


def charger(periode: str, nom: str) -> dict:
    return RY.lire_pickle(CF.chemin(periode, nom))


def mesures(s: dict) -> dict:
    j, rb = s["jour"], s["rebal"]
    st = RP.stats_serie(j["r_net"], j)
    sb = RP.stats_serie(j["r_brut"], j)
    r = j["r_net"]
    ans = len(j) / 252
    v63 = (r.rolling(63).std() * np.sqrt(252)).max()
    v252 = (r.rolling(252).std() * np.sqrt(252)).max()
    f = pd.DataFrame(s["formations"])
    jc = s["journal_cibles"]
    return {"IR net (vs T-bill + 4 %)": st["ir"], "IR avant coûts": sb["ir"], "Sharpe vs cash": st["sharpe"],
            "Valeur finale de 1 Md$ (Md$)": st["fin"], "Rendement annualisé %": 100 * st["tcac"],
            "Volatilité annualisée %": 100 * st["vol"], "Vol glissante 63 j max %": 100 * v63,
            "Vol glissante 252 j max %": 100 * v252 if np.isfinite(v252) else np.nan,
            "Pire baisse %": 100 * st["mdd"], "Pire mois %": 100 * st["pire_mois"], "Bêta quotidien": st["beta_j"],
            "Bêta mensuel": st["beta_m"], "Rotation %/an": 100 * rb["rotation"].sum() / ans,
            "Coûts de trading %VL/an": 100 * rb["cout_frac"].sum() / ans,
            "Positions min": int(f["n"].min()), "Positions max": int(f["n"].max()),
            "Brut max %": 100 * f["brut"].max(), "Net max abs %": 100 * f["net"].abs().max(),
            "Poids max d'un nom %": 100 * f["wmax"].max(),
            "Secteur net max (cibles) %": 100 * jc["secteur_max_final"].max(),
            "Secteur net max moyen %": 100 * jc["secteur_max_final"].mean(),
            "Secteurs détenus min": int(jc["secteurs_detenus"].min())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lignes, annuel, vol_an = [], [], []
    for pl, p in PERIODES.items():
        for ml, nom in MODELES.items():
            s = charger(p, nom)
            d = mesures(s)
            lignes.append({"période": pl, "modèle": ml, **d})
            r = s["jour"]["r_net"]
            a = (1 + r).groupby(r.index.year).prod() - 1
            v = r.groupby(r.index.year).std() * np.sqrt(252)
            for y in a.index:
                annuel.append({"période": pl, "modèle": ml, "année": y, "rendement net %": 100 * a[y],
                               "volatilité %": 100 * v[y]})
    m = pd.DataFrame(lignes)
    m.to_csv(OUT / "mesures.csv", index=False, float_format="%.4f")
    pd.DataFrame(annuel).to_csv(OUT / "annuel.csv", index=False, float_format="%.4f")

    # secteurs : résumé et série (test)
    res = []
    for ml, nom in MODELES.items():
        jc = charger("test", nom)["journal_cibles"].copy()
        gs = sorted({int(c[2:]) for c in jc.columns if c.startswith("L_")})
        ser = pd.DataFrame({"date": jc["date"]})
        for g in gs:
            if g not in NOMS:
                continue
            ser[f"{NOMS[g]} long %"] = 100 * jc[f"L_{g}"]
            ser[f"{NOMS[g]} short %"] = 100 * jc[f"S_{g}"]
            ser[f"{NOMS[g]} net %"] = 100 * (jc[f"L_{g}"] - jc[f"S_{g}"])
            net = 100 * (jc[f"L_{g}"] - jc[f"S_{g}"])
            res.append({"modèle": ml, "secteur": NOMS[g], "long moyen %": 100 * jc[f"L_{g}"].mean(),
                        "short moyen %": 100 * jc[f"S_{g}"].mean(), "net moyen %": net.mean(),
                        "|net| max %": net.abs().max()})
        ser["secteurs détenus"] = jc["secteurs_detenus"].values
        ser.to_csv(OUT / f"secteurs_serie_{nom}.csv", index=False, float_format="%.4f")
    sr = pd.DataFrame(res)
    sr.to_csv(OUT / "secteurs_resume.csv", index=False, float_format="%.3f")

    # contraintes de la Part 2, test
    t = m[m["période"].str.startswith("test")].set_index("modèle")
    rows = []
    for ml in MODELES:
        x = t.loc[ml]
        rows.append({"modèle": ml,
                     "positions 200-500": f"{int(x['Positions min'])}-{int(x['Positions max'])}",
                     "brut ≤ 200 %": f"{x['Brut max %']:.1f}", "net entre -50 et +50 %": f"{x['Net max abs %']:.1f}",
                     "poids max ≤ 5 %": f"{x['Poids max d\'un nom %']:.2f}",
                     "≥ 5 secteurs": int(x["Secteurs détenus min"]),
                     "secteur net ≤ 20 % (max)": f"{x['Secteur net max (cibles) %']:.2f}",
                     "vol ≤ 12-14 %": f"{x['Volatilité annualisée %']:.2f}"})
    pd.DataFrame(rows).to_csv(OUT / "contraintes.csv", index=False)

    # markdown
    def f(x, n=2):
        return f"{x:.{n}f}"
    L = ["# f-271 avant et après plafond sectoriel de 10 %", "",
         "Dépôt : Delta, 28/10/2026. Règle écrite avant calcul : `../REGLE.md`. Code : `src/kit/contraintes_finale.py`.",
         "Le « avant » est f-271 reproduit (écart de valeur liquidative nul, 5e-13, avec le cache du dépôt). Le plafond "
         "est dur : l'exposition nette de chaque secteur GICS à deux chiffres reste à 10 % de la valeur liquidative ou moins, "
         "à chaque cible et à chaque tranche.", ""]
    for pl in PERIODES:
        L += [f"## {pl}", "", "| | " + " | ".join(MODELES) + " |", "|---|" + "---:|" * len(MODELES)]
        sub = m[m["période"] == pl].set_index("modèle")
        for c in [c for c in sub.columns if c != "période"]:
            L.append(f"| {c} | " + " | ".join(f(sub.loc[ml, c]) if isinstance(sub.loc[ml, c], float) else str(sub.loc[ml, c])
                                              for ml in MODELES) + " |")
        L.append("")
    L += ["## Rendement net par année (test)", ""]
    an = pd.DataFrame(annuel)
    an = an[an["période"].str.startswith("test")].pivot(index="année", columns="modèle", values="rendement net %")
    L += ["| année | " + " | ".join(MODELES) + " |", "|---|" + "---:|" * len(MODELES)]
    for y, r in an.iterrows():
        L.append(f"| {y} | " + " | ".join(f(r[ml]) + " %" for ml in MODELES) + " |")
    L += ["", "## Exposition par secteur, moyenne sur les formations du test (% du capital)", "",
          "| secteur | f-271 long | f-271 short | f-271 net | f-271 \\|net\\| max | plafond long | plafond short | plafond net | plafond \\|net\\| max |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    a, b = sr[sr["modèle"] == list(MODELES)[0]].set_index("secteur"), sr[sr["modèle"] == list(MODELES)[1]].set_index("secteur")
    for s_ in a.index:
        L.append(f"| {s_} | {f(a.loc[s_, 'long moyen %'], 1)} | {f(a.loc[s_, 'short moyen %'], 1)} | {f(a.loc[s_, 'net moyen %'], 1)} | "
                 f"{f(a.loc[s_, '|net| max %'], 1)} | {f(b.loc[s_, 'long moyen %'], 1)} | {f(b.loc[s_, 'short moyen %'], 1)} | "
                 f"{f(b.loc[s_, 'net moyen %'], 1)} | {f(b.loc[s_, '|net| max %'], 1)} |")
    L += ["", "## Contraintes de la Part 2 (test)", "", "| modèle | " + " | ".join(pd.DataFrame(rows).columns[1:]) + " |",
          "|---|" + "---:|" * (len(rows[0]) - 1)]
    for r in rows:
        L.append("| " + " | ".join(str(v) for v in r.values()) + " |")
    L += ["", "## Limites déclarées", "",
          "- **Sur la validation, le plafond 10 % fait moins bien que f-271 :** IR net -0,74 contre -0,63 sur 2017-2020 regroupé "
          "(0,23 contre 0,37 en 2017-2018 ; -1,40 contre -1,32 en 2019-2020). Il fait mieux au test (0,56 contre 0,52). "
          "Les différences sont petites devant l'erreur type d'un IR sur quelques années : le plafond ne démontre pas un gain "
          "de performance, il sert à respecter la contrainte 9 à un coût faible.",
          "- La règle écrite avant calcul (`../REGLE.md`) désignait le plafond 10 % avec cible de volatilité 6 %. Le plafond 10 % "
          "sans cible présenté ici est choisi après lecture du test : à déclarer comme tel. Les séries du test ont été lues pour "
          "le tableau de choix, puis resimulées à l'identique pour ajouter le détail par secteur.",
          "- La cible de volatilité de 6 % fait tomber l'IR du test à 0,10 et la valeur finale à 1,54 Md$ (`../test.csv`).",
          "- Les positions ligne par ligne du plafond 10 % ne sont pas exportées ici (fichiers de plus de 1 Mo hors git) ; "
          "elles se recalculent avec `kit.contraintes_finale`.",
          "- Vérifié sur les cibles et les tranches du moteur ; Arcana n'a pas encore recalculé ce livre."]
    (OUT / "comparaison.md").write_text("\n".join(L), encoding="utf-8")
    print((OUT / "comparaison.md").read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
