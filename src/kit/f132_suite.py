"""Diagnostics de f-132 et unique combinaison f-190, sur F04 à 271 lignes."""
from __future__ import annotations

import json
import pickle
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import expositions_arcana as EA
from . import f04 as F4
from . import lot_construction as LC
from . import optimisation as O
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE_A = C.SORTIES / "jury_f132"
SORTIE_B = C.SORTIES / "f190"
CACHE = C.CACHE / "f132_suite"
LIGNE = "f-190_moyenne_arcana"
CONTEXTE = ("F04", "f-132_estimations", "f-172_arcana_moitie")
LIGNES = (*CONTEXTE, LIGNE)


def rotation_annuelle() -> pd.DataFrame:
    """Sépare les premières formations annuelles des autres échanges, construction initiale exclue."""
    lignes = []
    for nom in ("F04", "f-132_estimations"):
        s = RM.lire_serie("test", nom)
        rb = s["rebal"].copy()
        rb["date"] = pd.to_datetime(rb["date"])
        programme = rb[rb["motif"] == "programme"]
        janvier = set(programme.loc[programme["date"].dt.month == 1, "date"])
        ini = set(pd.to_datetime(s["initiales"]))
        rb = rb[~(rb["date"].isin(ini) & (rb["motif"] == "programme"))]
        ans = len(s["jour"]) / 252
        annuel = rb[rb["date"].isin(janvier) & (rb["motif"] == "programme")]
        autre = rb.drop(annuel.index)
        lignes.append({"ligne": nom, "rotation_premieres_formations_%/an": 100 * annuel["rotation"].sum() / ans,
                       "rotation_reste_%/an": 100 * autre["rotation"].sum() / ans,
                       "rotation_totale_%/an": 100 * rb["rotation"].sum() / ans,
                       "formations_annuelles": int(annuel["date"].nunique())})
    t = pd.DataFrame(lignes)
    SORTIE_A.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE_A / "rotation_annuelle.csv", index=False)
    return t


def correlations() -> tuple[pd.DataFrame, dict]:
    """Corrélations de prévisions par année et de rendements actifs mensuels gardés."""
    p0 = RM.previsions("test", "F04")
    p1 = RM.previsions("test", "f-132_estimations")
    p = p0.merge(p1, on=["permno", "eom"], suffixes=("_F04", "_f132"), validate="one_to_one")
    p["annee"] = (pd.to_datetime(p["eom"]) + pd.offsets.MonthBegin(1)).dt.year
    t = p.groupby("annee").apply(lambda x: pd.Series({"correlation_pearson": x["ridge_F04"].corr(x["ridge_f132"]),
                                                       "correlation_spearman": x["ridge_F04"].corr(x["ridge_f132"], method="spearman"),
                                                       "titres_mois": len(x)}), include_groups=False).reset_index()
    a = RM.lire_serie("test", "F04")["jour"]
    b = RM.lire_serie("test", "f-132_estimations")["jour"]
    mensuel = pd.DataFrame({"F04": (a["r_net"] - a["bench"]).resample("ME").sum(),
                            "f132": (b["r_net"] - b["bench"]).resample("ME").sum()})
    c = {"correlation_rendements_actifs_mensuels": float(mensuel["F04"].corr(mensuel["f132"])),
         "mois": len(mensuel)}
    SORTIE_A.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE_A / "correlations_previsions.csv", index=False)
    (SORTIE_A / "correlation_rendements.json").write_text(json.dumps(c, indent=2), encoding="utf-8")
    return t, c


def calendrier_seul_1718() -> dict:
    """F04 avec l'estimation annuelle la plus récente de f-132, sur 2017-2018 seulement."""
    chemin = CACHE / "previsions_calendrier_seul_v1718.parquet"
    if chemin.exists():
        pred = pd.read_parquet(chemin)
    else:
        cles, Z, mc, S = RM.contexte("2020-12")
        morceaux = []
        for annee in (2017, 2018):
            ii = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
            assert RM.calendrier(annee)[2] < mc[ii].min()
            x = cles.loc[ii, ["permno", "eom"]].copy()
            x["ridge"] = VR.prevoir(Z, ii, RM.apprendre(S, annee))
            morceaux.append(x)
        pred = pd.concat(morceaux, ignore_index=True)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(chemin, index=False)
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES["v1718"][0])
    pp, _ = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    res, obj = F4.simuler("equilibre", True, "v1718", prep, pp=pp, nom="calendrier_seul")
    d = {**F4.mesurer(res, obj), "annees": "2017-2018", "ligne": "calendrier_seul",
         "t_contre_F04": F4.t_contre(res["jour"], RM.lire_serie("v1718", "F04")["jour"])["t_diff"]}
    SORTIE_A.mkdir(parents=True, exist_ok=True)
    (SORTIE_A / "calendrier_seul_1718.json").write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")
    return d


def diagnostics_a() -> None:
    """Écrit les trois diagnostics descriptifs sans nouvelle simulation du test."""
    rotation_annuelle()
    correlations()
    calendrier_seul_1718()


def serie(periode: str, ligne: str) -> dict:
    """Séries archivées des trois comparaisons ou série propre à f-190."""
    if ligne == LIGNE:
        return pickle.loads((CACHE / "series" / f"{periode}_{LIGNE}.pkl").read_bytes())
    if ligne == "f-172_arcana_moitie":
        return EA.lire_pickle(EA.chemin_series(periode, ligne))
    return RM.lire_serie(periode, ligne)


def contexte_f190(periode: str) -> tuple[dict, dict, dict]:
    """Prévision f-132 et expositions de f-172 aux dates de formation de la période."""
    pred = RM.previsions(periode, "f-132_estimations")
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    est = EA.estimations(periode, prep)
    return prep, EA.enrichir(prep, "f-172_arcana_moitie", est), est


def simuler_f190(periode: str) -> dict:
    """Simule uniquement f-190, sans retraiter les lignes déjà archivées."""
    prep, enrichi, est = contexte_f190(periode)
    res, obj = EA.simuler("f-172_arcana_moitie", periode, prep, est)
    ini = LC.seances_initiales(LIGNE, res, obj)
    expo = EA.expo_ex_ante(obj, prep, est)
    d = EA.mesurer(res, obj, ini, expo, avec_industries=periode == "test")
    garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
             "initiales": ini, "annuel": O.annuel(res).assign(ligne=LIGNE, periode=periode),
             "expo_elargie": obj.expo_elargie, "ex_ante": expo}
    chemin = CACHE / "series" / f"{periode}_{LIGNE}.pkl"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(pickle.dumps(garde))
    return {"periode": periode, "ligne": LIGNE, "note": "", **d}


def joindre(ligne: str) -> dict:
    """Joint les deux blocs de validation sans compter deux constructions initiales."""
    a, b = (serie(p, ligne) for p in ("v1718", "v1920"))
    return {"jour": pd.concat([a["jour"], b["jour"]]),
            "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": a["formations"] + b["formations"],
            "initiales": a["initiales"] + b["initiales"]}


def mesurer_serie(s: dict, ligne: str, periode: str) -> dict:
    """Mesures communes des quatre livres selon la formule 9.3."""
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    return {"periode": periode, "ligne": ligne, "note": "", **d}


def ajouter_t(table: pd.DataFrame, periode: str) -> pd.DataFrame:
    """Ajoute le t mensuel net contre F04, sur les mêmes mois."""
    ref = joindre("F04")["jour"] if periode == "2017-2020" else serie(periode, "F04")["jour"]
    for i, ligne in table["ligne"].items():
        if ligne != "F04":
            jour = joindre(ligne)["jour"] if periode == "2017-2020" else serie(periode, ligne)["jour"]
            for k, v in F4.t_contre(jour, ref).items():
                table.loc[i, k] = v
    return table


def choisir(table: pd.DataFrame) -> dict:
    """Applique les quatre portes de la règle committée à la seule variante f-190."""
    t = table.set_index("ligne")
    f, r = t.loc["F04"], t.loc[LIGNE]
    conditions = {"t": float(r["t_diff"]) >= 1.5,
                  "betas": abs(float(r["beta_quotidien"])) <= 0.10 and abs(float(r["beta_mensuel"])) <= 0.10,
                  "rotation": float(r["rotation_9.3_%/an"]) < 400,
                  "marge_IR": float(r["IR_net"]) >= float(f["IR_net"]) + 0.10}
    refuse = isinstance(r["note"], str) and bool(r["note"])
    return {"ligne": LIGNE if all(conditions.values()) and not refuse else "F04",
            "conditions": conditions, "IR_net_F04": float(f["IR_net"]), "IR_net_f190": float(r["IR_net"]),
            "t_diff": float(r["t_diff"]), "ecrit_le": datetime.now().isoformat(timespec="seconds")}


def validation() -> dict:
    """Mesure 2017-2020 et écrit le choix avant toute lecture du test de f-190."""
    if (SORTIE_B / "test_horodatage.json").exists():
        raise RuntimeError("test déjà lu")
    SORTIE_B.mkdir(parents=True, exist_ok=True)
    for p in ("v1718", "v1920"):
        nouvelle = simuler_f190(p)
        contexte = [mesurer_serie(serie(p, n), n, p) for n in CONTEXTE]
        ajouter_t(pd.DataFrame([*contexte, nouvelle]), p).to_csv(SORTIE_B / f"{p}.csv", index=False)
    reg = ajouter_t(pd.DataFrame([mesurer_serie(joindre(n), n, "2017-2020") for n in LIGNES]), "2017-2020")
    reg.to_csv(SORTIE_B / "regroupe.csv", index=False)
    pd.concat([serie(p, n)["annuel"] for p in ("v1718", "v1920") for n in LIGNES]).to_csv(
        SORTIE_B / "annuel_2017_2020.csv", index=False)
    choix = choisir(reg)
    (SORTIE_B / "choix.json").write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
    return choix


def test(lecture: str) -> dict:
    """Lit le test une fois : f-190 simulée, trois lignes de contexte lues dans leurs archives."""
    ch = SORTIE_B / "choix.json"
    assert ch.exists() and not (SORTIE_B / "test_horodatage.json").exists()
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(ch)], capture_output=True).returncode == 0
    assert not subprocess.run(["git", "status", "--porcelain", "--", str(ch)], capture_output=True, text=True).stdout
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds"), "lignes": LIGNES}
    (SORTIE_B / "test_horodatage.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    nouvelle = simuler_f190("test")
    contexte = [mesurer_serie(serie("test", n), n, "test") for n in CONTEXTE]
    ajouter_t(pd.DataFrame([*contexte, nouvelle]), "test").to_csv(SORTIE_B / "test.csv", index=False)
    pd.concat([serie("test", n)["annuel"] for n in LIGNES]).to_csv(SORTIE_B / "test_annuel.csv", index=False)
    ic = pd.read_csv(RM.SORTIE / "ic_test.csv")
    ic[ic["ligne"] == "f-132_estimations"].assign(ligne=LIGNE).to_csv(SORTIE_B / "ic_test.csv", index=False)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    (SORTIE_B / "test_horodatage.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    return h


def controle_point_dans_le_temps() -> dict:
    """Vérifie le calendrier du score et l'absence de rendements futurs dans les expositions."""
    dates = {}
    for annee in range(2017, 2027):
        fin, dv, fv = RM.calendrier(annee)
        assert fin < dv <= fv < VR.m(f"{annee}-01")
        dates[annee] = str(fv)
    arcana = EA.controle_point_dans_le_temps("v1718", (0, 23))
    out = {"derniere_cible_validation": dates, "formations_arcana": arcana}
    SORTIE_B.mkdir(parents=True, exist_ok=True)
    (SORTIE_B / "controles.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("etape", nargs="?", choices=("diagnostics", "controles", "valider", "test"), default="diagnostics")
    p.add_argument("--lecture", default="")
    a = p.parse_args()
    if a.etape == "diagnostics":
        diagnostics_a()
    elif a.etape == "controles":
        print(controle_point_dans_le_temps())
    elif a.etape == "valider":
        print(validation())
    else:
        print(test(a.lecture))
