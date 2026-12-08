"""Trois neutralités élargies de F03, choisies sur 2017-2020 avant une lecture du test."""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import optimisation as O
from . import rapport as RP

SORTIE = C.SORTIES / "neutralite_arcana"
CACHE = C.CACHE / "neutralite_arcana"
LIGNES = ("F03", "f-080", "f-081", "f-082")
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"),
            "v1920": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
FACTEURS = ("marche", *AT.STYLES)
ARCANA = C.EXTERNES / "arcana"


def r2_arcana(dec: pd.DataFrame, test: bool = False) -> float:
    """R² OLS du brut excédentaire sur les facteurs quotidiens Arcana disponibles."""
    noms = ["facteurs_quotidiens_arcana_us.csv"]
    if test:
        noms.append("industries_quotidiennes_arcana_us.csv")
    facteurs = [pd.read_csv(ARCANA / nom, parse_dates=["date"]).set_index("date") for nom in noms]
    x = pd.concat(facteurs, axis=1).reindex(dec.index)
    y = dec["total_avant_couts"]
    ok = x.notna().all(axis=1) & y.notna()
    if ok.sum() < x.shape[1] + 2:
        raise ValueError("facteurs Arcana insuffisants ou dates décalées")
    xx = np.column_stack([np.ones(ok.sum()), x.loc[ok].to_numpy(dtype=float)])
    yy = y.loc[ok].to_numpy(dtype=float)
    residu = yy - xx @ np.linalg.lstsq(xx, yy, rcond=None)[0]
    return float(1 - residu @ residu / ((yy - yy.mean()) @ (yy - yy.mean())))


def recalculer_choix_arcana() -> None:
    """Réévalue seulement la validation matérialisée avant tout nouveau calcul du test."""
    t = pd.read_csv(SORTIE / "validation.csv")
    for i, nom in enumerate(t["ligne"]):
        dec = pd.concat([pd.read_csv(SORTIE / "attribution" / p / f"{nom}.csv",
                                     parse_dates=["date"]).set_index("date") for p in ("v1718", "v1920")])
        t.loc[i, "part_factorielle_%"] = 100 * r2_arcana(dec)
    t.to_csv(SORTIE / "validation_arcana.csv", index=False)
    choix = choisir(t)
    choix["regle"] = "JOURNAL.md, amendement 24/10, commit 71736e7"
    choix["mesure"] = "R2 Arcana-US, 14 facteurs sur 2017-2020"
    choix["premier_test_deja_lu"] = True
    choix["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    (SORTIE / "choix_arcana.json").write_text(json.dumps(choix, ensure_ascii=False, indent=2) + "\n")
    print(t.to_string(index=False), flush=True)
    print(choix, flush=True)


def predictions(periode: str) -> pd.DataFrame:
    """Lit les prévisions déjà figées ; chaque chemin est un lien en lecture seule."""
    chemin = (CACHE / "predictions_2017_2018.parquet" if periode == "v1718" else
              C.SORTIES / ("predictions_validation.parquet" if periode == "v1920" else "predictions.parquet"))
    return pd.read_parquet(chemin)[["permno", "eom", "ridge"]]


def scores_supplementaires(pg: pd.DataFrame, ctx: dict, n: int) -> np.ndarray:
    """Rangs du mois de qualité et du rendement des bénéfices, connus avant la formation."""
    brut = np.full((n, 2), np.nan)
    brut[pg["j"].to_numpy(), :] = pg[["qmj", "ni_me"]].to_numpy(dtype=float)
    return AT.scores_style(brut, ctx["univers"])


def enrichir(prep: dict, ligne: str, panel: pd.DataFrame) -> dict:
    """Ajoute les expositions du seul mois de formation ; ne touche pas à la préparation d'attribution."""
    if ligne == "F03":
        return prep
    par_mois = {eom: g for eom, g in panel.groupby("eom")}
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    formations = {}
    for f, ancien in prep["formations"].items():
        eom = (prep["dates"][f] - pd.offsets.MonthEnd(1)).normalize()
        pg = par_mois[eom]
        K.verifier_information(pg["date"], prep["dates"][f], "neutralité Arcana")
        pg = pg[pg["permno"].isin(j_de)].copy()
        pg["j"] = pg["permno"].map(j_de).astype(int)
        ctx = ancien.copy()
        supp = scores_supplementaires(pg, ctx, len(prep["permnos"]))
        blocs = [ancien["styles"], supp]
        if ligne in ("f-081", "f-082"):
            secteurs = np.unique(ctx["secteur"][ctx["univers"]])
            blocs.append((ctx["secteur"][:, None] == secteurs[None, :]).astype(float))
        ctx["styles"] = np.column_stack(blocs)
        if ligne == "f-082":
            b = B.betas_ex_ante(prep["R"], prep["bm"]["spx"].to_numpy(), f, fenetre=504)
            ctx["beta_ex_ante"] = 0.75 * b + 0.25  # 2/3 b + 1/3, puis moitié vers 1
        formations[f] = ctx
    return {**prep, "formations": formations}


def verifier_expositions(res: dict, prep: dict) -> float:
    """Vérifie à chaque formation bêta et nouveaux styles avec la tolérance du kit."""
    ecart = 0.0
    for f, stat in zip(sorted(prep["formations"]), res["formations"]):
        ctx = prep["formations"][f]
        pos = res["positions"]
        p = pos[pos["date"] == prep["dates"][f]]
        j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
        idx = p["permno"].map(j_de).to_numpy(dtype=int)
        w = p["poids"].to_numpy(dtype=float)
        x = np.column_stack([np.nan_to_num(ctx["beta_ex_ante"][idx], nan=1.0), ctx["styles"][idx]])
        ecart = max(ecart, float(np.abs(w @ x).max()))
    if ecart > C.TOLERANCE_NEUTRALITE + 1e-8:
        raise K.Violation(f"exposition élargie {ecart:.4f} > {C.TOLERANCE_NEUTRALITE:.4f}")
    return ecart


def mesurer(res: dict, dec: pd.DataFrame, ref: pd.DataFrame | None = None) -> dict:
    """IR, risque, rotation 9.3, frais et part factorielle, toujours aux mêmes cinq facteurs."""
    j = res["jour"]
    s = RP.stats_serie(j["r_net"], j)
    total = dec["total_avant_couts"]
    part = sum(dec[x].cov(total) for x in FACTEURS) / total.var()
    ans = len(j) / 252
    rb = res["rebal"]
    # La construction initiale n'est pas une rotation de maintien du livre.
    rb = rb.drop(rb.index[0])
    delta = np.nan
    t = np.nan
    if ref is not None:
        d = RP.mensuel(j["r_net"]) - RP.mensuel(ref["r_net"])
        delta = float(d.mean() * 12)
        t = float(ttest_1samp(d, 0).statistic)
    return {"IR_net": s["ir"], "IR_cash": s["sharpe"], "difference_F03_%_an": 100 * delta,
            "t_difference_F03": t, "part_factorielle_%": 100 * part,
            "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
            "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
            "trading_%/an": 100 * j["cout_trading"].sum() / ans,
            "emprunt_%/an": 100 * j["emprunt"].sum() / ans,
            "pire_baisse_%": 100 * s["mdd"]}


def reunir(series: list[dict]) -> dict:
    """Joint les deux validations sans compter deux fois la construction initiale."""
    return {"jour": pd.concat([x["jour"] for x in series]),
            "rebal": pd.concat([x["rebal"] if i == 0 else x["rebal"].iloc[1:]
                                for i, x in enumerate(series)], ignore_index=True)}


def executer(periode: str) -> dict:
    """Simule les quatre livres ensemble et garde les séries uniquement dans notre cache."""
    debut, fin = PERIODES[periode]
    prep = B.preparer(predictions(periode), "ridge", debut=debut)
    panel = D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]
    resultats = {}
    for ligne in LIGNES:
        p = enrichir(prep, ligne, panel)
        res = B.simuler(p, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=fin)
        exposition = verifier_expositions(res, p)
        att = AT.attribuer(res, prep)
        dossier = SORTIE / "attribution" / periode
        dossier.mkdir(parents=True, exist_ok=True)
        att["decomposition"].to_csv(dossier / f"{ligne}.csv")
        resultats[ligne] = {"res": res, "dec": att["decomposition"], "exposition_max": exposition}
        print(f"{periode} {ligne} fini", flush=True)
    return resultats


def choisir(t: pd.DataFrame) -> dict:
    """Applique littéralement la règle committée, avec F03 comme référence."""
    x = t.set_index("ligne")
    f = x.loc["F03"]
    candidats = list(LIGNES[1:])
    passes = [n for n in candidats if
              x.loc[n, "part_factorielle_%"] <= f["part_factorielle_%"] - 10 and
              x.loc[n, "IR_net"] >= f["IR_net"] - 0.10 and
              abs(x.loc[n, "beta_quotidien"]) <= 0.10 and
              abs(x.loc[n, "beta_mensuel"]) <= 0.10 and
              x.loc[n, "rotation_9.3_%/an"] < 400]
    ordre = lambda n: (x.loc[n, "part_factorielle_%"], -x.loc[n, "IR_net"], n)
    meilleur = min(candidats, key=ordre)
    return {"ligne": min(passes, key=ordre) if passes else "F03", "eligibles": passes,
            "meilleure_baisse": meilleur, "reference_part_factorielle_%": float(f["part_factorielle_%"]),
            "regle": "JOURNAL.md, 24/10 17:49, commit 5c2988a", "periode": "2017-2020",
            "test_lu": False}


def validation() -> None:
    """Mesure les deux périodes, écrit le choix avant toute lecture du test."""
    a, b = executer("v1718"), executer("v1920")
    refs = reunir([a["F03"]["res"], b["F03"]["res"]])["jour"]
    lignes = []
    for nom in LIGNES:
        rs = reunir([a[nom]["res"], b[nom]["res"]])
        dec = pd.concat([a[nom]["dec"], b[nom]["dec"]])
        lignes.append({"ligne": nom, **mesurer(rs, dec, None if nom == "F03" else refs),
                       "exposition_max": max(a[nom]["exposition_max"], b[nom]["exposition_max"])})
    t = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE / "validation.csv", index=False)
    choix = choisir(t)
    choix["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=2))
    print(t.to_string(index=False), flush=True)
    print(choix, flush=True)


def exporter_positions(res: dict, prep: dict, ligne: str) -> None:
    """Exporte la dernière formation au format dollars demandé par Arcana."""
    pos = res["positions"]
    date = pos["date"].max()
    p = pos[pos["date"] == date].copy()
    nav = next(x["nav"] for x in res["formations"] if x["date"] == date)
    mois = (date - pd.offsets.MonthEnd(1)).normalize()
    noms = D.panel()
    noms = noms[(noms["eom"] <= mois) & noms["ticker"].notna() & noms["company_name"].notna()]
    noms = noms.sort_values("eom").groupby("permno", as_index=False).tail(1)[
        ["permno", "ticker", "company_name"]]
    p = p.merge(noms, on="permno", how="left", validate="one_to_one")
    if p[["ticker", "company_name"]].isna().any().any():
        raise ValueError("identité absente pour une position Arcana")
    out = pd.DataFrame({"Date": p["date"].dt.strftime("%Y-%m-%d"), "Ticker": p["ticker"],
                        "Name": p["company_name"], "Weight": p["poids"],
                        "Market Value (USD)": (p["poids"] * nav).round(0)})
    out.to_csv(SORTIE / f"positions_arcana_{ligne}.csv", index=False)


def finir_export() -> None:
    """Relance technique du seul livre à exporter après l'échec de la jointure des noms."""
    choix = json.loads((SORTIE / "choix_arcana.json").read_text())
    if not (SORTIE / "test.csv").exists() or not (SORTIE / "test_annuel.csv").exists():
        raise ValueError("tableaux du lot T42 absents")
    ligne = choix["ligne"] if choix["ligne"] != "F03" else choix["meilleure_baisse"]
    if (SORTIE / f"positions_arcana_{ligne}.csv").exists():
        raise ValueError("positions déjà exportées")
    prep = B.preparer(predictions("test"), "ridge", debut=C.DEBUT_OOS)
    panel = D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]
    p = enrichir(prep, ligne, panel)
    res = B.simuler(p, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=C.FIN_OOS)
    verifier_expositions(res, p)
    exporter_positions(res, prep, ligne)
    choix.update(test_lu=True, export=ligne, export_relance_technique=True)
    (SORTIE / "choix_arcana.json").write_text(json.dumps(choix, ensure_ascii=False, indent=2) + "\n")


def test() -> None:
    """Lit le test une fois, pour les quatre livres, après le choix committé."""
    import subprocess
    if not (SORTIE / "choix.json").exists():
        raise ValueError("choix de validation absent")
    choix = json.loads((SORTIE / "choix.json").read_text())
    if choix["test_lu"]:
        raise ValueError("test déjà lu")
    if subprocess.run(["git", "status", "--porcelain", "--", "sorties/neutralite_arcana/choix.json"],
                      capture_output=True, text=True, check=True).stdout:
        raise ValueError("choix non committé")
    debut, fin = PERIODES["test"]
    prep = B.preparer(predictions("test"), "ridge", debut=debut)
    panel = D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]
    r = {}
    for nom in LIGNES:
        p = enrichir(prep, nom, panel)
        res = B.simuler(p, O.params_f03(), C.ParamsCouts(), nom=nom, fin=fin)
        exposition = verifier_expositions(res, p)
        dec = AT.attribuer(res, prep)["decomposition"]
        d = SORTIE / "attribution" / "test"
        d.mkdir(parents=True, exist_ok=True)
        dec.to_csv(d / f"{nom}.csv")
        r[nom] = {"res": res, "dec": dec, "exposition_max": exposition}
        print(f"test {nom} fini", flush=True)
    ref = r["F03"]["res"]["jour"]
    t = pd.DataFrame([{"ligne": nom, **mesurer(r[nom]["res"], r[nom]["dec"], None if nom == "F03" else ref),
                       "exposition_max": r[nom]["exposition_max"]} for nom in LIGNES])
    t.to_csv(SORTIE / "test.csv", index=False)
    annuel = pd.concat([O.annuel(r[nom]["res"]).assign(ligne=nom) for nom in LIGNES])
    annuel.to_csv(SORTIE / "test_annuel.csv", index=False)
    export = choix["ligne"] if choix["ligne"] != "F03" else choix["meilleure_baisse"]
    exporter_positions(r[export]["res"], prep, export)
    choix.update(test_lu=True, test_lu_le=datetime.now().isoformat(timespec="seconds"), export=export)
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=2))
    print(t.to_string(index=False), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("validation", "test", "finir_export"))
    etape = a.parse_args().etape
    {"validation": validation, "test": test, "finir_export": finir_export}[etape]()
