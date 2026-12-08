"""Trois moyennes Ridge sur F04, selon la règle du JOURNAL.md du 25/10 à 04:00."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import f04 as F4
from . import lot_construction as LC
from . import modele as M
from . import optimisation as O
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "ridge_moyenne"
CACHE = C.CACHE / "ridge_moyenne"
LIGNES = ("F04", "F03", "f-130_grille", "f-131_fenetres", "f-132_estimations")
CANDIDATS = LIGNES[2:]
ANNEES = {"v1718": (2017, 2018), "v1920": (2019, 2020), "test": tuple(C.ANNEES_TEST)}
REGLE = "JOURNAL.md, 25/10 04:00, commit 246653f"


def calendrier(annee: int) -> tuple[np.datetime64, np.datetime64, np.datetime64]:
    """Fin d'entraînement, début et fin de validation, toutes avant Y."""
    if annee == 2017:
        return VR.m("2015-12"), VR.m("2016-01"), VR.m("2016-12")
    if annee == 2018:
        return VR.m("2016-12"), VR.m("2017-01"), VR.m("2017-12")
    if annee == 2019:
        return VR.m("2016-12"), VR.m("2017-01"), VR.m("2018-12")
    if annee == 2020:
        return VR.m("2017-12"), VR.m("2018-01"), VR.m("2019-12")
    return VR.m(f"{annee - 3}-12"), VR.m(f"{annee - 2}-01"), VR.m(f"{annee - 1}-12")


def entrainement_grille(annee: int) -> np.datetime64:
    """Fin d'entraînement de la grille entière, sans choix de pénalité."""
    return VR.m("2018-12") if annee in (2019, 2020) else calendrier(annee)[0]


def debut_fenetre(fin: np.datetime64, annees: int | None) -> np.datetime64:
    """Début de fenêtre, borné au premier mois cible disponible."""
    if annees is None:
        return VR.DEBUT_TRAIN
    return max(VR.DEBUT_TRAIN, fin - np.timedelta64(12 * annees - 1, "M"))


def modele_grille(tr: dict) -> dict:
    """Moyenne des coefficients Ridge de toute la grille, à standardisation identique."""
    n = tr["n"]
    mu = tr["sx"] / n
    sd = np.sqrt(np.maximum(np.diag(tr["sxx"]) / n - mu * mu, 0.0))
    sd[sd < 1e-12] = 1.0
    ym = tr["sy"] / n
    G = (tr["sxx"] - n * np.outer(mu, mu)) / np.outer(sd, sd)
    Xy = (tr["sxy"] - n * mu * ym) / sd
    vp, V = np.linalg.eigh(G)
    vp = np.maximum(vp, 0.0)
    b = V @ ((V.T @ Xy) * (1.0 / (vp[:, None] + VR.ALPHAS[None, :])).mean(axis=1))
    return {"mu": mu, "sd": sd, "ym": ym, "b": b, "n_train": n}


def apprendre(S: VR.Sommes, annee: int, fenetre: int | None = None) -> dict:
    """Ridge avec pénalité choisie sur les deux ans antérieurs, sans cible future."""
    fin, dv, fv = calendrier(annee)
    assert fv < VR.m(f"{annee}-01")
    tr = S.total(debut_fenetre(fin, fenetre), fin)
    va = S.total(dv, fv)
    return VR.ajuster(tr, va)


def contexte(fin_cibles: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, VR.Sommes]:
    """Sommes mensuelles dont les cibles après fin_cibles sont masquées avant agrégation."""
    cles, Z, _ = M.rangs_mensuels()
    eom = VR.mois(cles["eom"])
    mc = eom + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    y[mc > VR.m(fin_cibles)] = np.nan
    return cles, Z, mc, VR.Sommes(Z, y, np.ones(len(y)), mc)


def previsions_f04(periode: str) -> pd.DataFrame:
    """Lit les prévisions de F04 dans ce worktree ou le dépôt qui porte son cache."""
    if periode == "v1718":
        return F4.predictions(periode)
    nom = "predictions_validation.parquet" if periode == "v1920" else "predictions.parquet"
    chemin = C.SORTIES / nom
    if not chemin.exists():
        chemin = C.CACHE.resolve().parent / "sorties" / nom
    return pd.read_parquet(chemin)[["permno", "eom", "ridge"]]


def moyenne_previsions(Z: np.ndarray, indices: np.ndarray, modeles: list[dict]) -> np.ndarray:
    """Moyenne arithmétique des prévisions, en unités de rendement."""
    return np.mean([VR.prevoir(Z, indices, mod) for mod in modeles], axis=0)


def previsions(periode: str, ligne: str, force: bool = False) -> pd.DataFrame:
    """Prévisions de la variante sur la période, sans lire les cibles du test en validation."""
    chemin = CACHE / "previsions" / f"{periode}_{ligne}.parquet"
    if chemin.exists() and not force:
        return pd.read_parquet(chemin)
    if ligne in ("F04", "F03"):
        return previsions_f04(periode)
    cles, Z, mc, S = contexte("2020-12" if periode != "test" else "2026-08")
    eom = VR.mois(cles["eom"])
    morceaux = []
    anciens = {}
    for annee in ANNEES[periode]:
        indices = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            indices = indices[eom[indices] <= VR.m("2026-07")]
        if ligne == "f-130_grille":
            fin = entrainement_grille(annee)
            mods = [modele_grille(S.total(VR.DEBUT_TRAIN, fin))]
        elif ligne == "f-131_fenetres":
            mods = [apprendre(S, annee, f) for f in (None, 10, 5)]
        else:
            mods = []
            for a in range(max(2017, annee - 2), annee + 1):
                if a not in anciens:
                    anciens[a] = apprendre(S, a)
                mods.append(anciens[a])
        if ligne == "f-130_grille":
            fin_max = entrainement_grille(annee)
        elif ligne == "f-131_fenetres":
            fin_max = calendrier(annee)[2]
        else:
            fin_max = max(calendrier(a)[2] for a in range(max(2017, annee - 2), annee + 1))
        assert fin_max < mc[indices].min(), (ligne, annee, fin_max, mc[indices].min())
        out = cles.loc[indices, ["permno", "eom"]].copy()
        out["ridge"] = moyenne_previsions(Z, indices, mods)
        morceaux.append(out)
    pred = pd.concat(morceaux, ignore_index=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(chemin, index=False)
    return pred


def chemin_serie(periode: str, ligne: str):
    """Chemin d'une série gardée hors git."""
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def simuler(periode: str, ligne: str) -> dict:
    """Une ligne dans le moteur F04, au rendement total."""
    pred = previsions(periode, ligne)[["permno", "eom", "ridge"]]
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    famille = "f03" if ligne == "F03" else "equilibre"
    pp, options = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert options["famille"] == "equilibre" and options["rendement_total"]
    res, obj = F4.simuler(famille, True, periode, prep, pp=pp, nom=ligne)
    ini = F4.initiales(res, obj)
    mesures = F4.mesurer(res, obj)
    mesures["frais_%VL/an"] = mesures["cout_trading_%VL/an"] + mesures["emprunt_%VL/an"]
    serie = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"], "initiales": ini,
             "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}
    chemin = chemin_serie(periode, ligne)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(pickle.dumps(serie))
    return {"periode": periode, "ligne": ligne, "note": "", **mesures}


def lire_serie(periode: str, ligne: str) -> dict:
    """Charge une série déjà calculée."""
    return pickle.loads(chemin_serie(periode, ligne).read_bytes())


def joindre(ligne: str) -> dict:
    """Joint 2017-2018 et 2019-2020 sans compter leurs constructions initiales."""
    a, b = (lire_serie(p, ligne) for p in ("v1718", "v1920"))
    return {"jour": pd.concat([a["jour"], b["jour"]]),
            "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": a["formations"] + b["formations"], "initiales": a["initiales"] + b["initiales"]}


def mesures_jointes(ligne: str) -> dict:
    """Mesures du livre regroupé selon la formule de rotation du moteur."""
    s = joindre(ligne)
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    return {"periode": "2017-2020", "ligne": ligne, "note": "", **d}


def ajouter_t(table: pd.DataFrame, periode: str) -> pd.DataFrame:
    """Ajoute le t de la différence mensuelle nette avec F04."""
    ref = joindre("F04")["jour"] if periode == "2017-2020" else lire_serie(periode, "F04")["jour"]
    for i, ligne in table["ligne"].items():
        if ligne == "F04" or not chemin_serie("v1718" if periode == "2017-2020" else periode, ligne).exists():
            continue
        jour = joindre(ligne)["jour"] if periode == "2017-2020" else lire_serie(periode, ligne)["jour"]
        for k, v in F4.t_contre(jour, ref).items():
            table.loc[i, k] = v
    return table


def choisir(table: pd.DataFrame) -> dict:
    """Applique exactement les quatre portes de la règle préalable."""
    lignes = table.set_index("ligne")
    ref = float(lignes.loc["F04", "IR_net"])
    candidats = {}
    for ligne in CANDIDATS:
        r = lignes.loc[ligne]
        frais = float(r["frais_%VL/an"])
        eligible = (float(r["t_diff"]) >= 1.5 and abs(float(r["beta_quotidien"])) <= 0.10
                    and abs(float(r["beta_mensuel"])) <= 0.10
                    and float(r["rotation_9.3_%/an"]) < 400 and float(r["IR_net"]) >= ref + 0.10
                    and not (isinstance(r["note"], str) and bool(r["note"])))
        candidats[ligne] = {"eligible": bool(eligible), "IR_net": float(r["IR_net"]), "t_diff": float(r["t_diff"]),
                             "beta_quotidien": float(r["beta_quotidien"]), "beta_mensuel": float(r["beta_mensuel"]),
                             "rotation": float(r["rotation_9.3_%/an"]), "frais": frais}
    admis = [x for x in CANDIDATS if candidats[x]["eligible"]]
    admis.sort(key=lambda x: (-candidats[x]["IR_net"], candidats[x]["frais"], x))
    return {"ligne": admis[0] if admis else "F04", "IR_net_F04": ref, "candidats": candidats}


def ic(periode: str) -> pd.DataFrame:
    """IC de rang mensuel des prévisions sur les cibles de la période lue."""
    cles = pd.read_parquet(C.CACHE / "rangs_cles.parquet")[["permno", "eom", "ret_exc_lead1m"]]
    lignes = []
    for nom in LIGNES:
        pred = previsions(periode, nom)[["permno", "eom", "ridge"]]
        p = pred.merge(cles, on=["permno", "eom"], validate="one_to_one")
        mensuel = p.groupby("eom").apply(lambda x: x["ridge"].corr(x["ret_exc_lead1m"], method="spearman"),
                                          include_groups=False).dropna()
        lignes.append({"periode": periode, "ligne": nom, "IC": float(mensuel.mean()),
                       "t_IC": float(mensuel.mean() / mensuel.std() * np.sqrt(len(mensuel))),
                       "mois": len(mensuel)})
    return pd.DataFrame(lignes)


def valider() -> dict:
    """Calcule et fige le choix sur 2017-2020 seulement."""
    if (SORTIE / "test_horodatage.json").exists():
        raise RuntimeError("test déjà lu")
    assert (SORTIE / "controles.json").exists(), "lancer controles avant les simulations"
    SORTIE.mkdir(parents=True, exist_ok=True)
    for p in ("v1718", "v1920"):
        lignes = [simuler(p, n) for n in LIGNES]
        table = ajouter_t(pd.DataFrame(lignes), p)
        table.to_csv(SORTIE / f"{p}.csv", index=False)
        f4 = float(table.set_index("ligne").loc["F04", "IR_net"])
        archive = float(pd.read_csv(F4.SORTIE / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"])
        assert abs(f4 - archive) < 0.005, (p, f4, archive)
    reg = ajouter_t(pd.DataFrame([mesures_jointes(n) for n in LIGNES]), "2017-2020")
    reg.to_csv(SORTIE / "regroupe.csv", index=False)
    pd.concat([lire_serie(p, n)["annuel"] for p in ("v1718", "v1920") for n in LIGNES]).to_csv(
        SORTIE / "annuel_2017_2020.csv", index=False)
    pd.concat([ic(p) for p in ("v1718", "v1920")]).to_csv(SORTIE / "ic_validation.csv", index=False)
    choix = choisir(reg)
    choix.update(regle=REGLE, ecrit_le=datetime.now().isoformat(timespec="seconds"), test_lu=False)
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=2), encoding="utf-8")
    return choix


def test(numero: str) -> dict:
    """Lit une seule fois le test de F04, F03 et des trois variantes."""
    choix = SORTIE / "choix.json"
    assert choix.exists() and not (SORTIE / "test_horodatage.json").exists()
    assert not subprocess.run(["git", "status", "--porcelain", "--", str(choix)], capture_output=True, text=True).stdout
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(choix)], capture_output=True).returncode == 0
    h = {"lecture": numero, "debut_lecture": datetime.now().isoformat(timespec="seconds"), "lignes": LIGNES}
    (SORTIE / "test_horodatage.json").write_text(json.dumps(h, ensure_ascii=False, indent=2), encoding="utf-8")
    lignes = [simuler("test", n) for n in LIGNES]
    table = ajouter_t(pd.DataFrame(lignes), "test")
    table.to_csv(SORTIE / "test.csv", index=False)
    pd.concat([lire_serie("test", n)["annuel"] for n in LIGNES]).to_csv(SORTIE / "test_annuel.csv", index=False)
    ic("test").to_csv(SORTIE / "ic_test.csv", index=False)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    (SORTIE / "test_horodatage.json").write_text(json.dumps(h, ensure_ascii=False, indent=2), encoding="utf-8")
    return h


def controles() -> dict:
    """Vérifie le calendrier et les identités sans calculer de rendement."""
    dates = {}
    for a in range(2017, 2027):
        fin, dv, fv = calendrier(a)
        assert VR.DEBUT_TRAIN <= fin < dv <= fv < VR.m(f"{a}-01")
        assert entrainement_grille(a) < VR.m(f"{a}-01")
        dates[a] = [str(fin), str(dv), str(fv)]
    assert len(VR.ALPHAS) == 91
    out = {"annees": dates, "penalites": len(VR.ALPHAS), "regle": REGLE}
    SORTIE.mkdir(parents=True, exist_ok=True)
    (SORTIE / "controles.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=("controles", "valider", "test"))
    p.add_argument("--lecture", default="")
    a = p.parse_args()
    if a.etape == "controles":
        print(controles())
    elif a.etape == "valider":
        print(valider())
    else:
        print(test(a.lecture))
