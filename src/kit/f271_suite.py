"""Robustesse de f-271 et budgets de conviction sur les mêmes titres que f-132."""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import f04 as F4
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import portefeuille as PF
from . import rapport as RP
from . import ridge_moyenne as RM
from . import rythmes as RY
from . import skfolio_f132 as SK

CACHE = C.CACHE / "f271_suite"
ROB = C.SORTIES / "robustesse_f271"
CONV = C.SORTIES / "f271_conviction"
CONFIGS = (("base", 271, 0), ("chemin_1", 271, 1), ("chemin_2", 271, 2),
           ("chemin_3", 271, 3), ("chemin_4", 271, 4), ("taille_201", 201, 0),
           ("taille_351", 351, 0), ("taille_469", 469, 0))


def decaler(prep: dict, periode: str, pas: int) -> dict:
    """Décale les formations en gardant le signal connu à leur date initiale."""
    if pas == 0:
        return prep
    ancien = LC.formations_periode(prep)
    _, s1 = F4.bornes(prep["dates"], periode)
    nouvelles = {}
    dates = sorted(ancien)
    for i, f in enumerate(dates):
        g = f + pas
        assert g <= s1 and (i + 1 == len(dates) or g < dates[i + 1])
        leger = LC.contexte_leger(prep, ancien, g)
        nouvelles[g] = {**ancien[f], **leger, "formation": True, "fin_info": f - 1,
                        "seance": g, "date": prep["dates"][g]}
    return {**prep, "formations": nouvelles}


def preparer(periode: str) -> dict:
    """Prépare les scores f-132 dans les mêmes conditions que leur simulation archivée."""
    return B.preparer(RM.previsions(periode, SK.LIGNE_F132), "ridge", debut=F4.PERIODES[periode][0])


def simuler(prep: dict, periode: str, nom: str, n: int = 271, pas: int = 0,
            crochet=None) -> dict:
    """Exécute une configuration avec le moteur commun de F04."""
    pp = replace(SK.parametres(), n_long=(n + 1) // 2, n_short=n // 2)
    p = decaler(prep, periode, pas)
    if crochet is not None:
        p = {**p, "formations": {f: {**ctx, "poids_depart": crochet} for f, ctx in p["formations"].items()}}
    elif nom == SK.BUDGET:
        p = SK.avec_crochet(p, SK.BUDGET, pp, [])
    elif nom != "f-132":
        raise ValueError(nom)
    mensuel = LC.formations_periode(p)
    _, s1 = F4.bornes(p["dates"], periode)
    obj = F4.EtaleEquilibre(F4.TRANCHES, cibler=SK.cibler_avec_repli([]) if nom != "f-132" else PF.cibles)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    poches = [{"part": 1.0, "calendrier": cal, "regle": obj.regle}]
    res = MR.simuler(p, poches, pp, C.ParamsCouts(), nom=nom,
                     fin=F4.PERIODES[periode][1], rendement_total=True)
    res["dates"] = p["dates"]
    return {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
            "initiales": F4.initiales(res, obj)}


def comparaison(periode: str, config: str, a: dict, b: dict) -> dict:
    """Compare IR, t mensuel et rotation 9.3 des deux livres."""
    ja, jb = a["jour"], b["jour"]
    assert ja.index.equals(jb.index)
    ia = float(RP.stats_serie(ja["r_net"], ja)["ir"])
    ib = float(RP.stats_serie(jb["r_net"], jb)["ir"])
    return {"periode": periode, "configuration": config, "IR_f132": ia, "IR_f271": ib,
            "ecart": ib - ia, "t_diff": F4.t_contre(jb, ja)["t_diff"],
            "rotation_f132": LC.mesurer(a, a["initiales"])["rotation_9.3_%/an"],
            "rotation_f271": LC.mesurer(b, b["initiales"])["rotation_9.3_%/an"]}


def nom_serie(periode: str, config: str, nom: str):
    return CACHE / "robustesse" / f"{periode}_{config}_{nom}.pkl"


def couper(s: dict, debut: str, fin: str) -> dict:
    """Coupe les jours et les échanges de la série de base."""
    j = s["jour"].loc[debut:fin]
    rb = s["rebal"]
    rb = rb[(rb["date"] >= j.index.min()) & (rb["date"] <= j.index.max())]
    ini = [d for d in s["initiales"] if j.index.min() <= d <= j.index.max()]
    return {"jour": j, "rebal": rb, "initiales": ini, "formations": []}


def robustesse(periode: str) -> pd.DataFrame:
    """Calcule huit configurations gelées ; le test constitue une lecture unique du lot."""
    if periode == "test" and (ROB / "test_horodatage.json").exists():
        raise RuntimeError("test de robustesse déjà lu")
    CACHE.joinpath("robustesse").mkdir(parents=True, exist_ok=True)
    ROB.mkdir(parents=True, exist_ok=True)
    if periode == "test":
        (ROB / "test_horodatage.json").write_text(json.dumps({"debut": datetime.now().isoformat(timespec="seconds"),
                                                                "statut": "en cours"}))
    prep = preparer(periode)
    lignes = []
    for config, n, pas in CONFIGS:
        a, b = (simuler(prep, periode, nom, n, pas) for nom in ("f-132", SK.BUDGET))
        for nom, s in (("f132", a), ("f271", b)):
            nom_serie(periode, config, nom).write_bytes(pickle.dumps(s))
        if config == "base":
            for nom, s, ref in (("f132", a, SK.serie(periode, SK.REFERENCE)),
                                ("f271", b, SK.serie(periode, SK.BUDGET))):
                assert SK.ecart_vl(s["jour"], ref["jour"]) == 0.0, (periode, nom)
        ligne = comparaison(periode, config, a, b)
        lignes.append(ligne)
        print(ligne, flush=True)
    if periode == "test":
        for nom, debut, fin in (("test_2021_2023", "2021-01-01", "2023-12-31"),
                                ("test_2024_2026", "2024-01-01", "2026-08-31")):
            a = pickle.loads(nom_serie(periode, "base", "f132").read_bytes())
            b = pickle.loads(nom_serie(periode, "base", "f271").read_bytes())
            lignes.append(comparaison(nom, nom, couper(a, debut, fin), couper(b, debut, fin)))
    table = pd.DataFrame(lignes)
    table.to_csv(ROB / f"{periode}.csv", index=False, float_format="%.17g")
    if periode == "test":
        ecarts = table["ecart"]
        chemins = table.loc[table["configuration"].isin([x[0] for x in CONFIGS[:5]]), "ecart"]
        resume = {"gagnees": int((ecarts > 0).sum()), "configurations": len(ecarts),
                  "part_gagnees": float((ecarts > 0).mean()), "mediane": float(ecarts.median()),
                  "minimum": float(ecarts.min()), "maximum": float(ecarts.max()),
                  "ecart_type_chemin": float(chemins.std(ddof=1))}
        (ROB / "resume.json").write_text(json.dumps(resume, indent=2))
        (ROB / "test_horodatage.json").write_text(json.dumps({"debut": json.loads((ROB / "test_horodatage.json").read_text())["debut"],
                                                                "fin": datetime.now().isoformat(timespec="seconds"),
                                                                "statut": "terminé"}, indent=2))
    return table


F273 = "f-273_rang"
F274 = "f-274_racine_rang"
UNIFORME = "f-271_budget_uniforme"
BASES = ("F04", "f-132", "f-271")
VARIANTES = (F273, F274)


def budgets_rang(scores: np.ndarray, permnos: np.ndarray, puissance: float) -> np.ndarray:
    """Budget croissant avec la conviction, égalités tranchées par permno."""
    scores = np.asarray(scores, dtype=float)
    permnos = np.asarray(permnos)
    ordre = np.lexsort((permnos, scores))
    rangs = np.empty(len(scores), dtype=float)
    rangs[ordre] = np.arange(1, len(scores) + 1, dtype=float)
    budget = rangs ** puissance
    return budget / budget.sum()


def poids_budget_conviction(X: np.ndarray, nobs: np.ndarray, budget: np.ndarray) -> np.ndarray:
    """Résout le budget de risque sur les titres estimables, avec la règle de manquants de f-271."""
    from skfolio.optimization import RiskBudgeting
    garde = nobs >= SK.MIN_OBS
    if not garde.any():
        raise ValueError("aucun titre estimable")
    b = budget[garde] / budget[garde].sum()
    w = np.asarray(RiskBudgeting(risk_budget=b, prior_estimator=SK.prior_ledoit_wolf()).fit(X[:, garde]).weights_,
                   dtype=float)
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError("poids de budget de risque invalides")
    out = np.empty(len(nobs), dtype=float)
    out[garde] = w / w.sum()
    out[~garde] = np.median(out[garde])
    out = np.maximum(out / out.sum(), SK.PLANCHER_NUMERIQUE)
    return out / out.sum()


def crochet_conviction(variante: str, R: np.ndarray, permnos: np.ndarray, pp, journal: list):
    """Poids de départ par conviction dans les deux jambes, repli de f-271 sur échec."""
    if variante == UNIFORME:
        return SK.crochet(SK.BUDGET, R, pp, journal)
    puissance = {F273: 1.0, F274: 0.5}[variante]

    def poids_depart(s, longs, shorts, ctx):
        iv = SK.inverse_vol(ctx, pp)
        out = iv.copy()
        for indices, sens, jambe in ((longs, 1.0, "long"), (shorts, -1.0, "short")):
            if not len(indices):
                continue
            X, nobs = SK.fenetre(R, ctx["fin_info"], ctx["seance"], indices)
            budgets = budgets_rang(sens * s[indices], permnos[indices], puissance)
            entree = {"date": ctx["date"], "seance": ctx["seance"], "jambe": jambe,
                      "noms": len(indices), "noms_courts": int((nobs < SK.FENETRE).sum()),
                      "noms_sans_estimation": int((nobs < SK.MIN_OBS).sum()), "repli_jambe": 0}
            try:
                w = poids_budget_conviction(X, nobs, budgets)
            except ImportError:
                raise
            except Exception as e:
                w = iv[indices] / iv[indices].sum()
                entree.update(repli_jambe=1, erreur=f"{type(e).__name__}: {str(e)[:200]}")
            entree["poids_max_depart"] = float(w.max())
            entree["noms_effectifs"] = float(1.0 / np.sum(w ** 2))
            journal.append(entree)
            out[indices] = w
        return out
    return poids_depart


def chemin_conviction(periode: str, nom: str):
    return CACHE / "conviction" / f"{periode}_{nom}.pkl"


def simuler_conviction(periode: str, nom: str, prep: dict | None = None) -> dict:
    """Simule une ligne de conviction avec le même moteur et les mêmes contraintes que f-271."""
    prep = preparer(periode) if prep is None else prep
    pp = SK.parametres()
    jj = []
    fn = crochet_conviction(nom, prep["R"], prep["permnos"], pp, jj)
    s = simuler(prep, periode, nom, crochet=fn)
    s["jambes"] = pd.DataFrame(jj)
    return s


def serie_conviction(periode: str, nom: str) -> dict:
    """Lit archives des références ou une variante de ce module."""
    if nom == "F04":
        return SK.serie(periode, "F04")
    if nom == "f-132":
        return SK.serie(periode, SK.REFERENCE)
    if nom == "f-271":
        return SK.serie(periode, SK.BUDGET)
    return pickle.loads(chemin_conviction(periode, nom).read_bytes())


def lire_conviction(periode: str, nom: str) -> dict:
    if periode == "2017-2020":
        return SK.joindre([serie_conviction(p, nom) for p in ("v1718", "v1920")])
    return serie_conviction(periode, nom)


def table_conviction(periode: str) -> pd.DataFrame:
    """IR, t, bêtas, rotation, frais et baisse des cinq lignes."""
    ref = lire_conviction(periode, "f-132")["jour"]
    lignes = []
    for nom in BASES + VARIANTES:
        s = lire_conviction(periode, nom)
        m = SK.mesurer_serie(s)
        t = 0.0 if nom == "f-132" else F4.t_contre(s["jour"], ref)["t_diff"]
        lignes.append({"periode": periode, "ligne": nom, "IR_net": m["IR_net"], "t_diff": t,
                       "beta_quotidien": m["beta_quotidien"], "beta_mensuel": m["beta_mensuel"],
                       "rotation_9.3_%/an": m["rotation_9.3_%/an"],
                       "cout_trading_%VL/an": m["cout_trading_%VL/an"], "emprunt_%VL/an": m["emprunt_%VL/an"],
                       "frais_%VL/an": m["frais_%VL/an"], "pire_baisse_%": m["pire_baisse_%"],
                       "replis_jambe": m.get("replis_jambe", 0)})
    return pd.DataFrame(lignes)


def controles_conviction() -> dict:
    """Contrôle les rangs, l'information disponible et l'identité du budget uniforme."""
    SK.version_skfolio()
    CACHE.joinpath("conviction").mkdir(parents=True, exist_ok=True)
    CONV.mkdir(parents=True, exist_ok=True)
    out = {}
    for p, annee in (("v1718", 2017), ("v1920", 2019)):
        prep = preparer(p)
        f = SK.premiere_formation(prep, annee)
        longs, shorts, scores, ctx = SK.jambes_formation(prep, f, SK.parametres())
        bruit = np.array(prep["R"], copy=True)
        bruit[f:] = np.random.default_rng(20261025).normal(0, .05, bruit[f:].shape)
        res = {}
        for v in VARIANTES:
            fn = crochet_conviction(v, prep["R"], prep["permnos"], SK.parametres(), [])
            fn_bruit = crochet_conviction(v, bruit, prep["permnos"], SK.parametres(), [])
            a, b = (fn(scores, longs, shorts, ctx), fn_bruit(scores, longs, shorts, ctx))
            res[v] = bool(np.array_equal(a, b))
        out[f"point_dans_le_temps_{annee}"] = res
        uniforme = simuler_conviction(p, UNIFORME, prep)
        out[f"uniforme_{p}"] = SK.ecart_vl(uniforme["jour"], serie_conviction(p, "f-271")["jour"])
        assert all(res.values()) and out[f"uniforme_{p}"] == 0.0
    (CONV / "controles.json").write_text(json.dumps(out, indent=2))
    return out


def choisir_conviction(table: pd.DataFrame) -> dict:
    """Applique les cinq portes déclarées face à f-132 sur 2017-2020."""
    t = table.set_index("ligne")
    ref = float(t.loc["f-132", "IR_net"])
    candidats = {}
    for nom in VARIANTES:
        r = t.loc[nom]
        eligible = (r["t_diff"] >= 1.5 and abs(r["beta_quotidien"]) <= .10
                    and abs(r["beta_mensuel"]) <= .10 and r["rotation_9.3_%/an"] < 400
                    and r["IR_net"] >= ref + .10 and r["replis_jambe"] == 0)
        candidats[nom] = {"eligible": bool(eligible), "IR_net": float(r["IR_net"]),
                           "t_diff": float(r["t_diff"]), "rotation": float(r["rotation_9.3_%/an"]),
                           "beta_quotidien": float(r["beta_quotidien"]), "beta_mensuel": float(r["beta_mensuel"]),
                           "frais": float(r["frais_%VL/an"]), "replis_jambe": int(r["replis_jambe"])}
    admis = sorted((n for n in VARIANTES if candidats[n]["eligible"]),
                   key=lambda n: (-candidats[n]["IR_net"], candidats[n]["frais"], n))
    return {"ligne": admis[0] if admis else "f-132", "reference": "f-132",
            "candidats": candidats, "ecrit_le": datetime.now().isoformat(timespec="seconds")}


def valider_conviction() -> dict:
    """Simule les deux blocs de validation et écrit le choix avant le test."""
    if (CONV / "test_horodatage.json").exists():
        raise RuntimeError("test déjà lu")
    assert (CONV / "controles.json").exists()
    for p in ("v1718", "v1920"):
        prep = preparer(p)
        for nom in VARIANTES:
            s = simuler_conviction(p, nom, prep)
            chemin_conviction(p, nom).write_bytes(pickle.dumps(s))
        table_conviction(p).to_csv(CONV / f"{p}.csv", index=False)
    reg = table_conviction("2017-2020")
    reg.to_csv(CONV / "regroupe.csv", index=False)
    choix = choisir_conviction(reg)
    (CONV / "choix.json").write_text(json.dumps(choix, indent=2))
    return choix


def test_conviction(numero: str) -> pd.DataFrame:
    """Lit une fois le test des cinq lignes après commit du choix."""
    import subprocess
    f = CONV / "choix.json"
    assert f.exists() and not (CONV / "test_horodatage.json").exists()
    assert subprocess.run(["git", "status", "--porcelain", "--", str(f)], capture_output=True, text=True).stdout == ""
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], capture_output=True).returncode == 0
    debut = datetime.now().isoformat(timespec="seconds")
    (CONV / "test_horodatage.json").write_text(json.dumps({"lecture": numero, "debut": debut, "statut": "en cours"}))
    prep = preparer("test")
    f0 = SK.premiere_formation(prep, 2021)
    longs, shorts, scores, ctx = SK.jambes_formation(prep, f0, SK.parametres())
    bruit = np.array(prep["R"], copy=True)
    bruit[f0:] = np.random.default_rng(20261025).normal(0, .05, bruit[f0:].shape)
    for v in VARIANTES:
        a = crochet_conviction(v, prep["R"], prep["permnos"], SK.parametres(), [])(scores, longs, shorts, ctx)
        b = crochet_conviction(v, bruit, prep["permnos"], SK.parametres(), [])(scores, longs, shorts, ctx)
        assert np.array_equal(a, b)
    uniforme = simuler_conviction("test", UNIFORME, prep)
    assert SK.ecart_vl(uniforme["jour"], serie_conviction("test", "f-271")["jour"]) == 0.0
    for nom in VARIANTES:
        s = simuler_conviction("test", nom, prep)
        chemin_conviction("test", nom).write_bytes(pickle.dumps(s))
    tab = table_conviction("test")
    tab.to_csv(CONV / "test.csv", index=False)
    (CONV / "test_horodatage.json").write_text(json.dumps({"lecture": numero, "debut": debut,
        "fin": datetime.now().isoformat(timespec="seconds"), "statut": "terminé",
        "ecart_uniforme": 0.0}, indent=2))
    return tab


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=("robustesse", "controles", "valider", "test"))
    p.add_argument("--periode", choices=("v1718", "v1920", "test"))
    p.add_argument("--lecture", default="")
    a = p.parse_args()
    if a.etape == "robustesse":
        if not a.periode:
            p.error("--periode obligatoire")
        print(robustesse(a.periode))
    elif a.etape == "controles":
        print(controles_conviction())
    elif a.etape == "valider":
        print(valider_conviction())
    else:
        if not a.lecture:
            p.error("--lecture obligatoire")
        print(test_conviction(a.lecture))
