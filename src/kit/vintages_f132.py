"""Nombre d'estimations annuelles moyennées dans f-132 (f-260 à f-262), règle du JOURNAL.md du 25/10 « 06:52 ».

    PYTHONPATH=src uv run python -m kit.vintages_f132 controles      # calendrier, reproduction de f-132, point dans le temps
    PYTHONPATH=src uv run python -m kit.vintages_f132 valider        # 2017-2018 et 2019-2020, choix.json face à f-132
    PYTHONPATH=src uv run python -m kit.vintages_f132 test --lecture T69   # refuse sans choix.json committé ; lecture unique

Les estimations sont celles de `kit.ridge_moyenne` (`apprendre`, `calendrier`) : une estimation par année, arrêtée
avant l'année qu'elle prédit, jamais réajustée ensuite. Seuls le nombre d'estimations moyennées et leurs poids changent.
F04 et f-132 sont lus dans les séries archivées de `cache/ridge_moyenne/series/`, sans nouvelle simulation.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import f04 as F4
from . import lot_construction as LC
from . import optimisation as O
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "vintages_f132"
CACHE = C.CACHE / "vintages_f132"
REGLE = "JOURNAL.md, 25/10 « 06:52 » (commit 5f54395, 06:47:51)"
PREMIERE = 2017                      # première estimation possible : cibles d'entraînement depuis février 2015
CONTROLE = "f-132_controle"
VARIANTES = ("f-260_deux", "f-261_cinq", "f-262_ponderee")
CALCULEES = (CONTROLE,) + VARIANTES
F132 = "f-132_estimations"
CONTEXTE = ("F04", F132)             # séries archivées de ridge_moyenne
# ligne -> (nombre d'estimations, poids de la plus récente à la plus ancienne ; None = équipondéré)
LISTES = {CONTROLE: (3, None), "f-260_deux": (2, None), "f-261_cinq": (5, None),
          "f-262_ponderee": (3, (1 / 2, 1 / 3, 1 / 6))}
ANNEES = RM.ANNEES
VALIDATION = ("v1718", "v1920")
T_MIN, MARGE_IR, BORNE_BETA, ROTATION_MAX = 1.5, 0.10, 0.10, 400.0
GRAINE = 260


# --- 1. Listes, poids, moyenne -------------------------------------------------------------------------------------------

def estimations(ligne: str, annee: int) -> tuple[list[int], np.ndarray | None]:
    """Années des estimations moyennées pour prédire `annee` (ordre croissant) et poids renormalisés (None = moyenne)."""
    profondeur, poids = LISTES[ligne]
    annees = list(range(max(PREMIERE, annee - profondeur + 1), annee + 1))
    if poids is None:
        return annees, None
    w = np.array([poids[annee - a] for a in annees], dtype=np.float64)
    return annees, w / w.sum()


def combiner(prevs: list[np.ndarray], poids: np.ndarray | None) -> np.ndarray:
    """Moyenne équipondérée par le calcul de ridge_moyenne.moyenne_previsions, ou moyenne pondérée."""
    if poids is None:
        return np.mean(prevs, axis=0)
    return np.sum([w * p for w, p in zip(poids, prevs)], axis=0)


def fin_cibles_utilisees(annees: list[int]) -> np.datetime64:
    """Dernier mois cible lu (validation) par les estimations de la liste."""
    return max(RM.calendrier(a)[2] for a in annees)


def tableau_estimations() -> dict:
    """Nombre d'estimations, années et poids, pour chaque ligne et chaque année prédite de 2017 à 2026."""
    out = {}
    for ligne in CALCULEES:
        out[ligne] = {}
        for annee in range(2017, 2027):
            annees, poids = estimations(ligne, annee)
            out[ligne][str(annee)] = {"nombre": len(annees), "annees": annees,
                                      "poids": [round(float(x), 10) for x in (poids if poids is not None
                                                                               else np.full(len(annees), 1 / len(annees)))]}
    return out


# --- 2. Prévisions ---------------------------------------------------------------------------------------------------------

def sommes(cles: pd.DataFrame, Z: np.ndarray, mc: np.ndarray, bruit_des: str | None = None,
           masque: str | None = None) -> VR.Sommes:
    """Sommes mensuelles ; cibles après `masque` retirées, ou cibles dès `bruit_des` remplacées par du bruit."""
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    if masque is not None:
        y[mc > VR.m(masque)] = np.nan
    if bruit_des is not None:
        sel = (mc >= VR.m(bruit_des)) & ~np.isnan(y)
        y[sel] = np.random.default_rng(GRAINE).normal(scale=0.2, size=int(sel.sum()))
    return VR.Sommes(Z, y, np.ones(len(y)), mc)


def predire(periode: str, cles: pd.DataFrame, Z: np.ndarray, mc: np.ndarray, S: VR.Sommes,
            lignes=CALCULEES, annees: tuple | None = None, eom_seul: str | None = None) -> tuple[dict, dict]:
    """Prévisions de chaque ligne sur les années de la période ; renvoie aussi la pénalité de chaque estimation."""
    eom = VR.mois(cles["eom"])
    mods, morceaux = {}, {ligne: [] for ligne in lignes}
    for annee in annees or ANNEES[periode]:
        indices = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            indices = indices[eom[indices] <= VR.m("2026-07")]
        if eom_seul is not None:
            indices = indices[eom[indices] == VR.m(eom_seul)]
        if not len(indices):
            continue
        prevs = {}
        for ligne in lignes:
            ans, poids = estimations(ligne, annee)
            assert fin_cibles_utilisees(ans) < mc[indices].min(), (ligne, annee)
            for a in ans:
                if a not in mods:
                    mods[a] = RM.apprendre(S, a)
                if a not in prevs:
                    prevs[a] = VR.prevoir(Z, indices, mods[a])
            out = cles.loc[indices, ["permno", "eom"]].copy()
            out["ridge"] = combiner([prevs[a] for a in ans], poids)
            morceaux[ligne].append(out)
    preds = {ligne: pd.concat(m, ignore_index=True) for ligne, m in morceaux.items()}
    alphas = {str(a): {"alpha": mods[a]["alpha"], "fin_entrainement": str(RM.calendrier(a)[0]),
                       "validation": [str(RM.calendrier(a)[1]), str(RM.calendrier(a)[2])]} for a in sorted(mods)}
    return preds, alphas


def chemin_prev(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def ecrire_previsions(periode: str, preds: dict) -> None:
    for ligne, p in preds.items():
        f = chemin_prev(periode, ligne)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        p.to_parquet(tmp, index=False)
        os.replace(tmp, f)


def previsions(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions gardées d'une ligne calculée, ou celles de F04 et f-132 lues dans ridge_moyenne."""
    if ligne in CONTEXTE:
        return RM.previsions(periode, ligne)[["permno", "eom", "ridge"]]
    return pd.read_parquet(chemin_prev(periode, ligne))


def ecart_previsions(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Écart absolu maximal entre deux jeux de prévisions aux mêmes clés, dans le même ordre."""
    assert len(a) == len(b)
    assert np.array_equal(a["permno"].to_numpy(), b["permno"].to_numpy())
    assert np.array_equal(a["eom"].to_numpy(), b["eom"].to_numpy())
    return float(np.max(np.abs(a["ridge"].to_numpy() - b["ridge"].to_numpy())))


# --- 3. Simulation et mesures --------------------------------------------------------------------------------------------

def chemin_serie(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer(periode: str, ligne: str) -> dict:
    """Une ligne calculée dans le moteur F04 à 271 lignes, rendement total ; série gardée hors git."""
    pred = previsions(periode, ligne)
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    pp, options = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert options["famille"] == "equilibre" and options["rendement_total"]
    out = {"periode": periode, "ligne": ligne, "note": ""}
    try:
        res, obj = F4.simuler("equilibre", True, periode, prep, pp=pp, nom=ligne)
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
        return out
    serie = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
             "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}
    f = chemin_serie(periode, ligne)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(serie))
    return out


def lancer(travaux: list[tuple[str, str]]) -> list[dict]:
    """Simulations en parallèle, une par processus."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(4, len(travaux)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer, p, n) for p, n in travaux]
        return [fu.result() for fu in futurs]


def lire_serie(periode: str, ligne: str) -> dict:
    """Série d'une ligne : archivée (F04, f-132) ou calculée ici."""
    if ligne in CONTEXTE:
        return RM.lire_serie(periode, ligne)
    return pickle.loads(chemin_serie(periode, ligne).read_bytes())


def serie_bloc(bloc: str, ligne: str) -> dict:
    """Série d'un bloc ; 2017-2020 joint les deux validations sans compter leurs constructions initiales."""
    if bloc != "2017-2020":
        return lire_serie(bloc, ligne)
    a, b = (lire_serie(p, ligne) for p in VALIDATION)
    assert a["jour"].index.max() < b["jour"].index.min()
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def ecart_vl(a: dict, b: dict) -> float:
    """Écart relatif maximal entre deux VL quotidiennes aux mêmes dates."""
    assert a["jour"].index.equals(b["jour"].index)
    return float(np.max(np.abs(a["jour"]["nav"].to_numpy() / b["jour"]["nav"].to_numpy() - 1)))


def mesurer(bloc: str, ligne: str, notes: dict) -> dict:
    """Mesures du moteur (rotation 9.3 sans construction initiale), t contre f-132 et contre F04."""
    out = {"bloc": bloc, "ligne": ligne, "note": notes.get(ligne, "")}
    if out["note"]:
        return out
    s = serie_bloc(bloc, ligne)
    out.update(LC.mesurer(s, s["initiales"]))
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    for ref, suffixe in ((F132, "f132"), ("F04", "F04")):
        if ligne == ref:
            continue
        d = F4.t_contre(s["jour"], serie_bloc(bloc, ref)["jour"])
        out[f"diff_mensuelle_%_{suffixe}"] = d["diff_mensuelle_%"]
        out[f"t_{suffixe}"] = d["t_diff"]
        out[f"mois_{suffixe}"] = d["mois_diff"]
    return out


def ic(periode: str, lignes=CONTEXTE + VARIANTES) -> pd.DataFrame:
    """IC de rang mensuel des scores sur tout l'univers, cibles de la période lue."""
    cles = pd.read_parquet(C.CACHE / "rangs_cles.parquet")[["permno", "eom", "ret_exc_lead1m"]]
    out = []
    for ligne in lignes:
        p = previsions(periode, ligne).merge(cles, on=["permno", "eom"], validate="one_to_one")
        m = p.groupby("eom").apply(lambda x: x["ridge"].corr(x["ret_exc_lead1m"], method="spearman"),
                                   include_groups=False).dropna()
        out.append({"periode": periode, "ligne": ligne, "IC": float(m.mean()),
                    "t_IC": float(m.mean() / m.std() * np.sqrt(len(m))), "mois": len(m)})
    return pd.DataFrame(out)


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 06:52 : face à f-132, t >= 1,5, bêtas dans ±0,10, rotation < 400 %, IR net >= f-132 + 0,10."""
    t = reg.set_index("ligne")
    ref = float(t.loc[F132, "IR_net"])
    cand = {}
    for ligne in VARIANTES:
        r = t.loc[ligne]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        if refuse:
            cand[ligne] = {"eligible": False, "refuse": True}
            continue
        d = {"IR_net": float(r["IR_net"]), "t_f132": float(r["t_f132"]), "beta_quotidien": float(r["beta_quotidien"]),
             "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"]),
             "frais": float(r["frais_%VL/an"]), "refuse": False}
        d["t_suffisant"] = bool(d["t_f132"] >= T_MIN)
        d["betas"] = bool(abs(d["beta_quotidien"]) <= BORNE_BETA and abs(d["beta_mensuel"]) <= BORNE_BETA)
        d["rotation_ok"] = bool(d["rotation"] < ROTATION_MAX)
        d["marge"] = bool(d["IR_net"] >= ref + MARGE_IR)
        d["eligible"] = d["t_suffisant"] and d["betas"] and d["rotation_ok"] and d["marge"]
        cand[ligne] = d
    admis = sorted((x for x in VARIANTES if cand[x]["eligible"]),
                   key=lambda x: (-cand[x]["IR_net"], cand[x]["frais"], x))
    return {"ligne": admis[0] if admis else F132, "IR_net_f132": ref, "candidats": cand}


# --- 4. Étapes -----------------------------------------------------------------------------------------------------------

def ecrire_json(chemin, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(f"{chemin.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


def controles() -> dict:
    """Calendrier, reproduction des prévisions de f-132, point dans le temps ; aucun rendement n'est lu."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu")
    calendrier = {}
    for ligne in CALCULEES:
        for annee in range(2017, 2027):
            ans, _ = estimations(ligne, annee)
            fin = fin_cibles_utilisees(ans)
            assert fin < VR.m(f"{annee}-01")
            calendrier.setdefault(ligne, {})[str(annee)] = str(fin)
    cles, Z, mc, S = RM.contexte("2020-12")
    preds = {p: predire(p, cles, Z, mc, S) for p in VALIDATION}
    for p in VALIDATION:
        ecrire_previsions(p, preds[p][0])
    reproduction = {p: ecart_previsions(preds[p][0][CONTROLE], RM.previsions(p, F132)) for p in VALIDATION}
    # point dans le temps : cibles après 2020-12 remplacées par du bruit, sans masque
    S_b = sommes(cles, Z, mc, bruit_des="2021-01")
    bruit = {}
    for p in VALIDATION:
        pb, _ = predire(p, cles, Z, mc, S_b)
        bruit[p] = {ligne: ecart_previsions(pb[ligne], preds[p][0][ligne]) for ligne in CALCULEES}
    # première formation de 2021 (fin 2020-12, cible 2021-01) : cibles dès 2021-01 en bruit contre cibles masquées
    p21, a21 = predire("test", cles, Z, mc, S, annees=(2021,), eom_seul="2020-12")
    p21b, _ = predire("test", cles, Z, mc, S_b, annees=(2021,), eom_seul="2020-12")
    bruit["formation_2021-01"] = {ligne: ecart_previsions(p21b[ligne], p21[ligne]) for ligne in CALCULEES}
    alphas = {**preds["v1718"][1], **preds["v1920"][1]}
    ok = all(v == 0.0 for v in reproduction.values()) and all(
        v == 0.0 for d in bruit.values() for v in d.values())
    out = {"regle": REGLE, "ecrit_le": datetime.now().isoformat(timespec="seconds"), "ok": bool(ok),
           "derniere_cible_lue_par_annee": calendrier, "estimations": tableau_estimations(),
           "reproduction_previsions_f132_ecart_max": reproduction, "point_dans_le_temps_ecart_max": bruit,
           "penalites_2017_2020": alphas,
           "lignes_formation_2021_01": int(len(p21[CONTROLE]))}
    ecrire_json(SORTIE / "controles.json", out)
    if not ok:
        raise SystemExit(f"contrôles échoués : {out}")
    return out


def tableau(bloc: str, lignes, notes: dict) -> pd.DataFrame:
    return pd.DataFrame([mesurer(bloc, ligne, notes) for ligne in lignes])


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés à part ; contrôle de VL de f-132 ; choix sur 2017-2020 regroupés."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert ctl["ok"], "lancer controles avant les simulations"
    debut = datetime.now().isoformat(timespec="seconds")
    res = lancer([(p, n) for p in VALIDATION for n in CALCULEES])
    notes = {}
    for r in res:
        if r["note"]:
            notes[r["ligne"]] = (notes.get(r["ligne"], "") + f" {r['periode']} : {r['note']}").strip()
    assert CONTROLE not in notes, notes
    vl = {p: ecart_vl(lire_serie(p, CONTROLE), lire_serie(p, F132)) for p in VALIDATION}
    ecrire_json(SORTIE / "controle_vl_validation.json", {"ecart_relatif_VL_max": vl, "debut": debut})
    assert all(v == 0.0 for v in vl.values()), vl
    lignes = CONTEXTE + VARIANTES
    for bloc in VALIDATION + ("2017-2020",):
        tableau(bloc, lignes, notes).to_csv(SORTIE / f"{'regroupe' if bloc == '2017-2020' else bloc}.csv", index=False)
    pd.concat([lire_serie(p, n)["annuel"] for p in VALIDATION for n in lignes if n not in notes]).to_csv(
        SORTIE / "annuel_2017_2020.csv", index=False)
    pd.concat([ic(p) for p in VALIDATION]).to_csv(SORTIE / "ic_validation.csv", index=False)
    choix = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 controle_vl_f132=vl, ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), test_lu=False,
                 config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    return choix


def choix_committe() -> dict:
    """choix.json existe, est suivi par git et n'a pas changé depuis son commit."""
    f = SORTIE / "choix.json"
    assert f.exists(), "pas de choix.json"
    assert not subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT,
                              capture_output=True, text=True).stdout.strip(), "choix.json modifié depuis le commit"
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT,
                          capture_output=True).returncode == 0, "choix.json non committé"
    return json.loads(f.read_text(encoding="utf-8"))


def test(numero: str) -> dict:
    """Lecture unique : contrôle de f-132 (prévisions puis VL), trois variantes, F04 et f-132 archivées."""
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": numero, "debut_lecture": datetime.now().isoformat(timespec="seconds"), "choix": choix["ligne"]}
    ecrire_json(f_h, h)
    cles, Z, mc, S = RM.contexte("2026-08")
    preds, alphas = predire("test", cles, Z, mc, S)
    ecrire_previsions("test", preds)
    h["reproduction_previsions_f132_ecart_max"] = ecart_previsions(preds[CONTROLE], RM.previsions("test", F132))
    p24, _ = predire("test", cles, Z, mc, S, annees=(2024,), eom_seul="2023-12")
    p24b, _ = predire("test", cles, Z, mc, sommes(cles, Z, mc, bruit_des="2024-01"), annees=(2024,),
                      eom_seul="2023-12")
    h["point_dans_le_temps_formation_2024-01"] = {n: ecart_previsions(p24b[n], p24[n]) for n in CALCULEES}
    h["penalites"] = alphas
    ecrire_json(f_h, h)
    assert h["reproduction_previsions_f132_ecart_max"] == 0.0, h
    assert all(v == 0.0 for v in h["point_dans_le_temps_formation_2024-01"].values()), h
    r0 = executer("test", CONTROLE)
    assert not r0["note"], r0
    h["ecart_relatif_VL_max_controle"] = ecart_vl(lire_serie("test", CONTROLE), lire_serie("test", F132))
    ecrire_json(f_h, h)
    assert h["ecart_relatif_VL_max_controle"] == 0.0, h
    res = lancer([("test", n) for n in VARIANTES])
    notes = {r["ligne"]: r["note"] for r in res if r["note"]}
    lignes = CONTEXTE + VARIANTES
    tableau("test", lignes, notes).to_csv(SORTIE / "test.csv", index=False)
    pd.concat([lire_serie("test", n)["annuel"] for n in lignes if n not in notes]).to_csv(
        SORTIE / "test_annuel.csv", index=False)
    ic("test").to_csv(SORTIE / "ic_test.csv", index=False)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return h


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("controles", "valider", "test"))
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "controles":
        print(json.dumps(controles(), ensure_ascii=False, indent=1, default=str)[:3000])
    elif x.etape == "valider":
        print(json.dumps(valider(), ensure_ascii=False, indent=1, default=str))
    else:
        assert x.lecture, "--lecture T.. obligatoire"
        print(json.dumps(test(x.lecture), ensure_ascii=False, indent=1, default=str))
