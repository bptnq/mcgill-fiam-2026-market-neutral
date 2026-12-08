"""Ridge de F04 selon la taille : f-200 à f-202 (règle du JOURNAL.md, 25/10 06:05, commit cfe6b4f).

    PYTHONPATH=src uv run python -m kit.ridge_taille controles             # reproduction, calendrier, point dans le temps
    PYTHONPATH=src uv run python -m kit.ridge_taille valider               # 2017-2018, 2019-2020, regroupés, choix.json
    PYTHONPATH=src uv run python -m kit.ridge_taille test --lecture T66    # refuse sans choix.json committé ; une lecture

Seul le score de F04 à 271 lignes change. `f-200` : Ridge appris sur la grande moitié par capitalisation, appliqué à
tous. `f-201` : un Ridge par moitié, rangs dans chaque moitié. `f-202` : Ridge de tout l'univers avec les interactions
des 20 variables les plus importantes du Ridge de F04 avec le rang de taille. Calendrier et grille de pénalité de F04.
Les étapes `controles` et `valider` ne lisent aucune cible ni aucun rendement postérieur à 2020-12.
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
from scipy.stats import rankdata

from . import backtest as B
from . import config as C
from . import controles as K
from . import f04 as F4
from . import lot_construction as LC
from . import modele as M
from . import optimisation as O
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "ridge_taille"
CACHE = C.CACHE / "ridge_taille"
REGLE = "JOURNAL.md, 25/10 06:05, commit cfe6b4f"
F04 = "F04"
CONTEXTE = "f-132_estimations"
KIT = "kit"                          # chemin « tout l'univers, 147 rangs » : doit redonner F04
VARIANTES = ("f-200_ridge_grands", "f-201_ridge_deux_moities", "f-202_interactions_taille")
SIMULEES = (F04,) + VARIANTES
LIGNES = (F04, CONTEXTE) + VARIANTES
ANNEES = {"v1718": (2017, 2018), "v1920": (2019, 2020), "test": tuple(C.ANNEES_TEST)}
VALIDATION = ("v1718", "v1920")
N_INTERACTIONS = 20
TAILLE = "market_equity"
FIN_VALIDATION = "2020-12"
TOL_PREV = 0.9999
TOL_REPRISE = 0.005
TOL_PIT = 1e-10
T_MIN, MARGE_IR, BORNE_BETA, ROTATION_MAX = 1.5, 0.10, 0.10, 400.0


def ecrire_json(chemin, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


# --- 1. Données, segments, sommes mensuelles ------------------------------------------------------------------------

def donnees() -> dict:
    """Rangs du kit, capitalisation du mois de formation, cible ; tout aligné sur cache/rangs_cles.parquet."""
    cles, X, caracs = M.rangs_mensuels()
    me = VR.colonnes_panel(["me"])["me"].to_numpy(dtype=np.float64)
    eom = VR.mois(cles["eom"])
    return {"cles": cles, "X": X, "caracs": list(caracs), "me": me, "eom": eom,
            "mc": eom + np.timedelta64(1, "M"), "y": cles["ret_exc_lead1m"].to_numpy(dtype=np.float64),
            "k_taille": list(caracs).index(TAILLE)}


def grande_moitie(me: np.ndarray, eom: np.ndarray) -> np.ndarray:
    """Vrai si la capitalisation du mois atteint la médiane du mois (toutes les lignes du mois, cible ou non)."""
    out = np.zeros(len(me), dtype=bool)
    for idx in pd.Series(np.arange(len(me))).groupby(np.asarray(eom)).indices.values():
        out[idx] = me[idx] >= np.median(me[idx])
    return out


def elargir(X: np.ndarray, k_taille: int, i: np.ndarray) -> np.ndarray:
    """Les 147 rangs des lignes i, puis leurs 147 produits par le rang de taille."""
    b = X[i].astype(np.float64)
    return np.hstack([b, b * b[:, [k_taille]]])


def sommes(X: np.ndarray, k_taille: int, y: np.ndarray, mc: np.ndarray, garder: np.ndarray,
           taille_bloc: int = 4000) -> VR.Sommes:
    """Sommes mensuelles de VR.Sommes (poids 1) sur les lignes `garder` dont la cible est connue, entrées élargies."""
    S = object.__new__(VR.Sommes)
    ok = garder & ~np.isnan(y)
    S.mois = np.unique(mc[ok])
    m, p = len(S.mois), 2 * X.shape[1]
    S.n, S.sy, S.syy = np.zeros(m), np.zeros(m), np.zeros(m)
    S.sx, S.sxy, S.sxx = np.zeros((m, p)), np.zeros((m, p)), np.zeros((m, p, p))
    lignes = np.flatnonzero(ok)
    ordre = lignes[np.argsort(mc[lignes], kind="stable")]
    coupes = np.searchsorted(mc[ordre], S.mois, side="right")
    debut = 0
    for k, fin in enumerate(coupes):
        idx = ordre[debut:fin]
        debut = fin
        for a in range(0, len(idx), taille_bloc):
            i = idx[a:a + taille_bloc]
            b, yy = elargir(X, k_taille, i), y[i]
            S.n[k] += len(i)
            S.sy[k] += yy.sum()
            S.syy[k] += yy @ yy
            S.sx[k] += b.sum(0)
            S.sxy[k] += b.T @ yy
            S.sxx[k] += b.T @ b
    return S


def sous(t: dict, cols: list[int]) -> dict:
    """Sommes restreintes aux colonnes `cols`."""
    c = np.asarray(cols)
    return {**t, "sx": t["sx"][c], "sxy": t["sxy"][c], "sxx": t["sxx"][np.ix_(c, c)]}


def ajouter(a: dict, b: dict) -> dict:
    """Sommes de deux ensembles de lignes disjoints."""
    return {k: (a[k] + b[k] if k != "mois" else max(a[k], b[k])) for k in a}


class Parties:
    """Sommes de la grande et de la petite moitié ; modèles gardés en mémoire."""

    def __init__(self, d: dict, fin_cibles: str, garder_cache: bool = False):
        y = d["y"].copy()
        y[d["mc"] > VR.m(fin_cibles)] = np.nan
        self.d, self.gm, self.p = d, grande_moitie(d["me"], d["eom"]), d["X"].shape[1]
        self.S = {}
        for seg, masque in (("grands", self.gm), ("petits", ~self.gm)):
            f = CACHE / f"sommes_{fin_cibles}_{seg}.pkl"
            if garder_cache and f.exists():
                self.S[seg] = pickle.loads(f.read_bytes())
                continue
            self.S[seg] = sommes(d["X"], d["k_taille"], y, d["mc"], masque)
            if garder_cache:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f.name + ".tmp")
                tmp.write_bytes(pickle.dumps(self.S[seg]))
                os.replace(tmp, f)
        self.modeles = {}

    def total(self, segment: str, debut, fin, cols: list[int]) -> dict:
        if segment == "tous":
            t = ajouter(self.S["grands"].total(debut, fin), self.S["petits"].total(debut, fin))
        else:
            t = self.S[segment].total(debut, fin)
        return sous(t, cols)


# --- 2. Modèles, calendrier de F04 ----------------------------------------------------------------------------------------

def calendrier(annee: int) -> dict:
    """Fenêtres du modèle qui prévoit `annee`, comme F04 : 2017-2018 à la pénalité du modèle de 2021."""
    if annee in (2017, 2018):
        return {"fin_train": VR.m(f"{annee - 1}-12"), "penalite_de": 2021}
    a = 2021 if annee in (2019, 2020) else annee
    return {"fin_train": VR.m(f"{a - 3}-12"), "debut_val": VR.m(f"{a - 2}-01"), "fin_val": VR.m(f"{a - 1}-12")}


def importance(parts: Parties, annee: int) -> list[int]:
    """Les 20 variables du Ridge de F04 (même fenêtre, même pénalité) au plus grand |coefficient standardisé|, sans la taille."""
    b = np.abs(ajuster(parts, "tous", KIT, annee)["b"])
    ordre = [int(k) for k in np.argsort(-b, kind="stable") if k != parts.d["k_taille"]]
    return ordre[:N_INTERACTIONS]


def colonnes(parts: Parties, ligne: str, annee: int) -> list[int]:
    """Entrées du modèle : les 147 rangs, plus 20 interactions pour f-202."""
    base = list(range(parts.p))
    if ligne != VARIANTES[2]:
        return base
    return base + [parts.p + k for k in importance(parts, annee)]


def ajuster(parts: Parties, segment: str, ligne: str, annee: int) -> dict:
    """Ridge d'une ligne et d'un segment pour l'année prédite, pénalité choisie comme le kit (grille de 91)."""
    cle = (segment, ligne, annee)
    if cle in parts.modeles:
        return parts.modeles[cle]
    cal = calendrier(annee)
    cols = colonnes(parts, ligne, annee)
    tr = parts.total(segment, VR.DEBUT_TRAIN, cal["fin_train"], cols)
    if "penalite_de" in cal:
        alpha = ajuster(parts, segment, ligne, cal["penalite_de"])["alpha"]
        mod = VR.ajuster(tr, alpha=alpha)
        fin_info = VR.m(FIN_VALIDATION)
    else:
        mod = VR.ajuster(tr, parts.total(segment, cal["debut_val"], cal["fin_val"], cols))
        fin_info = cal["fin_val"]
    mod.update(cols=cols, fin_train=str(cal["fin_train"]), fin_information=str(fin_info))
    parts.modeles[cle] = mod
    return mod


def prevoir(d: dict, indices: np.ndarray, mod: dict) -> np.ndarray:
    """Prévision brute, en unités de rendement."""
    Z = elargir(d["X"], d["k_taille"], indices)[:, mod["cols"]]
    return ((Z - mod["mu"]) / mod["sd"]) @ mod["b"] + mod["ym"]


def rang_centre(s: np.ndarray, groupes: np.ndarray) -> np.ndarray:
    """Rang moyen dans chaque groupe, ramené à [-1, 1] : (r - (n+1)/2) / ((n-1)/2)."""
    out = np.zeros(len(s))
    for idx in pd.Series(np.arange(len(s))).groupby(groupes).indices.values():
        n = len(idx)
        if n > 1:
            out[idx] = (rankdata(s[idx]) - (n + 1) / 2) / ((n - 1) / 2)
    return out


def lignes_annee(d: dict, periode: str, annee: int) -> np.ndarray:
    """Toutes les lignes qui ciblent `annee` (formations jusqu'en 2026-07 au test)."""
    idx = np.flatnonzero((d["mc"] >= VR.m(f"{annee}-01")) & (d["mc"] <= VR.m(f"{annee}-12")))
    if periode == "test":
        idx = idx[d["eom"][idx] <= VR.m("2026-07")]
    return idx


def score_annee(parts: Parties, ligne: str, annee: int, idx: np.ndarray) -> tuple[np.ndarray, dict]:
    """Score des lignes idx et journal des modèles."""
    d, gm = parts.d, parts.gm[idx]
    if ligne in (KIT, VARIANTES[2]):
        mod = ajuster(parts, "tous", ligne, annee)
        mods = {"tous": mod}
        s = prevoir(d, idx, mod)
    elif ligne == VARIANTES[0]:
        mod = ajuster(parts, "grands", ligne, annee)
        mods = {"grands": mod}
        s = prevoir(d, idx, mod)
    elif ligne == VARIANTES[1]:
        mods = {seg: ajuster(parts, seg, ligne, annee) for seg in ("grands", "petits")}
        brut = np.where(gm, prevoir(d, idx, mods["grands"]), prevoir(d, idx, mods["petits"]))
        groupes = np.char.add(d["eom"][idx].astype(str), np.where(gm, "|g", "|p"))
        s = rang_centre(brut, groupes)
    else:
        raise ValueError(ligne)
    journal = {"annee": annee, "lignes": int(len(idx)), "grande_moitie": int(gm.sum())}
    for seg, mod in mods.items():
        journal[seg] = {"alpha": mod["alpha"], "fin_train": mod["fin_train"], "fin_information": mod["fin_information"],
                        "n_train": int(mod["n_train"]), "mois_train": int(mod["mois_train"])}
    if ligne == VARIANTES[2]:
        journal["interactions"] = [d["caracs"][c - parts.p] for c in mods["tous"]["cols"][parts.p:]]
    return s, journal


def previsions_parties(parts: Parties, periode: str, ligne: str, annees=None) -> tuple[pd.DataFrame, list]:
    """Scores d'une ligne sur une période, depuis des sommes données (sert aussi aux contrôles)."""
    d = parts.d
    morceaux, journal = [], []
    for annee in annees or ANNEES[periode]:
        idx = lignes_annee(d, periode, annee)
        s, j = score_annee(parts, ligne, annee, idx)
        if periode == "test":
            assert all(VR.m(m[k]) < VR.m(f"{annee}-01") for m in j.values() if isinstance(m, dict)
                       for k in ("fin_train", "fin_information")), (ligne, annee, j)
        else:
            assert all(VR.m(m["fin_information"]) <= VR.m(FIN_VALIDATION) for m in j.values() if isinstance(m, dict))
        out = d["cles"].loc[idx, ["permno", "eom"]].copy()
        out["ridge"] = s
        out["grande_moitie"] = parts.gm[idx]
        morceaux.append(out)
        journal.append(j)
    return pd.concat(morceaux, ignore_index=True), journal


def chemin_previsions(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def calculer_previsions(periode: str, d: dict | None = None) -> dict:
    """Scores des trois variantes (et du chemin kit) sur la période, gardés dans le cache ; journal des modèles."""
    d = d or donnees()
    parts = Parties(d, FIN_VALIDATION if periode != "test" else "2026-08", garder_cache=True)
    journaux = {}
    for ligne in (KIT,) + VARIANTES:
        pred, journaux[ligne] = previsions_parties(parts, periode, ligne)
        f = chemin_previsions(periode, ligne)
        f.parent.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(f, index=False)
    ecrire_json(SORTIE / f"modeles_{periode}.json", journaux)
    return journaux


def previsions(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions d'une ligne : F04 et f-132 lues là où elles sont gardées, les variantes dans le cache."""
    if ligne == F04:
        return RM.previsions_f04(periode)
    if ligne == CONTEXTE:
        return pd.read_parquet(RM.CACHE / "previsions" / f"{periode}_{CONTEXTE}.parquet")
    return pd.read_parquet(chemin_previsions(periode, ligne))


# --- 3. Contrôles avant toute simulation ------------------------------------------------------------------------------------

def bruiter(d: dict, cibles_apres: str, lignes_apres: str, graine: int = 20261025) -> dict:
    """Copie des données : cibles des mois cibles après `cibles_apres`, et lignes des mois après `lignes_apres`, en bruit."""
    rng = np.random.default_rng(graine)
    y, X, me = d["y"].copy(), d["X"].copy(), d["me"].copy()
    fy = d["mc"] > VR.m(cibles_apres)
    y[fy] = rng.normal(0.0, 0.2, fy.sum())
    fl = d["eom"] > VR.m(lignes_apres)
    X[fl] = rng.uniform(-1.0, 1.0, (fl.sum(), X.shape[1])).astype(X.dtype)
    me[fl] = rng.lognormal(7.0, 2.0, fl.sum())
    return {**d, "y": y, "X": X, "me": me}


def ecart_previsions(a: pd.DataFrame, b: pd.DataFrame) -> float:
    m = a.merge(b, on=["permno", "eom"], validate="one_to_one")
    assert len(m) == len(a) == len(b)
    return float(np.max(np.abs(m["ridge_x"] - m["ridge_y"])))


def controle_pit(d: dict, cibles_apres: str, lignes_apres: str, periodes_annees: list, fin_reference: str) -> dict:
    """Prévisions identiques quand les cibles et les lignes futures sont du bruit, calculées sans masque des cibles."""
    ref = Parties(d, fin_reference)
    brt = Parties(bruiter(d, cibles_apres, lignes_apres), "2026-08")
    out = {}
    for periode, annees in periodes_annees:
        for ligne in (KIT,) + VARIANTES:
            a, ja = previsions_parties(ref, periode, ligne, annees)
            b, jb = previsions_parties(brt, periode, ligne, annees)
            if periode == "test":
                premier = a["eom"].min()
                a, b = a[a["eom"] == premier], b[b["eom"] == premier]
            ecart = ecart_previsions(a, b)
            memes = [x.get("interactions") for x in ja] == [x.get("interactions") for x in jb]
            out[f"{periode} {annees} {ligne}"] = {"ecart_max": ecart, "memes_interactions": memes,
                                                  "ok": bool(ecart <= TOL_PIT and memes)}
    return out


def controle_reproduction(periode: str) -> dict:
    """Le chemin kit redonne les prévisions de F04 (corrélation de rang mensuelle) et sa pénalité."""
    a = pd.read_parquet(chemin_previsions(periode, KIT))
    b = previsions(periode, F04)
    m = a.merge(b, on=["permno", "eom"], validate="one_to_one", suffixes=("", "_f04"))
    rho = m.groupby("eom")[["ridge", "ridge_f04"]].apply(lambda g: g["ridge"].corr(g["ridge_f04"], method="spearman"))
    return {"lignes": len(a), "lignes_f04": len(b), "communes": len(m), "rho_min": float(rho.min()),
            "ecart_abs_max": float((m["ridge"] - m["ridge_f04"]).abs().max()),
            "ok": bool(len(m) == len(a) == len(b) and rho.min() >= TOL_PREV)}


def controles() -> dict:
    """Reproduction de F04, calendrier, point dans le temps : avant toute simulation et tout IC."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu")
    d = donnees()
    journaux = {p: calculer_previsions(p, d) for p in VALIDATION}
    alpha_kit = float(next(x["alpha_ridge"] for x in json.loads((C.SORTIES / "modele_journal.json").read_text())
                           if int(x["annee_test"]) == 2021))
    repro = {p: controle_reproduction(p) for p in VALIDATION}
    alphas = {p: [j["tous"]["alpha"] for j in journaux[p][KIT]] for p in VALIDATION}
    repro["alpha_kit_2021"] = alpha_kit
    repro["alphas_chemin_kit"] = alphas
    repro["ok_alpha"] = bool(all(abs(a - alpha_kit) <= 1e-9 * alpha_kit for v in alphas.values() for a in v))
    cal = {}
    for a in list(range(2017, 2027)):
        c = calendrier(a)
        if "fin_val" in c:
            assert VR.DEBUT_TRAIN < c["fin_train"] < c["debut_val"] <= c["fin_val"] < VR.m(f"{max(a, 2021)}-01")
        cal[a] = {k: str(v) for k, v in c.items()}
    pit_v = controle_pit(d, FIN_VALIDATION, "2020-11", [("v1718", None), ("v1920", None)], FIN_VALIDATION)
    pit_t = controle_pit(d, FIN_VALIDATION, "2020-12", [("test", (2021,))], FIN_VALIDATION)
    gm = grande_moitie(d["me"], d["eom"])
    part = pd.Series(gm).groupby(np.asarray(d["eom"])).mean()
    out = {"regle": REGLE, "ecrit_le": datetime.now().isoformat(timespec="seconds"), "reproduction_F04": repro,
           "calendrier": cal, "point_dans_le_temps_validation": pit_v, "point_dans_le_temps_2021": pit_t,
           "part_grande_moitie": {"min": float(part.min()), "max": float(part.max())},
           "variables": len(d["caracs"]), "taille": TAILLE}
    out["ok"] = bool(all(repro[p]["ok"] for p in VALIDATION) and repro["ok_alpha"]
                     and all(x["ok"] for x in pit_v.values()) and all(x["ok"] for x in pit_t.values()))
    ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit("contrôles échoués : voir sorties/ridge_taille/controles.json")
    return out


# --- 4. Simulations ---------------------------------------------------------------------------------------------------------

def chemin_serie(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def lire_serie(periode: str, ligne: str) -> dict:
    """Série d'une ligne ; f-132 vient des séries gardées de kit.ridge_moyenne."""
    if ligne == CONTEXTE:
        return RM.lire_serie(periode, CONTEXTE)
    return pickle.loads(chemin_serie(periode, ligne).read_bytes())


def simuler(periode: str, ligne: str) -> dict:
    """Une ligne dans le moteur de F04 à 271 lignes (processus à part) ; seul le score change."""
    pred = previsions(periode, ligne)[["permno", "eom", "ridge"]]
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    pp, options = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert options["famille"] == "equilibre" and options["rendement_total"]
    d = {"periode": periode, "ligne": ligne, "note": ""}
    try:
        res, obj = F4.simuler("equilibre", True, periode, prep, pp=pp, nom=ligne)
    except K.Violation as e:
        d["note"] = f"refusé par les contrôles : {e}"
        return d
    d.update(F4.mesurer(res, obj))
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    serie = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
             "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}
    f = chemin_serie(periode, ligne)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_bytes(pickle.dumps(serie))
    os.replace(tmp, f)
    return d


def lancer(travaux: list[tuple[str, str]]) -> list[dict]:
    """Simulations en parallèle, chacune dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(8, len(travaux)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(simuler, p, n) for p, n in travaux]
        return [f.result() for f in futurs]


def joindre(ligne: str) -> dict:
    """2017-2018 et 2019-2020 bout à bout, sans leurs constructions initiales."""
    a, b = (lire_serie(p, ligne) for p in VALIDATION)
    assert a["jour"].index.max() < b["jour"].index.min()
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def serie_periode(periode: str, ligne: str) -> dict:
    return joindre(ligne) if periode == "2017-2020" else lire_serie(periode, ligne)


def mesures_serie(periode: str, ligne: str) -> dict:
    """Mesures d'une série gardée (f-132, ou le regroupement), formule de rotation du moteur."""
    s = serie_periode(periode, ligne)
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    return {"periode": periode, "ligne": ligne, "note": "", **d}


def ajouter_t(table: pd.DataFrame, periode: str) -> pd.DataFrame:
    """Différence mensuelle nette contre F04 et son t."""
    t = table.copy()
    ref = serie_periode(periode, F04)["jour"]
    for i, ligne in t["ligne"].items():
        if ligne == F04 or (isinstance(t.loc[i, "note"], str) and t.loc[i, "note"]):
            continue
        for k, v in F4.t_contre(serie_periode(periode, ligne)["jour"], ref).items():
            t.loc[i, k] = v
    return t


def tableau_periode(periode: str, simulees: list[dict]) -> pd.DataFrame:
    """F04, f-132 (contexte) et les variantes sur une période."""
    lignes = {d["ligne"]: d for d in simulees if d["periode"] == periode}
    lignes[CONTEXTE] = mesures_serie(periode, CONTEXTE)
    return ajouter_t(pd.DataFrame([lignes[n] for n in LIGNES]), periode)


# --- 5. IC des scores -------------------------------------------------------------------------------------------------------

def ic(periode: str) -> pd.DataFrame:
    """IC de rang mensuel des scores contre ret_exc_lead1m, sur tout l'univers et sur la grande moitié."""
    cles = pd.read_parquet(C.CACHE / "rangs_cles.parquet")[["permno", "eom", "ret_exc_lead1m"]]
    gm = pd.read_parquet(chemin_previsions(periode, KIT))[["permno", "eom", "grande_moitie"]]
    out = []
    for ligne in LIGNES:
        p = previsions(periode, ligne)[["permno", "eom", "ridge"]].merge(cles, on=["permno", "eom"], validate="one_to_one")
        p = p.merge(gm, on=["permno", "eom"], validate="one_to_one").dropna(subset=["ret_exc_lead1m"])
        for nom, q in (("univers", p), ("grande_moitie", p[p["grande_moitie"]])):
            mens = q.groupby("eom")[["ridge", "ret_exc_lead1m"]].apply(
                lambda g: g["ridge"].corr(g["ret_exc_lead1m"], method="spearman")).dropna()
            out.append({"periode": periode, "ligne": ligne, "echantillon": nom, "IC": float(mens.mean()),
                        "t_IC": float(mens.mean() / mens.std() * np.sqrt(len(mens))), "mois": len(mens)})
    return pd.DataFrame(out)


# --- 6. Choix, validation, test -------------------------------------------------------------------------------------------

def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 06:05 : aucun refus, t >= 1,5, bêtas dans ±0,10, rotation < 400 %, IR net >= F04 + 0,10."""
    t = reg.set_index("ligne")
    ref = float(t.loc[F04, "IR_net"])
    cand = {}
    for v in VARIANTES:
        r = t.loc[v]
        refuse = isinstance(r["note"], str) and bool(r["note"])
        c = {"refuse": refuse}
        if not refuse:
            c.update({k: float(r[k]) for k in ("IR_net", "t_diff", "beta_quotidien", "beta_mensuel",
                                                "rotation_9.3_%/an", "frais_%VL/an", "IR_cash_net")})
            c["t_suffisant"] = c["t_diff"] >= T_MIN
            c["betas"] = abs(c["beta_quotidien"]) <= BORNE_BETA and abs(c["beta_mensuel"]) <= BORNE_BETA
            c["rotation"] = c["rotation_9.3_%/an"] < ROTATION_MAX
            c["marge"] = c["IR_net"] >= ref + MARGE_IR
        c["eligible"] = bool(not refuse and c["t_suffisant"] and c["betas"] and c["rotation"] and c["marge"])
        cand[v] = c
    admis = sorted((v for v in VARIANTES if cand[v]["eligible"]),
                   key=lambda v: (-cand[v]["IR_net"], cand[v]["frais_%VL/an"], v))
    return {"ligne": admis[0] if admis else F04, "IR_net_F04": ref, "candidats": cand}


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés à part, regroupés ; choix.json avant le test."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert ctl["ok"], "contrôles échoués"
    simulees = lancer([(p, n) for p in VALIDATION for n in SIMULEES])
    for p in VALIDATION:
        table = tableau_periode(p, simulees)
        O.ecrire_atomique(table, SORTIE / f"{p}.csv")
        f04 = float(table.set_index("ligne").loc[F04, "IR_net"])
        archive = float(pd.read_csv(F4.SORTIE / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"])
        if abs(f04 - archive) > TOL_REPRISE:
            raise SystemExit(f"F04 recalculée ne redonne pas l'archive sur {p} : {f04} contre {archive}")
    notes = {n: " ; ".join(d["note"] for d in simulees if d["ligne"] == n and d["note"]) for n in LIGNES}
    reg = ajouter_t(pd.DataFrame([{"periode": "2017-2020", "ligne": n, "note": notes[n]} if notes[n]
                                  else mesures_serie("2017-2020", n) for n in LIGNES]), "2017-2020")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    O.ecrire_atomique(pd.concat([lire_serie(p, n)["annuel"].assign(ligne=n, periode=p)
                                 for p in VALIDATION for n in LIGNES if not notes[n]], ignore_index=True),
                      SORTIE / "annuel_2017_2020.csv")
    O.ecrire_atomique(pd.concat([ic(p) for p in VALIDATION], ignore_index=True), SORTIE / "ic_validation.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"), test_lu=False,
                 config_py="inchangé", empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"))
    ecrire_json(SORTIE / "choix.json", choix)
    return choix


def choix_committe() -> dict:
    """choix.json existe, est suivi par git et sans modification ; sinon refus."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json")
    sale = subprocess.run(["git", "status", "--porcelain", "--", str(f)], capture_output=True, text=True).stdout
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], capture_output=True).returncode == 0
    if sale.strip() or not suivi:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test(numero: str) -> dict:
    """Lecture unique du test pour F04, f-132 et les trois variantes."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": numero, "debut_lecture": datetime.now().isoformat(timespec="seconds"), "lignes": list(LIGNES)}
    ecrire_json(f_h, h)
    d = donnees()
    calculer_previsions("test", d)
    h["reproduction_F04_test"] = controle_reproduction("test")
    h["point_dans_le_temps_2024"] = controle_pit(d, "2023-12", "2023-12", [("test", (2024,))], "2023-12")
    ecrire_json(f_h, h)
    simulees = lancer([("test", n) for n in SIMULEES])
    table = tableau_periode("test", simulees)
    O.ecrire_atomique(table, SORTIE / "test.csv")
    refus = set(table.loc[table["note"].fillna("").astype(str) != "", "ligne"])
    O.ecrire_atomique(pd.concat([lire_serie("test", n)["annuel"].assign(ligne=n, periode="test") for n in LIGNES
                                 if n not in refus], ignore_index=True), SORTIE / "test_annuel.csv")
    O.ecrire_atomique(ic("test"), SORTIE / "ic_test.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return h


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("controles", "valider", "test"))
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "controles":
        print(json.dumps(controles()["ok"]))
    elif x.etape == "valider":
        print(json.dumps(valider(), ensure_ascii=False, indent=1, default=str))
    else:
        if not x.lecture:
            raise SystemExit("--lecture obligatoire")
        print(json.dumps(test(x.lecture), ensure_ascii=False, indent=1, default=str))
