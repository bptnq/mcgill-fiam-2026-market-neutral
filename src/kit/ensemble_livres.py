"""Mélange de livres cibles sur F04 à 271 lignes (règle du 25/10, « 06:10 », JOURNAL.md, commit d7622c3).

    PYTHONPATH=src uv run python -m kit.ensemble_livres controles            # 100 % F04, 100 % f-132, point dans le temps
    PYTHONPATH=src uv run python -m kit.ensemble_livres valider              # f-210 à f-212 sur 2017-2018 et 2019-2020
    PYTHONPATH=src uv run python -m kit.ensemble_livres test --lecture T67   # refuse sans choix.json committé

Trois composantes, toutes au moteur de F04 (trois tranches équilibrées, rendement total) : F04, f-132 (prévision
moyenne des trois dernières estimations annuelles du Ridge) et f-172 (prévision de F04, expositions Arcana estimées
ramenées à moitié). Chaque composante calcule sa cible sur son propre livre virtuel : le livre tenu, réparti ligne par
ligne au prorata de ce que chaque composante demandait à la formation précédente. Le livre échangé est le mélange
M = somme des λ_i c_i, contrôlé et exécuté exactement comme la cible de F04. Une garde coupe les plus petites lignes
nouvelles si les tranches devaient tenir plus de 490 lignes.
Les étapes `controles` et `valider` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import expositions_arcana as XA
from . import f04 as F4
from . import f04_neutralite as FN
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import ridge_moyenne as RM
from . import rythmes as RY

SORTIE = C.SORTIES / "ensemble_livres"
CACHE = C.CACHE / "ensemble_livres"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, mélange de livres cibles, 25/10 « 06:10 » (commit d7622c3)"
REFERENCE = "F04"
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
GARDE_LIGNES = 490                                # 10 lignes sous les 500 du mandat
COMPOSANTES = ("F04", "f-132", "f-172")
TIERS = 1.0 / 3.0
VARIANTES = {"f-210_f04_f132": {"F04": 0.5, "f-132": 0.5},
             "f-211_f04_f172": {"F04": 0.5, "f-172": 0.5},
             "f-212_trois": {"F04": TIERS, "f-132": TIERS, "f-172": TIERS}}
CANDIDATS = list(VARIANTES)
# contrôles : un mélange à 100 % d'une composante, les trois cibles calculées
CONTROLES = {"F04_100": {"F04": 1.0, "f-132": 0.0, "f-172": 0.0},
             "f-132_100": {"F04": 0.0, "f-132": 1.0, "f-172": 0.0}}
POIDS = {**VARIANTES, **CONTROLES}
# séries archivées des composantes (lues, jamais réécrites)
ARCHIVES = {"F04": (C.CACHE / "f04" / "series", "f-110_etale3_equilibre"),
            "f-132": (C.CACHE / "ridge_moyenne" / "series", "f-132_estimations"),
            "f-172": (C.CACHE / "expositions_arcana" / "series", "f-172_arcana_moitie")}
CONTEXTE = ("F04", "f-132", "f-172")
COUPURE_PIT = "2017-03-31"
FIN_PIT = "2017-06-30"

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Mélange ------------------------------------------------------------------------------------------------------

def repartir(w: np.ndarray, cibles: np.ndarray | None, melange: np.ndarray | None) -> np.ndarray:
    """Livres virtuels (composantes x titres) : v_i,j = w_j x c_i,j / M_j ; zéro là où M_j = 0 ou sans formation passée."""
    if cibles is None:
        return np.zeros((0, len(w)))
    v = np.zeros_like(cibles)
    nz = melange != 0
    v[:, nz] = w[nz] * (cibles[:, nz] / melange[nz])
    return v


def melanger(lam: np.ndarray, cibles: np.ndarray) -> np.ndarray:
    """M = somme des λ_i c_i, dans l'ordre des composantes (à λ = (1, 0, ...), M est c_0 bit pour bit)."""
    m = lam[0] * cibles[0]
    for i in range(1, len(lam)):
        m = m + lam[i] * cibles[i]
    return m


def garder_lignes(m: np.ndarray, w: np.ndarray, ctx: dict, nav: float, pp: C.ParamsPortefeuille,
                  maximum: int = GARDE_LIGNES) -> tuple[np.ndarray, int]:
    """Union des lignes de w et de m au plus `maximum` : coupe des plus petites lignes nouvelles de m, jambes ramenées
    à leur total au prorata sous le plafond de F04, puis bêta et styles annulés par f04.equilibrer. Rend (m, coupées)."""
    if int((m != 0).sum()) < C.MANDAT.n_min:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : mélange de {int((m != 0).sum())} lignes")
    union = int(((m != 0) | (w != 0)).sum())
    if union <= maximum:
        return m, 0
    nouvelles = np.flatnonzero((m != 0) & (w == 0))
    a_couper = union - maximum
    if len(nouvelles) < a_couper:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : {union} lignes pendant les tranches, garde impossible")
    ordre = nouvelles[np.lexsort((nouvelles, np.abs(m[nouvelles])))]
    out = m.copy()
    out[ordre[:a_couper]] = 0.0
    plafond = F4.plafond_lignes(ctx, nav, pp)
    for sens in (1.0, -1.0):
        avant = m[sens * m > 0].sum() * sens
        j = np.flatnonzero(sens * out > 0)
        out[j] = sens * PF.plafonner(np.abs(out[j]), plafond[j], avant)
    out = F4.equilibrer(out, np.zeros(len(out), dtype=bool), F4.matrice_expositions(ctx), plafond)
    return out, a_couper


class Melange:
    """Cibles des composantes sur leurs livres virtuels, mélange, garde du nombre de lignes (le cibleur de f-110)."""

    def __init__(self, poids: dict, contextes: dict):
        self.noms = [n for n in COMPOSANTES if n in poids]
        self.lam = np.array([float(poids[n]) for n in self.noms])
        self.contextes = contextes
        self.cibles_prec, self.melange_prec = None, None
        self.journal = []          # (séance, lignes de M, union pendant les tranches, coupées, brut de M)

    def cibler(self, ctx, w, nav, pp):
        f = ctx["seance"]
        v = repartir(w, self.cibles_prec, self.melange_prec)
        cibles = []
        for i, n in enumerate(self.noms):
            vi = v[i] if len(v) else np.zeros(len(w))
            ci, _ = PF.cibles(self.contextes[n][f], vi, nav, pp)
            cibles.append(ci)
        cibles = np.array(cibles)
        m = melanger(self.lam, cibles)
        self.cibles_prec, self.melange_prec = cibles, m
        union = int(((m != 0) | (w != 0)).sum())
        m, coupees = garder_lignes(m, w, ctx, nav, pp)
        self.journal.append((f, int((m != 0).sum()), union, coupees, float(np.abs(m).sum())))
        return m, {"lignes_melange": int((m != 0).sum()), "coupees": coupees}


# --- 2. Contextes et simulation ----------------------------------------------------------------------------------------

def preparer(periode: str) -> dict:
    """backtest.preparer avec la prévision de F04 (ridge_moyenne lit le dépôt principal si le worktree n'a pas le fichier)."""
    return B.preparer(RM.previsions_f04(periode), "ridge", debut=PERIODES[periode][0])


def contexte_signal(prep: dict, pred: pd.DataFrame) -> dict:
    """Contextes mensuels de F04 dont seul le signal change ; l'univers doit rester le même (styles identiques)."""
    dates = prep["dates"]
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    out = {}
    for eom, g in pred.groupby("eom"):
        f = int(np.searchsorted(dates, eom, side="right"))
        if f not in prep["formations"]:
            continue
        ctx = prep["formations"][f]
        s = np.full(len(prep["permnos"]), np.nan)
        gp = g[g["permno"].isin(j_de)]
        s[gp["permno"].map(j_de).to_numpy()] = gp["ridge"].to_numpy()
        if not np.array_equal(np.isnan(s), np.isnan(ctx["signal"])):
            raise ValueError(f"f-132 : couverture différente de F04 à la formation {dates[f]:%Y-%m-%d}")
        out[f] = {**ctx, "signal": s}
    if set(out) != set(prep["formations"]):
        raise ValueError("f-132 : formations différentes de F04")
    return out


def contextes(periode: str, prep: dict) -> dict:
    """{composante : {séance de formation : contexte marqué}} pour F04, f-132 et f-172."""
    p132 = {**prep, "formations": contexte_signal(prep, RM.previsions(periode, "f-132_estimations"))}
    p172 = XA.enrichir(prep, "f-172_arcana_moitie", XA.estimations(periode, prep))
    return {"F04": LC.formations_periode(prep), "f-132": LC.formations_periode(p132),
            "f-172": LC.formations_periode(p172)}


def params() -> C.ParamsPortefeuille:
    pp, opts = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert opts["famille"] == "equilibre" and opts["rendement_total"] and opts["tranches"] == F4.TRANCHES
    return pp


def simuler(ligne: str, periode: str, prep: dict, ctxs: dict, fin: str | None = None,
            lignes: list | None = None) -> tuple[dict, object, Melange]:
    """Une ligne (variante ou contrôle) au moteur de F04 : une poche, trois tranches équilibrées, cible mélangée."""
    fin = fin or PERIODES[periode][1]
    s1 = int(np.searchsorted(prep["dates"], pd.Timestamp(fin), side="right")) - 1
    mensuel = ctxs["F04"]
    assert min(mensuel) == F4.bornes(prep["dates"], periode)[0]
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    mel = Melange(POIDS[ligne], ctxs)
    obj = F4.EtaleEquilibre(F4.TRANCHES, cibler=mel.cibler)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    res = MR.simuler(prep, [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], params(), C.ParamsCouts(),
                     nom=ligne, fin=fin, rendement_total=True, lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj, mel


# --- 3. Mesures ------------------------------------------------------------------------------------------------------

def mesurer_serie(s: dict) -> dict:
    """Mesures de kit.f04 sur une série (rotation 9.3 sans la construction initiale), frais, part propre 14 facteurs."""
    out = LC.mesurer(s, s["initiales"])
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(s["jour"]["n"].max())
    reg = XA.regression(s["jour"], FN.facteurs_arcana(False))
    out.update({"R2_%_14": reg["R2_%"], "part_propre_%/an_14": reg["part_propre_%/an"],
                "t_part_propre_14": reg["t_part_propre"]})
    return out


def garder(res: dict, obj, mel: Melange | None, ligne: str, periode: str) -> dict:
    jo = pd.DataFrame(mel.journal, columns=["seance", "lignes_melange", "union", "coupees", "brut_melange"]) \
        if mel is not None else None
    return {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
            "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=ligne, periode=periode),
            "melange": jo, "expo_max_intermediaire": LC.extra(obj, res).get("expo_max_intermediaire", np.nan)}


def resume_melange(jo: pd.DataFrame | None) -> dict:
    if jo is None or not len(jo):
        return {}
    return {"coupes": int((jo["coupees"] > 0).sum()), "lignes_coupees": int(jo["coupees"].sum()),
            "lignes_melange_moyenne": float(jo["lignes_melange"].mean()),
            "union_tranches_max": int(jo["union"].max()), "brut_melange_moyen_%": 100 * float(jo["brut_melange"].mean())}


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def lire_archive(periode: str, comp: str) -> dict:
    """Série archivée d'une composante (jour, rebal, formations, initiales, annuel)."""
    dossier, nom = ARCHIVES[comp]
    s = lire_pickle(dossier / f"{periode}_{nom}.pkl")
    return {k: s[k] for k in ("jour", "rebal", "formations", "initiales", "annuel")}


def executer_lot(periode: str, noms: list[str]) -> list[dict]:
    """Lignes d'une période dans un processus : une préparation, les contextes, une simulation par ligne."""
    t0 = time.time()
    prep = preparer(periode)
    ctxs = contextes(periode, prep)
    trace(f"{periode} : préparation {time.time() - t0:.0f} s")
    out = []
    for nom in noms:
        t1 = time.time()
        d = {"periode": periode, "ligne": nom}
        try:
            res, obj, mel = simuler(nom, periode, prep, ctxs)
            g = garder(res, obj, mel, nom, periode)
            ecrire_pickle(g, chemin_series(periode, nom))
            d.update(mesurer_serie(g), **resume_melange(g["melange"]),
                     expo_max_intermediaire=g["expo_max_intermediaire"], note="")
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t1, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple[str, list[str]]], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms)] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_lot, p, n) for p, n in lots]
        for fu in as_completed(futurs):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : {d['note'] or 'fait'} ({d['secondes']} s)")
    return lignes


def joindre(series: list[dict]) -> dict:
    """2017-2020 : deux périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = series
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"]),
            "melange": pd.concat([x["melange"] for x in series if x.get("melange") is not None], ignore_index=True)
            if any(x.get("melange") is not None for x in series) else None}


def serie(periode: str, ligne: str) -> dict:
    """Série d'une ligne : simulée ici (variante, contrôle) ou archivée (F04, f-132, f-172)."""
    if ligne in ARCHIVES:
        return lire_archive(periode, ligne)
    return lire_pickle(chemin_series(periode, ligne))


def table(periode: str, noms: list[str], notes: dict | None = None) -> pd.DataFrame:
    """Mesures de chaque ligne sur une période ('2017-2020' = blocs joints) et t contre F04."""
    notes = notes or {}
    lire = (lambda n: joindre([serie(p, n) for p in VALIDATION])) if periode == "2017-2020" else \
        (lambda n: serie(periode, n))
    ref = lire(REFERENCE)["jour"]
    lignes = []
    for n in noms:
        d = {"periode": periode, "ligne": n, "statut": "candidate" if n in CANDIDATS else "contexte"}
        if notes.get(n):
            d["note"] = notes[n]
            lignes.append(d)
            continue
        s = lire(n)
        d.update(mesurer_serie(s), **resume_melange(s.get("melange")), note="")
        if n != REFERENCE:
            d.update(F4.t_contre(s["jour"], ref))
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 06:10 : aucun refus, t >= 1,5, bêtas dans ±0,10, rotation < 400 %, IR net >= F04 + 0,10 ;
    meilleur IR net, puis frais les plus bas, puis numéro le plus bas ; sinon F04."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    cand = {}
    for c in CANDIDATS:
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "t_diff", "beta_quotidien", "beta_mensuel",
                                                     "rotation_9.3_%/an", "frais_%VL/an")}
        dc["refuse"] = refuse
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["eligible"] = bool(not refuse and dc["t_suffisant"] and dc["betas"] and dc["rotation"] and dc["marge"])
        cand[c] = dc
    admis = sorted((c for c in cand if cand[c]["eligible"]),
                   key=lambda c: (-cand[c]["IR_net"], cand[c]["frais_%VL/an"], c))
    return {"ligne": admis[0] if admis else REFERENCE, "IR_net_F04": ref, "eligibles": admis, "candidats": cand}


# --- 4. Contrôles avant toute simulation d'une variante -----------------------------------------------------------------

def ecart_vl(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if not a.index.equals(b.index):
        return np.inf
    return float(np.max(np.abs(a["nav"].to_numpy() / b["nav"].to_numpy() - 1.0)))


def controle_cent_pour_cent(periode: str, prep: dict | None = None, ctxs: dict | None = None,
                            noms=("F04_100", "f-132_100")) -> dict:
    """Mélange à 100 % d'une composante = sa série archivée (même mécanique), écart de VL nul."""
    prep = prep or preparer(periode)
    ctxs = ctxs or contextes(periode, prep)
    out = {}
    for nom in noms:
        comp = nom.replace("_100", "")
        res, obj, mel = simuler(nom, periode, prep, ctxs)
        arch = lire_archive(periode, comp)["jour"]
        e = ecart_vl(res["jour"], arch)
        out[nom] = {"ecart_relatif_VL_max": e, "coupes": int(sum(1 for x in mel.journal if x[3] > 0)),
                    "ok": bool(e == 0.0)}
        if comp == "F04" and periode in VALIDATION:
            # sorties/f04/<période>.csv arrondit à 6 décimales : égalité à 5e-7 ; la série archivée, elle, à l'identique
            archive_ir = float(pd.read_csv(F4.SORTIE / f"{periode}.csv").set_index("ligne")
                               .loc["f-110_etale3_equilibre", "IR_net"])
            s = garder(res, obj, mel, nom, periode)
            ir = float(LC.mesurer(s, s["initiales"])["IR_net"])
            a = lire_archive(periode, comp)
            ir_serie = float(LC.mesurer(a, a["initiales"])["IR_net"])
            out[nom].update(IR_net=ir, IR_net_serie_archivee=ir_serie, IR_net_csv=archive_ir,
                            ok=bool(e == 0.0 and ir == ir_serie and abs(ir - archive_ir) <= 5e-7))
    return out


def controle_point_dans_le_temps() -> dict:
    """f-212 sur le premier semestre 2017, rendements remplacés par du bruit après COUPURE_PIT : mêmes cibles et
    mêmes livres jusqu'à la coupure. Aucun rendement n'est lu."""
    prep = preparer("v1718")
    ctxs = contextes("v1718", prep)
    t_c = int(np.searchsorted(prep["dates"], pd.Timestamp(COUPURE_PIT), side="right")) - 1
    rng = np.random.default_rng(20261025)
    bruit = dict(prep)
    for k in ("R", "R_total"):
        x = prep[k].copy()
        apres = x[t_c + 1:]
        apres[:] = np.where(np.isnan(apres), np.nan, rng.normal(0.0, 0.03, apres.shape)).astype(x.dtype)
        bruit[k] = x
    l1, l2 = [], []
    _, o1, m1 = simuler("f-212_trois", "v1718", prep, ctxs, fin=FIN_PIT, lignes=l1)
    _, o2, m2 = simuler("f-212_trois", "v1718", bruit, ctxs, fin=FIN_PIT, lignes=l2)
    c1 = [(t, c) for t, c in o1.cibles if t <= t_c]
    c2 = [(t, c) for t, c in o2.cibles if t <= t_c]
    cibles_egales = len(c1) == len(c2) and all(a == b and np.array_equal(x, y) for (a, x), (b, y) in zip(c1, c2))
    # le relevé à la séance t porte le livre tenu à la clôture de t - 1
    b1 = [(t, i, w) for t, i, w, _ in l1 if t <= t_c + 1]
    b2 = [(t, i, w) for t, i, w, _ in l2 if t <= t_c + 1]
    livres_egaux = len(b1) == len(b2) and all(a == b and np.array_equal(i, j) and np.array_equal(x, y)
                                              for (a, i, x), (b, j, y) in zip(b1, b2))
    apres_differe = any(not (np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]))
                        for a, b in zip(l1, l2) if a[0] > t_c + 25)
    return {"coupure": COUPURE_PIT, "formations_avant_coupure": len(c1), "cibles_egales": bool(cibles_egales),
            "livres_egaux": bool(livres_egaux), "livres_differents_apres": bool(apres_differe),
            "ok": bool(cibles_egales and livres_egaux and apres_differe)}


def controles() -> dict:
    """Contrôles (b) et (c) de la règle ; refus de continuer si l'un échoue."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {"regle": REGLE}
    for p in VALIDATION:
        out[p] = controle_cent_pour_cent(p)
        trace(f"{p} : {out[p]}")
    out["point_dans_le_temps"] = controle_point_dans_le_temps()
    trace(f"point dans le temps : {out['point_dans_le_temps']}")
    out["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    out["ok"] = bool(all(v["ok"] for p in VALIDATION for v in out[p].values()) and out["point_dans_le_temps"]["ok"])
    ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit("contrôles échoués : aucune variante ne sera simulée")
    return out


# --- 5. Validation et choix ------------------------------------------------------------------------------------------

def valider() -> dict:
    """f-210 à f-212 sur 2017-2018 et 2019-2020 ; F04, f-132, f-172 en contexte (archives) ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    f_c = SORTIE / "controles.json"
    ctl = json.loads(f_c.read_text(encoding="utf-8")) if f_c.exists() else {}
    if not ctl.get("ok"):
        raise SystemExit("contrôles absents ou échoués")
    lots = [(p, [n]) for p in VALIDATION for n in CANDIDATS]
    t = pd.DataFrame(lancer(lots))
    O.ecrire_atomique(t, SORTIE / "simulations_validation.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x) for n in CANDIDATS}
    noms = list(CONTEXTE) + CANDIDATS
    for p in VALIDATION:
        O.ecrire_atomique(table(p, noms, {n: notes[n] for n in CANDIDATS if notes[n]}), SORTIE / f"{p}.csv")
    reg = table("2017-2020", noms, {n: notes[n] for n in CANDIDATS if notes[n]})
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [serie(p, n)["annuel"].assign(ligne=n, periode=p) for p in VALIDATION for n in noms if not notes.get(n)]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"), empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni simulation ni lecture avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (éligibles : {choix['eligibles']})")
    return choix


# --- 6. Test : lecture unique ------------------------------------------------------------------------------------------

def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test(lecture: str) -> pd.DataFrame:
    """Lecture unique du test : f-210 à f-212 et le mélange à 100 % F04 simulés ; F04, f-132, f-172 archivés."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    t = pd.DataFrame(lancer([("test", [n]) for n in CANDIDATS + ["F04_100"]]))
    O.ecrire_atomique(t, SORTIE / "simulations_test.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x) for n in CANDIDATS}
    ctl = {"ecart_relatif_VL_max_F04_100": ecart_vl(serie("test", "F04_100")["jour"], serie("test", "F04")["jour"])}
    noms = list(CONTEXTE) + CANDIDATS
    tab = table("test", noms, {n: notes[n] for n in CANDIDATS if notes[n]})
    O.ecrire_atomique(tab, SORTIE / "test.csv")
    an = [serie("test", n)["annuel"].assign(ligne=n, periode="test") for n in noms if not notes.get(n)]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h.update(fin_lecture=datetime.now().isoformat(timespec="seconds"), controle=ctl,
             lignes=noms, archives={k: str(v[0].relative_to(C.KIT)) for k, v in ARCHIVES.items()})
    ecrire_json(f_h, h)
    trace(f"contrôle 100 % F04 sur le test : {ctl}")
    return tab


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire (numéro vérifié juste avant)")
    {"controles": controles, "valider": valider, "test": lambda: test(x.lecture)}[x.etape]()
