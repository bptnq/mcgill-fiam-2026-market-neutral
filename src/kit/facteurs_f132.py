"""Leviers doux sur la part factorielle de f-132 (règle du 25/10, 07:14, JOURNAL.md, commit 1c4ebb8).

    PYTHONPATH=src uv run python -m kit.facteurs_f132 controles   # points dans le temps, f-132 et f-172 reproduites
    PYTHONPATH=src uv run python -m kit.facteurs_f132 valider     # f-290 à f-292 sur 2017-2018 et 2019-2020, choix.json
    PYTHONPATH=src uv run python -m kit.facteurs_f132 test --lecture T71   # lecture unique, choix committé avant

Une seule construction à deux réglages, sur le score de f-132 et la construction de F04 à 271 lignes :
- `part` : fraction de l'exposition Arcana estimée (Quality, Growth, Earnings Yield, Excess Beta) retirée, par le
  mécanisme de f-172 (kit.expositions_arcana) ; 0 = f-132, 0,5 = f-172 ;
- `plafond` : borne de l'exposition nette de chaque secteur GICS à deux chiffres (titres sans GICS en un groupe), en
  fraction du brut de départ de la cible ; infini = f-132. Ensemble actif : on projette sans contrainte de secteur, puis
  chaque groupe qui dépasse est fixé à +L ou -L et on reprojette, à la cible, après la bande et à chaque tranche.
Avec part 0 et plafond infini, le code suit exactement le chemin de F04 (portefeuille.cibles, f04.EtaleEquilibre).
Les étapes `controles` et `valider` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import bande_poids as BP
from . import config as C
from . import controles as K
from . import donnees as D
from . import expositions_arcana as EA
from . import f04 as F4
from . import f04_neutralite as FN
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import ridge_moyenne as RM
from . import rythmes as RY

SORTIE = C.SORTIES / "facteurs_f132"
CACHE = C.CACHE / "facteurs_f132"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, leviers doux sur la part factorielle de f-132, 25/10 07:14 (commit 1c4ebb8)"
REFERENCE = "f-132"
LIGNE_F132 = "f-132_estimations"
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
BAISSE_R2, PERTE_IR_B = 10.0, 0.10
TOL_PLAFOND = 1e-3          # dépassement toléré du plafond sectoriel, en fraction de la VL, avant refus
EPS_PLAFOND = 1e-6          # un groupe « dépasse » au-delà de L + EPS_PLAFOND
TOURS_MAX = 13              # projections au plus dans l'ensemble actif
NB_BASE = EA.NB_BASE        # bêta ex ante et quatre styles de F04
QUATRE = EA.QUATRE


@dataclass(frozen=True)
class Reglage:
    """part : fraction de l'exposition Arcana retirée ; plafond : borne sectorielle en fraction du brut ; score."""
    part: float = 0.0
    plafond: float = np.inf
    score: str = REFERENCE


VARIANTES = {"f-290_arcana_trois_quarts": Reglage(part=0.25),
             "f-291_secteurs_plafond5": Reglage(plafond=0.05),
             "f-292_les_deux": Reglage(part=0.25, plafond=0.05)}
CANDIDATS = list(VARIANTES)
CONTROLES = {"f-132_controle": Reglage(), "f-172_controle": Reglage(part=0.5, score="F04")}
REGLAGES = {**VARIANTES, **CONTROLES}
ARCHIVES = {"F04": "F04", REFERENCE: LIGNE_F132}     # séries gardées de kit.ridge_moyenne
CONTEXTE = ("F04", REFERENCE)
CONTROLE_F132 = "f-132_controle"
F172 = "f-172_arcana_moitie"

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Plafond sectoriel : ensemble actif ------------------------------------------------------------------------------

def nets_secteurs(w: np.ndarray, sect: np.ndarray) -> dict:
    """Exposition nette de chaque groupe présent parmi les lignes non nulles."""
    tenu = w != 0
    return {int(g): float(w[sect == g].sum()) for g in np.unique(sect[tenu])}


def max_secteur(w: np.ndarray, sect: np.ndarray) -> float:
    n = nets_secteurs(w, sect)
    return max((abs(v) for v in n.values()), default=0.0)


def plafonner_secteurs(x: np.ndarray, sect: np.ndarray, L: float, projeter) -> tuple[np.ndarray, dict]:
    """Ensemble actif : tant qu'un groupe dépasse L, il est fixé à +L ou -L et le livre est reprojeté.

    projeter(S, bornes) rend le livre projeté avec les lignes de groupes S (0/1) égales à `bornes` en plus.
    Un plafond infini rend x tel quel. Renvoie (livre, {groupe : borne}).
    """
    actifs: dict[int, float] = {}
    if not np.isfinite(L):
        return x, actifs
    for _ in range(TOURS_MAX):
        nouveaux = {g: float(np.sign(v)) * L for g, v in nets_secteurs(x, sect).items()
                    if abs(v) > L + EPS_PLAFOND and g not in actifs}
        if not nouveaux:
            break
        actifs.update(nouveaux)
        gs = sorted(actifs)
        S = np.vstack([(sect == g).astype(np.float64) for g in gs])
        x = projeter(S, np.array([actifs[g] for g in gs]))
    return x, actifs


def zeros_si_none(vise, n: int) -> np.ndarray:
    return np.zeros(n) if vise is None else np.asarray(vise, dtype=np.float64)


def elargi(ctx: dict) -> dict:
    """Contexte aux styles élargis des quatre colonnes Arcana, construit comme expositions_arcana.enrichir (même
    disposition en mémoire, donc mêmes arrondis que f-172)."""
    return {**ctx, "styles": np.column_stack([ctx["styles"], ctx["arcana"]])}


# --- 2. Construction de la cible ------------------------------------------------------------------------------------------

def cibles_doux(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                reglage: Reglage = Reglage()) -> tuple[np.ndarray, dict]:
    """portefeuille.cibles de F04 ; part > 0 : colonnes Arcana gardées à (1 - part) comme f-172 ; plafond fini :
    exposition nette de chaque groupe sectoriel bornée à plafond x brut (ensemble actif), cible puis bande."""
    EA.verifier_configuration(pp)
    if "choix_jambes" in ctx or "poids_depart" in ctx:
        raise ValueError("facteurs_f132 : crochet inattendu dans le contexte")
    part = reglage.part
    s = PF.neutraliser_signal(ctx["signal"], ctx)
    if part > 0:
        s1 = PF.neutraliser_signal(ctx["signal"], elargi(ctx))
        s = (1.0 - part) * s + part * s1
    base = ~np.isnan(s) & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    pos_long = pp.brut_cible / 2 / pp.n_long * nav
    pos_short = pp.brut_cible / 2 / pp.n_short * nav
    elig_long = base & (ctx["adv"] * pp.max_jours_adv >= pos_long)
    elig_short = (base & (ctx["adv"] * pp.max_jours_adv >= pos_short) & (ctx["me_formation"] >= m.plancher_short_me)
                  & (ctx["me_eom"] >= m.plancher_short_me))
    n_el, n_es = int(elig_long.sum()), int(elig_short.sum())
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    if not (len(longs) and len(shorts)):
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : une jambe vide")
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    inv_vol = 1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4)
    w = np.zeros(len(s))
    w[longs] = PF.plafonner(inv_vol[longs], plafond[longs], pp.brut_cible / 2)
    w[shorts] = -PF.plafonner(inv_vol[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    A0 = np.vstack([b[tenus], ctx["styles"][tenus].T])
    brut = float(np.abs(w[tenus]).sum())
    w0t = w[tenus].copy()
    w1 = PF.ajuster_facteurs(w[tenus], A0, plafond[tenus], brut)
    if part > 0:
        Aa = ctx["arcana"][tenus].T
        t = (1.0 - part) * (Aa @ w1)        # part retirée : 0 garde l'exposition de F04, 1 l'annule
        A_c = np.vstack([A0, Aa])
        vise_c = np.concatenate([np.zeros(len(A0)), t])
        x = PF.ajuster_facteurs(w[tenus], A_c, plafond[tenus], brut, vise=vise_c)
    else:
        t, A_c, vise_c, x = None, A0, None, w1
    sect = ctx["secteur"]
    L = reglage.plafond * brut
    w_av = np.zeros(len(s))
    w_av[tenus] = x
    max_avant = max_secteur(w_av, sect)
    proj_c = lambda S, bornes: PF.ajuster_facteurs(w0t, np.vstack([A_c, S]), plafond[tenus], brut,
                                                   vise=np.concatenate([zeros_si_none(vise_c, len(A_c)), bornes]))
    x, actifs_c = plafonner_secteurs(x, sect[tenus], L, proj_c)
    w[tenus] = x
    # bande (échange partiel) puis correction, comme bande_poids.appliquer ; visée Arcana et groupes fixés en plus
    w_b, continues, figees = BP.bander(w, w_actuel, plafond, pp.bande, pp.bande_valeur)
    A = BP.expositions(elargi(ctx) if part > 0 else ctx, "facteurs")
    vise = np.concatenate([np.zeros(NB_BASE), ctx["arcana"].T @ w]) if part > 0 else None
    wf, passe = BP.corriger(w_b, w, figees, A, plafond, vise=vise)
    passes = [passe]

    def proj_b(S, bornes):
        x_, p_ = BP.corriger(w_b, w, figees, np.vstack([A, S]), plafond,
                             vise=np.concatenate([zeros_si_none(vise, len(A)), bornes]))
        passes.append(p_)
        return x_

    wf, actifs_b = plafonner_secteurs(wf, sect, L, proj_b)
    if part > 0:
        ecart = float(np.abs(ctx["arcana"].T @ wf - t).max())
        if ecart > C.TOLERANCE_NEUTRALITE + 1e-8:
            raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, colonnes Arcana à {ecart:.4f} de leur visée")
    m_final = max_secteur(wf, sect)
    if np.isfinite(L) and m_final > L + TOL_PLAFOND:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, secteur net {m_final:.4f} > plafond {L:.4f}")
    demi = lambda v: 0.5 * float(np.abs(v).sum())
    info = {"n_elig_long": n_el, "n_elig_short": n_es, "n_long": int(len(longs)), "n_short": int(len(shorts)),
            "jambe_long": float(wf[wf > 0].sum()), "jambe_short": float(-wf[wf < 0].sum()),
            "beta_ex_ante_livre": float(wf @ b), "secteurs_d_un_seul_cote": 0,
            "bande_continues": int(continues.sum()), "bande_figees": int(figees.sum()), "bande_passe": passes[-1],
            "rotation_cible": demi(w - w_actuel), "rotation_bande": demi(w_b - w_actuel),
            "rotation_correction": demi(wf - w_b), "rotation_finale": demi(wf - w_actuel),
            "brut_depart": brut, "plafond_secteur": L, "secteur_max_avant": max_avant,
            "secteur_max_cible": max_secteur(w, sect), "secteur_max_final": m_final,
            "groupes_plafonnes_cible": len(actifs_c), "groupes_plafonnes_bande": len(actifs_b)}
    return wf, info


# --- 3. Tranches ------------------------------------------------------------------------------------------------------------

class EtaleDoux(F4.EtaleEquilibre):
    """f-110 ; chaque tranche ramenée à la visée de la cible (zéro sur bêta et styles, cible sur les colonnes Arcana si
    part > 0), puis groupes sectoriels bornés au plafond de la formation (ensemble actif)."""

    def __init__(self, n: int, reglage: Reglage, cibler=PF.cibles, tol: float = C.TOLERANCE_NEUTRALITE):
        super().__init__(n, cibler, tol)
        self.reglage = reglage
        self.A, self.vise, self.L = None, None, np.inf
        self.expo_elargie = []     # (séance, k, écart à la visée Arcana), part > 0
        self.journal = []          # une ligne par formation : informations de la cible
        self.secteurs = []         # (séance, k, groupes fixés, plus forte exposition nette sectorielle)

    def regle(self, ctx, w, nav, pp):
        part = self.reglage.part
        if ctx["formation"]:
            self.cible, info = self.cibler(ctx, w, nav, pp)
            K.verifier_neutralite(self.cible, ctx, pp.neutralite, ctx["date"])
            self.k, self.ctx_f = 1, ctx
            self.cibles.append((ctx["seance"], self.cible.copy()))
            self.journal.append({"seance": ctx["seance"], "date": ctx["date"], **{k: info.get(k) for k in (
                "brut_depart", "plafond_secteur", "secteur_max_avant", "secteur_max_cible", "secteur_max_final",
                "groupes_plafonnes_cible", "groupes_plafonnes_bande", "bande_passe")}})
            self.L = info.get("plafond_secteur", np.inf)
            A = F4.matrice_expositions(elargi(ctx) if part > 0 else ctx)
            if part > 0:
                self.vise = np.concatenate([np.zeros(NB_BASE), A[NB_BASE:] @ self.cible])
                e = float(np.abs(A[:NB_BASE] @ self.cible).max())
                if e > self.tol + 1e-8:
                    raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, exposition {e:.4f} > {self.tol}")
            else:
                self.vise = None
            self.A = A
        else:
            if self.cible is None or self.k >= self.n:
                return w, {"execution": False}
            self.k += 1
        wn, fixes = F4.pas_de_tranche(w, self.cible, self.n, self.k, ctx)
        e0 = K.expositions_livre(wn, self.ctx_f)
        avant = max(abs(v) for c, v in e0.items() if c != "net")
        correction = 0.0
        actifs = {}
        if not np.allclose(wn, self.cible, rtol=0.0, atol=1e-12):
            pl = F4.plafond_lignes(ctx, nav, pp)
            wc = F4.equilibrer(wn, fixes, self.A, pl, vise=self.vise)
            proj = lambda S, bornes: F4.equilibrer(wn, fixes, np.vstack([self.A, S]), pl, vise=np.concatenate(
                [zeros_si_none(self.vise, len(self.A)), bornes]))
            wc, actifs = plafonner_secteurs(wc, self.ctx_f["secteur"], self.L, proj)
            correction = 0.5 * float(np.abs(wc - wn).sum())
            wn = wc
        if not (np.abs(wn - w) > 1e-12).any():
            return w, {"execution": False}
        ev = K.verifier_neutralite(wn, self.ctx_f, pp.neutralite, ctx["date"], self.tol)
        expo = max(abs(v) for c, v in ev.items() if c != "net")
        if part > 0:
            e = float(np.abs(self.A @ wn - self.vise).max())
            if e > self.tol + 1e-8:
                raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : tranche {self.k}, écart à la visée "
                                  f"{e:.4f} > {self.tol}")
            self.expo_elargie.append((ctx["seance"], self.k, e))
        if np.isfinite(self.L):
            ms = max_secteur(wn, self.ctx_f["secteur"])
            if ms > self.L + TOL_PLAFOND:
                raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : tranche {self.k}, secteur net {ms:.4f} > "
                                  f"plafond {self.L:.4f}")
            self.secteurs.append((ctx["seance"], self.k, len(actifs), ms))
        self.tranches.append((ctx["seance"], self.k, expo))
        self.corrections.append((ctx["seance"], self.k, correction, avant))
        return wn, {"execution": True, "partielle": self.k < self.n, "complete": False, "controle_neutralite": False,
                    "tranche": self.k, "expo_max": expo}


# --- 4. Contextes et simulation -------------------------------------------------------------------------------------------

def parametres() -> C.ParamsPortefeuille:
    pp, opts = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert opts["famille"] == "equilibre" and opts["rendement_total"]
    EA.verifier_configuration(pp)
    return pp


def preparer(periode: str, score: str = REFERENCE) -> dict:
    """Contextes du score (f-132 gardée par ridge_moyenne, ou F04) sur la période."""
    pred = RM.previsions(periode, LIGNE_F132 if score == REFERENCE else "F04")[["permno", "eom", "ridge"]]
    return B.preparer(pred, "ridge", debut=PERIODES[periode][0])


def estimations(periode: str, prep: dict) -> dict:
    """Expositions estimées de kit.expositions_arcana (cache lu, jamais réécrit), une par formation de la période."""
    if not EA.chemin_estimations(periode).exists():
        raise SystemExit(f"estimations Arcana absentes : {EA.chemin_estimations(periode)}")
    est = EA.lire_pickle(EA.chemin_estimations(periode))
    manque = set(prep["formations"]) - set(est)
    if manque:
        raise SystemExit(f"{periode} : formations sans estimation ({len(manque)})")
    return est


def enrichir(prep: dict, reglage: Reglage, est: dict | None) -> dict:
    """Chaque formation reçoit la construction du réglage ; part > 0 : colonnes Arcana de f-172 (QUATRE)."""
    formations = {}
    for f, ctx in prep["formations"].items():
        c = dict(ctx)
        if reglage.part > 0:
            Bf, n = est[f]
            c["arcana"], _, _ = EA.colonnes(Bf.astype(np.float64), n.astype(np.int64), ctx["univers"], QUATRE)
        c["cibles"] = partial(cibles_doux, reglage=reglage)
        formations[f] = c
    return {**prep, "formations": formations}


def poches(periode: str, prep: dict, reglage: Reglage) -> tuple[list[dict], EtaleDoux]:
    _, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    obj = EtaleDoux(F4.TRANCHES, reglage)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    return [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], obj


def simuler(nom: str, periode: str, prep: dict, est: dict | None, lignes: list | None = None):
    reglage = REGLAGES[nom]
    p = enrichir(prep, reglage, est)
    po, obj = poches(periode, p, reglage)
    res = MR.simuler(p, po, parametres(), C.ParamsCouts(), nom=nom, fin=PERIODES[periode][1], rendement_total=True,
                     lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj


def chemin_serie(periode: str, nom: str):
    return CACHE / "series" / f"{periode}_{nom}.pkl"


def executer_lot(periode: str, noms: list[str], exporter: str | None = None) -> list[dict]:
    """Lignes d'une période dans un processus (même score) : une préparation, une simulation par ligne."""
    scores = {REGLAGES[n].score for n in noms}
    assert len(scores) == 1, scores
    prep = preparer(periode, scores.pop())
    est = estimations(periode, prep)
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        releve = [] if nom == exporter else None
        try:
            res, obj = simuler(nom, periode, prep, est, lignes=releve)
            garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                     "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                     "journal": pd.DataFrame(obj.journal), "ex_ante": EA.expo_ex_ante(obj, prep, est),
                     "secteurs": pd.DataFrame(obj.secteurs, columns=["seance", "k", "groupes_fixes", "secteur_max"]),
                     "expo_elargie": obj.expo_elargie}
            if releve is not None:
                garde["positions"] = F4.positions_arcana(res, prep, F4.livres_quotidiens(releve, len(prep["permnos"])))
            ecrire_pickle(garde, chemin_serie(periode, nom))
            d["note"] = ""
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms[, ligne à exporter])] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        for fu in as_completed([ex.submit(executer_lot, *lot) for lot in lots]):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : {d['note'] or 'fait'} ({d['secondes']} s)")
    return lignes


# --- 5. Mesures, tables, choix --------------------------------------------------------------------------------------------

def serie(periode: str, nom: str) -> dict:
    """Archives de ridge_moyenne pour F04 et f-132, de expositions_arcana pour f-172, cache de ce module sinon."""
    if nom in ARCHIVES:
        return RM.lire_serie(periode, ARCHIVES[nom])
    if nom == F172:
        return EA.lire_pickle(EA.chemin_series(periode, F172))
    return lire_pickle(chemin_serie(periode, nom))


def joindre(series: list[dict]) -> dict:
    a, b = series
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    out = {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
           "formations": list(a["formations"]) + list(b["formations"]),
           "initiales": list(a["initiales"]) + list(b["initiales"])}
    for k in ("journal", "ex_ante", "secteurs"):
        if k in a and k in b:
            out[k] = pd.concat([a[k], b[k]], ignore_index=True)
    return out


def lire(periode: str, nom: str) -> dict:
    return joindre([serie(p, nom) for p in VALIDATION]) if periode == "2017-2020" else serie(periode, nom)


def mesures_construction(s: dict) -> dict:
    """Exposition ex ante moyenne aux quatre coefficients estimés ; plafond sectoriel : morsures et expositions."""
    d = {}
    if s.get("ex_ante") is not None and len(s["ex_ante"]):
        d.update(EA.resumer_ex_ante(s["ex_ante"]))
    j = s.get("journal")
    if j is not None and len(j):
        brut = j["brut_depart"]
        d["secteur_max_avant_%brut"] = 100 * float((j["secteur_max_avant"] / brut).mean())
        d["secteur_max_cible_%brut"] = 100 * float((j["secteur_max_final"] / brut).mean())
        mord = (j["groupes_plafonnes_cible"] + j["groupes_plafonnes_bande"]) > 0
        d["part_formations_plafond_mord_%"] = 100 * float(mord.mean())
        d["groupes_plafonnes_moyen"] = float(j[["groupes_plafonnes_cible", "groupes_plafonnes_bande"]].max(axis=1).mean())
    sc = s.get("secteurs")
    if sc is not None and len(sc):
        d["part_tranches_plafond_mord_%"] = 100 * float((sc["groupes_fixes"] > 0).mean())
    return d


def mesurer_serie(s: dict, avec_industries: bool) -> dict:
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    for suffixe, ind in [("14", False)] + ([("74", True)] if avec_industries else []):
        for c, v in EA.regression(s["jour"], FN.facteurs_arcana(ind)).items():
            d[f"{c}_{suffixe}"] = v
    d.update(mesures_construction(s))
    return d


def table(periode: str, noms: list[str], notes: dict | None = None) -> pd.DataFrame:
    """Mesures de chaque ligne ('2017-2020' = blocs joints), t contre f-132 ; f-132 prend aussi les mesures de
    construction de sa resimulation (f-132_controle, VL identique)."""
    notes = notes or {}
    ref = lire(periode, REFERENCE)["jour"]
    out = []
    for n in noms:
        d = {"periode": periode, "ligne": n, "statut": "candidate" if n in CANDIDATS else "contexte"}
        if notes.get(n):
            d["note"] = notes[n]
            out.append(d)
            continue
        s = lire(periode, n)
        if n == REFERENCE:
            blocs = VALIDATION if periode == "2017-2020" else (periode,)
            if all(chemin_serie(b, CONTROLE_F132).exists() for b in blocs):
                ctl = lire(periode, CONTROLE_F132)
                s = {**s, **{k: ctl[k] for k in ("journal", "ex_ante") if k in ctl}}
        d.update(mesurer_serie(s, avec_industries=periode == "test"), note="")
        if n != REFERENCE:
            d.update(F4.t_contre(s["jour"], ref))
        out.append(d)
    return pd.DataFrame(out)


def annuel(periodes, noms, notes) -> pd.DataFrame:
    an = [serie(p, n)["annuel"].assign(ligne=n, periode=p) for p in periodes for n in noms if not notes.get(n)]
    return pd.concat(an, ignore_index=True)


def choisir(reg: pd.DataFrame) -> dict:
    """Critère (a) d'abord (meilleur IR net, puis numéro), sinon (b) (plus forte baisse du R², puis IR net, puis
    numéro), sinon f-132 ; tout face à f-132 sur 2017-2020 regroupés."""
    t = reg.set_index("ligne")
    f = t.loc[REFERENCE]
    ir_f, r2_f = float(f["IR_net"]), float(f["R2_%_14"])
    choix = {"ligne": REFERENCE, "statut": "f-132 reste", "IR_net_f132": ir_f, "R2_%_14_f132": r2_f, "candidats": {}}
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "R2_%_14", "part_propre_%/an_14", "frais_%VL/an")}
        dc["refuse"] = bool(refuse)
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["a_marge"] = bool(dc["IR_net"] >= ir_f + MARGE_IR)
        dc["a_t"] = bool(dc["t_diff"] >= T_MIN)
        dc["b_baisse_R2"] = bool(dc["R2_%_14"] <= r2_f - BAISSE_R2)
        dc["b_IR"] = bool(dc["IR_net"] >= ir_f - PERTE_IR_B)
        socle = (not refuse) and dc["betas"] and dc["rotation"]
        dc["critere_a"] = bool(socle and dc["a_marge"] and dc["a_t"])
        dc["critere_b"] = bool(socle and dc["b_baisse_R2"] and dc["b_IR"])
        choix["candidats"][c] = dc
    cd = choix["candidats"]
    a = [c for c in cd if cd[c]["critere_a"]]
    b = [c for c in cd if cd[c]["critere_b"]]
    if a:
        choix.update(ligne=min(a, key=lambda c: (-cd[c]["IR_net"], FN.numero(c))), statut="désignée, critère (a)")
    elif b:
        choix.update(ligne=min(b, key=lambda c: (cd[c]["R2_%_14"], -cd[c]["IR_net"], FN.numero(c))),
                     statut="candidate produit, critère (b)")
    choix["export"] = choix["ligne"] if choix["ligne"] != REFERENCE else None
    choix["passent_a"], choix["passent_b"] = a, b
    return choix


# --- 6. Contrôles ---------------------------------------------------------------------------------------------------------

def ecart_vl(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if not a.index.equals(b.index):
        return np.inf
    return float(np.max(np.abs(a["nav"].to_numpy() / b["nav"].to_numpy() - 1.0)))


def controle_estimations(periode: str, rangs: tuple[int, ...], graine: int = 20261025) -> list[dict]:
    """Estimations du cache = calcul direct ; calcul direct inchangé avec rendements, facteurs et taux sans risque
    remplacés par du bruit à partir de la séance de formation."""
    prep = preparer(periode)
    est = estimations(periode, prep)
    Fx = EA.aligner(prep["dates"], EA.facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    fs = sorted(prep["formations"])
    rng = np.random.default_rng(graine)
    out = []
    for i in rangs:
        f = fs[i]
        Bd, nd = EA.estimer(prep["R"], rf, Fx, f)
        R2, F2, rf2 = prep["R"].copy(), Fx.copy(), rf.copy()
        R2[f:] = rng.normal(0, 0.05, R2[f:].shape).astype(R2.dtype)
        F2[f:] = rng.normal(0, 0.01, F2[f:].shape)
        rf2[f:] = 0.5
        Bb, nb = EA.estimer(R2, rf2, F2, f)
        Bc, nc = est[f]
        cache_ok = bool(np.array_equal(Bc, Bd.astype(np.float32), equal_nan=True) and np.array_equal(nc, nd.astype(np.int16)))
        futur_ok = bool(np.array_equal(Bd, Bb, equal_nan=True) and np.array_equal(nd, nb))
        out.append({"formation": f"{prep['dates'][f]:%Y-%m-%d}", "cache_egal_calcul": cache_ok,
                    "futur_sans_effet": futur_ok, "derniere_seance_lue": f"{prep['dates'][f - 1]:%Y-%m-%d}",
                    "premiere_seance_lue": f"{prep['dates'][f - EA.FENETRE]:%Y-%m-%d}"})
    return out


def controle_secteurs(periode: str, rangs: tuple[int, ...]) -> list[dict]:
    """Code de secteur du contexte = celui recalculé depuis le seul panel des mois <= t ; lignes datées avant f."""
    prep = preparer(periode)
    dates, permnos = prep["dates"], prep["permnos"]
    j_de = {int(x): i for i, x in enumerate(permnos)}
    panel = D.panel()[["permno", "eom", "date", "gics"]]
    pred = RM.previsions(periode, LIGNE_F132)
    eoms = sorted(pred["eom"].unique())
    fs = sorted(prep["formations"])
    out = []
    for i in rangs:
        f = fs[i]
        e = [x for x in eoms if int(np.searchsorted(dates, x, side="right")) == f]
        assert len(e) == 1, e
        e = pd.Timestamp(e[0])
        passe = panel[panel["eom"] <= e]
        pg = passe[(passe["eom"] == e) & passe["permno"].isin(j_de)]
        sect = np.zeros(len(permnos), dtype=np.int16)
        sect[pg["permno"].map(j_de).to_numpy()] = PF.code_secteur(pg["gics"].values)
        out.append({"formation": f"{dates[f]:%Y-%m-%d}", "mois_panel": f"{e:%Y-%m}",
                    "identique": bool(np.array_equal(sect, prep["formations"][f]["secteur"])),
                    "date_max_lue": f"{pd.Timestamp(pg['date'].max()):%Y-%m-%d}",
                    "avant_formation": bool(pd.Timestamp(pg["date"].max()) < dates[f]),
                    "groupes": int(len(np.unique(sect[prep["formations"][f]["univers"]])))})
    return out


def controles() -> dict:
    """(1) f-132_controle = série gardée de f-132 et (2) f-172_controle = série gardée de f-172 sur 2017-2018 et
    2019-2020 ; (3) points dans le temps des expositions et des secteurs. Arrêt si un contrôle échoue."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu")
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {"regle": REGLE}
    rangs = {"v1718": (0, 11, 23), "v1920": (0,)}
    out["point_dans_le_temps_expositions"] = [x for p in VALIDATION for x in controle_estimations(p, rangs[p])]
    out["point_dans_le_temps_secteurs"] = [x for p in VALIDATION for x in controle_secteurs(p, rangs[p])]
    t = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CONTROLES]))
    for p in VALIDATION:
        for n, ref in ((CONTROLE_F132, REFERENCE), ("f-172_controle", F172)):
            note = t.loc[(t["periode"] == p) & (t["ligne"] == n), "note"].iloc[0]
            e = ecart_vl(serie(p, n)["jour"], serie(p, ref)["jour"]) if not note else np.inf
            out[f"{p}_{n}"] = {"ecart_relatif_VL_max": e, "reference": ref, "note": note, "ok": bool(e == 0.0)}
            trace(f"{p} {n} contre {ref} : écart de VL {e}")
    pit = out["point_dans_le_temps_expositions"] + out["point_dans_le_temps_secteurs"]
    out["ok"] = bool(all(v["ok"] for k, v in out.items() if isinstance(v, dict) and "ok" in v)
                     and all(x.get("cache_egal_calcul", True) and x.get("futur_sans_effet", True)
                             and x.get("identique", True) and x.get("avant_formation", True) for x in pit))
    out["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit("contrôles échoués : aucune variante ne sera simulée")
    return out


# --- 7. Validation et choix -----------------------------------------------------------------------------------------------

def valider() -> dict:
    """f-290 à f-292 sur 2017-2018 et 2019-2020 ; F04 et f-132 en contexte (archives) ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8")) if (SORTIE / "controles.json").exists() \
        else {}
    if not ctl.get("ok"):
        raise SystemExit("contrôles absents ou échoués")
    t = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CANDIDATS]))
    O.ecrire_atomique(t, SORTIE / "simulations_validation.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x) for n in CANDIDATS}
    noms = list(CONTEXTE) + CANDIDATS
    for p in VALIDATION:
        O.ecrire_atomique(table(p, noms, notes), SORTIE / f"{p}.csv")
    reg = table("2017-2020", noms, notes)
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    O.ecrire_atomique(annuel(VALIDATION, noms, notes), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes), face à f-132",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 controle_vl={k: v["ecart_relatif_VL_max"] for k, v in ctl.items() if isinstance(v, dict) and "ecart_relatif_VL_max" in v},
                 test_2021_2026="ni simulation ni lecture avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} ({choix['statut']})")
    return choix


# --- 8. Test : lecture unique ---------------------------------------------------------------------------------------------

def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def ecrire_positions(pos: pd.DataFrame, ligne: str) -> list[str]:
    """Positions Arcana : un fichier par année dans sorties/, l'historique entier dans le cache ; dernière date à part."""
    for vieux in SORTIE.glob("positions_arcana_*.csv"):
        vieux.unlink()
    CACHE.mkdir(parents=True, exist_ok=True)
    pos.to_csv(CACHE / f"positions_arcana_{ligne}.csv", index=False)
    noms = []
    for an, g in pos.groupby(pos["Date"].str[:4]):
        noms.append(f"positions_arcana_{ligne}_{an}.csv")
        g.to_csv(SORTIE / noms[-1], index=False)
    pos[pos["Date"] == pos["Date"].max()].to_csv(SORTIE / f"positions_arcana_{ligne}_derniere.csv", index=False)
    return noms


def test(lecture: str) -> pd.DataFrame:
    """Lecture unique : f-132 resimulée (contrôle, arrêt si écart de VL), puis f-290 à f-292 ; F04 et f-132 archivés."""
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    t0 = pd.DataFrame(lancer([("test", [CONTROLE_F132])]))
    note = t0["note"].iloc[0]
    e = ecart_vl(serie("test", CONTROLE_F132)["jour"], serie("test", REFERENCE)["jour"]) if not note else np.inf
    h["controle"] = {"ecart_relatif_VL_max_f132": e, "note": note}
    ecrire_json(f_h, h)
    trace(f"contrôle f-132 resimulée sur le test : écart de VL {e}")
    if e != 0.0:
        raise SystemExit(f"f-132 resimulée s'écarte de sa série gardée ({e}) : lecture arrêtée")
    exporter = choix.get("export")
    t = pd.DataFrame(lancer([("test", [n], exporter if n == exporter else None) for n in CANDIDATS], ouvriers=3))
    O.ecrire_atomique(pd.concat([t0, t], ignore_index=True), SORTIE / "simulations_test.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x) for n in CANDIDATS}
    noms = list(CONTEXTE) + CANDIDATS
    tab = table("test", noms, notes)
    O.ecrire_atomique(tab, SORTIE / "test.csv")
    O.ecrire_atomique(annuel(("test",), noms, notes), SORTIE / "test_annuel.csv")
    if exporter and chemin_serie("test", exporter).exists():
        h["positions"] = ecrire_positions(lire_pickle(chemin_serie("test", exporter))["positions"], exporter)
    h.update(fin_lecture=datetime.now().isoformat(timespec="seconds"), lignes=noms,
             archives="cache/ridge_moyenne/series/ (F04, f-132_estimations)")
    ecrire_json(f_h, h)
    return tab


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire (numéro vérifié juste avant)")
    {"controles": controles, "valider": valider, "test": lambda: test(x.lecture)}[x.etape]()
