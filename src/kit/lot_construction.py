"""Trois pistes de construction autour de F03 (règle du 24/10, 16:32, dans JOURNAL.md, commit 0d9a676).

    PYTHONPATH=src uv run python -m kit.lot_construction controles   # moteur, N = 1, point dans le temps (paires, pertes)
    PYTHONPATH=src uv run python -m kit.lot_construction valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.lot_construction test        # refuse sans choix.json committé ; une seule lecture

Piste 1, exécution étalée (f-050, f-051) : la cible de F03 calculée en f, échangée en N tranches de f à f+N-1.
Piste 2, paires dans le secteur (f-052 ; la poche seule est une mesure de contrôle) : F03 à 80 % du brut et une poche
de paires d'au plus 20 % du brut, décidée en t et exécutée en t+1.
Piste 3, contrôle des pertes (f-053 à f-055) : F03 multipliée par une échelle de 1 ou 0,5, décidée à la clôture de t
sur la VL de fin de séance et appliquée en t+1.
Les étapes `controles` et `valider` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import rythmes as RY

SORTIE = C.SORTIES / "lot_construction"
CACHE = C.CACHE / "lot_construction"
REFERENCE = "F03"
PERIODES = RY.PERIODES
VALIDATION = RY.VALIDATION
REGLE = ("JOURNAL.md, trois pistes de construction autour de F03, 24/10 16:32 (commit 0d9a676), "
         "règles de 14:35, 14:38 et 15:32")
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
PART_FRAIS = 0.5                                  # filtre des frais de 13:50, pour information

# Piste 2, paires dans le secteur
PART_PAIRES = 0.20             # part du brut de 190 %
ME_MIN_PAIRES = 2000.0         # M$
ADV_MIN_PAIRES = 25e6          # $ par jour (dolvol_126d)
FENETRE = 252
MIN_OBS = 240
ECRETAGE = 0.30
SEUIL_CORR = 0.70
MAX_SUIVIES = 100
MAX_OUVERTES = 50
Z_ENTREE = 2.0
Z_SORTIE = 0.5
DUREE_MAX = 20

# Piste 3, contrôle des pertes
ECHELLE_BASSE = 0.5
SANS_CREUX = 42

# ligne -> (famille, paramètre)
LIGNES = {REFERENCE: ("f03", None), "f-050_etale5": ("etale", 5), "f-051_etale3": ("etale", 3),
          "f-052_paires20": ("paires", PART_PAIRES), "paires_seules": ("paires_seules", PART_PAIRES),
          "f-053_perte5": ("perte", 0.05), "f-054_perte8": ("perte", 0.08), "f-055_sous_ref3": ("sous_ref", 3)}
CONTROLES_SEULS = ("paires_seules",)
CANDIDATS = [n for n in LIGNES if n != REFERENCE and n not in CONTROLES_SEULS]

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Contextes -----------------------------------------------------------------------------------------------------

def formations_periode(prep: dict) -> dict:
    """Contextes mensuels de F03 (backtest.preparer), marqués : séance, fin_info = f - 1, formation."""
    return {f: {**ctx, "fin_info": f - 1, "formation": True, "seance": f, "date": prep["dates"][f]}
            for f, ctx in prep["formations"].items()}


def contexte_leger(prep: dict, mensuel: dict, f: int) -> dict:
    """Séance hors formation : panel du mois de la dernière formation, capitalisation mise à jour jusqu'à f inclus."""
    fm = max(k for k in mensuel if k <= f)
    c = mensuel[fm]
    R = prep["R"]
    me = c["me_eom"] * np.prod(1.0 + np.nan_to_num(R[fm:f + 1].astype(np.float64)), axis=0)
    return {"fin_info": f - 1, "formation": False, "seance": f, "date": prep["dates"][f], "me_eom": c["me_eom"],
            "me_formation": me, "adv": c["adv"], "vol": c["vol"], "groupe": c["groupe"],
            "cote": ~np.isnan(R[f])}


def sous_plancher(ctx: dict, m=C.MANDAT) -> np.ndarray:
    """Vrai pour un titre qu'on ne peut pas vendre à découvert ce jour : capitalisation connue ou du jour sous 500 M$."""
    return ~((ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me))


def regle_f03_part(part: float):
    """F03 pour un fonds de part x VL : la cible est à l'échelle de F03, le moteur la multiplie par la part."""
    def regle(ctx, w, nav, pp):
        cible, info = PF.cibles(ctx, w, nav * part, pp)
        return cible, {**info, "complete": True}
    return regle


# --- 2. Piste 1 : exécution étalée -------------------------------------------------------------------------------------

class Etale:
    """Cible de F03 en f ; la k-ième séance de f à f+N-1 échange 1/(N-k+1) de l'écart restant."""

    def __init__(self, n: int, cibler=PF.cibles):
        self.n, self.cibler = n, cibler
        self.cible, self.k, self.ctx_f = None, 0, None
        self.cibles = []           # (séance de formation, cible) : la décision, pour les contrôles
        self.tranches = []         # (séance, k, exposition maximale du livre après la tranche)

    def regle(self, ctx, w, nav, pp):
        if ctx["formation"]:
            self.cible, _ = self.cibler(ctx, w, nav, pp)
            K.verifier_neutralite(self.cible, ctx, pp.neutralite, ctx["date"])
            self.k, self.ctx_f = 1, ctx
            self.cibles.append((ctx["seance"], self.cible.copy()))
        else:
            if self.cible is None or self.k >= self.n:
                return w, {"execution": False}
            self.k += 1
        wn = w + (self.cible - w) / (self.n - self.k + 1)
        # plancher des shorts : un short tenu ou à ouvrir sous 500 M$ ce jour ne bouge pas, sauf rachat entier
        gel = ((w < 0) | (self.cible < 0)) & sous_plancher(ctx)
        reste_short = gel & (self.cible < 0)
        wn[reste_short] = w[reste_short]
        rachat = gel & (self.cible >= 0)               # short tenu dont la cible n'est pas un short : racheté en entier
        wn[rachat] = np.maximum(wn[rachat], 0.0)
        if not (np.abs(wn - w) > 1e-12).any():
            return w, {"execution": False}
        e = K.expositions_livre(wn, self.ctx_f)
        expo = max(abs(v) for k, v in e.items() if k != "net")
        self.tranches.append((ctx["seance"], self.k, expo))
        return wn, {"execution": True, "partielle": self.k < self.n, "complete": False, "controle_neutralite": False,
                    "tranche": self.k, "expo_max": expo}


def seances_tranches(mensuel: dict, n: int, s1: int) -> list[int]:
    """Séances de formation et leurs N-1 séances suivantes, sans dépasser la formation suivante ni la période."""
    fs = sorted(mensuel)
    out = []
    for i, f in enumerate(fs):
        borne = min(fs[i + 1] - 1 if i + 1 < len(fs) else s1, s1, f + n - 1)
        out.extend(range(f, borne + 1))
    return out


# --- 3. Piste 2 : paires dans le secteur -------------------------------------------------------------------------------

def selection_paires(R: np.ndarray, spx: np.ndarray, t: int, me: np.ndarray, adv: np.ndarray,
                     secteur: np.ndarray) -> list[tuple[int, int, float]]:
    """Paires suivies à la clôture de t : résidus contre le SPY sur 252 séances, corrélation >= 0,70 dans le secteur.

    Ne lit que R[t-251 : t+1], le SPY sur la même fenêtre et le panel connu en t. Rend [(i, j, corrélation)].
    """
    a = t - FENETRE + 1
    X = R[a:t + 1].astype(np.float64)
    obs = (~np.isnan(X)).sum(axis=0)
    elig = ((me >= ME_MIN_PAIRES) & (adv >= ADV_MIN_PAIRES) & (secteur > 0) & ~np.isnan(R[t].astype(np.float64))
            & (obs >= MIN_OBS))
    J = np.flatnonzero(elig)
    if len(J) < 2:
        return []
    X = np.clip(np.nan_to_num(X[:, J]), -ECRETAGE, ECRETAGE)
    m = np.nan_to_num(spx[a:t + 1].astype(np.float64))
    mc = m - m.mean()
    Xc = X - X.mean(axis=0)
    beta = (mc @ Xc) / (mc @ mc)
    E = Xc - np.outer(mc, beta)                          # résidu avec constante
    sd = E.std(axis=0)
    ok = sd > 0
    J, E, sd = J[ok], E[:, ok], sd[ok]
    Z = E / sd
    cand = []
    sect = secteur[J]
    for s in np.unique(sect):
        idx = np.flatnonzero(sect == s)
        if len(idx) < 2:
            continue
        Cm = Z[:, idx].T @ Z[:, idx] / Z.shape[0]
        iu = np.triu_indices(len(idx), 1)
        c = Cm[iu]
        garde = c >= SEUIL_CORR
        for i, j, v in zip(idx[iu[0][garde]], idx[iu[1][garde]], c[garde]):
            cand.append((-float(v), int(J[i]), int(J[j])))
    cand.sort()
    pris, sel = set(), []
    for v, i, j in cand:
        if i in pris or j in pris:
            continue
        sel.append((i, j, -v))
        pris.update((i, j))
        if len(sel) == MAX_SUIVIES:
            break
    return sel


def decisions_paires(R: np.ndarray, spx: np.ndarray, panels: dict, t0: int, t1: int, q: float) -> tuple[dict, dict]:
    """Décisions de la poche de paires aux clôtures t0..t1, exécutées en t+1.

    panels : {t_m: (me, adv, secteur)} pour chaque dernière séance de mois t_m (panel du mois connu à sa clôture).
    Rend ({séance d'exécution: {"decision", "ouvrir": [(A, B, wA, wB)], "fermer": [(A, B, motif)]}}, statistiques).
    Une décision en t ne lit que R jusqu'à t (fonction causale, testée dans tests/test_lot_construction.py).
    """
    debut = max(0, t0 - FENETRE - 5)
    Rw = np.clip(np.nan_to_num(R[debut:t1 + 1].astype(np.float64)), -ECRETAGE, ECRETAGE)
    LG = np.cumsum(np.log1p(Rw), axis=0)                # LG[u - debut] = somme des log(1 + r) jusqu'à u
    cote_m = ~np.isnan(R[debut:t1 + 1])

    def lg(u, j):
        return LG[u - debut, j] if u >= debut else 0.0

    def ecart(p, u):
        return (lg(u, p["A"]) - lg(p["a"] - 1, p["A"])) - (lg(u, p["B"]) - lg(p["a"] - 1, p["B"]))

    def z(p, u):
        return (ecart(p, u) - p["mu"]) / p["sd"]

    suivies, ouvertes, decisions = [], [], {}
    st = {"selections": {}, "ouvertes_par_seance": [], "fermetures": [], "ouvertures": 0}
    for t in range(t0, t1 + 1):
        if t in panels:
            me, adv, sect = panels[t]
            sel = selection_paires(R, spx, t, me, adv, sect)
            suivies = []
            for i, j, c in sel:
                p = {"A": i, "B": j, "a": t - FENETRE + 1, "corr": c, "bloquee": False}
                u = np.arange(p["a"], t + 1) - debut
                s = (LG[u, i] - lg(p["a"] - 1, i)) - (LG[u, j] - lg(p["a"] - 1, j))
                p["mu"], p["sd"] = float(s.mean()), float(s.std())
                if p["sd"] > 0:
                    suivies.append(p)
            st["selections"][t] = len(suivies)
        cote = cote_m[t - debut]
        fermer, restent = [], []
        for pos in ouvertes:
            if not (cote[pos["A"]] and cote[pos["B"]]):
                motif = "cote"
            else:
                zz = z(pos, t)
                motif = ("retour" if pos["signe"] * zz <= Z_SORTIE
                         else "duree" if t + 1 - pos["e"] >= DUREE_MAX else None)
            if motif is None:
                restent.append(pos)
            else:
                fermer.append((pos["A"], pos["B"], motif))
                st["fermetures"].append({"motif": motif, "duree": t + 1 - pos["e"]})
                for p in suivies:
                    if {p["A"], p["B"]} == {pos["A"], pos["B"]}:
                        p["bloquee"] = True
        ouvertes = restent
        occupes = {x for pos in ouvertes for x in (pos["A"], pos["B"])} | {x for f in fermer for x in f[:2]}
        cand = []
        for p in suivies:
            if not (cote[p["A"]] and cote[p["B"]]):
                continue
            zz = z(p, t)
            if p["bloquee"]:
                if abs(zz) <= Z_ENTREE:
                    p["bloquee"] = False
                continue
            if abs(zz) > Z_ENTREE and p["A"] not in occupes and p["B"] not in occupes:
                cand.append((-abs(zz), p["A"], p["B"], zz, p))
        cand.sort(key=lambda x: x[:3])
        ouvrir = []
        for _, A, B, zz, p in cand[:max(0, MAX_OUVERTES - len(ouvertes))]:
            sg = float(np.sign(zz))
            # z > 2 : A a fait mieux que B, on vend A et on achète B
            ouvertes.append({"A": A, "B": B, "a": p["a"], "mu": p["mu"], "sd": p["sd"], "signe": sg, "e": t + 1})
            ouvrir.append((A, B, -sg * q, sg * q))
            p["bloquee"] = True       # ouverte : elle ne se rouvrira qu'après un passage sous 2
        st["ouvertures"] += len(ouvrir)
        st["ouvertes_par_seance"].append(len(ouvertes))
        if ouvrir or fermer:
            decisions[t + 1] = {"decision": t, "ouvrir": ouvrir, "fermer": fermer}
    return decisions, st


def panels_selection(prep: dict) -> dict:
    """{t_m: (me, adv, secteur)} : le panel du mois fini en t_m est celui de la formation F03 en t_m + 1."""
    return {f - 1: (ctx["me_eom"], ctx["adv"], ctx["secteur"].astype(np.int64)) for f, ctx in prep["formations"].items()}


def chemin_paires(periode: str):
    return CACHE / f"paires_{periode}.pkl"


def paires_periode(prep: dict, periode: str) -> tuple[dict, dict]:
    """Décisions de la poche de paires sur une période (cache), de la veille de la première séance à l'avant-dernière."""
    f = chemin_paires(periode)
    if f.exists():
        return lire_pickle(f)
    s0, s1 = RY.bornes(prep["dates"], periode)
    q = PART_PAIRES * O.params_f03().brut_cible / (2 * MAX_OUVERTES)
    out = decisions_paires(prep["R"], prep["bm"]["spx"].to_numpy(), panels_selection(prep), s0 - 1, s1 - 1, q)
    ecrire_pickle(out, f)
    return out


class Paires:
    """Poche de paires : à chaque séance d'exécution, fermetures puis ouvertures décidées la veille."""

    def __init__(self, decisions: dict):
        self.decisions = decisions

    def regle(self, ctx, w, nav, pp):
        d = self.decisions.get(ctx["seance"])
        if not d:
            return w, {"execution": False}
        if d["decision"] >= ctx["seance"]:
            raise K.Violation(f"{ctx['date']:%Y-%m-%d} : paire décidée le jour de son exécution")
        wn = w.copy()
        for A, B, _ in d["fermer"]:
            wn[A] = wn[B] = 0.0
        for A, B, wa, wb in d["ouvrir"]:
            wn[A], wn[B] = wa, wb
        return wn, {"execution": True, "partielle": True, "complete": False, "controle_neutralite": False,
                    "ouvertures": len(d["ouvrir"]), "fermetures": len(d["fermer"])}


# --- 4. Piste 3 : contrôle des pertes ----------------------------------------------------------------------------------

class Pertes:
    """Échelle de F03 (1 ou 0,5) décidée à la clôture de t sur la VL de fin de séance, appliquée en t+1."""

    def __init__(self, mode: str, param: float, dates: pd.DatetimeIndex, bench: np.ndarray, cibler=PF.cibles):
        self.mode, self.param, self.dates, self.bench, self.cibler = mode, param, dates, bench, cibler
        self.echelle = 1.0                 # échelle du livre tenu
        self.prochaine = 1.0               # échelle décidée pour la séance suivante
        self.reduit = False
        self.plus_haut = C.MANDAT.capital_initial
        self.creux, self.sans_creux = None, 0
        self.vl_mois, self.bench_mois, self.mois_ok, self.mois_sous = C.MANDAT.capital_initial, 1.0, True, 0
        self.journal = []                  # (séance, échelle du livre en fin de séance, échelle décidée pour t+1)
        self.declenchements, self.remises = [], []

    def fin_de_mois(self, t: int) -> bool:
        return t + 1 >= len(self.dates) or self.dates[t + 1].month != self.dates[t].month

    def observer(self, t: int, vl: float) -> None:
        """Clôture de t : met à jour l'état avec la VL de t (frais compris) et décide l'échelle de t+1."""
        self.bench_mois *= 1.0 + float(self.bench[t])
        if self.reduit:
            self.mois_ok = False
            if vl < self.creux:
                self.creux, self.sans_creux = vl, 0
            else:
                self.sans_creux += 1
            if self.sans_creux >= SANS_CREUX:
                self.reduit, self.prochaine, self.plus_haut, self.mois_sous = False, 1.0, vl, 0
                self.remises.append(t)
        else:
            self.plus_haut = max(self.plus_haut, vl)
            if self.mode == "perte" and vl <= self.plus_haut * (1.0 - self.param):
                self.declencher(t, vl)
        if self.fin_de_mois(t):
            if self.mode == "sous_ref" and not self.reduit and self.mois_ok:
                sous = vl / self.vl_mois - 1.0 < self.bench_mois - 1.0
                self.mois_sous = self.mois_sous + 1 if sous else 0
                if self.mois_sous >= self.param:
                    self.declencher(t, vl)
            self.vl_mois, self.bench_mois, self.mois_ok = vl, 1.0, not self.reduit
        self.journal.append((t, self.echelle, self.prochaine))

    def declencher(self, t: int, vl: float) -> None:
        self.reduit, self.prochaine, self.creux, self.sans_creux, self.mois_sous = True, ECHELLE_BASSE, vl, 0, 0
        self.declenchements.append(t)

    def regle(self, ctx, w, nav, pp):
        s_av, s_ap = self.echelle, self.prochaine
        if ctx["formation"]:
            cible, info = self.cibler(ctx, w / s_av, nav * s_ap, pp)
            self.echelle = s_ap
            return cible * s_ap, {**info, "complete": True, "echelle": s_ap}
        if s_ap == s_av:
            return w, {"execution": False}
        wn = w * (s_ap / s_av)
        gel = (w < 0) & sous_plancher(ctx)
        wn[gel] = w[gel]
        self.echelle = s_ap
        return wn, {"execution": True, "partielle": True, "complete": False, "controle_neutralite": False,
                    "echelle": s_ap}


# --- 5. Une ligne -----------------------------------------------------------------------------------------------------

def poches_ligne(ligne: str, periode: str, prep: dict) -> tuple[list[dict], object]:
    fam, par = LIGNES[ligne]
    dates = prep["dates"]
    s0, s1 = RY.bornes(dates, periode)
    mensuel = formations_periode(prep)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else contexte_leger(prep, mensuel, f)
    if fam == "f03":
        return [{"part": 1.0, "calendrier": mensuel, "regle": RY.regle_f03}], None
    if fam == "etale":
        e = Etale(par)
        return [{"part": 1.0, "calendrier": RY.Calendrier(seances_tranches(mensuel, par, s1), leger),
                 "regle": e.regle}], e
    if fam in ("paires", "paires_seules"):
        dec, _ = paires_periode(prep, periode)
        p = Paires(dec)
        poche = {"part": 1.0, "calendrier": RY.Calendrier([t for t in dec if s0 <= t <= s1], leger), "regle": p.regle}
        if fam == "paires_seules":
            return [poche], p
        return [{"part": 1.0 - par, "calendrier": mensuel, "regle": regle_f03_part(1.0 - par)}, poche], p
    if fam in ("perte", "sous_ref"):
        obj = Pertes(fam, par, dates, prep["bm"]["bench"].to_numpy())
        return [{"part": 1.0, "calendrier": RY.Calendrier(range(s0, s1 + 1), leger), "regle": obj.regle,
                 "observer": obj.observer}], obj
    raise ValueError(ligne)


def seances_initiales(ligne: str, res: dict, obj) -> list:
    """Séances de la construction initiale : la première exécution, et toutes les tranches de la première cible."""
    rb = res["rebal"]
    prem = rb.loc[rb["motif"] == "programme", "date"]
    if isinstance(obj, Etale) and obj.cibles:
        f0 = obj.cibles[0][0]
        f1 = obj.cibles[1][0] if len(obj.cibles) > 1 else np.inf
        return [res["jour"].index[0]] + [res["dates"][t] for t, k, _ in obj.tranches if f0 <= t < f1]
    return [prem.iloc[0]] if len(prem) else []


def mesurer(res: dict, initiales: list) -> dict:
    """Mesures de rythmes.mesurer ; rotation 9.3 sans les séances de construction initiale ; frais par dollar échangé."""
    out = RY.mesurer(res)
    rb, j = res["rebal"], res["jour"]
    ans = len(j) / 252
    hors = ~(rb["date"].isin(initiales) & (rb["motif"] == "programme"))
    out["rotation_9.3_%/an"] = 100 * rb.loc[hors, "rotation"].sum() / ans
    echange = 2 * rb["rotation"].sum()
    out["frais_par_dollar_pb"] = 1e4 * rb["cout_frac"].sum() / echange if echange > 0 else np.nan
    return out


def extra(obj, res: dict) -> dict:
    """Mesures propres à chaque piste."""
    j = res["jour"]
    if isinstance(obj, Etale):
        ex = [e for _, k, e in obj.tranches if k < obj.n]
        return {"expo_max_intermediaire": float(max(ex)) if ex else np.nan, "tranches": len(obj.tranches)}
    if isinstance(obj, Paires):
        st = obj.stats
        fe = pd.DataFrame(st["fermetures"])
        ans = len(j) / 252
        return {"paires_suivies_moyenne": float(np.mean(list(st["selections"].values()))),
                "positions_ouvertes_moyenne": float(np.mean(st["ouvertes_par_seance"])),
                "ouvertures_par_an": st["ouvertures"] / ans,
                "duree_moyenne": float(fe["duree"].mean()) if len(fe) else np.nan,
                "part_fermee_par_le_temps": float((fe["motif"] == "duree").mean()) if len(fe) else np.nan}
    if isinstance(obj, Pertes):
        ech = np.array([e for _, e, _ in obj.journal])
        return {"part_seances_a_0,5": float((ech < 1).mean()), "declenchements": len(obj.declenchements),
                "remises": len(obj.remises)}
    return {}


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def simuler_ligne(periode: str, ligne: str, prep: dict | None = None, fin: str | None = None,
                  rendement_total: bool = C.RENDEMENT_TOTAL) -> tuple[dict, object]:
    prep = prep or RY.preparer_periode(periode, None)
    poches, obj = poches_ligne(ligne, periode, prep)
    if isinstance(obj, Paires):
        obj.stats = paires_periode(prep, periode)[1]
    mandat = replace(C.MANDAT, n_min=0) if LIGNES[ligne][0] == "paires_seules" else C.MANDAT
    res = MR.simuler(prep, poches, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=fin or PERIODES[periode][1],
                     mandat=mandat, rendement_total=rendement_total)
    res["dates"] = prep["dates"]
    return res, obj


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : simulation, mesures, séries gardées."""
    t0 = time.time()
    out = {"periode": periode, "ligne": ligne,
           "statut": "référence" if ligne == REFERENCE else "contrôle" if ligne in CONTROLES_SEULS else "candidat"}
    try:
        res, obj = simuler_ligne(periode, ligne)
        ini = seances_initiales(ligne, res, obj)
        out.update(mesurer(res, ini), **extra(obj, res), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"], "initiales": ini,
                       "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 6) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/lot_construction/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    # les décisions de paires d'une période sont calculées une fois, avant de lancer les lignes
    for p in sorted({p for p, n in a_faire if LIGNES[n][0] in ("paires", "paires_seules")}):
        if not chemin_paires(p).exists():
            paires_periode(RY.preparer_periode(p, None), p)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = {ex.submit(executer_ligne, p, n): (p, n) for p, n in a_faire}
            for fu in as_completed(futurs):
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : rotation {r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} "
                      f"({r['secondes']} s)")
    return tables


# --- 6. Contrôles avant la validation -----------------------------------------------------------------------------------

def controle_moteur(periode: str) -> dict:
    """Moteur aux options absentes = backtest.simuler sur F03 ; IR net de F03 contre 14:43 ; N = 1 = F03.

    En rendement de prix, comme à 14:43 (la correction des dividendes change l'IR de F03).
    """
    prep = RY.preparer_periode(periode, None)
    pp, pc = O.params_f03(), C.ParamsCouts()
    fin = PERIODES[periode][1]
    ref = B.simuler(prep, pp, pc, fin=fin, rendement_total=False)
    res, _ = simuler_ligne(periode, REFERENCE, prep, rendement_total=False)
    ecart = float(np.max(np.abs(res["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    ir = RY.mesurer(res)["IR_net"]
    ir_1443 = float(pd.read_csv(C.SORTIES / "validation_2017_2018" / f"{periode}.csv").set_index("ligne")
                    .loc[REFERENCE, "IR_net"])
    s0, s1 = RY.bornes(prep["dates"], periode)
    mensuel = formations_periode(prep)
    e = Etale(1)
    leger = lambda f: mensuel[f] if f in mensuel else contexte_leger(prep, mensuel, f)
    r1 = MR.simuler(prep, [{"part": 1.0, "calendrier": RY.Calendrier(seances_tranches(mensuel, 1, s1), leger),
                            "regle": e.regle}], pp, pc, fin=fin, rendement_total=False)
    ecart1 = float(np.max(np.abs(r1["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    return {"periode": periode, "ecart_relatif_VL_max": ecart, "IR_net": ir, "IR_net_1443": ir_1443,
            "etale_N1_ecart_relatif_VL_max": ecart1,
            "ok": bool(ecart <= 1e-9 and abs(ir - ir_1443) <= 0.005 and ecart1 <= 1e-9)}


def perturber_R(R: np.ndarray, t: int, graine: int) -> np.ndarray:
    """Tout ce qui suit la clôture de t est changé : rendements inversés et bruités, trous remplis."""
    rng = np.random.default_rng(graine)
    R2 = R.copy()
    bruit = rng.normal(0, 0.05, size=R2[t + 1:].shape).astype(np.float32)
    R2[t + 1:] = np.where(np.isnan(R2[t + 1:]), bruit, -R2[t + 1:] + bruit)
    return R2


def controle_paires(prep: dict, periode: str) -> dict:
    """Vraies données : décisions des paires jusqu'à t inchangées quand tout ce qui suit t change (trois séances)."""
    s0, s1 = RY.bornes(prep["dates"], periode)
    spx = prep["bm"]["spx"].to_numpy()
    panels = panels_selection(prep)
    q = PART_PAIRES * O.params_f03().brut_cible / (2 * MAX_OUVERTES)
    base, st = paires_periode(prep, periode)
    fins_mois = sorted(t for t in panels if s0 <= t < s1)
    choix = [fins_mois[len(fins_mois) // 3], s0 + (s1 - s0) // 2 + 7, s0 + 4 * (s1 - s0) // 5 + 3]
    verifs = []
    for t in choix:
        R2 = perturber_R(prep["R"], t, graine=t)
        spx2 = spx.copy()
        spx2[t + 1:] = -spx2[t + 1:]
        d2, _ = decisions_paires(R2, spx2, panels, s0 - 1, s1 - 1, q)
        a = {k: v for k, v in base.items() if v["decision"] <= t}
        b = {k: v for k, v in d2.items() if v["decision"] <= t}
        assert a == b, (periode, t)
        assert all(k == v["decision"] + 1 for k, v in base.items())
        apres = sum(1 for k, v in base.items() if v["decision"] > t and d2.get(k) != v)
        verifs.append({"decision": str(prep["dates"][t].date()), "decisions_identiques_jusqu_a_t": len(a),
                       "decisions_differentes_apres_t": apres})
    return {"verifications": verifs, "ok": True}


def controle_pertes(periode: str) -> dict:
    """Vraies données : f-053 avec des rendements changés après t garde les mêmes échelles jusqu'à t+1."""
    prep = RY.preparer_periode(periode, None)
    s0, s1 = RY.bornes(prep["dates"], periode)
    fin = str(prep["dates"][s0 + 300].date())
    _, o1 = simuler_ligne(periode, "f-053_perte5", prep, fin=fin)
    # une séance à pleine exposition, puis une chute forcée en t+1 : titres du décile haut du signal à -10 %, du bas à +10 %
    t = next(u for u, e, p in o1.journal if u >= s0 + 120 and e == 1.0 and p == 1.0)
    sig = prep["formations"][max(f for f in prep["formations"] if f <= t)]["signal"]
    haut, bas = sig >= np.nanquantile(sig, 0.9), sig <= np.nanquantile(sig, 0.1)
    R2 = perturber_R(prep["R"], t, graine=7)
    R2[t + 1, haut], R2[t + 1, bas] = -0.10, 0.10
    _, o2 = simuler_ligne(periode, "f-053_perte5", {**prep, "R": R2}, fin=fin)
    j1 = [x for x in o1.journal if x[0] <= t]
    j2 = [x for x in o2.journal if x[0] <= t]
    assert j1 == j2, "échelles différentes avant t"
    a1 = [x[1] for x in o1.journal if x[0] == t + 1]
    a2 = [x[1] for x in o2.journal if x[0] == t + 1]
    assert a1 == a2, "échelle de t+1 différente"
    d2 = [d for d in o2.declenchements if d > t]
    return {"seance": str(prep["dates"][t].date()), "echelles_identiques_jusqu_a_t_plus_1": True,
            "declenchements_base": len(o1.declenchements), "declenchements_perturbe": len(o2.declenchements),
            "premier_declenchement_perturbe_apres_t": str(prep["dates"][d2[0]].date()) if d2 else None,
            "journaux_differents_apres_t": o1.journal != o2.journal,
            "ok": bool(o1.journal != o2.journal)}


def controles() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    res = {}
    for p in VALIDATION:
        res[f"moteur_{p}"] = controle_moteur(p)
        trace(f"moteur {p} : {res[f'moteur_{p}']}")
    prep = RY.preparer_periode("v1718", None)
    res["paires_v1718"] = controle_paires(prep, "v1718")
    trace(f"paires : {res['paires_v1718']}")
    res["pertes_v1718"] = controle_pertes("v1718")
    trace(f"pertes : {res['pertes_v1718']}")
    res["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "controles.json", res)
    echecs = [k for k, x in res.items() if isinstance(x, dict) and x.get("ok") is False]
    if echecs:
        raise SystemExit(f"contrôles échoués : {echecs}")
    return res


# --- 7. Regroupement, différence mensuelle, choix ------------------------------------------------------------------------

def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    out = {"periode": "2017-2020", "ligne": ligne,
           "statut": "référence" if ligne == REFERENCE else "contrôle" if ligne in CONTROLES_SEULS else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    res = {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
           "formations": list(a["formations"]) + list(b["formations"])}
    out.update(mesurer(res, list(a["initiales"]) + list(b["initiales"])), note="")
    return out, res


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 16:32 : aucun refus, bêtas dans ±0,10, rotation < 400 %, marge de 0,10, t >= 1,5 ; meilleur IR net."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "diff_mensuelle_%", "supplement_frais_%/an",
                                                     "supplement_avant_frais_%/an")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["frais_information"] = bool(r.get("filtre_frais_ecart", False))
        dc["eligible"] = (not refuse) and dc["betas"] and dc["rotation"] and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert all(ctl[k]["ok"] for k in ("moteur_v1718", "moteur_v1920", "paires_v1718", "pertes_v1718"))
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    lignes, jours = [], {}
    for n in LIGNES:
        d, res = regrouper(n, notes[n])
        lignes.append(d)
        jours[n] = None if res is None else res["jour"]
    reg = RY.ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tables[p] = RY.ajouter_t(tables[p], jp)
        O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    return ch


def choix_committe() -> dict:
    import subprocess
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : décisions, simulations, t, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        ecrire_json(f_h, h)
    lancer([("test", n) for n in LIGNES], ouvriers=6)
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in LIGNES}
    t = RY.ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    e = a.parse_args().etape
    {"controles": controles, "valider": valider, "test": test}[e]()
