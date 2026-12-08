"""Neutralité aux expositions Arcana estimées par titre, sur F04 à 271 lignes (règle du 25/10, 00:30, JOURNAL.md,
commit 84413dc).

    PYTHONPATH=src uv run python -m kit.expositions_arcana controles   # point dans le temps des expositions estimées
    PYTHONPATH=src uv run python -m kit.expositions_arcana valider     # F04, puis f-170 à f-172 sur 2017-2018 et 2019-2020
    PYTHONPATH=src uv run python -m kit.expositions_arcana test        # refuse sans choix.json committé ; lecture unique

À chaque formation f, l'exposition de chaque titre aux 14 facteurs Arcana-US (bêta et styles) est estimée par MCO de
son rendement quotidien de prix (écrêté à ±30 %, moins le taux sans risque) sur les 252 séances f - 252 à f - 1 ;
moins de 63 séances : exposition nulle ; sinon coefficient x n / (n + 63). Les colonnes de neutralité sont ces
coefficients écrêtés aux centiles 1 et 99 de l'univers puis divisés par leur écart type, sans centrage.
f-170 : Quality et Growth ajoutés aux quatre styles de F04 ; f-171 : plus Earnings Yield et Excess Beta ; f-172 :
les quatre colonnes de f-171 à moitié (signal moyen des deux résidus, visée = moitié de l'exposition du livre pondéré
comme F04, bande et tranches ramenées aux expositions de la cible).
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
from functools import partial
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import attribution as AT
from . import bande_poids as BP
from . import config as C
from . import controles as K
from . import f04 as F4
from . import f04_neutralite as FN
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import rythmes as RY

SORTIE = C.SORTIES / "expositions_arcana"
CACHE = C.CACHE / "expositions_arcana"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, neutralité aux expositions Arcana estimées, 25/10 00:30 (commit 84413dc)"
REFERENCE = "F04"
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
BAISSE_R2, PERTE_IR_B = 10.0, 0.10
TOL_REPRISE = 0.005
FACTEURS = ["Market", "Beta Factor", "Size", "Quality", "Momentum", "Dividend Yield", "Earnings Yield", "Excess Beta",
            "Growth", "Leverage", "Liquidity", "Mid Cap", "Value", "Volatility"]
QUATRE = ("Quality", "Growth", "Earnings Yield", "Excess Beta")
FENETRE, MINIMUM, N0 = 252, 63, 63
CENTILES = (1.0, 99.0)
NB_BASE = 1 + len(AT.STYLES)            # bêta ex ante et quatre styles de F04
# ligne -> (colonnes Arcana ajoutées, part neutralisée)
VARIANTES = {"f-170_arcana_qualite_croissance": (("Quality", "Growth"), 1.0),
             "f-171_arcana_quatre": (QUATRE, 1.0),
             "f-172_arcana_moitie": (QUATRE, 0.5)}
CANDIDATS = list(VARIANTES)
FICHIER_MCP = CACHE / "facteurs_arcana_us_2015_2017.csv"     # MCP Arcana, modèle 3, relu le 25/10 à 00:20
FIN_MCP = "2017-01-02"

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Facteurs et expositions estimées --------------------------------------------------------------------------

def facteurs() -> pd.DataFrame:
    """Rendements quotidiens des 14 facteurs : MCP jusqu'au 2017-01-02, puis donnees_externes/arcana."""
    a = pd.read_csv(FICHIER_MCP, parse_dates=["date"]).set_index("date").loc[:FIN_MCP, FACTEURS]
    b = pd.read_csv(FN.ARCANA / "facteurs_quotidiens_arcana_us.csv", parse_dates=["date"]).set_index("date")[FACTEURS]
    f = pd.concat([a, b.loc[b.index > pd.Timestamp(FIN_MCP)]]).sort_index()
    if not f.index.is_unique or f.isna().any().any():
        raise ValueError("facteurs Arcana : dates en double ou valeurs manquantes")
    return f


def aligner(dates: pd.DatetimeIndex, f: pd.DataFrame) -> np.ndarray:
    """Facteurs sur les séances du fichier quotidien (NaN avant le premier jour connu)."""
    return f.reindex(dates).to_numpy(dtype=np.float64)


def estimer(R: np.ndarray, rf: np.ndarray, F: np.ndarray, f: int, fenetre: int = FENETRE,
            minimum: int = MINIMUM) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (titres x 14) et séances valides n de chaque titre, MCO sur les séances f - fenetre à f - 1."""
    a = f - fenetre
    if a < 0:
        raise ValueError("fenêtre avant le début du fichier quotidien")
    X = F[a:f]
    if np.isnan(X).any():
        raise ValueError(f"facteurs Arcana manquants dans la fenêtre de la séance {f}")
    Xc = np.column_stack([np.ones(fenetre), X])
    Y = np.clip(R[a:f].astype(np.float64), -AT.CLIP_RENDEMENT, AT.CLIP_RENDEMENT) - rf[a:f, None]
    ok = ~np.isnan(Y)
    n = ok.sum(axis=0)
    B = np.full((R.shape[1], X.shape[1]), np.nan)
    plein = n == fenetre
    if plein.any():
        B[plein] = np.linalg.lstsq(Xc, Y[:, plein], rcond=None)[0][1:].T
    for j in np.flatnonzero((n >= minimum) & ~plein):
        m = ok[:, j]
        B[j] = np.linalg.lstsq(Xc[m], Y[m, j], rcond=None)[0][1:]
    return B, n


def retrecir(B: np.ndarray, n: np.ndarray, minimum: int = MINIMUM, n0: int = N0) -> np.ndarray:
    """Coefficient x n / (n + n0) ; zéro sous `minimum` séances."""
    lam = np.where(n >= minimum, n / (n + n0), 0.0)
    return np.where(lam[:, None] > 0, np.nan_to_num(B) * lam[:, None], 0.0)


def colonnes(B: np.ndarray, n: np.ndarray, univers: np.ndarray, noms) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(colonnes de neutralité, écarts types de la coupe, coefficients rétrécis écrêtés) pour les facteurs `noms`."""
    idx = [FACTEURS.index(x) for x in noms]
    shr = retrecir(B[:, idx], n)
    ok = univers & (n >= MINIMUM)
    if ok.sum() < 20:
        raise ValueError("moins de 20 titres avec une exposition estimée")
    cols, brut, ech = np.zeros_like(shr), np.zeros_like(shr), np.zeros(len(idx))
    for k in range(len(idx)):
        lo, hi = np.percentile(shr[ok, k], CENTILES)
        x = np.clip(shr[:, k], lo, hi)
        ech[k] = x[ok].std()
        brut[:, k] = np.where(ok, x, 0.0)
        cols[:, k] = np.where(ok, x / ech[k], 0.0)
    return cols, ech, brut


def chemin_estimations(periode: str):
    return CACHE / f"estimations_{periode}.pkl"


def estimations(periode: str, prep: dict) -> dict:
    """{séance de formation : (coefficients float32, séances valides)} de la période, gardés dans le cache."""
    ch = chemin_estimations(periode)
    if ch.exists():
        return lire_pickle(ch)
    F = aligner(prep["dates"], facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    est = {}
    for f in sorted(prep["formations"]):
        B, n = estimer(prep["R"], rf, F, f)
        est[f] = (B.astype(np.float32), n.astype(np.int16))
    ecrire_pickle(est, ch)
    return est


# --- 2. Contextes enrichis et construction de f-172 ----------------------------------------------------------------

def enrichir(prep: dict, ligne: str, est: dict) -> dict:
    """Colonnes Arcana ajoutées aux styles de chaque formation ; f-172 reçoit aussi sa construction partielle."""
    noms, part = VARIANTES[ligne]
    formations = {}
    for f, ctx in prep["formations"].items():
        B, n = est[f]
        cols, ech, _ = colonnes(B.astype(np.float64), n.astype(np.int64), ctx["univers"], noms)
        c = dict(ctx)
        c["styles_f04"] = ctx["styles"]
        c["styles"] = np.column_stack([ctx["styles"], cols])
        c["arcana"], c["arcana_ech"] = cols, ech
        if part < 1.0:
            c["cibles"] = partial(cibles_partielles, part=part)
        formations[f] = c
    return {**prep, "formations": formations}


def verifier_configuration(pp: C.ParamsPortefeuille) -> None:
    """La construction partielle reprend seulement le chemin de F04 dans portefeuille.cibles."""
    ok = (pp.neutralite == "facteurs" and not pp.neutre_secteur and pp.taille_risque and pp.bande == "partielle"
          and getattr(pp, "resultats_k", 0) == 0 and getattr(pp, "renouvellement", 1) == 1)
    if not ok:
        raise ValueError("f-172 : paramètres hors du chemin de F04")


def cibles_partielles(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                      part: float = 0.5) -> tuple[np.ndarray, dict]:
    """portefeuille.cibles de F04, colonnes Arcana neutralisées à `part` (signal, poids, bande) : le signal est
    (1 - part) x résidu de F04 + part x résidu sur toutes les colonnes, et les colonnes Arcana du livre valent
    (1 - part) x celles du même livre pondéré comme F04."""
    verifier_configuration(pp)
    if "choix_jambes" in ctx or "poids_depart" in ctx:
        raise ValueError("f-172 : crochet inattendu dans le contexte")
    s0 = PF.neutraliser_signal(ctx["signal"], {**ctx, "styles": ctx["styles_f04"]})
    s1 = PF.neutraliser_signal(ctx["signal"], ctx)
    s = (1.0 - part) * s0 + part * s1
    base = ~np.isnan(s) & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    pos_long = pp.brut_cible / 2 / pp.n_long * nav
    pos_short = pp.brut_cible / 2 / pp.n_short * nav
    elig_long = base & (ctx["adv"] * pp.max_jours_adv >= pos_long)
    elig_short = (base & (ctx["adv"] * pp.max_jours_adv >= pos_short) & (ctx["me_formation"] >= m.plancher_short_me)
                  & (ctx["me_eom"] >= m.plancher_short_me))
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    inv_vol = 1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4)
    w = np.zeros(len(s))
    w[longs] = PF.plafonner(inv_vol[longs], plafond[longs], pp.brut_cible / 2)
    w[shorts] = -PF.plafonner(inv_vol[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    A0 = np.vstack([b[tenus], ctx["styles_f04"][tenus].T])
    Aa = ctx["arcana"][tenus].T
    brut = float(np.abs(w[tenus]).sum())
    w1 = PF.ajuster_facteurs(w[tenus], A0, plafond[tenus], brut)
    t = (1.0 - part) * (Aa @ w1)        # part neutralisée : 1 annule, 0 garde l'exposition de F04
    w[tenus] = PF.ajuster_facteurs(w[tenus], np.vstack([A0, Aa]), plafond[tenus], brut,
                                   vise=np.concatenate([np.zeros(len(A0)), t]))
    w_b, continues, figees = BP.bander(w, w_actuel, plafond, pp.bande, pp.bande_valeur)
    A = BP.expositions(ctx, "facteurs")
    vise = np.concatenate([np.zeros(NB_BASE), ctx["arcana"].T @ w])
    wf, passe = BP.corriger(w_b, w, figees, A, plafond, vise=vise)
    ecart = float(np.abs(ctx["arcana"].T @ wf - t).max())
    if ecart > C.TOLERANCE_NEUTRALITE + 1e-8:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, colonnes Arcana à {ecart:.4f} de leur visée")
    demi = lambda x: 0.5 * float(np.abs(x).sum())
    info = {"n_elig_long": int(elig_long.sum()), "n_elig_short": int(elig_short.sum()), "n_long": int(len(longs)),
            "n_short": int(len(shorts)), "jambe_long": float(wf[wf > 0].sum()), "jambe_short": float(-wf[wf < 0].sum()),
            "beta_ex_ante_livre": float(wf @ b), "secteurs_d_un_seul_cote": 0,
            "bande_continues": int(continues.sum()), "bande_figees": int(figees.sum()), "bande_passe": passe,
            "rotation_cible": demi(w - w_actuel), "rotation_bande": demi(w_b - w_actuel),
            "rotation_correction": demi(wf - w_b), "rotation_finale": demi(wf - w_actuel)}
    return wf, info


def visee(A: np.ndarray, cible: np.ndarray) -> np.ndarray:
    """Zéro sur le bêta et les quatre styles de F04, exposition de la cible sur les colonnes Arcana."""
    return np.concatenate([np.zeros(NB_BASE), A[NB_BASE:] @ cible])


class EtaleVise(F4.EtaleEquilibre):
    """f-172 : f-110 dont chaque tranche est ramenée aux expositions de la cible (zéro hors colonnes Arcana)."""

    def __init__(self, n: int, cibler=PF.cibles, tol: float = C.TOLERANCE_NEUTRALITE):
        super().__init__(n, cibler, tol)
        self.vise = None
        self.expo_elargie = []     # (séance, k, plus grand écart à la visée sur le bêta et toutes les colonnes)

    def regle(self, ctx, w, nav, pp):
        if ctx["formation"]:
            self.cible, _ = self.cibler(ctx, w, nav, pp)
            K.verifier_neutralite(self.cible, ctx, pp.neutralite, ctx["date"])
            self.k, self.ctx_f = 1, ctx
            self.cibles.append((ctx["seance"], self.cible.copy()))
            self.vise = visee(F4.matrice_expositions(ctx), self.cible)
            e = float(np.abs(F4.matrice_expositions(ctx)[:NB_BASE] @ self.cible).max())
            if e > self.tol + 1e-8:
                raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, exposition {e:.4f} > {self.tol}")
        else:
            if self.cible is None or self.k >= self.n:
                return w, {"execution": False}
            self.k += 1
        A = F4.matrice_expositions(self.ctx_f)
        wn, fixes = F4.pas_de_tranche(w, self.cible, self.n, self.k, ctx)
        e0 = K.expositions_livre(wn, self.ctx_f)
        avant = max(abs(v) for c, v in e0.items() if c != "net")
        correction = 0.0
        if not np.allclose(wn, self.cible, rtol=0.0, atol=1e-12):
            wc = F4.equilibrer(wn, fixes, A, F4.plafond_lignes(ctx, nav, pp), vise=self.vise)
            correction = 0.5 * float(np.abs(wc - wn).sum())
            wn = wc
        if not (np.abs(wn - w) > 1e-12).any():
            return w, {"execution": False}
        ev = K.verifier_neutralite(wn, self.ctx_f, pp.neutralite, ctx["date"], self.tol)
        expo = max(abs(v) for c, v in ev.items() if c != "net")
        e = float(np.abs(A @ wn - self.vise).max())
        if e > self.tol + 1e-8:
            raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : tranche {self.k}, écart à la visée {e:.4f} > {self.tol}")
        self.tranches.append((ctx["seance"], self.k, expo))
        self.corrections.append((ctx["seance"], self.k, correction, avant))
        self.expo_elargie.append((ctx["seance"], self.k, e))
        return wn, {"execution": True, "partielle": self.k < self.n, "complete": False, "controle_neutralite": False,
                    "tranche": self.k, "expo_max": expo}


# --- 3. Une ligne ---------------------------------------------------------------------------------------------------

def poches(periode: str, prep: dict, ligne: str) -> tuple[list[dict], object]:
    """Poche unique : trois tranches équilibrées, contrôle sur toutes les colonnes (f-170, f-171) ou visée (f-172)."""
    _, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    obj = EtaleVise(F4.TRANCHES) if VARIANTES[ligne][1] < 1.0 else FN.EtaleElargi(F4.TRANCHES)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    return [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], obj


def simuler(ligne: str, periode: str, prep: dict, est: dict | None = None,
            lignes: list | None = None) -> tuple[dict, object]:
    """F04 (kit.f04) ou une variante (contextes enrichis, tranches contrôlées)."""
    if ligne == REFERENCE:
        return F4.simuler("equilibre", True, periode, prep, pp=F4.params(), nom=ligne, lignes=lignes)
    p = enrichir(prep, ligne, est)
    po, obj = poches(periode, p, ligne)
    res = MR.simuler(p, po, F4.params(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1], rendement_total=True,
                     lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj


def initiales(res: dict, obj) -> list:
    return LC.seances_initiales("", res, obj)


# --- 4. Mesures -----------------------------------------------------------------------------------------------------

def regression(jour: pd.DataFrame, x: pd.DataFrame) -> dict:
    """MCO avec constante de r_brut - rf : R², part propre annualisée et son t, coefficients des quatre facteurs."""
    y = jour["r_brut"] - jour["rf"]
    xx = x.reindex(y.index)
    ok = xx.notna().all(axis=1) & y.notna()
    n, k = int(ok.sum()), xx.shape[1] + 1
    if n < k + 20:
        raise ValueError("facteurs Arcana insuffisants ou dates décalées")
    X = np.column_stack([np.ones(n), xx.loc[ok].to_numpy(dtype=float)])
    Y = y.loc[ok].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ coef
    s2 = e @ e / (n - k)
    se0 = float(np.sqrt(s2 * np.linalg.pinv(X.T @ X)[0, 0]))
    out = {"R2_%": 100 * float(1 - e @ e / ((Y - Y.mean()) @ (Y - Y.mean()))),
           "part_propre_%/an": 100 * 252 * float(coef[0]), "t_part_propre": float(coef[0] / se0), "seances": n}
    noms = list(xx.columns)
    for f in QUATRE:
        out[f"coef_{f}"] = float(coef[1 + noms.index(f)])
    return out


def expo_ex_ante(obj, prep: dict, est: dict) -> pd.DataFrame:
    """Exposition de chaque cible aux quatre coefficients estimés (rétrécis, écrêtés, non mis à l'échelle)."""
    out = []
    for f, cible in getattr(obj, "cibles", []):
        B, n = est[f]
        _, _, brut = colonnes(B.astype(np.float64), n.astype(np.int64), prep["formations"][f]["univers"], QUATRE)
        out.append({"formation": prep["dates"][f], **{f"exante_{x}": float(cible @ brut[:, k])
                                                      for k, x in enumerate(QUATRE)}})
    return pd.DataFrame(out)


def resumer_ex_ante(ex: pd.DataFrame) -> dict:
    return {f"exante_{x}": float(ex[f"exante_{x}"].mean()) for x in QUATRE} if len(ex) else {}


def mesurer(res: dict, obj, ini: list, ex: pd.DataFrame, avec_industries: bool = False) -> dict:
    """Mesures de kit.f04 (rotation 9.3 sans la construction initiale), frais, régressions Arcana, ex ante."""
    out = LC.mesurer(res, ini)
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(res["jour"]["n"].max())
    if isinstance(obj, LC.Etale):
        out.update(LC.extra(obj, res))
    if getattr(obj, "expo_elargie", None):
        out["expo_elargie_max"] = float(max(e for _, _, e in obj.expo_elargie))
    for suffixe, ind in [("14", False)] + ([("74", True)] if avec_industries else []):
        for c, v in regression(res["jour"], FN.facteurs_arcana(ind)).items():
            out[f"{c}_{suffixe}"] = v
    out.update(resumer_ex_ante(ex))
    return out


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_lot(periode: str, noms: list[str], exporter: str | None = None) -> list[dict]:
    """Lignes d'une période dans un processus : une préparation, une simulation par ligne, séries gardées."""
    prep = F4.preparer(periode)
    est = estimations(periode, prep)
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        releve = [] if nom == exporter else None
        try:
            res, obj = simuler(nom, periode, prep, est, lignes=releve)
            ini = initiales(res, obj)
            ex = expo_ex_ante(obj, prep, est)
            d.update(mesurer(res, obj, ini, ex, avec_industries=periode == "test"), note="")
            garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"], "initiales": ini,
                     "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                     "expo_elargie": getattr(obj, "expo_elargie", None), "ex_ante": ex}
            if releve is not None:
                garde["positions"] = F4.positions_arcana(res, prep, F4.livres_quotidiens(releve, len(prep["permnos"])))
            ecrire_pickle(garde, chemin_series(periode, nom))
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
        futurs = [ex.submit(executer_lot, *lot) for lot in lots]
        for fu in as_completed(futurs):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : IR net {d.get('IR_net', np.nan):.3f}, "
                      f"R² {d.get('R2_%_14', np.nan):.2f} %, {d['note']} ({d['secondes']} s)")
    return lignes


# --- 5. Regroupement et choix ---------------------------------------------------------------------------------------

def regrouper(ligne: str) -> dict:
    """2017-2020 : les deux périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    expo = [e for x in (a, b) for e in (x["expo_elargie"] or [])]
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"]),
            "expo_elargie_max": max((e for _, _, e in expo), default=np.nan),
            "ex_ante": pd.concat([a["ex_ante"], b["ex_ante"]], ignore_index=True)}


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """Différence des rendements nets mensuels avec F04 et son t."""
    t = table.copy()
    for c in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[c] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for c, x in F4.t_contre(jours[n], jours[REFERENCE]).items():
                t.loc[i, c] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 00:30 : critère (a) d'abord (meilleur IR net), sinon (b) (plus forte baisse du R²), sinon F04 ;
    export : la désignée, sinon la non refusée à la meilleure part propre sur 2017-2020."""
    t = reg.set_index("ligne")
    f = t.loc[REFERENCE]
    ir_f, r2_f = float(f["IR_net"]), float(f["R2_%_14"])
    choix = {"ligne": REFERENCE, "statut": "F04 reste", "IR_net_F04": ir_f, "R2_%_14_F04": r2_f, "candidats": {}}
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "R2_%_14", "part_propre_%/an_14", "expo_elargie_max")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["a_marge"] = bool(dc["IR_net"] >= ir_f + MARGE_IR)
        dc["a_t"] = bool(dc["t_diff"] >= T_MIN)
        dc["b_baisse_R2"] = bool(dc["R2_%_14"] <= r2_f - BAISSE_R2)
        dc["b_IR"] = bool(dc["IR_net"] >= ir_f - PERTE_IR_B)
        base = (not refuse) and dc["betas"] and dc["rotation"]
        dc["critere_a"] = bool(base and dc["a_marge"] and dc["a_t"])
        dc["critere_b"] = bool(base and dc["b_baisse_R2"] and dc["b_IR"])
        choix["candidats"][c] = dc
    cd = choix["candidats"]
    a = [c for c in cd if cd[c]["critere_a"]]
    b = [c for c in cd if cd[c]["critere_b"]]
    if a:
        choix.update(ligne=min(a, key=lambda c: (-cd[c]["IR_net"], FN.numero(c))), statut="désignée, critère (a)")
    elif b:
        choix.update(ligne=min(b, key=lambda c: (cd[c]["R2_%_14"], -cd[c]["IR_net"], FN.numero(c))),
                     statut="candidate produit, critère (b)")
    non_refuses = [c for c in cd if not cd[c]["refuse"]]
    choix["export"] = choix["ligne"] if choix["ligne"] != REFERENCE else (
        min(non_refuses, key=lambda c: (-cd[c]["part_propre_%/an_14"], FN.numero(c))) if non_refuses else None)
    choix["passent_a"], choix["passent_b"] = a, b
    return choix


def verifier_reprise(tables: dict) -> dict:
    """F04 recalculée redonne l'IR net de f-110_etale3_equilibre de sorties/f04/ à TOL_REPRISE près."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(F4.SORTIE / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[REFERENCE, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > TOL_REPRISE:
        raise SystemExit(f"F04 recalculée s'écarte de sorties/f04/ : {ecarts}")
    return ecarts


def mesures_regroupees(n: str) -> dict:
    res = regrouper(n)
    d = {"periode": "2017-2020", "ligne": n, **LC.mesurer(res, res["initiales"]), "note": ""}
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    d["lignes_max"] = int(res["jour"]["n"].max())
    d["expo_elargie_max"] = res["expo_elargie_max"]
    d.update({f"{c}_14": v for c, v in regression(res["jour"], FN.facteurs_arcana(False)).items()})
    d.update(resumer_ex_ante(res["ex_ante"]))
    return d, res["jour"]


def valider() -> dict:
    """F04 (reprise contrôlée), puis f-170 à f-172 sur 2017-2018 et 2019-2020 ; regroupement ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    SORTIE.mkdir(parents=True, exist_ok=True)
    for p in VALIDATION:                       # estimations une fois, avant les processus qui les lisent
        estimations(p, F4.preparer(p))
    t_ref = pd.DataFrame(lancer([(p, [REFERENCE]) for p in VALIDATION]))
    ecarts = verifier_reprise({p: t_ref[t_ref["periode"] == p] for p in VALIDATION})
    trace(f"reprise de F04 : écarts d'IR net {ecarts}")
    t_var = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CANDIDATS]))
    tables = pd.concat([t_ref, t_var], ignore_index=True)
    noms = [REFERENCE] + CANDIDATS
    lignes, jours = [], {}
    for n in noms:
        notes = " ; ".join(x for x in tables.loc[tables["ligne"] == n, "note"] if isinstance(x, str) and x)
        if notes:
            lignes.append({"periode": "2017-2020", "ligne": n, "note": notes})
            jours[n] = None
        else:
            d, jours[n] = mesures_regroupees(n)
            lignes.append(d)
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        tp = tables[tables["periode"] == p].copy()
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in noms}
        O.ecrire_atomique(ajouter_t(tp, jp), SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in noms if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 reprise_F04=ecarts, ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} ({choix['statut']}), export {choix['export']}")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert (ref["ligne"], ref["statut"], ref["export"]) == (ch["ligne"], ch["statut"], ch["export"]), (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        assert ch["ecrit_le"] < json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
    return ch


# --- 6. Test : lecture unique ---------------------------------------------------------------------------------------

def choix_committe() -> dict:
    """choix.json existe et est committé tel quel, sinon refus."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def ecrire_positions(pos: pd.DataFrame, ligne: str) -> list[str]:
    """Positions Arcana : un fichier par année si l'historique dépasse 1 Mo, sinon un seul ; dernière date à part."""
    for vieux in SORTIE.glob("positions_arcana_*.csv"):
        vieux.unlink()
    CACHE.mkdir(parents=True, exist_ok=True)
    tout = CACHE / f"positions_arcana_{ligne}.csv"
    pos.to_csv(tout, index=False)
    if tout.stat().st_size <= 1_000_000:
        noms = [f"positions_arcana_{ligne}.csv"]
        pos.to_csv(SORTIE / noms[0], index=False)
    else:
        noms = []
        for annee, g in pos.groupby(pos["Date"].str[:4]):
            noms.append(f"positions_arcana_{ligne}_{annee}.csv")
            g.to_csv(SORTIE / noms[-1], index=False)
    pos[pos["Date"] == pos["Date"].max()].to_csv(SORTIE / f"positions_arcana_{ligne}_derniere.csv", index=False)
    return noms


def test(lecture: str) -> pd.DataFrame:
    """Lecture unique du test : F04 et les trois variantes ; positions de la ligne exportée."""
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    estimations("test", F4.preparer("test"))
    noms = [REFERENCE] + CANDIDATS
    exporter = choix["export"]
    t = pd.DataFrame(lancer([("test", [n], exporter if n == exporter else None) for n in noms], ouvriers=4))
    t = t.set_index("ligne").loc[noms].reset_index()
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in noms}
    t = ajouter_t(t, jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in noms if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    if exporter and chemin_series("test", exporter).exists():
        h["positions"] = ecrire_positions(lire_pickle(chemin_series("test", exporter))["positions"], exporter)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


# --- 7. Contrôles avant la validation -------------------------------------------------------------------------------

def controle_point_dans_le_temps(periode: str, rangs: tuple[int, ...], graine: int = 20261025) -> list[dict]:
    """Expositions d'une formation identiques quand rendements des titres et facteurs sont remplacés par du bruit à
    partir de la séance de formation ; la dernière séance lue précède la formation."""
    prep = F4.preparer(periode)
    F = aligner(prep["dates"], facteurs())
    rf = prep["bm"]["rf"].to_numpy(dtype=np.float64)
    fs = sorted(prep["formations"])
    rng = np.random.default_rng(graine)
    out = []
    for i in rangs:
        f = fs[i]
        B, n = estimer(prep["R"], rf, F, f)
        R2, F2, rf2 = prep["R"].copy(), F.copy(), rf.copy()
        R2[f:] = rng.normal(0, 0.05, R2[f:].shape).astype(R2.dtype)
        F2[f:] = rng.normal(0, 0.01, F2[f:].shape)
        rf2[f:] = 0.5
        B2, n2 = estimer(R2, rf2, F2, f)
        if not (np.array_equal(B, B2, equal_nan=True) and np.array_equal(n, n2)):
            raise K.Violation(f"point dans le temps rompu à la formation du {prep['dates'][f]:%Y-%m-%d}")
        U = prep["formations"][f]["univers"]
        _, ech, brut = colonnes(B, n, U, QUATRE)
        out.append({"formation": f"{prep['dates'][f]:%Y-%m-%d}", "premiere_seance_lue": f"{prep['dates'][f - FENETRE]:%Y-%m-%d}",
                    "derniere_seance_lue": f"{prep['dates'][f - 1]:%Y-%m-%d}", "univers": int(U.sum()),
                    "part_univers_63_seances": float((n[U] >= MINIMUM).mean()),
                    "part_univers_252_seances": float((n[U] == FENETRE).mean()),
                    **{f"ecart_type_{x}": float(ech[k]) for k, x in enumerate(QUATRE)}})
    return out


def controles() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    pit = controle_point_dans_le_temps("v1718", (0, 11, 23)) + controle_point_dans_le_temps("v1920", (0,))
    res = {"point_dans_le_temps": pit, "facteurs": {"premier_jour": str(facteurs().index.min().date()),
                                                    "dernier_jour": str(facteurs().index.max().date())},
           "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(SORTIE / "controles.json", res)
    trace(f"contrôles : {res}")
    return res


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test":
        if not x.lecture:
            raise SystemExit("--lecture Txx obligatoire")
        test(x.lecture)
    else:
        {"controles": controles, "valider": valider}[x.etape]()
