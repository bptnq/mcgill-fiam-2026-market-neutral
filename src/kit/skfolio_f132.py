"""Poids par skfolio dans les jambes de f-132 (règle du 25/10, JOURNAL.md, commit 1d457ae).

    uv run --with skfolio==1.8.1 env PYTHONPATH=src python -m kit.skfolio_f132 controles   # (a) et (b), avant tout
    uv run --with skfolio==1.8.1 env PYTHONPATH=src python -m kit.skfolio_f132 valider     # f-270 à f-272, choix.json
    uv run --with skfolio==1.8.1 env PYTHONPATH=src python -m kit.skfolio_f132 test --lecture T71   # lecture unique

Les noms de f-132 (136 longs, 135 shorts, tampon 5) ne changent pas. Seuls les poids de départ de chaque jambe, qui
valent 1 / rvol_21d dans F04, sont remplacés par le crochet `ctx["poids_depart"]` de `portefeuille.cibles` :
f-270 par HRP (covariance de Ledoit-Wolf), f-271 par un budget de risque égal (Ledoit-Wolf), f-272 par le score
divisé par la variance spécifique d'une covariance débruitée. Plafonds, neutralité, échange partiel, brut, trois
tranches et coûts restent ceux de F04 à 271 lignes. La covariance se lit sur les 252 séances f - 252 à f - 1.
skfolio n'est pas une dépendance du dépôt : elle se charge à la volée (`uv run --with skfolio==1.8.1`) et n'est
importée que dans les fonctions qui s'en servent.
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
from . import f04 as F4
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import ridge_moyenne as RM
from . import rythmes as RY

SORTIE = C.SORTIES / "skfolio_f132"
CACHE = C.CACHE / "skfolio_f132"
VERSION_SKFOLIO = "1.8.1"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, poids par skfolio dans les jambes de f-132, 25/10 (commit 1d457ae, 07:12:40)"
REFERENCE = "f-132"
LIGNE_F132 = "f-132_estimations"
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
FENETRE = 252
MIN_OBS = 20
PLANCHER_NUMERIQUE = 1e-6
PLANCHER_CONVICTION = 0.10                        # comme paquet_signaux.PLANCHER_CONVICTION (f-005, 24/10)
TOL_DEBRUITAGE = 1e-10

HRP, BUDGET, SPECIFIQUE, CONTROLE = "f-270_hrp", "f-271_budget_risque", "f-272_score_specifique", "f-132_controle"
CANDIDATS = [HRP, BUDGET, SPECIFIQUE]
ARCHIVES = {"F04": "F04", REFERENCE: LIGNE_F132}  # séries gardées de kit.ridge_moyenne
CONTEXTE = ("F04", REFERENCE)

trace, ecrire_json, ecrire_pickle, lire_pickle = F4.trace, F4.ecrire_json, F4.ecrire_pickle, F4.lire_pickle


# --- 1. Fenêtre de rendements -------------------------------------------------------------------------------------------

def fenetre(R: np.ndarray, fin_info: int, seance: int, colonnes: np.ndarray, n: int = FENETRE
            ) -> tuple[np.ndarray, np.ndarray]:
    """Rendements des séances fin_info - n + 1 à fin_info pour les colonnes ; manquants : colonne centrée, 0 aux
    séances manquantes, puis multipliée par √(n / n observés). Refuse une fenêtre qui touche la séance de décision."""
    if not fin_info < seance:
        raise K.Violation(f"fenêtre de covariance jusqu'à la séance {fin_info}, décision en {seance}")
    debut = fin_info - n + 1
    if debut < 0:
        raise ValueError(f"fenêtre de {n} séances impossible avant la séance {seance}")
    X = np.asarray(R[debut:fin_info + 1][:, colonnes], dtype=np.float64)
    obs = np.isfinite(X)
    nobs = obs.sum(axis=0)
    moy = np.where(nobs > 0, np.where(obs, X, 0.0).sum(axis=0) / np.maximum(nobs, 1), 0.0)
    Xc = np.where(obs, X - moy, 0.0) * np.sqrt(n / np.maximum(nobs, 1))
    return Xc, nobs


# --- 2. Poids d'une jambe par skfolio -----------------------------------------------------------------------------------

def prior_ledoit_wolf():
    from skfolio.moments import LedoitWolf
    from skfolio.prior import EmpiricalPrior
    return EmpiricalPrior(covariance_estimator=LedoitWolf())


def poids_hrp(X: np.ndarray) -> np.ndarray:
    """f-270 : HRP de skfolio, variance, a priori de Ledoit-Wolf, distance et classification par défaut."""
    from skfolio.optimization import HierarchicalRiskParity
    return np.asarray(HierarchicalRiskParity(prior_estimator=prior_ledoit_wolf()).fit(X).weights_, dtype=np.float64)


def poids_budget(X: np.ndarray) -> np.ndarray:
    """f-271 : budget de risque égal de skfolio, variance, a priori de Ledoit-Wolf, Clarabel."""
    from skfolio.optimization import RiskBudgeting
    return np.asarray(RiskBudgeting(prior_estimator=prior_ledoit_wolf()).fit(X).weights_, dtype=np.float64)


def debruiter(X: np.ndarray) -> dict:
    """DenoiseCovariance de skfolio, refait pas à pas pour lire k et la partie bruit ; écart à skfolio vérifié.

    Rend la covariance de skfolio, celle refaite ici, k (valeurs propres au-dessus du bord de Marchenko-Pastur), la
    variance spécifique v_i = σ_i² x (partie bruit)_ii / (corrélation débruitée avant renormalisation)_ii et l'écart
    relatif maximal entre les deux covariances.
    """
    import scipy.optimize as sco
    import sklearn.neighbors as skn
    from skfolio.moments import DenoiseCovariance
    from skfolio.utils.stats import corr_to_cov, cov_nearest, cov_to_corr

    est = DenoiseCovariance().fit(X)
    cov0 = est.covariance_estimator_.covariance_
    n_obs, n = X.shape
    q = n_obs / n
    corr, std = cov_to_corr(cov0)
    e_val, e_vec = np.linalg.eigh(corr)
    ordre = e_val.argsort()[::-1]
    e_val, e_vec = e_val[ordre], e_vec[:, ordre]

    def marchenko(x):
        v = x[0]
        e_min, e_max = v * (1 - (1.0 / q) ** 0.5) ** 2, v * (1 + (1.0 / q) ** 0.5) ** 2
        lin = np.linspace(e_min, e_max, 1000)
        pdf0 = q / (2 * np.pi * v * lin) * ((e_max - lin) * (lin - e_min)) ** 0.5
        kde = skn.KernelDensity(kernel="gaussian", bandwidth=0.01).fit(e_val.reshape(-1, 1))
        pdf1 = np.exp(kde.score_samples(lin.reshape(-1, 1)))
        return np.sum((pdf1 - pdf0) ** 2)

    var = sco.minimize(marchenko, x0=0.5, bounds=((1e-5, 1 - 1e-5),))["x"][0]
    k = int(e_val.shape[0] - e_val[::-1].searchsorted(var * (1 + (1.0 / q) ** 0.5) ** 2))
    e_val_ = e_val.copy()
    e_val_[k:] = e_val_[k:].sum() / float(e_val_.shape[0] - k)
    c_tilde = e_vec @ np.diag(e_val_) @ e_vec.T
    corr2, _ = cov_to_corr(c_tilde)
    cov2 = cov_nearest(corr_to_cov(corr2, std), higham=False, higham_max_iteration=100, warn=False)
    ecart = float(np.max(np.abs(cov2 - est.covariance_)) / np.max(np.abs(est.covariance_)))
    bruit = (e_vec[:, k:] * e_val_[k:]) @ e_vec[:, k:].T
    v = std ** 2 * np.diag(bruit) / np.diag(c_tilde)
    return {"cov": est.covariance_, "cov_refaite": cov2, "k": k, "variance_specifique": v, "ecart": ecart}


def conviction(c: np.ndarray) -> np.ndarray:
    """sens x score avec plancher à 10 % de la médiane de la jambe (paquet_signaux.poids_conviction) ; 1 sinon."""
    c = np.nan_to_num(np.asarray(c, dtype=np.float64), nan=0.0)
    med = float(np.median(c))
    if not med > 0:
        return np.ones(len(c))
    return np.maximum(c, PLANCHER_CONVICTION * med)


class DebruitageDifferent(RuntimeError):
    """La covariance débruitée refaite ici s'écarte de celle de skfolio : arrêt, jamais de repli."""


def poids_specifique(X: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, int]:
    """f-272 : conviction / variance spécifique ; arrêt si la covariance refaite s'écarte de celle de skfolio."""
    d = debruiter(X)
    if not d["ecart"] <= TOL_DEBRUITAGE:
        raise DebruitageDifferent(f"débruitage refait à {d['ecart']:.2e} de skfolio : arrêt (règle de 07:12)")
    return conviction(c) / d["variance_specifique"], d["k"]


def poids_jambe(variante: str, X: np.ndarray, nobs: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, dict]:
    """Poids de départ d'une jambe (somme 1, plancher numérique) ; noms à moins de MIN_OBS rendements : médiane."""
    garde = nobs >= MIN_OBS
    info = {"noms_courts": int((nobs < FENETRE).sum()), "noms_sans_estimation": int((~garde).sum()), "k": np.nan}
    if variante == HRP:
        w = poids_hrp(X[:, garde])
    elif variante == BUDGET:
        w = poids_budget(X[:, garde])
    elif variante == SPECIFIQUE:
        w, info["k"] = poids_specifique(X[:, garde], c[garde])
    else:
        raise ValueError(f"variante inconnue : {variante}")
    if not (np.isfinite(w).all() and w.sum() > 0 and (w >= 0).all()):
        raise ValueError("poids de skfolio non finis, négatifs ou de somme nulle")
    out = np.empty(len(nobs))
    out[garde] = w / w.sum()
    out[~garde] = np.median(out[garde])
    out = np.maximum(out / out.sum(), PLANCHER_NUMERIQUE)
    return out / out.sum(), info


# --- 3. Crochet, repli au mandat, poches --------------------------------------------------------------------------------

def parametres():
    pp, opts = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert opts["famille"] == "equilibre" and opts["rendement_total"] and opts["tranches"] == F4.TRANCHES
    assert pp.neutralite == "facteurs" and pp.taille_risque and not pp.neutre_secteur
    return pp


def inverse_vol(ctx: dict, pp) -> np.ndarray:
    """La formule de portefeuille.cibles quand taille_risque est vrai."""
    return 1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4)


def crochet(variante: str, R: np.ndarray, pp, journal: list):
    """ctx["poids_depart"] de la variante ; repli (1) sur 1 / rvol_21d si skfolio échoue sur une jambe."""
    def poids_depart(s, longs, shorts, ctx):
        iv = inverse_vol(ctx, pp)
        if variante == CONTROLE:
            return iv
        out = iv.copy()
        for jambe, sens, nom in ((longs, 1.0, "long"), (shorts, -1.0, "short")):
            if not len(jambe):
                continue
            X, nobs = fenetre(R, ctx["fin_info"], ctx["seance"], jambe)
            d = {"date": ctx["date"], "seance": ctx["seance"], "jambe": nom, "noms": len(jambe), "repli_jambe": 0}
            try:
                w, info = poids_jambe(variante, X, nobs, sens * s[jambe])
                d.update(info)
            except (ImportError, DebruitageDifferent):
                raise
            except Exception as e:                 # échec de skfolio ou du solveur : repli (1), compté et publié
                w = iv[jambe] / iv[jambe].sum()
                d.update(repli_jambe=1, erreur=f"{type(e).__name__}: {str(e)[:200]}")
            d["poids_max_depart"] = float(w.max())
            d["noms_effectifs"] = float(1.0 / np.sum(w ** 2))
            journal.append(d)
            out[jambe] = w
        return out
    return poids_depart


def cibler_avec_repli(journal: list):
    """Repli (2) : cible refusée par verifier_neutralite ou verifier_livre, formation refaite à 1 / rvol_21d."""
    def cibler(ctx, w, nav, pp):
        cible, info = PF.cibles(ctx, w, nav, pp)
        d = {"date": ctx["date"], "seance": ctx["seance"], "repli_formation": 0}
        try:
            K.verifier_neutralite(cible, ctx, pp.neutralite, ctx["date"])
            K.verifier_livre(cible, np.where(cible < 0, ctx["me_formation"], np.inf), ctx["date"])
        except K.Violation as e:
            sans = {k: v for k, v in ctx.items() if k != "poids_depart"}
            cible, info = PF.cibles(sans, w, nav, pp)
            d.update(repli_formation=1, erreur=str(e)[:200])
        journal.append(d)
        return cible, info
    return cibler


def poches(periode: str, prep: dict, cibler) -> tuple[list[dict], object]:
    """f04.poches pour la famille « equilibre », avec le cibleur de ce module."""
    s0, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    obj = F4.EtaleEquilibre(F4.TRANCHES, cibler=cibler)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    return [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], obj


def preparer(periode: str) -> dict:
    """Contextes de f-132 (score gardé de ridge_moyenne), comme ridge_moyenne.simuler."""
    pred = RM.previsions(periode, LIGNE_F132)[["permno", "eom", "ridge"]]
    return B.preparer(pred, "ridge", debut=PERIODES[periode][0])


def avec_crochet(prep: dict, variante: str, pp, journal: list) -> dict:
    fn = crochet(variante, prep["R"], pp, journal)
    return {**prep, "formations": {f: {**ctx, "poids_depart": fn} for f, ctx in prep["formations"].items()}}


def simuler(nom: str, periode: str, prep: dict, fin: str | None = None):
    """Une ligne (variante ou contrôle) sur une période, moteur de F04 à 271 lignes, rendement total."""
    pp = parametres()
    j_jambes, j_formations = [], []
    p = avec_crochet(prep, nom, pp, j_jambes)
    po, obj = poches(periode, p, cibler_avec_repli(j_formations))
    res = MR.simuler(p, po, pp, C.ParamsCouts(), nom=nom, fin=fin or PERIODES[periode][1], rendement_total=True)
    res["dates"] = p["dates"]
    return res, obj, pd.DataFrame(j_jambes), pd.DataFrame(j_formations)


def chemin_serie(periode: str, nom: str):
    return CACHE / "series" / f"{periode}_{nom}.pkl"


def executer_lot(periode: str, noms: list[str]) -> list[dict]:
    """Plusieurs lignes d'une période dans un processus : une préparation, une simulation par ligne."""
    prep = preparer(periode)
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        try:
            res, obj, jj, jf = simuler(nom, periode, prep)
            ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                           "initiales": F4.initiales(res, obj), "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                           "jambes": jj, "journal_formations": jf, "mesures_moteur": F4.mesurer(res, obj)},
                          chemin_serie(periode, nom))
            d["note"] = ""
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple[str, list]], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms)] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        for fu in as_completed([ex.submit(executer_lot, p, n) for p, n in lots]):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : {d['note'] or 'fait'} ({d['secondes']} s)")
    return lignes


# --- 4. Mesures, tables, choix ------------------------------------------------------------------------------------------

def serie(periode: str, nom: str) -> dict:
    """Série d'une ligne : archives de ridge_moyenne pour F04 et f-132, cache de ce module sinon."""
    if nom in ARCHIVES:
        return RM.lire_serie(periode, ARCHIVES[nom])
    return lire_pickle(chemin_serie(periode, nom))


def joindre(series: list[dict]) -> dict:
    a, b = series
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    out = {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
           "formations": list(a["formations"]) + list(b["formations"]),
           "initiales": list(a["initiales"]) + list(b["initiales"])}
    for k in ("jambes", "journal_formations"):
        if k in a and k in b:
            out[k] = pd.concat([a[k], b[k]], ignore_index=True)
    return out


def lire(periode: str, nom: str) -> dict:
    return joindre([serie(p, nom) for p in VALIDATION]) if periode == "2017-2020" else serie(periode, nom)


def mesurer_serie(s: dict) -> dict:
    d = LC.mesurer(s, s["initiales"])
    d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
    jj, jf = s.get("jambes"), s.get("journal_formations")
    if jf is not None and len(jf):
        d["cibles_calculees"] = int(len(jf))
        d["replis_formation"] = int(jf["repli_formation"].sum())
    if jj is not None and len(jj):
        d["replis_jambe"] = int(jj["repli_jambe"].sum())
        for nom in ("long", "short"):
            g = jj[jj["jambe"] == nom]
            d[f"poids_max_depart_{nom}_%"] = 100 * float(g["poids_max_depart"].mean())
            d[f"noms_effectifs_{nom}"] = float(g["noms_effectifs"].mean())
        if "k" in jj and jj["k"].notna().any():
            d["k_moyen"] = float(jj["k"].mean())
        d["noms_courts_par_jambe"] = float(jj["noms_courts"].mean()) if "noms_courts" in jj else np.nan
        d["noms_sans_estimation"] = int(jj["noms_sans_estimation"].sum()) if "noms_sans_estimation" in jj else 0
    return d


def table(periode: str, noms: list[str], notes: dict | None = None) -> pd.DataFrame:
    """Mesures de chaque ligne sur une période ('2017-2020' = blocs joints) et t contre f-132."""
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
        d.update(mesurer_serie(s), note="")
        if n != REFERENCE:
            d.update(F4.t_contre(s["jour"], ref))
        out.append(d)
    return pd.DataFrame(out)


def choisir(reg: pd.DataFrame) -> dict:
    """Règle : aucun refus, t >= 1,5 face à f-132, bêtas dans ±0,10, rotation < 400 %, IR net >= f-132 + 0,10 ;
    meilleur IR net, puis frais les plus bas, puis numéro le plus bas ; sinon f-132."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    cand = {}
    for c in CANDIDATS:
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "t_diff", "beta_quotidien", "beta_mensuel",
                                                     "rotation_9.3_%/an", "frais_%VL/an")}
        dc["refuse"] = bool(refuse)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["eligible"] = bool(not refuse and dc["t_suffisant"] and dc["betas"] and dc["rotation"] and dc["marge"])
        cand[c] = dc
    admis = sorted((c for c in cand if cand[c]["eligible"]),
                   key=lambda c: (-cand[c]["IR_net"], cand[c]["frais_%VL/an"], c))
    return {"ligne": admis[0] if admis else REFERENCE, "IR_net_f132": ref, "eligibles": admis, "candidats": cand}


def annuel(periodes, noms, notes) -> pd.DataFrame:
    an = [serie(p, n)["annuel"].assign(ligne=n, periode=p) for p in periodes for n in noms if not notes.get(n)]
    return pd.concat(an, ignore_index=True)


# --- 5. Contrôles --------------------------------------------------------------------------------------------------------

def ecart_vl(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if not a.index.equals(b.index):
        return np.inf
    return float(np.max(np.abs(a["nav"].to_numpy() / b["nav"].to_numpy() - 1.0)))


def jambes_formation(prep: dict, f: int, pp) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Longs, shorts et score neutralisé de f-132 à la formation f, livre vide (sans crochet)."""
    ctx = LC.formations_periode(prep)[f]
    vu = {}

    def capte(s, longs, shorts, c):
        vu.update(s=s, longs=longs, shorts=shorts)
        return inverse_vol(c, pp)
    PF.cibles({**ctx, "poids_depart": capte}, np.zeros(len(prep["permnos"])), C.MANDAT.capital_initial, pp)
    return vu["longs"], vu["shorts"], vu["s"], ctx


def point_dans_le_temps(prep: dict, f: int, graine: int = 20261025) -> dict:
    """(b) Poids de départ des trois variantes à la formation f : identiques avec les séances f et suivantes en bruit."""
    pp = parametres()
    longs, shorts, s, ctx = jambes_formation(prep, f, pp)
    R = prep["R"]
    Rb = np.array(R, copy=True)
    rng = np.random.default_rng(graine)
    Rb[f:] = rng.normal(0.0, 0.05, Rb[f:].shape).astype(Rb.dtype)
    out = {"date": str(prep["dates"][f].date()), "fin_info": int(ctx["fin_info"]), "seance": int(f)}
    for v in CANDIDATS:
        a = crochet(v, R, pp, [])(s, longs, shorts, ctx)
        b = crochet(v, Rb, pp, [])(s, longs, shorts, ctx)
        idx = np.concatenate([longs, shorts])
        out[v] = {"identiques": bool(np.array_equal(a[idx], b[idx])), "ecart_max": float(np.max(np.abs(a[idx] - b[idx])))}
    try:
        fenetre(R, f, f, longs)
        out["fenetre_qui_touche_f_refusee"] = False
    except K.Violation:
        out["fenetre_qui_touche_f_refusee"] = True
    out["ok"] = bool(all(out[v]["identiques"] for v in CANDIDATS) and out["fenetre_qui_touche_f_refusee"])
    return out


def premiere_formation(prep: dict, annee: int) -> int:
    return min(f for f in prep["formations"] if prep["dates"][f].year == annee)


def version_skfolio() -> str:
    import skfolio
    if skfolio.__version__ != VERSION_SKFOLIO:
        raise SystemExit(f"skfolio {skfolio.__version__} chargée, la règle fixe {VERSION_SKFOLIO}")
    return skfolio.__version__


def controles() -> dict:
    """(a) chemin à 1 / rvol_21d = f-132 à écart de VL nul sur 2017-2018 et 2019-2020 ; (b) point dans le temps."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = {"regle": REGLE, "skfolio": version_skfolio()}
    for p, annee in (("v1718", 2017), ("v1920", 2019)):
        prep = preparer(p)
        out[f"point_dans_le_temps_{annee}"] = point_dans_le_temps(prep, premiere_formation(prep, annee))
        trace(f"point dans le temps {annee} : {out[f'point_dans_le_temps_{annee}']}")
    t = pd.DataFrame(lancer([(p, [CONTROLE]) for p in VALIDATION]))
    for p in VALIDATION:
        note = t.loc[t["periode"] == p, "note"].iloc[0]
        e = ecart_vl(serie(p, CONTROLE)["jour"], serie(p, REFERENCE)["jour"]) if not note else np.inf
        jf = serie(p, CONTROLE)["journal_formations"] if not note else pd.DataFrame()
        out[f"chemin_{p}"] = {"ecart_relatif_VL_max": e, "note": note,
                              "replis_formation": int(jf["repli_formation"].sum()) if len(jf) else None,
                              "ok": bool(e == 0.0)}
        trace(f"{p} contrôle à 1 / rvol_21d : écart de VL {e}")
    out["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    out["ok"] = bool(all(v["ok"] for k, v in out.items() if isinstance(v, dict)))
    ecrire_json(SORTIE / "controles.json", out)
    if not out["ok"]:
        raise SystemExit("contrôles échoués : aucune variante ne sera simulée")
    return out


# --- 6. Validation et choix ----------------------------------------------------------------------------------------------

def valider() -> dict:
    """f-270 à f-272 sur 2017-2018 et 2019-2020 ; F04 et f-132 en contexte (archives) ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8")) if (SORTIE / "controles.json").exists() \
        else {}
    if not ctl.get("ok"):
        raise SystemExit("contrôles absents ou échoués")
    version_skfolio()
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
    choix.update(regle=REGLE, skfolio=VERSION_SKFOLIO,
                 periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, séries jointes), "
                                  "face à f-132",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni simulation ni lecture avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (éligibles : {choix['eligibles']})")
    return choix


# --- 7. Test : lecture unique --------------------------------------------------------------------------------------------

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
    """Lecture unique : (b) en 2021, contrôle (a), f-270 à f-272 ; F04 et f-132 lus dans leurs archives."""
    choix_committe()
    version_skfolio()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": lecture, "debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    prep = preparer("test")
    h["point_dans_le_temps_2021"] = point_dans_le_temps(prep, premiere_formation(prep, 2021))
    del prep
    t = pd.DataFrame(lancer([("test", [n]) for n in [CONTROLE] + CANDIDATS]))
    O.ecrire_atomique(t, SORTIE / "simulations_test.csv")
    notes = {n: " ; ".join(x for x in t.loc[t["ligne"] == n, "note"] if isinstance(x, str) and x)
             for n in [CONTROLE] + CANDIDATS}
    h["controle_chemin"] = {"ecart_relatif_VL_max": ecart_vl(serie("test", CONTROLE)["jour"],
                                                             serie("test", REFERENCE)["jour"])
                            if not notes[CONTROLE] else np.inf, "note": notes[CONTROLE]}
    noms = list(CONTEXTE) + CANDIDATS
    tab = table("test", noms, notes)
    O.ecrire_atomique(tab, SORTIE / "test.csv")
    O.ecrire_atomique(annuel(("test",), noms, notes), SORTIE / "test_annuel.csv")
    h.update(fin_lecture=datetime.now().isoformat(timespec="seconds"), lignes=noms,
             archives="cache/ridge_moyenne/series/ (F04, f-132_estimations)")
    ecrire_json(f_h, h)
    trace(f"contrôle du chemin sur le test : {h['controle_chemin']}")
    return tab


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    a.add_argument("--lecture", default="")
    x = a.parse_args()
    if x.etape == "test" and not x.lecture:
        raise SystemExit("--lecture obligatoire (numéro vérifié juste avant)")
    {"controles": controles, "valider": valider, "test": lambda: test(x.lecture)}[x.etape]()
