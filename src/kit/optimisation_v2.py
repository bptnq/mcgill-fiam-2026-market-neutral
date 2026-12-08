"""Seconde série d'optimisation à brut 190 % (règle du 24/10, 14:52, dans JOURNAL.md, committée en 7c5378b avant tout
calcul) : modèle de risque statistique (A), mélange avec F03 (B), ancrage sur les noms de F03 (C), alpha au rang (D).

    PYTHONPATH=src uv run python -m kit.optimisation_v2 validation   # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.optimisation_v2 test         # refuse sans choix.json committé ; une lecture

Le choix se fait sur 2017-2020 regroupés, comme la règle de 14:35 ; la validation ne lit rien de 2021-2026.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import backtest as B
from . import config as C
from . import controles as K
from . import modele as M
from . import optimisation as O
from . import optimisation_brut as OB
from . import portefeuille as PF
from . import validation_2017_2018 as VB
from .attribution import CLIP_RENDEMENT

SORTIE = C.SORTIES / "optimisation_v2"
CACHE = C.CACHE / "optimisation_v2"
PERIODES = {"v1718": ("2017-01-01", "2018-12-31"), "v1920": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
VALIDATION = ("v1718", "v1920")
KAPPAS = (2.0, 4.0, 8.0)
COMPOSANTES = (10, 20)
K_DIAGNOSTIC = 20
ANCRES = (0.25, 0.5, 0.75)
KAPPAS_ANCRE = (2.0, 8.0)
PLANCHER_ANCRE = 0.25
REFERENCE = O.REFERENCE
TOL_REPRISE = 0.005
TOL_IC = 1e-6
REGLE = "JOURNAL.md, seconde série d'optimisation, 24/10 14:52 (commit 7c5378b)"


def nom_f015(k: float) -> str:
    return OB.nom_ligne("f-015_mv190", k)


def lignes() -> dict:
    """{nom: spécification} ; les quatre premières sont des entrées (référence et livres de B), puis 18 candidats."""
    out = {REFERENCE: {"famille": "F03"}}
    out.update({nom_f015(k): {"famille": "f015", "kappa": k} for k in KAPPAS})
    out.update({f"f-017_stat{n}_k{k:g}": {"famille": "A", "kappa": k, "K": n} for n in COMPOSANTES for k in KAPPAS})
    out.update({f"f-018_melange_k{k:g}": {"famille": "B", "kappa": k} for k in KAPPAS})
    out.update({f"f-019_ancre{round(100 * a)}_k{k:g}": {"famille": "C", "kappa": k, "a": a}
                for a in ANCRES for k in KAPPAS_ANCRE})
    out.update({f"f-020_rang_k{k:g}": {"famille": "D", "kappa": k} for k in KAPPAS})
    return out


LIGNES = lignes()
CANDIDATS = [n for n, s in LIGNES.items() if s["famille"] in ("A", "B", "C", "D")]
ETAGE_1 = [n for n, s in LIGNES.items() if s["famille"] in ("F03", "f015", "A", "D")]
ETAGE_2 = [n for n, s in LIGNES.items() if s["famille"] in ("B", "C")]
FAMILLES = {"f-017_stat": "A", "f-018_melange": "B", "f-019_ancre": "C", "f-020_rang": "D"}


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Modèle de risque statistique (A) ------------------------------------------------------------------------------

def ledoit_wolf(fr: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, float]:
    """Covariance pondérée de fr (T x k, poids p de somme 1), corrélations tirées vers l'identité (Ledoit-Wolf 2004)."""
    mu = p @ fr
    d = fr - mu
    S = (d * p[:, None]).T @ d
    sd = np.sqrt(np.diag(S))
    sd = np.where(sd > 0, sd, 1.0)
    z = d / sd
    R = (z * p[:, None]).T @ z
    k = len(R)
    ident = np.eye(k)
    zz = (z * z).sum(axis=1)
    zRz = np.einsum("ti,ij,tj->t", z, R, z)
    pi = float(np.sum(p ** 2 * (zz ** 2 - 2.0 * zRz + (R * R).sum())))
    d2 = float(((R - ident) ** 2).sum())
    rho = 1.0 if d2 <= 0 else min(1.0, max(0.0, pi / d2))
    Rs = rho * ident + (1.0 - rho) * R
    return sd[:, None] * Rs * sd[None, :], rho


def modele_statistique(R: np.ndarray, f: int, ctx: dict, composantes: tuple = COMPOSANTES) -> dict:
    """{K: modèle} : les 17 facteurs de 14:10 plus K composantes principales des résidus, séances f-251 à f seulement."""
    U = np.flatnonzero(ctx["univers"])
    X = O.expositions(ctx, U)
    me = ctx["me_eom"][U]
    me = np.where(np.isfinite(me) & (me > 0), me, np.nanmedian(me[me > 0]))
    sw = np.sqrt(np.sqrt(me))
    a = max(0, f - O.FENETRE + 1)
    r = np.clip(R[a:f + 1][:, U].astype(np.float64), -CLIP_RENDEMENT, CLIP_RENDEMENT)
    T, n = r.shape
    k = X.shape[1]
    fr = np.full((T, k), np.nan)
    e = np.full((T, n), np.nan)
    for t in range(T):                                    # même régression que optimisation.modele_risque
        ok = ~np.isnan(r[t])
        if ok.sum() < 3 * k:
            continue
        coef = np.linalg.lstsq(X[ok] * sw[ok, None], r[t, ok] * sw[ok], rcond=None)[0]
        fr[t] = coef
        e[t, ok] = r[t, ok] - X[ok] @ coef
    jours = ~np.isnan(fr).any(axis=1)
    obs = ~np.isnan(e)
    nobs = obs.sum(axis=0)
    assez = nobs >= O.MIN_OBS
    sig = np.nanstd(np.where(obs, e, np.nan)[:, assez], axis=0, ddof=1)
    sig = np.where(sig > 0, sig, 1.0)
    Z = np.nan_to_num(e[:, assez] / sig)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    p = O.poids_exponentiels(T)
    pf = p[jours] / p[jours].sum()
    pos = np.full(len(ctx["univers"]), -1, dtype=np.int64)
    pos[U] = np.arange(len(U))
    out = {}
    for K_ in composantes:
        V = Vt[:K_].T                                     # n_assez x K
        g = Z @ V                                         # rendements des composantes, T x K
        Bk = np.zeros((n, K_))
        Bk[assez] = sig[:, None] * V
        u = e - g @ Bk.T                                  # absents restent absents
        Fj, rho = ledoit_wolf(np.column_stack([fr[jours], g[jours]]), pf)
        pe = np.where(obs, p[:, None], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (pe * np.where(obs, u * u, 0.0)).sum(axis=0) / pe.sum(axis=0)
        var = np.where(assez, var, np.nan)
        var = np.where(np.isnan(var), np.nanmedian(var), var)
        out[K_] = {"U": U, "pos": pos, "X": np.column_stack([X, Bk]), "F": 21.0 * Fj, "omega2": 21.0 * var,
                   "rho_lw": rho, "premiere_seance": a, "derniere_seance": f}
    return out


# --- 2. Alpha au rang (D) ---------------------------------------------------------------------------------------------

def alpha_rang(ctx: dict, s: np.ndarray, rm: dict) -> np.ndarray:
    """α = IC x médiane du risque spécifique x rang centré réduit du score sur l'univers (NaN hors univers)."""
    U = ctx["univers"] & ~np.isnan(s)
    n = int(U.sum())
    u = (rankdata(s[U]) - (n + 1) / 2.0) / np.sqrt((n * n - 1) / 12.0)
    out = np.full(len(s), np.nan)
    out[U] = O.IC * float(np.median(np.sqrt(rm["omega2"]))) * u
    return out


# --- 3. Problèmes et cibles -------------------------------------------------------------------------------------------

def remplacer_risque(d: dict, rm: dict) -> dict:
    """Le problème d de 14:10 avec un autre modèle de risque (mêmes candidats, même alpha)."""
    p = rm["pos"][d["idx"]]
    return {**d, "X": rm["X"][p], "F": rm["F"], "omega": np.sqrt(rm["omega2"][p])}


def donnees(ctx, s, w_actuel, nav, pp, m, pc, famille: str, K_: int | None = None):
    """Éligibilité, présélection, alpha et risque d'une famille à présélection (f015, A, D)."""
    ann = ctx["annotation"]
    rm = ann["rm17"]
    el, es = O.eligibles(ctx, s, nav, pp, m)
    longs, shorts = O.preselection(s, el, es, w_actuel)
    a = alpha_rang(ctx, s, rm) if famille == "D" else O.alpha(ctx, s, rm)
    d = O.donnees_probleme(ctx, s, rm, a, longs, shorts, nav, w_actuel, pc, m)
    if famille == "A":
        d = remplacer_risque(d, ann["stat"][K_])
    return d, el, es


def lambda_famille(ann: dict, famille: str, K_: int | None = None) -> float:
    return {"f015": ann["rm17"]["lambda"], "A": ann["lambda_stat"].get(K_), "D": ann["lambda_rang"]}[famille]


def finir(ctx, d, x, passe, w_actuel, nav, pp, m, el, es, lam, initiale):
    """Livre final : solution remise sur ses bornes, ou passe 3, la cible de F03 sur le livre tenu."""
    if x is None:
        sans = {k: v for k, v in ctx.items() if k != "cibles"}
        w, info = PF.cibles(sans, w_actuel, nav, pp, m)
    else:
        x = d["sens"] * np.clip(d["sens"] * x, 0.0, d["cap"])
        x[np.abs(x) < O.SEUIL_ZERO] = 0.0
        w = np.zeros(len(ctx["signal"]))
        w[d["idx"]] = x
        b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
        info = {"n_elig_long": int(el.sum()), "n_elig_short": int(es.sum()),
                "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
                "jambe_long": float(w[w > 0].sum()), "jambe_short": float(-w[w < 0].sum()),
                "beta_ex_ante_livre": float(w @ b)}
    info.update({"passe": passe, "lambda": lam, "initiale": initiale})
    return w, info


def cibles_preselection(ctx, w_actuel, nav, pp, m=C.MANDAT, *, famille: str, kappa: float, pc: C.ParamsCouts,
                        K_: int | None = None):
    """f015, A et D : brut = 190 %, construction initiale à κ = 0, replis de 14:10."""
    s = O.signal_neutre(ctx)
    d, el, es = donnees(ctx, s, w_actuel, nav, pp, m, pc, famille, K_)
    lam = lambda_famille(ctx["annotation"], famille, K_)
    initiale = not (w_actuel != 0).any()
    x, passe = O.resoudre(d, 0.0 if initiale else kappa, None, lam, brut_egal=True)
    return finir(ctx, d, x, passe, w_actuel, nav, pp, m, el, es, lam, initiale)


def remise(w: np.ndarray, ctx: dict, nav: float, pp, m=C.MANDAT) -> np.ndarray:
    """Plafonds, 500 lignes au plus, puis bêta et styles annulés à brut 190 % sans changer de sens (B)."""
    w = w.copy()
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * np.nan_to_num(ctx["adv"], nan=0.0) / nav)
    w = np.sign(w) * np.minimum(np.abs(w), plafond)
    tenus = np.flatnonzero(w)
    if len(tenus) > m.n_max:
        garde = tenus[np.argsort(-np.abs(w[tenus]), kind="stable")[:m.n_max]]
        w[np.setdiff1d(tenus, garde)] = 0.0
        tenus = np.sort(garde)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    A = np.vstack([b[tenus], ctx["styles"][tenus].T])
    out = np.zeros(len(w))
    out[tenus] = PF.ajuster_facteurs(w[tenus], A, plafond[tenus], O.BRUT, plancher=PLANCHER_ANCRE)
    out[np.abs(out) < O.SEUIL_ZERO] = 0.0
    return out


def livre_valide(w: np.ndarray, ctx: dict, quand, pp, m=C.MANDAT) -> bool:
    try:
        K.verifier_livre(w, ctx["me_formation"], quand, m)
        K.verifier_neutralite(w, ctx, pp.neutralite, quand)
    except K.Violation:
        return False
    return abs(np.abs(w).sum() - O.BRUT) < 1e-3 and abs(w.sum()) <= O.NET_MAX + 1e-4


def cibles_melange(ctx, w_actuel, nav, pp, m=C.MANDAT, *, w_f03: np.ndarray, w_opt: np.ndarray, quand):
    """B : moitié F03, moitié f-015 (livres de leurs propres simulations), puis remise ; passe 3 : cible de F03."""
    passe = 1
    try:
        w = remise(0.5 * w_f03 + 0.5 * w_opt, ctx, nav, pp, m)
        if not livre_valide(w, ctx, quand, pp, m):
            raise ValueError("remise refusée")
    except ValueError:
        sans = {k: v for k, v in ctx.items() if k != "cibles"}
        w, _ = PF.cibles(sans, w_actuel, nav, pp, m)
        passe = 3
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    return w, {"n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()), "jambe_long": float(w[w > 0].sum()),
               "jambe_short": float(-w[w < 0].sum()), "beta_ex_ante_livre": float(w @ b), "passe": passe,
               "lignes_avant_remise": int(((w_f03 != 0) | (w_opt != 0)).sum()),
               "initiale": not (w_actuel != 0).any()}


def probleme_ancre(ctx, s, w_actuel, nav, pp, m, pc, w_f03):
    """C : variables = noms de F03 dans l'univers du modèle ; les autres noms de F03 gardent leur poids."""
    rm = ctx["annotation"]["rm17"]
    a = O.alpha(ctx, s, rm)
    noms = np.flatnonzero(w_f03)
    var = noms[(rm["pos"][noms] >= 0) & np.isfinite(a[noms])]
    fixe = np.setdiff1d(noms, var)
    sens = np.sign(w_f03[var])
    p = rm["pos"][var]
    from .couts import taux_par_groupe
    adv = ctx["adv"][var]
    cap = np.minimum(m.poids_max, 0.25 * adv / nav)
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    A_tous = np.vstack([b, ctx["styles"].T])
    return {"idx": var, "fixe": fixe, "w_fixe": w_f03[fixe], "sens": sens, "alpha": a[var], "X": rm["X"][p],
            "F": rm["F"], "omega": np.sqrt(rm["omega2"][p]), "A": A_tous[:, var],
            "A_fixe": A_tous[:, fixe] @ w_f03[fixe], "brut_fixe": float(np.abs(w_f03[fixe]).sum()),
            "net_fixe": float(w_f03[fixe].sum()), "cap": cap,
            "plancher": np.minimum(PLANCHER_ANCRE * np.abs(w_f03[var]), cap), "w_ancre": w_f03[var],
            "w0": w_actuel[var], "c_lin": pc.commission + taux_par_groupe(pc.demi_spread)[ctx["groupe"][var]],
            "c_imp": pc.coef_impact * ctx["vol"][var] * np.sqrt(nav / adv)}


def resoudre_ancre(d: dict, kappa: float, lam: float, ancre: float) -> tuple[np.ndarray | None, int]:
    """max α'w - λ/2 w'Σw - λγ/2 (w - w_F03)'Σ(w - w_F03) - κ coût, γ = a / (1 - a) ; Clarabel puis SCS."""
    import cvxpy as cp
    gamma = ancre / (1.0 - ancre)
    L = np.linalg.cholesky(d["F"] + 1e-12 * np.eye(len(d["F"])))

    def risque(v):
        return cp.sum_squares(L.T @ (d["X"].T @ v)) + cp.sum_squares(cp.multiply(d["omega"], v))

    for passe, solveur in ((1, cp.CLARABEL), (2, cp.SCS)):
        w = cp.Variable(len(d["idx"]))
        obj = d["alpha"] @ w - lam / 2 * risque(w) - lam * gamma / 2 * risque(w - d["w_ancre"])
        if kappa > 0:
            dw = cp.abs(w - d["w0"])
            obj = obj - kappa * (d["c_lin"] @ dw + d["c_imp"] @ cp.power(dw, 1.5))
        sw = cp.multiply(d["sens"], w)
        cons = [sw >= d["plancher"], sw <= d["cap"], d["A"] @ w + d["A_fixe"] == 0,
                d["sens"] @ w + d["brut_fixe"] == O.BRUT,
                cp.sum(w) + d["net_fixe"] <= O.NET_MAX, cp.sum(w) + d["net_fixe"] >= -O.NET_MAX]
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=solveur)
        except cp.error.SolverError:
            continue
        x = w.value
        if prob.status in ("optimal", "optimal_inaccurate") and x is not None and np.isfinite(x).all():
            sx = d["sens"] * x
            ok = (sx >= d["plancher"] - 1e-6).all() and (sx <= d["cap"] + 1e-6).all()
            ok &= np.abs(d["A"] @ x + d["A_fixe"]).max() <= 1e-3
            ok &= abs(d["sens"] @ x + d["brut_fixe"] - O.BRUT) <= 1e-4 and abs(x.sum() + d["net_fixe"]) <= O.NET_MAX + 1e-4
            if ok:
                return np.asarray(x), passe
    return None, 3


def cibles_ancre(ctx, w_actuel, nav, pp, m=C.MANDAT, *, kappa: float, ancre: float, w_f03: np.ndarray,
                 pc: C.ParamsCouts):
    """C : repondère les seuls noms du livre cible de F03 ; passe 3 : ce livre de F03 tel quel."""
    s = O.signal_neutre(ctx)
    d = probleme_ancre(ctx, s, w_actuel, nav, pp, m, pc, w_f03)
    lam = ctx["annotation"]["rm17"]["lambda"]
    initiale = not (w_actuel != 0).any()
    x, passe = resoudre_ancre(d, 0.0 if initiale else kappa, lam, ancre)
    w = np.zeros(len(s))
    if x is None:
        w[:] = w_f03
    else:
        x = d["sens"] * np.clip(d["sens"] * x, d["plancher"], d["cap"])
        w[d["idx"]] = x
        w[d["fixe"]] = d["w_fixe"]
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    return w, {"n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()), "jambe_long": float(w[w > 0].sum()),
               "jambe_short": float(-w[w < 0].sum()), "beta_ex_ante_livre": float(w @ b), "passe": passe,
               "lambda": lam, "initiale": initiale, "noms_fixes": int(len(d["fixe"])),
               "ecart_l1_f03": float(np.abs(w - w_f03).sum())}


# --- 4. Annotation des formations (modèles de risque, λ, bêta de 60 mois) ---------------------------------------------

def chemin_predictions_1718():
    return VB.chemin_predictions()


def predictions_2017_2018() -> None:
    """Ridge de 2017 et de 2018 par validation_2017_2018.ridge_annee ; IC de rang comparés à modele.json."""
    f = chemin_predictions_1718()
    ref = {int(x["annee"]): x for x in json.loads((VB.SORTIE / "modele.json").read_text(encoding="utf-8"))}
    if not f.exists():
        cles, X, _ = M.rangs_mensuels()
        alpha = VB.penalite()
        morceaux = []
        for annee in VB.ANNEES:
            p, _ = VB.ridge_annee(cles, X, annee, alpha)
            morceaux.append(p)
        pred = pd.concat(morceaux, ignore_index=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        pred.to_parquet(tmp, index=False)
        os.replace(tmp, f)
    pred = pd.read_parquet(f)
    for annee in VB.ANNEES:
        p = pred[pd.to_datetime(pred["mois_cible"]).dt.year == annee]
        ic = VB.ic_rang(p)["ic_rang_moyen"]
        if abs(ic - ref[annee]["ic_rang_moyen"]) > TOL_IC:
            raise SystemExit(f"Ridge {annee} : IC de rang {ic:.6f} contre {ref[annee]['ic_rang_moyen']:.6f} : arrêt")
    trace("Ridge 2017 et 2018 : IC de rang identiques à modele.json")


def prep_periode(periode: str) -> dict:
    if periode == "test":
        return O.prep_periode("test")
    return VB.prep_periode(periode)


def lambda_calibre(ctx, s, rm_alpha, rm_risque, rang: bool, pp, pc) -> float:
    """Dichotomie de 14:10 (κ = 0, présélection sans tampon, VL de 1 Md$) pour un alpha et un modèle de risque."""
    el, es = O.eligibles(ctx, s, O.VL_LAMBDA, pp)
    longs, shorts = O.preselection(s, el, es, np.zeros(len(s)))
    a = alpha_rang(ctx, s, rm_alpha) if rang else O.alpha(ctx, s, rm_alpha)
    d = O.donnees_probleme(ctx, s, rm_alpha, a, longs, shorts, O.VL_LAMBDA, np.zeros(len(s)), pc)
    if rm_risque is not rm_alpha:
        d = remplacer_risque(d, rm_risque)
    return O.calibrer_lambda(d)


def annoter_lot(periode: str, fs: list[int]) -> dict:
    """Annotation d'un lot de formations, dans un processus à part ; aucune séance après la formation."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    prep = prep_periode(periode)
    pp, pc = O.params_f03(), C.ParamsCouts()
    out = {}
    for f in fs:
        ctx = prep["formations"][f]
        rm = O.modele_risque(prep["R"], f, ctx)
        s = O.signal_neutre(ctx)
        rm["lambda"] = lambda_calibre(ctx, s, rm, rm, False, pp, pc)
        stat = modele_statistique(prep["R"], f, ctx)
        out[f] = {"rm17": rm, "stat": stat,
                  "lambda_stat": {K_: lambda_calibre(ctx, s, rm, stat[K_], False, pp, pc) for K_ in COMPOSANTES},
                  "lambda_rang": lambda_calibre(ctx, s, rm, rm, True, pp, pc)}
    return out


def chemin_annotation(periode: str):
    return CACHE / f"annotation_{periode}.pkl"


def annoter(periode: str, ouvriers: int = 8) -> None:
    f_a = chemin_annotation(periode)
    if f_a.exists():
        return
    t0 = time.time()
    prep = prep_periode(periode)
    fs = sorted(prep["formations"])
    b60 = OB.betas_60m(prep)
    lots = [fs[i::ouvriers] for i in range(ouvriers)]
    ann = {}
    with ProcessPoolExecutor(max_workers=ouvriers, mp_context=get_context("spawn")) as ex:
        for r in ex.map(annoter_lot, [periode] * len(lots), lots):
            ann.update(r)
    for f in fs:
        ann[f]["b60"] = b60[f]
    VB.ecrire_pickle(ann, f_a)
    lam = [ann[f]["rm17"]["lambda"] for f in fs]
    trace(f"{periode} : {len(fs)} formations annotées en {time.time() - t0:.0f} s (λ médian {np.median(lam):.3g} ; "
          + ", ".join(f"K = {K_} : λ médian {np.median([ann[f]['lambda_stat'][K_] for f in fs]):.3g}, ρ LW médian "
                      f"{np.median([ann[f]['stat'][K_]['rho_lw'] for f in fs]):.2f}" for K_ in COMPOSANTES)
          + f" ; rang : λ médian {np.median([ann[f]['lambda_rang'] for f in fs]):.3g})")


# --- 5. Simulation d'une ligne ----------------------------------------------------------------------------------------

CHAMPS_FORMATION = ("date", "n", "passe", "lambda", "initiale", "vol_ex_ante", "vol_stat", "vol_historique",
                    "beta60_livre", "noms_fixes", "lignes_avant_remise", "ecart_l1_f03")


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def livres_cibles(periode: str, ligne: str) -> dict:
    """{formation: livre cible} d'une ligne de l'étage 1, en vecteur sur l'index global des titres."""
    return VB.lire_pickle(chemin_series(periode, ligne))["cibles"]


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période, dans un processus à part : simulation, mesures, séries et livres cibles gardés."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    t0 = time.time()
    spec = LIGNES[ligne]
    fam = spec["famille"]
    prep = prep_periode(periode)
    ann = VB.lire_pickle(chemin_annotation(periode))
    pp, pc = O.params_f03(), C.ParamsCouts()
    nJ = len(prep["permnos"])
    wF = wO = None
    if fam in ("B", "C"):
        wF = livres_cibles(periode, REFERENCE)
    if fam == "B":
        wO = livres_cibles(periode, nom_f015(spec["kappa"]))
    forms = {}
    for f, ctx in prep["formations"].items():
        c = {**ctx, "risque": ann[f]["rm17"], "annotation": ann[f]}
        if fam in ("f015", "A", "D"):
            def cible(ctx_, w_, nav_, pp_, m_, _fam=fam, _k=spec["kappa"], _K=spec.get("K")):
                return cibles_preselection(ctx_, w_, nav_, pp_, m_, famille=_fam, kappa=_k, pc=pc, K_=_K)
            c["cibles"] = cible
        elif fam == "B":
            def cible(ctx_, w_, nav_, pp_, m_, _f=f):
                return cibles_melange(ctx_, w_, nav_, pp_, m_, w_f03=wF[_f], w_opt=wO[_f], quand=prep["dates"][_f])
            c["cibles"] = cible
        elif fam == "C":
            def cible(ctx_, w_, nav_, pp_, m_, _f=f):
                return cibles_ancre(ctx_, w_, nav_, pp_, m_, kappa=spec["kappa"], ancre=spec["a"], w_f03=wF[_f], pc=pc)
            c["cibles"] = cible
        forms[f] = c
    prep = {**prep, "formations": forms}
    out = {"periode": periode, "ligne": ligne, "famille": fam, "kappa": spec.get("kappa"), "K": spec.get("K"),
           "ancre": spec.get("a"), "statut": "candidat" if ligne in CANDIDATS else "entrée"}
    try:
        res = B.simuler(prep, pp, pc, nom=ligne, fin=PERIODES[periode][1])
        cibles = annoter_livres(res, prep, ann, nJ)
        out.update(mesurer(res), note="")
        series = {"jour": res["jour"], "rebal": res["rebal"],
                  "formations": [{k: x.get(k) for k in CHAMPS_FORMATION if k in x} for x in res["formations"]],
                  "annuel": O.annuel(res).assign(ligne=ligne, periode=periode), "cibles": cibles}
        VB.ecrire_pickle(series, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def annoter_livres(res: dict, prep: dict, ann: dict, nJ: int) -> dict:
    """Volatilités ex ante (17 facteurs, statistique K = 20), historique, bêta de 60 mois ; rend les livres cibles."""
    pos = res["positions"]
    f_de = {prep["dates"][f]: f for f in prep["formations"]}
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    cibles = {}
    for x in res["formations"]:
        f = f_de[x["date"]]
        p = pos[pos["date"] == x["date"]]
        w = np.zeros(nJ)
        w[p["permno"].map(j_de).to_numpy()] = p["poids"].to_numpy()
        cibles[f] = w
        x["vol_ex_ante"] = O.vol_ex_ante(w, ann[f]["rm17"])
        x["vol_stat"] = O.vol_ex_ante(w, ann[f]["stat"][K_DIAGNOSTIC])
        x["vol_historique"] = OB.vol_historique(w, prep["R"], f)
        x["beta60_livre"] = float(w @ ann[f]["b60"])
    return cibles


def mesurer(res: dict) -> dict:
    out = OB.mesurer(res, res.get("nom", ""))
    fs = res["formations"]
    out["vol_stat_moy_%"] = 100 * float(np.mean([x["vol_stat"] for x in fs]))
    out["realisee_sur_stat"] = out["vol_livre_%"] / out["vol_stat_moy_%"]
    for k in ("noms_fixes", "lignes_avant_remise", "ecart_l1_f03"):
        v = [x[k] for x in fs if k in x]
        if v:
            out[f"{k}_moy"] = float(np.mean(v))
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 8) -> dict:
    """Travaux [(période, ligne)] en parallèle ; chaque ligne finie est ajoutée à sorties/…/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    periodes = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in periodes}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    if not a_faire:
        return tables
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_ligne, p, n) for p, n in a_faire]
        for fu in futurs:
            r = fu.result()
            p = r["periode"]
            tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
            O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
            trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, bêta mensuel "
                  f"{r.get('beta_mensuel', np.nan):.3f}, rotation {r.get('rotation_9.3_%/an', np.nan):.0f} %, "
                  f"{r['note']} ({r['secondes']} s)")
    return tables


# --- 6. Regroupement, choix, test -------------------------------------------------------------------------------------

def mesurer_regroupe(ligne: str, notes: dict) -> dict:
    spec = LIGNES[ligne]
    out = {"periode": "2017-2020", "ligne": ligne, "famille": spec["famille"], "kappa": spec.get("kappa"),
           "K": spec.get("K"), "ancre": spec.get("a"), "statut": "candidat" if ligne in CANDIDATS else "entrée"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out
    a, b = (VB.lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    res = VB.regrouper_series(a, b)
    out.update(mesurer(res), note="")
    out["formations"] = len(res["formations"])
    return out


def verifier_reprise(reg: pd.DataFrame) -> dict:
    """F03 et f-015 à κ = 2, 4 et 8 redonnent les IR nets de 2017-2020 de validation_2017_2018 à 0,005 près."""
    ref = pd.read_csv(VB.SORTIE / "regroupe.csv").set_index("ligne")
    t = reg.set_index("ligne")
    ecarts = {n: float(t.loc[n, "IR_net"] - ref.loc[n, "IR_net"]) for n in [REFERENCE] + [nom_f015(k) for k in KAPPAS]}
    pire = max(abs(x) for x in ecarts.values())
    if not pire <= TOL_REPRISE:
        raise SystemExit(f"reprise de 2017-2020 : écart de {pire:.4f} d'IR net avec validation_2017_2018 : arrêt")
    return ecarts


def choisir(reg: pd.DataFrame) -> dict:
    """Meilleure IR nette des 18 candidats qui passent ; elle remplace F03 si elle la bat d'au moins 0,10."""
    choix = O.choisir(reg, CANDIDATS)
    t = reg.set_index("ligne")
    par_famille = {}
    for prefixe in FAMILLES:
        passent = [n for n in CANDIDATS if n.startswith(prefixe) and n in t.index and O.passe_filtres(t.loc[n])]
        par_famille[prefixe] = max(passent, key=lambda n: float(t.loc[n, "IR_net"])) if passent else None
    choix["meilleur_par_famille"] = par_famille
    return choix


def validation() -> dict:
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    predictions_2017_2018()
    for p in VALIDATION:
        annoter(p)
    lancer([(p, n) for p in VALIDATION for n in ETAGE_1])
    tables = lancer([(p, n) for p in VALIDATION for n in ETAGE_2])
    notes = {n: {p: tables[p].set_index("ligne").loc[n, "note"] for p in VALIDATION} for n in LIGNES}
    reg = pd.DataFrame([mesurer_regroupe(n, notes[n]) for n in LIGNES])
    ecarts = verifier_reprise(reg)
    trace(f"reprise 2017-2020 : écarts d'IR net {ecarts}")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [VB.lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in LIGNES
          if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), reprise_2017_2020_ecarts_IR_net=ecarts,
                 config_py="inchangé, même si une ligne est retenue")
    VB.ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur candidat éligible : {choix['meilleur_candidat']})")
    return choix


def choix_committe() -> bool:
    """choix.json est suivi par git et sans modification en cours."""
    racine = C.SORTIES.parent
    f = str((SORTIE / "choix.json").relative_to(racine))
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", f], cwd=racine, capture_output=True).returncode == 0
    propre = subprocess.run(["git", "status", "--porcelain", f], cwd=racine, capture_output=True, text=True).stdout == ""
    return suivi and propre


def verifier_choix() -> dict:
    """choix.json suit la règle recalculée sur regroupe.csv, qui n'a pas changé, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    if choix["empreinte_regroupe"] != O.empreinte(SORTIE / "regroupe.csv"):
        raise AssertionError("regroupe.csv a changé depuis le choix")
    if choisir(pd.read_csv(SORTIE / "regroupe.csv"))["ligne"] != choix["ligne"]:
        raise AssertionError("la règle recalculée ne donne pas la ligne de choix.json")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
        if not (h["lu_le"] >= choix["ecrit_le"] and h["choix_ecrit_le"] == choix["ecrit_le"]):
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


def test() -> dict:
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : la validation d'abord")
    choix = verifier_choix()
    f_h = SORTIE / "test_horodatage.json"
    if not f_h.exists():
        if not choix_committe():
            raise SystemExit("choix.json n'est pas committé : le test attend")
        f_h.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                   "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    annoter("test")
    lancer([("test", n) for n in ETAGE_1])
    tables = lancer([("test", n) for n in ETAGE_2])
    an = [VB.lire_pickle(chemin_series("test", n))["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    return tables


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["validation", "test"])
    e = a.parse_args().etape
    {"validation": validation, "test": test}[e]()
