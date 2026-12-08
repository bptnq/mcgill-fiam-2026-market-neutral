"""Optimisation moyenne-variance des poids, à signal égal (règle du 24/10, 14:10, dans JOURNAL.md, écrite et committée
avant tout calcul).

    PYTHONPATH=src uv run python -m kit.optimisation validation   # F03, (a), (b) pour cinq κ, puis (c) ; choix.json
    PYTHONPATH=src uv run python -m kit.optimisation test         # refuse sans choix.json ; une seule lecture
    PYTHONPATH=src uv run python -m kit.optimisation glissante    # information hors règle, après le test

Signal : le Ridge du kit neutralisé comme dans F03. Poids : maximiser α'w - (λ/2) w'Σw - κ coût(w - w0), sous les
contraintes du mandat et de F03 : bêta et styles nuls, 250 + 250 candidats présélectionnés (dont 100 + 100 à 5 pb au
moins), brut ≤ 190 %, |net| ≤ 45 %, 5 % et 0,25 jour de volume par ligne, shorts ≥ 500 M$. Σ : modèle à facteurs
(bêta, quatre styles, secteurs GICS) et risque spécifique, estimés sur les 252 séances jusqu'à la formation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import portefeuille as PF
from . import rapport as RP
from .attribution import CLIP_RENDEMENT

SORTIE = C.SORTIES / "optimisation"
CACHE = C.CACHE / "optimisation"
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}
IC = 0.05
FENETRE = 252
DEMI_VIE = 63
MIN_OBS = 60
Z_MAX = 3.0
N_CANDIDATS = 250
RANG_TAMPON = 680            # tampon 5 de F03 : 5 x 136
N_NOYAU = 100
PLANCHER = 5e-4              # 5 points de base de la VL
SEUIL_ZERO = 1e-6
BRUT = 1.90
NET_MAX = 0.45
TOL_BRUT = 0.005
VL_LAMBDA = 1e9
VOL_MAX = 0.12
KAPPAS = (0.5, 1.0, 2.0, 4.0, 8.0)
BORNE_BETA = 0.10
MARGE_IR = 0.10
REFERENCE = "F03"


def nom_kappa(k: float) -> str:
    return f"f-013_mv_frais_k{k:g}"


LIGNES_B = {nom_kappa(k): k for k in KAPPAS}
LIGNE_A = "f-012_mv"
LIGNE_C = "f-014_mv_vol12"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Modèle de risque ---------------------------------------------------------------------------------------------

def expositions(ctx: dict, U: np.ndarray) -> np.ndarray:
    """Bêta ex ante (inconnu = 1), quatre styles, une indicatrice par secteur GICS présent dans l'univers."""
    b = np.nan_to_num(ctx["beta_ex_ante"][U], nan=1.0)
    sect = ctx["secteur"][U]
    ind = (sect[:, None] == np.unique(sect)[None, :]).astype(np.float64)
    return np.column_stack([b, ctx["styles"][U], ind])


def poids_exponentiels(T: int) -> np.ndarray:
    """Poids de la séance t sur T (la dernière pèse 1), demi-vie DEMI_VIE."""
    return 0.5 ** ((T - 1 - np.arange(T)) / DEMI_VIE)


def modele_risque(R: np.ndarray, f: int, ctx: dict) -> dict:
    """Facteurs et risque spécifique, mensuels, sur l'univers de la formation, avec les séances f-251 à f seulement."""
    U = np.flatnonzero(ctx["univers"])
    X = expositions(ctx, U)
    me = ctx["me_eom"][U]
    me = np.where(np.isfinite(me) & (me > 0), me, np.nanmedian(me[me > 0]))
    sw = np.sqrt(np.sqrt(me))                     # régression pondérée par la racine de la capitalisation
    a = max(0, f - FENETRE + 1)
    r = np.clip(R[a:f + 1][:, U].astype(np.float64), -CLIP_RENDEMENT, CLIP_RENDEMENT)
    T, n = r.shape
    k = X.shape[1]
    fr = np.full((T, k), np.nan)
    e = np.full((T, n), np.nan)
    for t in range(T):
        ok = ~np.isnan(r[t])
        if ok.sum() < 3 * k:
            continue
        Xo = X[ok] * sw[ok, None]
        coef = np.linalg.lstsq(Xo, r[t, ok] * sw[ok], rcond=None)[0]
        fr[t] = coef
        e[t, ok] = r[t, ok] - X[ok] @ coef
    p = poids_exponentiels(T)
    jours = ~np.isnan(fr).any(axis=1)
    pf = p[jours] / p[jours].sum()
    moy = pf @ fr[jours]
    d = fr[jours] - moy
    F = 21.0 * (d * pf[:, None]).T @ d
    ok = ~np.isnan(e)
    nobs = ok.sum(axis=0)
    pe = np.where(ok, p[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (pe * np.where(ok, e * e, 0.0)).sum(axis=0) / pe.sum(axis=0)
    var = np.where(nobs >= MIN_OBS, var, np.nan)
    var = np.where(np.isnan(var), np.nanmedian(var), var)
    pos = np.full(len(ctx["univers"]), -1, dtype=np.int64)
    pos[U] = np.arange(len(U))
    return {"U": U, "pos": pos, "X": X, "F": F, "omega2": 21.0 * var, "premiere_seance": a, "derniere_seance": f}


def vol_ex_ante(w: np.ndarray, rm: dict) -> float:
    """Volatilité annuelle ex ante d'un livre (fraction de la VL) ; les lignes hors univers comptent pour zéro."""
    tenu = np.flatnonzero(w)
    p = rm["pos"][tenu]
    garde = p >= 0
    wp, p = w[tenu][garde], p[garde]
    x = rm["X"][p].T @ wp
    return float(np.sqrt(12.0 * (x @ rm["F"] @ x + np.sum(rm["omega2"][p] * wp * wp))))


# --- 2. Alpha, présélection, problème --------------------------------------------------------------------------------

def signal_neutre(ctx: dict) -> np.ndarray:
    return PF.neutraliser_signal(ctx["signal"], ctx, styles=True, secteur=False)


def eligibles(ctx: dict, s: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT):
    """Éligibilité de F03 (portefeuille.cibles) : cotation, volume, filtre de capacité, plancher des shorts."""
    adv = ctx["adv"]
    base = ~np.isnan(s) & ctx["cote"] & ~np.isnan(adv) & (adv > 0)
    cap_long = base & (adv * pp.max_jours_adv >= pp.brut_cible / 2 / pp.n_long * nav)
    cap_short = base & (adv * pp.max_jours_adv >= pp.brut_cible / 2 / pp.n_short * nav)
    plancher = (ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me)
    return cap_long, cap_short & plancher


def preselection(s, elig_long, elig_short, w_actuel):
    """250 candidats par côté ; les lignes tenues restent tant qu'elles sont dans les 680 meilleurs scores du côté."""
    tampon = RANG_TAMPON / N_CANDIDATS
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, N_CANDIDATS, tampon, +1)
    es = elig_short.copy()
    es[longs] = False
    shorts = PF.choisir_jambe(s, es, w_actuel < 0, N_CANDIDATS, tampon, -1)
    return longs, shorts


def alpha(ctx: dict, s: np.ndarray, rm: dict) -> np.ndarray:
    """α = IC x risque spécifique mensuel x score centré réduit sur l'univers, écrêté à ±3 (NaN hors univers)."""
    U = ctx["univers"] & ~np.isnan(s)
    z = np.full(len(s), np.nan)
    z[U] = np.clip((s[U] - s[U].mean()) / s[U].std(), -Z_MAX, Z_MAX)
    om = np.full(len(s), np.nan)
    om[rm["U"]] = np.sqrt(rm["omega2"])
    return IC * om * z


def donnees_probleme(ctx, s, rm, a, longs, shorts, nav, w0, pc: C.ParamsCouts, m=C.MANDAT):
    """Tout ce que le problème lit, restreint aux candidats (longs puis shorts)."""
    idx = np.concatenate([longs, shorts])
    sens = np.concatenate([np.ones(len(longs)), -np.ones(len(shorts))])
    p = rm["pos"][idx]
    if (p < 0).any():
        raise ValueError("candidat hors de l'univers du modèle de risque")
    noyau = np.zeros(len(idx), dtype=bool)
    noyau[np.argsort(-s[longs], kind="stable")[:N_NOYAU]] = True
    noyau[len(longs) + np.argsort(s[shorts], kind="stable")[:N_NOYAU]] = True
    adv = ctx["adv"][idx]
    from .couts import taux_par_groupe
    return {
        "idx": idx, "sens": sens, "alpha": a[idx], "X": rm["X"][p], "F": rm["F"], "omega": np.sqrt(rm["omega2"][p]),
        "A": np.vstack([np.nan_to_num(ctx["beta_ex_ante"][idx], nan=1.0), ctx["styles"][idx].T]),
        "cap": np.minimum(m.poids_max, pc_cap(adv, nav)), "plancher": np.where(noyau, PLANCHER, 0.0),
        "w0": w0[idx], "c_lin": pc.commission + taux_par_groupe(pc.demi_spread)[ctx["groupe"][idx]],
        "c_imp": pc.coef_impact * ctx["vol"][idx] * np.sqrt(nav / adv),
    }


def pc_cap(adv: np.ndarray, nav: float, jours: float = 0.25) -> np.ndarray:
    return jours * adv / nav


def construire(d: dict, kappa: float, vol_max: float | None, lam, brut_egal: bool = False):
    """Problème cvxpy ; lam est un nombre ou un cp.Parameter (dichotomie) ; brut_egal : brut = 190 % au lieu de ≤."""
    import cvxpy as cp
    n = len(d["alpha"])
    w = cp.Variable(n)
    L = np.linalg.cholesky(d["F"] + 1e-12 * np.eye(len(d["F"])))
    risque = cp.sum_squares(L.T @ (d["X"].T @ w)) + cp.sum_squares(cp.multiply(d["omega"], w))
    obj = d["alpha"] @ w - lam / 2 * risque
    if kappa > 0:
        dw = cp.abs(w - d["w0"])
        obj = obj - kappa * (d["c_lin"] @ dw + d["c_imp"] @ cp.power(dw, 1.5))
    sw = cp.multiply(d["sens"], w)
    cons = [sw >= d["plancher"], sw <= d["cap"], d["A"] @ w == 0,
            d["sens"] @ w == BRUT if brut_egal else d["sens"] @ w <= BRUT,
            cp.sum(w) <= NET_MAX, cp.sum(w) >= -NET_MAX]
    if vol_max is not None:
        cons.append(risque <= vol_max ** 2 / 12.0)
    return cp.Problem(cp.Maximize(obj), cons), w


def acceptable(d: dict, x: np.ndarray | None, vol_max: float | None, brut_egal: bool = False) -> bool:
    """La solution tient ses contraintes, à des tolérances serrées devant celles des contrôles du moteur."""
    if x is None or not np.isfinite(x).all():
        return False
    sx = d["sens"] * x
    ok = (sx >= d["plancher"] - 1e-6).all() and (sx <= d["cap"] + 1e-6).all()
    ok &= np.abs(d["A"] @ x).max() <= 1e-3 and d["sens"] @ x <= BRUT + 1e-4 and abs(x.sum()) <= NET_MAX + 1e-4
    if brut_egal:
        ok &= d["sens"] @ x >= BRUT - 1e-4
    if vol_max is not None:
        ok &= risque_mensuel(d, x) <= vol_max ** 2 / 12.0 * 1.01
    return bool(ok)


def risque_mensuel(d: dict, x: np.ndarray) -> float:
    y = d["X"].T @ x
    return float(y @ d["F"] @ y + np.sum(d["omega"] ** 2 * x * x))


def resoudre(d: dict, kappa: float, vol_max: float | None, lam: float,
             brut_egal: bool = False) -> tuple[np.ndarray | None, int]:
    """Passe 1 Clarabel, passe 2 SCS ; (None, 3) si rien n'aboutit."""
    import cvxpy as cp
    for passe, solveur in ((1, cp.CLARABEL), (2, cp.SCS)):
        prob, w = construire(d, kappa, vol_max, lam, brut_egal)
        try:
            prob.solve(solver=solveur)
        except cp.error.SolverError:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and acceptable(d, w.value, vol_max, brut_egal):
            return np.asarray(w.value), passe
    return None, 3


def calibrer_lambda(d: dict) -> float:
    """Plus grand λ pour lequel le problème sans frais emploie encore le brut de 190 % (à 0,5 point), par dichotomie."""
    import cvxpy as cp
    lam = cp.Parameter(nonneg=True)
    prob, w = construire(d, 0.0, None, lam)

    def brut(l):
        lam.value = l
        prob.solve(solver=cp.CLARABEL)
        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise ValueError(f"dichotomie de λ : statut {prob.status}")
        return float(d["sens"] @ w.value)

    l0 = float(np.sum(np.abs(d["alpha"]) / d["omega"] ** 2) / BRUT)
    bas = haut = l0
    for _ in range(12):
        if brut(bas) >= BRUT - TOL_BRUT:
            break
        bas /= 4
    for _ in range(12):
        if brut(haut) < BRUT - TOL_BRUT:
            break
        haut *= 4
    for _ in range(8):
        mil = float(np.sqrt(bas * haut))
        if brut(mil) >= BRUT - TOL_BRUT:
            bas = mil
        else:
            haut = mil
    return bas


def annoter(prep: dict, pp: C.ParamsPortefeuille, pc: C.ParamsCouts) -> dict:
    """Modèle de risque et λ de chaque formation (présélection sans tampon, VL de 1 Md$), sans rendement après f."""
    out = {}
    for f, ctx in sorted(prep["formations"].items()):
        rm = modele_risque(prep["R"], f, ctx)
        s = signal_neutre(ctx)
        el, es = eligibles(ctx, s, VL_LAMBDA, pp)
        longs, shorts = preselection(s, el, es, np.zeros(len(s)))
        d = donnees_probleme(ctx, s, rm, alpha(ctx, s, rm), longs, shorts, VL_LAMBDA, np.zeros(len(s)), pc)
        rm["lambda"] = calibrer_lambda(d)
        out[f] = rm
    return out


def cibles_optimisees(ctx, w_actuel, nav, pp, m=C.MANDAT, *, kappa: float, vol_max: float | None,
                      pc: C.ParamsCouts):
    """Poids cibles de l'optimisation ; passe 3 : la cible de F03 ce mois-là."""
    rm = ctx["risque"]
    s = signal_neutre(ctx)
    el, es = eligibles(ctx, s, nav, pp, m)
    longs, shorts = preselection(s, el, es, w_actuel)
    d = donnees_probleme(ctx, s, rm, alpha(ctx, s, rm), longs, shorts, nav, w_actuel, pc, m)
    # complément de 14:11 : livre vide (première formation de la période), construction initiale sans pénalité
    initiale = not (w_actuel != 0).any()
    x, passe = resoudre(d, 0.0 if initiale else kappa, vol_max, rm["lambda"])
    if x is None:
        sans = {k: v for k, v in ctx.items() if k != "cibles"}
        w, info = PF.cibles(sans, w_actuel, nav, pp, m)
    else:
        x = d["sens"] * np.clip(d["sens"] * x, 0.0, d["cap"])
        x[np.abs(x) < SEUIL_ZERO] = 0.0
        w = np.zeros(len(s))
        w[d["idx"]] = x
        b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
        info = {"n_elig_long": int(el.sum()), "n_elig_short": int(es.sum()),
                "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
                "jambe_long": float(w[w > 0].sum()), "jambe_short": float(-w[w < 0].sum()),
                "beta_ex_ante_livre": float(w @ b)}
    v = vol_ex_ante(w, rm)
    info.update({"passe": passe, "lambda": rm["lambda"], "vol_ex_ante": v, "initiale": initiale,
                 "vol_mord": bool(vol_max is not None and v >= 0.995 * vol_max)})
    return w, info


# --- 3. Lignes, mesures, choix ---------------------------------------------------------------------------------------

def params_f03() -> C.ParamsPortefeuille:
    from .secteur_risque import params_retenue
    return params_retenue()


def chemin_annotation(periode: str):
    return CACHE / f"annotation_{periode}.pkl"


def prep_periode(periode: str) -> dict:
    source = "predictions_validation.parquet" if periode == "validation" else "predictions.parquet"
    pred = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]]
    return B.preparer(pred, "ridge", debut=PERIODES[periode][0])


def preparer_annotation(periode: str) -> None:
    f_a = chemin_annotation(periode)
    if f_a.exists():
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prep = prep_periode(periode)
    ann = annoter(prep, params_f03(), C.ParamsCouts())
    tmp = f_a.with_name(f_a.name + ".tmp")
    tmp.write_bytes(pickle.dumps(ann))
    os.replace(tmp, f_a)
    lam = [a["lambda"] for a in ann.values()]
    trace(f"{periode} : modèle de risque et λ de {len(ann)} formations en {time.time() - t0:.0f} s "
          f"(λ médian {np.median(lam):.3g}, de {min(lam):.3g} à {max(lam):.3g})")


def mesurer(res: dict, nom: str) -> dict:
    from .paquet_signaux import mesurer as mesurer_ps
    out = mesurer_ps(res)
    fs = res["formations"]
    out.update({
        "lignes_moyenne": float(np.mean([x["n"] for x in fs])), "lignes_min_formation": int(min(x["n"] for x in fs)),
        "vol_ex_ante_moy_%": 100 * float(np.mean([x["vol_ex_ante"] for x in fs])),
        "lambda_median": float(np.median([x["lambda"] for x in fs])) if "lambda" in fs[0] else np.nan,
        "part_vol_mord": float(np.mean([x.get("vol_mord", False) for x in fs])),
        "formations_passe1": int(sum(x.get("passe") == 1 for x in fs)),
        "formations_passe2": int(sum(x.get("passe") == 2 for x in fs)),
        "formations_passe3": int(sum(x.get("passe") == 3 for x in fs)),
    })
    return out


def annuel(res: dict) -> pd.DataFrame:
    """Année par année : rendement net, IR net contre T-bill + 4 %, bêtas quotidien et mensuel."""
    j = res["jour"]
    out = []
    for a in sorted(set(j.index.year)):
        jj = j[j.index.year == a]
        s = RP.stats_serie(jj["r_net"], jj)
        out.append({"annee": a, "rendement_net_%": 100 * ((1 + jj["r_net"]).prod() - 1),
                    "reference_%": 100 * ((1 + jj["bench"]).prod() - 1), "IR_net": s["ir"],
                    "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"]})
    return pd.DataFrame(out)


def garder_series(res: dict, periode: str, ligne: str) -> None:
    d = CACHE / "series"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"][["r_net", "r_brut", "rf", "bench", "spx", "cout_trading", "emprunt", "nav", "brut", "n"]].to_parquet(
        d / f"jour_{periode}_{ligne}.parquet")
    res["rebal"].to_parquet(d / f"rebal_{periode}_{ligne}.parquet", index=False)


def executer_ligne(periode: str, ligne: str, kappa: float | None, vol_max: float | None) -> tuple[dict, list]:
    """Une ligne d'une période (lancée dans un processus à part) : simulation, mesures, séries, année par année."""
    t0 = time.time()
    prep = prep_periode(periode)
    ann = pickle.loads(chemin_annotation(periode).read_bytes())
    pp, pc = params_f03(), C.ParamsCouts()
    forms = {}
    for f, ctx in prep["formations"].items():
        c = {**ctx, "risque": ann[f]}
        if kappa is not None:
            def cible(ctx_, w_, nav_, pp_, m_, _k=kappa, _v=vol_max):
                return cibles_optimisees(ctx_, w_, nav_, pp_, m_, kappa=_k, vol_max=_v, pc=pc)
            c["cibles"] = cible
        forms[f] = c
    prep = {**prep, "formations": forms}
    ligne_out = {"periode": periode, "ligne": ligne, "kappa": kappa, "vol_max": vol_max,
                 "statut": "référence" if kappa is None else "candidat"}
    an = []
    try:
        res = B.simuler(prep, pp, pc, nom=ligne, fin=PERIODES[periode][1])
        if kappa is None:                 # F03 : ses livres passés au même modèle de risque
            pos = res["positions"]
            f_de = {prep["dates"][f]: f for f in forms}
            j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
            for x in res["formations"]:
                f = f_de[x["date"]]
                p = pos[pos["date"] == x["date"]]
                w = np.zeros(len(prep["permnos"]))
                w[p["permno"].map(j_de).to_numpy()] = p["poids"].to_numpy()
                x["vol_ex_ante"] = vol_ex_ante(w, ann[f])
        ligne_out.update(mesurer(res, ligne), note="")
        garder_series(res, periode, ligne)
        if periode == "test":
            an = annuel(res).assign(ligne=ligne).to_dict("records")
    except K.Violation as e:
        ligne_out["note"] = f"refusé par les contrôles : {e}"
    ligne_out["secondes"] = round(time.time() - t0, 1)
    return ligne_out, an


def lancer(periode: str, lignes: dict) -> pd.DataFrame:
    """Lignes {nom: (κ, vol_max)} en parallèle ; chaque ligne finie est ajoutée au CSV de la période."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    chemin = SORTIE / f"{periode}.csv"
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=["periode", "ligne"])
    a_faire = {n: v for n, v in lignes.items() if not (t["ligne"] == n).any()}
    f_an = SORTIE / "test_annuel.csv"
    an = pd.read_csv(f_an) if f_an.exists() else pd.DataFrame()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(8, max(1, len(a_faire))), mp_context=get_context("spawn")) as ex:
        futurs = {ex.submit(executer_ligne, periode, n, k, v): n for n, (k, v) in a_faire.items()}
        for fu in futurs:
            ligne, lignes_an = fu.result()
            t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
            ecrire_atomique(t, chemin)
            if lignes_an:
                an = pd.concat([an, pd.DataFrame(lignes_an)], ignore_index=True)
                ecrire_atomique(an, f_an)
            trace(f"{periode} {ligne['ligne']} : IR net {ligne.get('IR_net', np.nan):.3f}, rotation "
                  f"{ligne.get('rotation_9.3_%/an', np.nan):.0f} %, {ligne['note']} ({ligne['secondes']} s)")
    return t


def ecrire_atomique(t: pd.DataFrame, chemin) -> None:
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


def passe_filtres(r) -> bool:
    if pd.isna(r.get("IR_net", np.nan)):
        return False
    return bool(abs(r["beta_quotidien"]) <= BORNE_BETA and abs(r["beta_mensuel"]) <= BORNE_BETA
                and r["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)


def choisir_kappa(v: pd.DataFrame) -> dict:
    """Meilleure IR nette parmi les cinq κ qui passent ; sinon (b) inéligible et κ = 8 pour (c)."""
    t = v.set_index("ligne")
    passent = [n for n in LIGNES_B if n in t.index and passe_filtres(t.loc[n])]
    if not passent:
        return {"ligne_b": None, "kappa": max(KAPPAS), "passent": []}
    meilleur = max(passent, key=lambda n: float(t.loc[n, "IR_net"]))
    return {"ligne_b": meilleur, "kappa": LIGNES_B[meilleur], "passent": passent}


def choisir(v: pd.DataFrame, candidats: list[str], marge_ir: float = MARGE_IR) -> dict:
    """Le meilleur IR net des candidats qui passent remplace F03 s'il la bat d'au moins `marge_ir`."""
    t = v.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in candidats:
        if c is None or c not in t.index:
            continue
        r = t.loc[c]
        dc = {"IR_net": float(r.get("IR_net", np.nan)), "beta_quotidien": float(r.get("beta_quotidien", np.nan)),
              "beta_mensuel": float(r.get("beta_mensuel", np.nan)), "rotation": float(r.get("rotation_9.3_%/an", np.nan)),
              "passe": passe_filtres(r), "note": str(r.get("note", ""))}
        choix["candidats"][c] = dc
        if dc["passe"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["ligne"] = meilleur
    return choix


def empreinte(chemin) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def lignes_premier_tour() -> dict:
    return {REFERENCE: (None, None), LIGNE_A: (0.0, None), **{n: (k, None) for n, k in LIGNES_B.items()}}


def validation() -> dict:
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    preparer_annotation("validation")
    v = lancer("validation", lignes_premier_tour())
    ck = choisir_kappa(v)
    trace(f"κ retenu pour (b) et (c) : {ck}")
    v = lancer("validation", {LIGNE_C: (ck["kappa"], VOL_MAX)})
    choix = choisir(v, [LIGNE_A, ck["ligne_b"], LIGNE_C])
    choix.update(kappa=ck, regle="JOURNAL.md, optimisation moyenne-variance des poids, 24/10 14:10",
                 periode_de_choix="validation 2019-01 à 2020-12", ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def verifier_choix() -> dict:
    """choix.json suit la règle recalculée sur validation.csv, qui n'a pas changé, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    v = pd.read_csv(SORTIE / "validation.csv")
    ck = choisir_kappa(v)
    if ck["kappa"] != choix["kappa"]["kappa"]:
        raise AssertionError("le κ recalculé diffère de choix.json")
    if choisir(v, [LIGNE_A, ck["ligne_b"], LIGNE_C])["ligne"] != choix["ligne"]:
        raise AssertionError("la règle recalculée ne donne pas la ligne de choix.json")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
        if not (h["lu_le"] >= choix["ecrit_le"] and h["choix_ecrit_le"] == choix["ecrit_le"]):
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


def test() -> pd.DataFrame:
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : la validation d'abord")
    choix = verifier_choix()
    preparer_annotation("test")
    f_h = SORTIE / "test_horodatage.json"
    if not f_h.exists():
        f_h.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                   "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    lignes = {**lignes_premier_tour(), LIGNE_C: (choix["kappa"]["kappa"], VOL_MAX)}
    return lancer("test", lignes)


# --- 4. Validation glissante (information, après le test) -----------------------------------------------------------

def glissante(sortie=None, cache=None) -> dict:
    """Chaque année choisit sur ses deux années précédentes, en un seul tour parmi les lignes du test ; information."""
    sortie, cache = sortie or SORTIE, cache or CACHE
    if not (sortie / "test_horodatage.json").exists():
        raise SystemExit("information hors règle : seulement après la lecture du test")
    tv = pd.read_csv(sortie / "test.csv")
    lignes = [l for l in tv.loc[tv["IR_net"].notna(), "ligne"]]
    d = cache / "series"
    S = {}
    for l in lignes:
        jv, jt = (pd.read_parquet(d / f"jour_{p}_{l}.parquet") for p in ("validation", "test"))
        rv, rt = (pd.read_parquet(d / f"rebal_{p}_{l}.parquet") for p in ("validation", "test"))
        S[l] = (pd.concat([jv, jt]), pd.concat([rv.iloc[1:], rt.iloc[1:]], ignore_index=True))
    annees, morceaux = [], []
    for annee in range(2021, 2027):
        fen = []
        for l in lignes:
            j, rb = S[l]
            jj = j[(j.index.year >= annee - 2) & (j.index.year <= annee - 1)]
            rr = rb[(pd.to_datetime(rb["date"]).dt.year >= annee - 2) & (pd.to_datetime(rb["date"]).dt.year <= annee - 1)]
            s = RP.stats_serie(jj["r_net"], jj)
            fen.append({"ligne": l, "IR_net": s["ir"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
                        "rotation_9.3_%/an": 100 * rr["rotation"].sum() / (len(jj) / 252), "note": ""})
        ch = choisir(pd.DataFrame(fen), [l for l in lignes if l != REFERENCE])
        j = S[ch["ligne"]][0]
        morceaux.append(j[j.index.year == annee])
        annees.append({"annee": annee, "ligne_choisie": ch["ligne"], "meilleur_candidat": ch["meilleur_candidat"]})
    j = pd.concat(morceaux)
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    out = {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"], "IR_cash_net": s_net["sharpe"],
           "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"], "annees": annees,
           "note": f"information hors règle ; un tour de choix parmi les {len(lignes) - 1} candidats ; changement de "
                   "livre au 1er janvier non simulé"}
    (sortie / "glissante.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["validation", "test", "glissante"])
    e = a.parse_args().etape
    {"validation": validation, "test": test, "glissante": glissante}[e]()
