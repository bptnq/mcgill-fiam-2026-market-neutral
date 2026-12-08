"""f-271-SB : f-271 + plafond sectoriel 10 % + bêta ex ante visé b* (Delta, 28/10). Règle : sorties/beta_vise_delta/REGLE.md.

    .venv/Scripts/python.exe -m kit.beta_vise          # grille b* de -0,06 à +0,14, trois périodes, tableau et choix

Le modèle retenu (kit.contraintes_finale, L10) n'est pas modifié. Ici, la ligne du bêta ex ante de la matrice de
neutralité vise b* au lieu de 0 (cible, bande, tranches) ; les styles restent à 0. Les contrôles de neutralité du kit
sont appliqués à l'écart à la visée.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import bande_poids as BP
from . import config as C
from . import contraintes_finale as CF
from . import controles as K
from . import f04 as F4
from . import facteurs_f132 as FF
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import portefeuille as PF
from . import rapport as RP
from . import rythmes as RY
from . import skfolio_f132 as SK

SORTIE = C.SORTIES / "beta_vise_delta"
L = 0.10
GRILLE = [round(-0.06 + 0.02 * i, 2) for i in range(11)]
PERIODES = ("v1718", "v1920", "test")
_B = {"b": 0.0}
_verifier_origine = K.verifier_neutralite


def verifier_ecart(w, ctx, neutralite, quand, tol=C.TOLERANCE_NEUTRALITE):
    """controles.verifier_neutralite appliqué à l'écart à la visée : bêta - b*, styles - 0."""
    from .attribution import STYLES
    e = dict(K.expositions_livre(w, ctx))
    e["beta"] = e["beta"] - _B["b"]
    cles = {"dollar": ["net"], "beta": ["beta"], "facteurs": ["beta", *STYLES]}[neutralite]
    ecarts = [f"{k} {e[k]:+.3f}" for k in cles if abs(e[k]) > tol]
    if ecarts:
        raise K.Violation(f"{pd.Timestamp(quand):%Y-%m-%d} : écart à la visée ({', '.join(ecarts)}, tolérance {tol})")
    return e


K.verifier_neutralite = verifier_ecart


def vise(n: int) -> np.ndarray:
    v = np.zeros(n)
    v[0] = _B["b"]
    return v


def cibles_beta(ctx, w_actuel, nav, pp, m=C.MANDAT):
    """contraintes_finale.cibles_plafonnees avec la ligne du bêta visée à b*."""
    s = PF.neutraliser_signal(ctx["signal"], ctx)
    base = ~np.isnan(s) & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
    pos_long = pp.brut_cible / 2 / pp.n_long * nav
    pos_short = pp.brut_cible / 2 / pp.n_short * nav
    elig_long = base & (ctx["adv"] * pp.max_jours_adv >= pos_long)
    elig_short = (base & (ctx["adv"] * pp.max_jours_adv >= pos_short) & (ctx["me_formation"] >= m.plancher_short_me)
                  & (ctx["me_eom"] >= m.plancher_short_me))
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    shorts = PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    if not (len(longs) and len(shorts)):
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : une jambe vide")
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    plafond = np.minimum(m.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
    iv = ctx["poids_depart"](s, longs, shorts, ctx) if "poids_depart" in ctx else \
        1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4)
    w = np.zeros(len(s))
    w[longs] = PF.plafonner(iv[longs], plafond[longs], pp.brut_cible / 2)
    w[shorts] = -PF.plafonner(iv[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    A0 = np.vstack([b[tenus], ctx["styles"][tenus].T])
    v0 = vise(len(A0))
    brut = float(np.abs(w[tenus]).sum())
    w0t = w[tenus].copy()
    x = PF.ajuster_facteurs(w[tenus], A0, plafond[tenus], brut, vise=v0)
    sect = ctx["secteur"]
    proj_c = lambda S, bornes: PF.ajuster_facteurs(w0t, np.vstack([A0, S]), plafond[tenus], brut,
                                                   vise=np.concatenate([v0, bornes]))
    x, _ = FF.plafonner_secteurs(x, sect[tenus], L, proj_c)
    w[tenus] = x
    w_b, _, figees = BP.bander(w, w_actuel, plafond, pp.bande, pp.bande_valeur)
    A = BP.expositions(ctx, "facteurs")
    va = vise(len(A))
    wf, passe = BP.corriger(w_b, w, figees, A, plafond, vise=va)
    proj_b = lambda S, bornes: BP.corriger(w_b, w, figees, np.vstack([A, S]), plafond,
                                           vise=np.concatenate([va, bornes]))[0]
    wf, _ = FF.plafonner_secteurs(wf, sect, L, proj_b)
    m_final = FF.max_secteur(wf, sect)
    if m_final > L + FF.TOL_PLAFOND:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, secteur net {m_final:.4f} > plafond {L:.4f}")
    return wf, {"plafond_secteur": L, "secteur_max_final": m_final, "bande_passe": passe,
                "beta_ex_ante_livre": float(wf @ b)}


class EtaleBeta(FF.EtaleDoux):
    """EtaleDoux dont la visée vaut toujours (b*, 0, 0, 0, 0) : les tranches reprojettent sur b* et non sur 0."""

    @property
    def vise(self):
        return None if getattr(self, "A", None) is None else vise(len(self.A))

    @vise.setter
    def vise(self, v):
        pass


def nom(b: float) -> str:
    return f"B{b:+.2f}"


def chemin(periode: str, b: float):
    return SORTIE / "series" / f"{periode}_{nom(b)}.pkl"


def simuler(periode: str, b: float) -> dict:
    _B["b"] = b
    jj, jf, infos = [], [], []
    prep = SK.preparer(periode)
    pp = SK.parametres()
    fn = SK.crochet(CF.VARIANTE_SK, prep["R"], pp, jj)
    p = {**prep, "formations": {f: {**ctx, "poids_depart": fn, "cibles": cibles_beta} for f, ctx in prep["formations"].items()}}
    _, s1 = F4.bornes(p["dates"], periode)
    mensuel = LC.formations_periode(p)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    base = SK.cibler_avec_repli(jf)

    def cibler(ctx, w, nav, pp_):
        c, i = base(ctx, w, nav, pp_)
        sect = ctx["secteur"]
        infos.append({"date": ctx["date"], "secteurs_detenus": int(len(np.unique(sect[(c != 0) & (sect > 0)]))),
                      "secteur_max_final": FF.max_secteur(c, sect),
                      "beta_ex_ante_livre": float(c @ np.nan_to_num(ctx["beta_ex_ante"], nan=1.0))})
        return c, i
    obj = EtaleBeta(F4.TRANCHES, FF.Reglage(), cibler=cibler)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    res = MR.simuler(p, [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], pp, C.ParamsCouts(), nom=nom(b),
                     fin=F4.PERIODES[periode][1], rendement_total=True)
    return {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
            "journal_cibles": pd.DataFrame(infos), "journal_formations": pd.DataFrame(jf)}


def tache(periode: str, b: float) -> dict:
    t0 = time.time()
    d = {"periode": periode, "b": b}
    try:
        s = simuler(periode, b)
        chemin(periode, b).parent.mkdir(parents=True, exist_ok=True)
        RY.ecrire_pickle(s, chemin(periode, b))
        d["note"] = ""
    except K.Violation as e:
        d["note"] = f"refusée : {e}"
    d["secondes"] = round(time.time() - t0, 1)
    return d


def lancer(grille, ouvriers: int = 6):
    lots = [(p, b) for p in PERIODES for b in grille if not chemin(p, b).exists()]
    with ProcessPoolExecutor(max_workers=ouvriers, mp_context=get_context("spawn")) as ex:
        for f in as_completed([ex.submit(tache, p, b) for p, b in lots]):
            print(json.dumps(f.result(), ensure_ascii=False), flush=True)


def regression(j: pd.DataFrame) -> dict:
    def reg(y, x):
        X = np.column_stack([np.ones(len(x)), x])
        c = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ c
        se = np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1])
        return float(c[1]), float(se)
    y, x = (j["r_net"] - j["rf"]), (j["spx"] - j["rf"])
    bj, sj = reg(y.values, x.values)
    m = pd.DataFrame({"y": y, "x": x}).resample("ME").apply(lambda s: (1 + s).prod() - 1)
    bm, sm = reg(m["y"].values, m["x"].values)
    return {"beta_j": bj, "se_j": sj, "beta_m": bm, "se_m": sm}


def table(grille) -> pd.DataFrame:
    rows = []
    for b in grille:
        r = {"b_vise": b}
        ok, js = True, []
        for p in PERIODES:
            if not chemin(p, b).exists():
                r[f"{p}_note"] = "refusée"
                ok = False
                continue
            s = RY.lire_pickle(chemin(p, b))
            j = s["jour"]
            st = RP.stats_serie(j["r_net"], j)
            rg = regression(j)
            jc = s["journal_cibles"]
            r.update({f"{p}_IR_net": st["ir"], f"{p}_Sharpe": st["sharpe"], f"{p}_VL_Md$": st["fin"],
                      f"{p}_vol_%": 100 * st["vol"], f"{p}_pire_baisse_%": 100 * st["mdd"],
                      f"{p}_beta_j": rg["beta_j"], f"{p}_se_j": rg["se_j"], f"{p}_beta_m": rg["beta_m"],
                      f"{p}_se_m": rg["se_m"], f"{p}_secteur_max_%": 100 * jc["secteur_max_final"].max(),
                      f"{p}_beta_ex_ante_moyen": jc["beta_ex_ante_livre"].mean()})
            ok &= abs(rg["beta_j"]) < 0.1 and abs(rg["beta_m"]) < 0.1
            ok &= 100 * st["vol"] <= 12.0 and 100 * jc["secteur_max_final"].max() <= 100 * L + 0.1
            if p != "test":
                js.append(j)
        if len(js) == 2:
            jj = pd.concat(js)
            r["IR_validation_2017-2020"] = RP.stats_serie(jj["r_net"], jj)["ir"]
        r["respecte"] = bool(ok)
        rows.append(r)
    return pd.DataFrame(rows)


def choisir(t: pd.DataFrame) -> dict:
    f = t[t["respecte"]]
    if f.empty:
        return {"b_vise": None, "note": "aucune ligne ne respecte les contraintes"}
    best = f["IR_validation_2017-2020"].max()
    pr = f[f["IR_validation_2017-2020"] >= best - 0.05].copy()
    pr["absb"] = pr["b_vise"].abs()
    ch = pr.sort_values("absb").iloc[0]
    return {"b_vise": float(ch["b_vise"]), "IR_validation": float(ch["IR_validation_2017-2020"]),
            "meilleur_IR_validation": float(best), "horodatage": datetime.now().isoformat(timespec="seconds")}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    lancer(GRILLE)
    t = table(GRILLE)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE / "grille.csv", index=False, float_format="%.4f")
    ch = choisir(t)
    (SORTIE / "choix.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["b_vise", "IR_validation_2017-2020", "v1718_beta_j", "v1920_beta_j", "test_beta_j", "test_beta_m",
            "test_IR_net", "test_Sharpe", "test_VL_Md$", "test_vol_%", "test_pire_baisse_%", "respecte"]
    print(t[[c for c in cols if c in t]].round(3).to_string(index=False))
    print(json.dumps(ch, ensure_ascii=False))
