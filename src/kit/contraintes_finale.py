"""f-271 sous les contraintes 8 et 9 de la Part 2 : plafond dur de l'exposition nette sectorielle (Delta, 28/10).

    .venv/Scripts/python.exe -m kit.contraintes_finale simuler --periodes v1718 v1920 --lignes controle L10 L5
    .venv/Scripts/python.exe -m kit.contraintes_finale simuler --periodes test --lignes controle L10 L5   # après choix

Règle écrite avant calcul : sorties/contraintes_finale_delta/REGLE.md. La construction est celle de f-271
(kit.skfolio_f132 : budget de risque égal Ledoit-Wolf dans chaque jambe, F04 à 271 lignes) ; seul s'ajoute le plafond
de l'exposition nette de chaque secteur GICS à deux chiffres, en fraction de la VL, par l'ensemble actif de
kit.facteurs_f132, à la cible, après la bande et à chaque tranche. L infini doit redonner f-271.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import bande_poids as BP
from . import config as C
from . import controles as K
from . import f04 as F4
from . import facteurs_f132 as FF
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import portefeuille as PF
from . import rythmes as RY
from . import skfolio_f132 as SK

SORTIE = C.SORTIES / "contraintes_finale_delta"
LIGNES = {"controle": np.inf, "L10": 0.10, "L5": 0.05}
VARIANTE_SK = "f-271_budget_risque"


def parse_nom(nom: str) -> tuple[float, float]:
    """(plafond L en fraction de la VL, bêta ex ante visé) : « L10 », « L10_b+0.020 » (b = bêta ex ante visé)."""
    base, _, b = nom.partition("_b")
    return plafond_de(base), float(b) if b else 0.0


def plafond_de(nom: str) -> float:
    """Plafond en fraction de la VL : « controle », un nom de LIGNES, ou « L<pourcentage> » (L7 = 7 %)."""
    if nom in LIGNES:
        return LIGNES[nom]
    if nom.startswith("L"):
        return float(nom[1:]) / 100.0
    raise ValueError(f"ligne inconnue : {nom}")


def cibles_plafonnees(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                      L: float = np.inf, b_vise: float = 0.0, mult: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """facteurs_f132.cibles_doux avec part 0, les poids de départ de f-271 (crochet poids_depart) et L en VL.

    mult (kit.agent_risque, None par défaut) : multiplicateur du poids de départ de chaque titre, 0 retire la ligne ;
    la jambe est ensuite remise à sa taille et tout le livre reprojeté comme d'habitude.
    """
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
    if "poids_depart" in ctx:
        iv = ctx["poids_depart"](s, longs, shorts, ctx)
    else:
        iv = 1.0 / np.maximum(ctx[getattr(pp, "vol_risque", "vol")], 1e-4)
    if mult is not None:
        iv = iv * mult
        longs, shorts = longs[mult[longs] > 0], shorts[mult[shorts] > 0]
    w = np.zeros(len(s))
    w[longs] = PF.plafonner(iv[longs], plafond[longs], pp.brut_cible / 2)
    w[shorts] = -PF.plafonner(iv[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    A0 = np.vstack([b[tenus], ctx["styles"][tenus].T])
    brut = float(np.abs(w[tenus]).sum())
    w0t = w[tenus].copy()
    vise0 = np.zeros(len(A0))
    vise0[0] = b_vise                       # ligne 0 : bêta ex ante du livre ; les styles restent à zéro
    x = PF.ajuster_facteurs(w[tenus], A0, plafond[tenus], brut, vise=vise0)
    sect = ctx["secteur"]
    w_av = np.zeros(len(s))
    w_av[tenus] = x
    max_avant = FF.max_secteur(w_av, sect)
    proj_c = lambda S, bornes: PF.ajuster_facteurs(w0t, np.vstack([A0, S]), plafond[tenus], brut,
                                                   vise=np.concatenate([vise0, bornes]))
    x, actifs_c = FF.plafonner_secteurs(x, sect[tenus], L, proj_c)
    w[tenus] = x
    w_b, continues, figees = BP.bander(w, w_actuel, plafond, pp.bande, pp.bande_valeur)
    A = BP.expositions(ctx, "facteurs")
    viseA = np.zeros(len(A))
    viseA[0] = b_vise
    wf, passe = BP.corriger(w_b, w, figees, A, plafond, vise=viseA if b_vise else None)
    proj_b = lambda S, bornes: BP.corriger(w_b, w, figees, np.vstack([A, S]), plafond,
                                           vise=np.concatenate([viseA, bornes]))[0]
    wf, actifs_b = FF.plafonner_secteurs(wf, sect, L, proj_b)
    m_final = FF.max_secteur(wf, sect)
    if np.isfinite(L) and m_final > L + FF.TOL_PLAFOND:
        raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, secteur net {m_final:.4f} > plafond {L:.4f}")
    info = {"n_long": int(len(longs)), "n_short": int(len(shorts)), "brut_depart": brut, "plafond_secteur": L,
            "secteur_max_avant": max_avant, "secteur_max_cible": FF.max_secteur(w, sect), "secteur_max_final": m_final,
            "groupes_plafonnes_cible": len(actifs_c), "groupes_plafonnes_bande": len(actifs_b), "bande_passe": passe,
            "secteurs_detenus": int(len(np.unique(sect[(wf != 0) & (sect > 0)])))}
    return wf, info


class BetaDoux(FF.EtaleDoux):
    """EtaleDoux dont chaque tranche vise le bêta ex ante `b_vise` (styles à zéro) au lieu de zéro."""
    b_vise = 0.0

    @property
    def vise(self):
        if self._vise is None and self.A is not None and self.b_vise:
            v = np.zeros(len(self.A))
            v[0] = self.b_vise
            return v
        return self._vise

    @vise.setter
    def vise(self, v):
        self._vise = v


def preparer(periode: str, L: float, journal_jambes: list, b_vise: float = 0.0) -> dict:
    prep = SK.preparer(periode)
    pp = SK.parametres()
    fn = SK.crochet(VARIANTE_SK, prep["R"], pp, journal_jambes)
    cib = lambda ctx, w, nav, pp_, m=C.MANDAT: cibles_plafonnees(ctx, w, nav, pp_, m, L=L, b_vise=b_vise)
    formations = {f: {**ctx, "poids_depart": fn, "cibles": cib} for f, ctx in prep["formations"].items()}
    return {**prep, "formations": formations}


def simuler(nom: str, periode: str, lignes: list | None = None) -> dict:
    L, b_vise = parse_nom(nom)
    jj, jf = [], []
    p = preparer(periode, L, jj, b_vise)
    _, s1 = F4.bornes(p["dates"], periode)
    mensuel = LC.formations_periode(p)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    base, infos = SK.cibler_avec_repli(jf), []

    def cibler(ctx, w, nav, pp_):
        c, i = base(ctx, w, nav, pp_)
        sect = ctx["secteur"]
        infos.append({"date": ctx["date"], "secteurs_detenus": int(len(np.unique(sect[(c != 0) & (sect > 0)]))),
                      "secteur_max_final": FF.max_secteur(c, sect), "secteur_max_avant": i.get("secteur_max_avant"),
                      **{f"L_{g}": float(c[(sect == g) & (c > 0)].sum()) for g in np.unique(sect)},
                      **{f"S_{g}": float(-c[(sect == g) & (c < 0)].sum()) for g in np.unique(sect)}})
        return c, i
    obj = BetaDoux(F4.TRANCHES, FF.Reglage(), cibler=cibler)
    obj.b_vise = b_vise
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    po = [{"part": 1.0, "calendrier": cal, "regle": obj.regle}]
    res = MR.simuler(p, po, SK.parametres(), C.ParamsCouts(), nom=nom, fin=F4.PERIODES[periode][1],
                     rendement_total=True, lignes=lignes)
    res["dates"] = p["dates"]
    sect = pd.DataFrame(obj.secteurs, columns=["seance", "tranche", "groupes_fixes", "secteur_max"])
    if lignes is not None:                 # export Arcana : le moteur, le contexte et l'objet de tranches, non écrits en cache
        return {"_res": res, "_prep": p, "_obj": obj}
    return {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
            "initiales": F4.initiales(res, obj), "jambes": pd.DataFrame(jj), "journal_formations": pd.DataFrame(jf),
            "journal_cibles": pd.DataFrame(infos), "secteurs_tranches": sect,
            "mesures_moteur": F4.mesurer(res, obj)}


def chemin(periode: str, nom: str):
    return SORTIE / "series" / f"{periode}_{nom}.pkl"


def tache(periode: str, nom: str) -> dict:
    t0 = time.time()
    d = {"periode": periode, "ligne": nom}
    try:
        s = simuler(nom, periode)
        chemin(periode, nom).parent.mkdir(parents=True, exist_ok=True)
        RY.ecrire_pickle(s, chemin(periode, nom))
        d["note"] = ""
    except K.Violation as e:
        d["note"] = f"refusée : {e}"
    d["secondes"] = round(time.time() - t0, 1)
    return d


def lancer(periodes, lignes, ouvriers: int = 6) -> list[dict]:
    lots = [(p, n) for p in periodes for n in lignes]
    out = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(tache, p, n): (p, n) for p, n in lots}
        for f in as_completed(futs):
            r = f.result()
            print(json.dumps(r, ensure_ascii=False), flush=True)
            out.append(r)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["simuler"])
    a.add_argument("--periodes", nargs="+", required=True)
    a.add_argument("--lignes", nargs="+", default=list(LIGNES))
    a.add_argument("--ouvriers", type=int, default=6)
    x = a.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    lancer(x.periodes, x.lignes, x.ouvriers)
