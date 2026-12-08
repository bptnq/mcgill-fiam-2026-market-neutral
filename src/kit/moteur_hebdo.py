"""Moteur à deux poches : la retenue mensuelle (F03) et une poche hebdomadaire, dans un même fonds.

Même comptabilité que backtest.simuler, séance par séance, sur la somme des deux poches :
- chaque poche garde ses propres poids, qui dérivent avec les rendements ; le livre est leur somme,
  et un titre présent dans les deux poches porte la somme des deux poids ;
- la poche mensuelle est la retenue de backtest.simuler multipliée par `part_mensuelle` : sa cible sort de
  portefeuille.cibles, appelée sur ses propres poids ramenés à l'échelle de la retenue (tampon et bande
  voient donc la poche, pas le livre entier) ;
- la poche hebdomadaire reçoit sa cible de `cibles_hebdo(ctx, nav)` aux séances de `hebdo` ;
- un ordre est la variation du livre total : quand les deux poches échangent le même titre en sens
  contraires, seul l'écart passe au marché et paie les coûts ;
- garde-fous quotidiens (brut, plafond par ligne, net) sur le livre total, comme backtest.simuler,
  répartis entre les poches au prorata de leurs poids.

Convention de temps (section 7) : une formation hebdomadaire à la séance f ne lit que des rendements
jusqu'à f-1 (`ctx["fin_info"]`, contrôlé ici) ; le livre est formé à la clôture de f et gagne d'abord
le rendement de f+1. Avec part_mensuelle = 1 et aucune formation hebdomadaire, le moteur redonne
backtest.simuler au centime (contrôle dans kit.verifications).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K
from . import couts as CO
from . import portefeuille as PF


def _rendements_comptes(prep: dict) -> np.ndarray:
    """Rendements comptés : les rendements totaux si une étude les a ajoutés et que config le demande."""
    if getattr(C, "RENDEMENT_TOTAL", False) and "R_total" in prep:
        return prep["R_total"]
    return prep["R"]


def repartir(w_m: np.ndarray, w_h: np.ndarray, w_g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Répartit le livre après garde-fou entre les poches, sans créer de ligne là où une poche n'a rien.

    Un titre tenu par une seule poche lui rend w_g exactement (sans poche hebdomadaire, le moteur redonne
    backtest.simuler) ; un titre tenu par les deux est réparti au prorata de leurs poids.
    """
    w = w_m + w_h
    ratio = np.divide(w_g, w, out=np.zeros(len(w)), where=w != 0)
    nm = np.where(w_m == 0, 0.0, np.where(w_h == 0, w_g, w_m * ratio))
    nh = np.where(w_h == 0, 0.0, np.where(w_m == 0, w_g, w_h * ratio))
    return nm, nh


def simuler(prep: dict, pp: C.ParamsPortefeuille, pc: C.ParamsCouts, hebdo: dict | None = None,
            cibles_hebdo=None, part_mensuelle: float = 1.0, emprunt: dict | None = None,
            nom: str = "poches", fin: str = C.FIN_OOS) -> dict:
    """Fait tourner le fonds à deux poches. hebdo : {séance f: contexte}, cibles_hebdo(ctx, nav) -> (w, info)."""
    m = C.MANDAT
    dates, R, derniere, bm = prep["dates"], prep["R"], prep["derniere"], prep["bm"]
    Rc = _rendements_comptes(prep)
    hebdo = hebdo or {}
    nT, nJ = R.shape
    emprunt = emprunt or pc.emprunt
    s0 = int(np.searchsorted(dates, pd.Timestamp(prep["debut"])))
    s1 = int(np.searchsorted(dates, pd.Timestamp(fin), side="right"))
    rf = bm["rf"].to_numpy()
    mensuel = prep["formations"] if part_mensuelle > 0 else {}

    w_m = np.zeros(nJ)            # poche mensuelle
    w_h = np.zeros(nJ)            # poche hebdomadaire
    nav = m.capital_initial
    adv_c = np.full(nJ, np.nan)
    vol_c = np.full(nJ, 0.03)
    grp_c = np.full(nJ, 4, dtype=np.int8)
    me_short_m = np.full(nJ, np.nan)   # capitalisation des shorts de chaque poche à leur propre formation
    me_short_h = np.full(nJ, np.nan)
    jour, rebal, formations, positions = [], [], [], []
    entree = np.full(nJ, -1)
    somme_abs = np.zeros(nJ)
    sejours = []
    signe_prec = np.zeros(nJ)

    def executer(w_cible, w_avant, t, motif):
        nonlocal nav
        dw = w_cible - w_avant
        montant = np.abs(dw) * nav
        adv = np.where(np.isnan(adv_c), 0.0, adv_c)
        cout = float(np.nansum(CO.cout_ordres(montant, adv, vol_c, grp_c, pc)))
        rebal.append({"date": dates[t], "motif": motif, "rotation": 0.5 * float(np.abs(dw).sum()),
                      "cout_frac": cout / nav, "n_ordres": int((np.abs(dw) > 1e-10).sum())})
        nav -= cout
        return cout / (nav + cout)

    def connaitre(ctx):
        connu = ~np.isnan(ctx["adv"])
        adv_c[connu] = ctx["adv"][connu]
        vol_c[connu] = ctx["vol"][connu]
        grp_c[connu] = ctx["groupe"][connu]

    for t in range(s0, s1):
        # --- rendement de la séance sur le livre de la veille (comme backtest.simuler) ---------
        w = w_m + w_h
        r = Rc[t].astype(np.float64)
        tenu = w != 0
        radie = tenu & (t > derniere)
        suspendu = tenu & np.isnan(r) & ~radie
        r = np.where(np.isnan(r), 0.0, r)
        if radie.any():
            st = prep["sortie"][radie]
            defaut = np.where(w[radie] > 0, -0.30, 0.0)
            r[radie] = np.where(np.isnan(st), defaut, st)
        r[suspendu] = 0.0
        r_brut = float(np.sum(w * r) + (1.0 - w.sum()) * rf[t])
        emp = CO.emprunt_quotidien(w, grp_c, emprunt, pc.actif)
        nav_avant = nav
        nav = nav * (1.0 + r_brut - emp)
        w_m = w_m * (1.0 + r) / (1.0 + r_brut - emp)      # même ordre d'opérations que backtest.simuler
        w_h = w_h * (1.0 + r) / (1.0 + r_brut - emp)
        w_m[radie] = 0.0
        w_h[radie] = 0.0
        w = w_m + w_h
        cout_frac = 0.0

        # --- formations programmées ----------------------------------------------------------
        f_m, f_h = t in mensuel, t in hebdo
        if f_m or f_h:
            nouv_m, nouv_h = w_m, w_h
            info = {}
            if f_m:
                ctx = mensuel[t]
                connaitre(ctx)
                cible, info_m = PF.cibles(ctx, w_m / part_mensuelle, nav, pp)
                K.verifier_neutralite(cible, ctx, pp.neutralite, dates[t])
                nouv_m = part_mensuelle * cible
                me_short_m[:] = np.where(nouv_m < 0, ctx["me_formation"], np.nan)
                info.update({f"mensuel_{k}": v for k, v in info_m.items()})
            if f_h:
                ctx_h = hebdo[t]
                if not ctx_h["fin_info"] < t:
                    raise K.Violation(f"{dates[t]:%Y-%m-%d} : la poche hebdomadaire lit la séance {ctx_h['fin_info']}")
                connaitre(ctx_h)
                nouv_h, info_h = cibles_hebdo(ctx_h, nav)
                me_short_h[:] = np.where(nouv_h < 0, ctx_h["me_formation"], np.nan)
                info.update({f"hebdo_{k}": v for k, v in info_h.items()})
            if f_h and not f_m and np.abs(nouv_m + nouv_h).sum() > pp.brut_garde:
                # garde-fou de brut du moteur, le jour où seule la poche hebdomadaire est refaite : la poche
                # mensuelle, qui a dérivé depuis sa formation, est ramenée pour que le livre retombe au brut cible
                nouv_m = nouv_m * max(0.0, (pp.brut_cible - np.abs(nouv_h).sum()) / np.abs(nouv_m).sum())
                info["garde_mensuelle"] = 1
            w_cible = nouv_m + nouv_h
            # plancher des shorts : chaque short est vérifié avec la capitalisation de la formation de la poche
            # (ou des deux poches) qui le vend ; une poche qui n'est pas refaite ce jour garde la sienne
            me_ctl = np.where((nouv_h < 0) & (nouv_m < 0), np.fmin(me_short_h, me_short_m),
                              np.where(nouv_h < 0, me_short_h, me_short_m))
            stats = K.verifier_livre(w_cible, np.where(w_cible < 0, me_ctl, np.inf), dates[t], m)
            motif = "programme_" + ("les_deux" if f_m and f_h else "mensuel" if f_m else "hebdo")
            cout_frac = executer(w_cible, w, t, motif)
            w_m, w_h = nouv_m, nouv_h
            w = w_cible
            K.verifier_rendement_gagne(dates[t], dates[t + 1] if t + 1 < nT else dates[t] + pd.Timedelta(days=1))
            for j in np.flatnonzero(w):
                positions.append((dates[t], int(prep["permnos"][j]), float(w_m[j]), float(w_h[j])))
            adv_safe = np.where(adv_c > 0, adv_c, np.nan)
            jours_adv = np.abs(w[w != 0]) * nav / adv_safe[w != 0]
            formations.append({"date": dates[t], "motif": motif, **stats, **info,
                               "communs": int(((w_m != 0) & (w_h != 0)).sum()),
                               "brut_mensuel": float(np.abs(w_m).sum()), "brut_hebdo": float(np.abs(w_h).sum()),
                               "jours_adv_max": float(np.nanmax(jours_adv)) if len(jours_adv) else np.nan})
        else:
            # --- garde-fous quotidiens sur le livre total, répartis au prorata des poches ------
            brut = np.abs(w).sum()
            w_g = w.copy()
            if brut > pp.brut_garde:
                w_g = w_g * pp.brut_cible / brut
            if np.abs(w_g).max(initial=0) > m.poids_max:
                w_g = np.clip(w_g, -m.poids_max * 0.98, m.poids_max * 0.98)
            net = w_g.sum()
            if net > m.net_max - 0.02:
                lg = w_g > 0
                w_g[lg] *= (w_g[lg].sum() - (net - (m.net_max - 0.05))) / w_g[lg].sum()
            elif net < m.net_min + 0.02:
                sh = w_g < 0
                w_g[sh] *= (-w_g[sh].sum() - ((m.net_min + 0.05) - net)) / (-w_g[sh].sum())
            if not np.allclose(w_g, w):
                cout_frac = executer(w_g, w, t, "garde")
                w_m, w_h = repartir(w_m, w_h, w_g)
                w = w_g

        # --- suivi (séjours comme backtest.simuler) -------------------------------------------
        signe = np.sign(w)
        fini = (entree >= 0) & ((signe == 0) | (signe != signe_prec))
        for j in np.where(fini)[0]:
            d = t - entree[j]
            sejours.append((d, somme_abs[j] / max(d, 1)))
            entree[j], somme_abs[j] = -1, 0.0
        nouveau = (signe != 0) & (entree < 0)
        entree[nouveau] = t
        somme_abs += np.abs(w)
        signe_prec = signe
        jour.append({
            "date": dates[t], "nav": nav, "r_brut": r_brut, "emprunt": emp, "cout_trading": cout_frac,
            "r_net": nav / nav_avant - 1.0, "brut": float(np.abs(w).sum()), "net": float(w.sum()),
            "n": int((w != 0).sum()), "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
            "n_radies": int(radie.sum()), "brut_mensuel": float(np.abs(w_m).sum()),
            "brut_hebdo": float(np.abs(w_h).sum()),
        })
    for j in np.where(entree >= 0)[0]:
        d = s1 - entree[j]
        sejours.append((d, somme_abs[j] / max(d, 1)))
    jr = pd.DataFrame(jour).set_index("date").join(bm[["rf", "bench", "spx"]])
    return {"nom": nom, "jour": jr, "rebal": pd.DataFrame(rebal), "formations": formations,
            "sejours": np.array(sejours),
            "positions": pd.DataFrame(positions, columns=["date", "permno", "poids_mensuel", "poids_hebdo"])}
