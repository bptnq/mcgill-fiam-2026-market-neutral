"""Moteur à poches et à calendriers quelconques, pour les rythmes de rééquilibrage (règle du 24/10, 16:03, JOURNAL.md).

Même comptabilité que backtest.simuler, séance par séance, sur la somme des poches :
- chaque poche garde ses propres poids, qui dérivent avec les rendements ; le livre est leur somme ;
- une poche a une part (fraction du livre F03) et un calendrier {séance d'exécution f: contexte} ; sa règle
  reçoit ses poids ramenés à l'échelle de F03 et rend sa cible à cette échelle, que le moteur multiplie par la part ;
- une règle peut ne rien échanger (info["execution"] = False) : la séance n'est alors pas une exécution ;
- un ordre est la variation du livre total, coûté une fois ;
- garde-fous quotidiens (brut, plafond par ligne, net) les séances sans exécution, comme backtest.simuler, et aussi
  après une exécution partielle (info["partielle"]) ou dans un livre à plusieurs poches, répartis entre les poches au
  prorata de leurs poids.

Convention de temps : le contexte d'une exécution en f porte `fin_info`, la séance de décision t ; le moteur refuse
fin_info >= f. Le livre formé à la clôture de f gagne d'abord le rendement de f+1. Un short est contrôlé avec la
capitalisation de la séance où sa poche l'a formé ou échangé pour la dernière fois. Avec une seule poche de part 1 et
le calendrier de F03, le moteur redonne backtest.simuler (contrôle dans kit.rythmes et kit.verifications).

Options absentes par défaut (kit.lot_construction, règle du 24/10, 16:32) : info["controle_neutralite"] = False dispense
un livre intermédiaire (tranche, poche de paires, mise à l'échelle) du contrôle de neutralité ; po["observer"](t, vl)
reçoit la VL de fin de séance, frais compris, pour une décision du lendemain ; `mandat` remplace C.MANDAT (mesure de
contrôle d'une poche seule, sans le minimum de 200 lignes).

Rendement compté (fusion de la branche `dividendes`, 24/10) : avec `rendement_total` (par défaut C.RENDEMENT_TOTAL),
le moteur compte prep["R_total"] (dividendes et résidu mensuel du panel, backtest.rendements_totaux), comme
backtest.simuler ; les décisions (capitalisations, bêtas, cotation) continuent de lire le rendement de prix prep["R"].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import controles as K
from . import couts as CO


def garde_fous(w: np.ndarray, pp: C.ParamsPortefeuille, m=C.MANDAT) -> np.ndarray:
    """Garde-fous quotidiens de backtest.simuler : brut, plafond par ligne, net."""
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
    return w_g


def repartir(poids: list[np.ndarray], w_g: np.ndarray) -> list[np.ndarray]:
    """Répartit le livre après garde-fou entre les poches au prorata, sans créer de ligne là où une poche n'a rien."""
    w = np.sum(poids, axis=0)
    ratio = np.divide(w_g, w, out=np.zeros(len(w)), where=w != 0)
    return [np.where(p == 0, 0.0, p * ratio) for p in poids]


def simuler(prep: dict, poches: list[dict], pp: C.ParamsPortefeuille, pc: C.ParamsCouts,
            emprunt: dict | None = None, nom: str = "rythme", fin: str = C.FIN_OOS, mandat: C.Mandat = C.MANDAT,
            lignes: list | None = None, rendement_total: bool = C.RENDEMENT_TOTAL) -> dict:
    """Fait tourner le fonds. poches : [{"part", "calendrier": {f: ctx}, "regle": regle(ctx, w, nav, pp) -> (w, info)}]."""
    m = mandat
    dates, R, derniere, bm = prep["dates"], prep["R"], prep["derniere"], prep["bm"]
    R_compte = prep.get("R_total", R) if rendement_total else R
    nT, nJ = R.shape
    emprunt = emprunt or pc.emprunt
    s0 = int(np.searchsorted(dates, pd.Timestamp(prep["debut"])))
    s1 = int(np.searchsorted(dates, pd.Timestamp(fin), side="right"))
    rf = bm["rf"].to_numpy()
    P = len(poches)
    wp = [np.zeros(nJ) for _ in range(P)]
    me_short = [np.full(nJ, np.nan) for _ in range(P)]
    nav = m.capital_initial
    adv_c = np.full(nJ, np.nan)
    vol_c = np.full(nJ, 0.03)
    grp_c = np.full(nJ, 4, dtype=np.int8)
    jour, rebal, formations = [], [], []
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
        # --- rendement de la séance sur le livre de la veille (comme backtest.simuler) -------------------
        w = np.sum(wp, axis=0)
        r = R_compte[t].astype(np.float64)
        tenu = w != 0
        radie = tenu & (t > derniere)
        suspendu = tenu & np.isnan(r) & ~radie
        r = np.where(np.isnan(r), 0.0, r)
        if radie.any():
            st = prep["sortie"][radie]
            long_sans_ret, short_sans_ret = prep.get("sortie_sans_ret", (-0.30, 0.0))
            defaut = np.where(w[radie] > 0, long_sans_ret, short_sans_ret)
            r[radie] = np.where(np.isnan(st), defaut, st)
        r[suspendu] = 0.0
        if lignes is not None:
            tenus_veille = np.flatnonzero(w)
            lignes.append((t, tenus_veille, w[tenus_veille].copy(), r[tenus_veille].copy()))
        r_brut = float(np.sum(w * r) + (1.0 - w.sum()) * rf[t])
        emp = CO.emprunt_quotidien(w, grp_c, emprunt, pc.actif)
        nav_avant = nav
        nav = nav * (1.0 + r_brut - emp)
        for k in range(P):
            wp[k] = wp[k] * (1.0 + r) / (1.0 + r_brut - emp)
            wp[k][radie] = 0.0
        w = np.sum(wp, axis=0)
        cout_frac = 0.0

        # --- exécutions programmées ------------------------------------------------------------------
        nouv = list(wp)
        execute, partielle, info = False, False, {}
        me_nouv = [x.copy() for x in me_short]
        for k, po in enumerate(poches):
            if t not in po["calendrier"]:
                continue
            ctx = po["calendrier"][t]
            if not ctx["fin_info"] < t:
                raise K.Violation(f"{dates[t]:%Y-%m-%d} : la poche {k} décide avec la séance {ctx['fin_info']}")
            connaitre(ctx)
            part = po["part"]
            cible, inf = po["regle"](ctx, wp[k] / part, nav, pp)
            if prep.get("exclure_radies", False):
                cible = np.where(t > derniere, 0.0, cible)   # titre déjà radié : pas de position rouverte
            if not inf.get("execution", True):
                continue
            if inf.get("controle_neutralite", True):
                K.verifier_neutralite(cible, ctx, pp.neutralite, dates[t])
            nouv[k] = part * cible
            change = np.abs(nouv[k] - wp[k]) > 1e-12
            forme = (nouv[k] < 0) & (change | bool(inf.get("complete", True)))
            me_nouv[k] = np.where(nouv[k] < 0, np.where(forme, ctx["me_formation"], me_short[k]), np.nan)
            execute = True
            partielle = partielle or bool(inf.get("partielle", False))
            info.update({f"p{k}_{c}": v for c, v in inf.items() if np.isscalar(v)})
        if execute:
            w_cible = np.sum(nouv, axis=0)
            garde = False
            if partielle or P > 1:
                # garde-fous après la décision : échange partiel, ou poche qui n'est pas refaite ce jour (deux poches)
                w_g = garde_fous(w_cible, pp, m)
                if not np.allclose(w_g, w_cible):
                    nouv = repartir(nouv, w_g)
                    w_cible = np.sum(nouv, axis=0)
                    garde = True
            me_ctl = np.full(nJ, np.inf)
            for k in range(P):
                me_ctl = np.where(nouv[k] < 0, np.fmin(me_ctl, me_nouv[k]), me_ctl)
            stats = K.verifier_livre(w_cible, np.where(w_cible < 0, me_ctl, np.inf), dates[t], m)
            cout_frac = executer(w_cible, w, t, "programme")
            wp, me_short = nouv, me_nouv
            w = w_cible
            K.verifier_rendement_gagne(dates[t], dates[t + 1] if t + 1 < nT else dates[t] + pd.Timedelta(days=1))
            formations.append({"date": dates[t], **stats, **info, "garde_apres": int(garde),
                               "brut_poches": [float(np.abs(x).sum()) for x in wp]})
        else:
            w_g = garde_fous(w, pp, m)
            if not np.allclose(w_g, w):
                cout_frac = executer(w_g, w, t, "garde")
                wp = repartir(wp, w_g)
                w = w_g

        # --- suivi (séjours comme backtest.simuler) -------------------------------------------------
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
            "n_radies": int(radie.sum()),
        })
        for po in poches:
            if "observer" in po:
                po["observer"](t, nav)
    for j in np.where(entree >= 0)[0]:
        d = s1 - entree[j]
        sejours.append((d, somme_abs[j] / max(d, 1)))
    jr = pd.DataFrame(jour).set_index("date").join(bm[["rf", "bench", "spx"]])
    return {"nom": nom, "jour": jr, "rebal": pd.DataFrame(rebal), "formations": formations,
            "sejours": np.array(sejours)}
