"""Simulation quotidienne d'un fonds de 1 Md$ qui se capitalise, 01/2021-08/2026.

Convention de temps (section 7) : la ligne du panel datée eom = t contient de
l'information jusqu'à la dernière séance du mois t. Le livre est formé à la
clôture de la séance suivante (première séance du mois t+1) et gagne d'abord le
rendement de la séance d'après. Le jour de formation sert aussi à mesurer la
capitalisation « à la formation » pour le plancher des shorts.

Comptabilité d'une séance t, poids w en fraction de la valeur liquidative :
    r_brut = somme(w_i r_i) + (1 - somme(w_i)) * rf     # le cash et le produit des shorts rapportent rf
    emprunt = somme(|w_i| taux_i, shorts) / 252
    VL_t = VL_{t-1} (1 + r_brut - emprunt) - coûts de transaction de la séance
Radiations : une ligne dont le titre disparaît du fichier quotidien est soldée la
séance suivante. Son rendement de sortie est déduit du panel mensuel quand c'est
possible ((1 + ret mensuel) / (1 + rendements quotidiens composés) - 1) ; sinon
-30 % pour un long et 0 pour un short (hypothèse prudente dans les deux sens).
Suspension (rendement vide alors que le titre cote encore plus tard) : 0.
Dividendes datés : crédit ou débit à la séance ex-dividende, si un calendrier est
fourni. Le solde entre le panel et le rendement quotidien composé est compté à
la dernière séance du mois pour les titres encore cotés.
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import attribution as AT
from . import config as C
from . import controles as K
from . import couts as CO
from . import donnees as D
from . import portefeuille as PF


def betas_ex_ante(R, spx, fin: int, fenetre: int = 252, minimum: int = 120) -> np.ndarray:
    """Bêta de chaque titre contre le SPY sur les `fenetre` séances jusqu'à `fin` incluse.

    Rétréci vers 1 (2/3 bêta + 1/3), à la Vasicek. Moins de `minimum` séances : NaN.
    """
    a = max(0, fin - fenetre + 1)
    r = R[a:fin + 1].astype(np.float64)
    m = spx[a:fin + 1]
    ok = ~np.isnan(r) & ~np.isnan(m)[:, None]
    n = ok.sum(0)
    mm = np.where(ok, m[:, None], 0.0)
    rr = np.where(ok, r, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sm, sr = mm.sum(0) / n, rr.sum(0) / n
        cov = (mm * rr).sum(0) / n - sm * sr
        var = (mm * mm).sum(0) / n - sm * sm
        b = cov / var
    b[n < minimum] = np.nan
    return 2.0 / 3.0 * b + 1.0 / 3.0


def rendements_totaux(dates: pd.DatetimeIndex, R: np.ndarray, panel: pd.DataFrame,
                      dividendes: pd.DataFrame | None = None) -> np.ndarray:
    """Compte les dividendes datés, puis le résidu du panel en fin de mois."""
    total = R.copy()
    if dividendes is not None:
        jours = dates.get_indexer(pd.to_datetime(dividendes["date"]))
        titres = dividendes["j"].to_numpy(dtype=np.int64)
        taux = dividendes["montant"].to_numpy(dtype=np.float64) / dividendes["prix_veille"].to_numpy(dtype=np.float64)
        if (jours < 0).any() or (taux < 0).any() or not np.isfinite(taux).all():
            raise ValueError("Dividende daté ou prix de veille invalide")
        if not np.isfinite(R[jours, titres]).all():
            raise ValueError("Rendement de prix absent à la date ex-dividende")
        np.add.at(total, (jours, titres), taux)
    mois = dates.to_period("M")
    for m, lignes in panel.groupby(panel["eom"].dt.to_period("M")):
        indices = np.flatnonzero(mois == m)
        if not len(indices):
            continue
        premier, dernier = indices[0], indices[-1]
        j = lignes["j"].to_numpy(dtype=np.int64)
        rm = lignes["ret"].to_numpy(dtype=np.float64)
        quotidien = total[premier:dernier + 1, j].astype(np.float64)
        comp = np.prod(1.0 + np.nan_to_num(quotidien, nan=0.0), axis=0)
        admissible = np.isfinite(rm) & np.isfinite(total[dernier, j]) & (comp > 0) & (rm >= -1)
        j = j[admissible]
        total[dernier, j] = ((1.0 + total[dernier, j].astype(np.float64))
                             * (1.0 + rm[admissible]) / comp[admissible] - 1.0)
    return total


def preparer(pred: pd.DataFrame, signal: str, debut: str = C.DEBUT_OOS,
             dividendes: pd.DataFrame | None = None) -> dict:
    """Assemble tout ce que la simulation lit, aligné sur l'index global des titres."""
    dates, permnos, R, derniere = D.matrice_quotidienne()
    bm = D.benchmark(dates)
    spx = bm["spx"].to_numpy()
    p = D.panel()[["permno", "eom", "date", "me", "dolvol_126d", "rvol_21d", "size_grp", "ticker",
                   "company_name", "ret", "gics"] + AT.VARIABLES_STYLE]
    p = p[p["eom"] >= pd.Timestamp(debut) - pd.offsets.MonthEnd(2)]
    j_de = {int(x): i for i, x in enumerate(permnos)}
    p = p[p["permno"].isin(j_de)].copy()
    p["j"] = p["permno"].map(j_de).astype(np.int64)
    nT, nJ = R.shape

    # Rendement de sortie déduit du panel pour chaque titre qui disparaît.
    sortie = np.full(nJ, np.nan)
    fin = nT - 1
    pr = p.set_index(["j", "eom"])["ret"]
    for j in np.where(derniere < fin)[0]:
        t = derniere[j]
        if dates[t] < pd.Timestamp(debut) - pd.offsets.MonthEnd(1):
            continue
        m0 = np.searchsorted(dates, dates[t].to_period("M").to_timestamp())
        comp = np.nanprod(1.0 + R[m0:t + 1, j].astype(np.float64)) - 1.0
        eom = dates[t].to_period("M").to_timestamp(how="end").normalize()
        rm = pr.get((j, eom), np.nan)
        if not np.isnan(rm):
            sortie[j] = np.clip((1 + rm) / (1 + comp) - 1, -1.0, 1.0)

    formations = {}
    for eom, g in pred.groupby("eom"):
        f = int(np.searchsorted(dates, eom, side="right"))
        if f >= nT or dates[f] < pd.Timestamp(debut):
            continue
        ctx = {k: np.full(nJ, np.nan) for k in ["signal", "me_eom", "adv", "vol"]}
        ctx["groupe"] = np.full(nJ, 4, dtype=np.int8)
        pg = p[p["eom"] == eom]
        K.verifier_information(pg["date"], dates[f], f"panel {eom:%Y-%m}")
        ctx["me_eom"][pg["j"].values] = pg["me"].values
        ctx["adv"][pg["j"].values] = pg["dolvol_126d"].values
        ctx["vol"][pg["j"].values] = pg["rvol_21d"].values
        ctx["groupe"][pg["j"].values] = CO.code_groupe(pg["size_grp"].values)
        # secteur GICS à 2 chiffres de la ligne du mois t (connue à la formation) ; 0 = inconnu, un groupe à part
        ctx["secteur"] = np.zeros(nJ, dtype=np.int16)
        ctx["secteur"][pg["j"].values] = PF.code_secteur(pg["gics"].values)
        gp = g[g["permno"].isin(j_de)]
        ctx["signal"][gp["permno"].map(j_de).values] = gp[signal].values
        r_f = R[f].astype(np.float64)
        ctx["cote"] = ~np.isnan(r_f)
        # capitalisation à la formation : fin de mois t, mise à jour du rendement de la séance f
        ctx["me_formation"] = ctx["me_eom"] * (1.0 + np.nan_to_num(r_f))
        ctx["beta_ex_ante"] = betas_ex_ante(R, spx, f)   # séances jusqu'à f incluse, connues à la clôture de f
        med_vol = np.nanmedian(ctx["vol"])
        ctx["vol"] = np.where(np.isnan(ctx["vol"]), med_vol, ctx["vol"])
        # univers investissable et scores de style, tous deux connus à la formation
        ctx["univers"] = ~np.isnan(ctx["signal"]) & ctx["cote"] & ~np.isnan(ctx["adv"]) & (ctx["adv"] > 0)
        ctx["styles"] = AT.scores_style(AT.brut_style(pg, ctx["me_formation"], nJ), ctx["univers"])
        formations[f] = ctx
    tick = p.sort_values("eom").groupby("j")[["ticker", "company_name"]].last()
    if dividendes is not None:
        dividendes = dividendes.copy()
        dividendes["j"] = dividendes["permno"].map(j_de)
        if dividendes["j"].isna().any():
            raise ValueError("Permno de dividende absent du fichier quotidien")
    R_total = rendements_totaux(dates, R, p, dividendes)
    return {"dates": dates, "permnos": permnos, "R": R, "R_total": R_total,
            "derniere": derniere, "bm": bm, "debut": debut,
            "formations": formations, "sortie": sortie, "noms": tick}


def simuler(prep: dict, pp: C.ParamsPortefeuille, pc: C.ParamsCouts, emprunt: dict | None = None,
            crochet=None, nom: str = "base", fin: str = C.FIN_OOS,
            rendement_total: bool = C.RENDEMENT_TOTAL) -> dict:
    """Fait tourner le fonds séance par séance. `crochet` : voir README (agent)."""
    m = C.MANDAT
    dates, R, derniere, bm = prep["dates"], prep["R"], prep["derniere"], prep["bm"]
    R_compte = prep.get("R_total", R) if rendement_total else R
    nT, nJ = R.shape
    emprunt = emprunt or pc.emprunt
    s0 = int(np.searchsorted(dates, pd.Timestamp(prep["debut"])))
    s1 = int(np.searchsorted(dates, pd.Timestamp(fin), side="right"))
    rf = bm["rf"].to_numpy()

    w = np.zeros(nJ)
    nav = m.capital_initial
    # dernières caractéristiques connues de chaque titre (pour coûter une sortie)
    adv_c = np.full(nJ, np.nan)
    vol_c = np.full(nJ, 0.03)
    grp_c = np.full(nJ, 4, dtype=np.int8)
    jour = []
    rebal = []
    positions = []
    formation_stats = []
    contrib = np.zeros(nJ)
    somme_w = np.zeros(nJ)
    entree = np.full(nJ, -1)
    somme_abs = np.zeros(nJ)
    sejours = []   # (jours, |w| moyen)
    n_jours = 0
    signe_prec = np.zeros(nJ)
    journal_agent = []
    lignes = []   # par séance : (t, titres portés, poids portés, rendement compté), pour l'attribution

    def executer(w_cible, w_avant, t, motif):
        nonlocal nav
        dw = w_cible - w_avant
        montant = np.abs(dw) * nav
        adv = np.where(np.isnan(adv_c), 0.0, adv_c)
        c = CO.cout_ordres(montant, adv, vol_c, grp_c, pc)
        cout = float(np.nansum(c))
        to = 0.5 * float(np.abs(dw).sum())
        rebal.append({"date": dates[t], "motif": motif, "rotation": to, "cout_frac": cout / nav,
                      "n_ordres": int((np.abs(dw) > 1e-10).sum())})
        nav -= cout
        return cout / (nav + cout)

    for t in range(s0, s1):
        # --- rendement de la séance sur le livre de la veille ------------------
        r = R_compte[t].astype(np.float64)
        tenu = w != 0
        radie = tenu & (t > derniere)
        suspendu = tenu & np.isnan(r) & ~radie
        r = np.where(np.isnan(r), 0.0, r)
        if radie.any():
            st = prep["sortie"][radie]
            defaut = np.where(w[radie] > 0, -0.30, 0.0)
            r[radie] = np.where(np.isnan(st), defaut, st)
        r[suspendu] = 0.0
        tenus_veille = np.flatnonzero(w)
        lignes.append((t, tenus_veille, w[tenus_veille].copy(), r[tenus_veille].copy()))
        r_brut = float(np.sum(w * r) + (1.0 - w.sum()) * rf[t])
        emp = CO.emprunt_quotidien(w, grp_c, emprunt, pc.actif)
        contrib += w * nav * r
        nav_avant = nav
        nav = nav * (1.0 + r_brut - emp)
        w = w * (1.0 + r) / (1.0 + r_brut - emp)
        w[radie] = 0.0            # soldé au dernier prix, le produit passe en cash
        cout_frac = 0.0

        # --- rebalancement programmé ------------------------------------------
        if t in prep["formations"]:
            ctx = prep["formations"][t]
            connu = ~np.isnan(ctx["adv"])
            adv_c[connu] = ctx["adv"][connu]
            vol_c[connu] = ctx["vol"][connu]
            grp_c[connu] = ctx["groupe"][connu]
            w_cible, info = PF.cibles(ctx, w, nav, pp)
            if crochet is not None:
                w_agent, raison = crochet(dates[t], w_cible.copy(), w.copy(), ctx, info)
                journal_agent.append({"date": str(dates[t].date()), "raison": raison,
                                      "ecart_l1": float(np.abs(w_agent - w_cible).sum())})
                w_cible = w_agent
            # le code tranche : contraintes dures vérifiées après l'agent
            stats = K.verifier_livre(w_cible, ctx["me_formation"], dates[t], m)
            stats.update({f"expo_{k}": v for k, v in K.verifier_neutralite(w_cible, ctx, pp.neutralite, dates[t]).items()})
            cout_frac = executer(w_cible, w, t, "programme")
            w = w_cible
            K.verifier_rendement_gagne(dates[t], dates[t + 1] if t + 1 < nT else dates[t] + pd.Timedelta(days=1))
            tenus = np.where(w != 0)[0]
            for j in tenus:
                positions.append((dates[t], int(prep["permnos"][j]), float(w[j])))
            adv_safe = np.where(ctx["adv"] > 0, ctx["adv"], np.nan)
            formation_stats.append({
                "date": dates[t], **info, **stats,
                "jours_adv_long": (np.abs(w[w > 0]) * nav / adv_safe[w > 0]).tolist(),
                "jours_adv_short": (np.abs(w[w < 0]) * nav / adv_safe[w < 0]).tolist(),
                "me_short": ctx["me_formation"][w < 0].tolist(),
                "adv_short": ctx["adv"][w < 0].tolist(),
                "nav": nav,
            })
        else:
            # --- garde-fous quotidiens : brut, net, plafond par ligne ----------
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
                w = w_g

        # --- suivi -------------------------------------------------------------
        r_net = nav / nav_avant - 1.0
        n_jours += 1
        somme_w += w
        signe = np.sign(w)
        # séjours : une ligne entre, sort ou change de côté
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
            "r_net": r_net, "brut": float(np.abs(w).sum()), "net": float(w.sum()),
            "n": int((w != 0).sum()), "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
            "n_radies": int(radie.sum()),
        })
    for j in np.where(entree >= 0)[0]:
        d = s1 - entree[j]
        sejours.append((d, somme_abs[j] / max(d, 1)))
    jr = pd.DataFrame(jour).set_index("date")
    jr = jr.join(bm[["rf", "bench", "spx"]])
    res = {
        "nom": nom, "jour": jr, "rebal": pd.DataFrame(rebal), "positions": pd.DataFrame(
            positions, columns=["date", "permno", "poids"]),
        "formations": formation_stats, "contrib": contrib, "poids_moyen": somme_w / n_jours,
        "sejours": np.array(sejours), "params": {"portefeuille": asdict(pp), "couts": asdict(pc),
                                                 "emprunt": emprunt, "rendement_total": rendement_total},
        "journal_agent": journal_agent, "lignes": lignes,
    }
    return res
