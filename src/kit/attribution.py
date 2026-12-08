"""Attribution du rendement, dans l'esprit de la revue Arcana (section 11).

Trois questions, toutes calculées séance par séance à partir des poids que le
moteur a réellement portés et des rendements qu'il a réellement comptés
(`res["lignes"]`), pour que chaque décomposition retombe exactement sur
r_brut - rf :

1. Part factorielle contre part propre. Pour une séance t, le rendement
   excédentaire de chaque titre est découpé en
       r_i - rf = beta_i (m - rf) + a + somme_k z_ik f_k + u_i
   - beta_i : bêta ex ante du moteur (252 séances jusqu'à la formation, rétréci) ;
   - z_ik : scores de style connus à la formation (taille, value, momentum,
     faible volatilité), rang centré réduit sur l'univers investissable ;
   - a, f_k : rendements du jour du niveau commun et des styles, estimés par
     une régression en coupe (moindres carrés pondérés par racine de la
     capitalisation) sur tout l'univers de la formation, pas sur le livre ;
   - u_i : le reste, propre au titre.
   Au niveau du livre : marché = bêta du livre x (m - rf) + net x a ;
   style k = exposition du livre x f_k ; propre = somme des w_i u_i.
   Les expositions viennent de la formation qui précède strictement la séance :
   rien de ce qui est connu après la formation n'entre dans une exposition.
2. Choix des titres contre dimensionnement, jambe par jambe :
       somme w_i r_i = net x r_U + sélection + dimensionnement
   r_U est le rendement moyen à poids égaux de l'univers, rendements écrêtés à
   ±30 % (erreurs de données en 2026) ; la sélection est ce
   qu'auraient gagné les mêmes titres à poids égaux (même taille de jambe)
   par rapport à l'univers ; le dimensionnement est l'écart entre les poids
   réels et ces poids égaux.
3. Taux de réussite et ratio gain moyen / perte moyenne, longs et shorts
   séparés, par ligne-mois et par séjour complet dans le livre.

Les facteurs sont construits ici sur le panel ; Arcana appliquera Barra ou
Axioma, dont les définitions diffèrent. Les ordres de grandeur doivent
concorder, pas les décimales.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C

STYLES = ["taille", "value", "momentum", "faible_vol"]
# taille : petites capitalisations positives ; faible_vol : titres calmes positifs
VARIABLES_STYLE = ["be_me", "ret_12_1", "ivol_capm_252d"]
CLIP_RENDEMENT = 0.30   # écrêtage des rendements qui servent de référence (facteurs, univers), jamais de ceux du livre


def brut_style(pg: pd.DataFrame, me_formation: np.ndarray, nJ: int) -> np.ndarray:
    """Variables de style brutes, orientées (valeur haute = exposition positive), alignées sur l'index global."""
    brut = np.full((nJ, len(STYLES)), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        brut[:, 0] = -np.log(np.where(me_formation > 0, me_formation, np.nan))
    idx = pg["j"].to_numpy()
    brut[idx, 1] = pg["be_me"].to_numpy(dtype=np.float64)
    brut[idx, 2] = pg["ret_12_1"].to_numpy(dtype=np.float64)
    brut[idx, 3] = -pg["ivol_capm_252d"].to_numpy(dtype=np.float64)
    return brut


def scores_style(brut: np.ndarray, univers: np.ndarray) -> np.ndarray:
    """Rang centré réduit sur l'univers de la formation ; 0 hors univers ou si la variable manque."""
    z = np.zeros_like(brut, dtype=np.float64)
    for k in range(brut.shape[1]):
        x = brut[:, k]
        ok = univers & ~np.isnan(x)
        if ok.sum() < 20:
            continue
        r = pd.Series(x[ok]).rank(pct=True).to_numpy()
        r = r - r.mean()
        z[ok, k] = r / r.std()
    return z


def _projecteur(ctx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrice qui donne les rendements du jour du niveau commun et des styles (moindres carrés pondérés)."""
    U = np.flatnonzero(ctx["univers"])
    X = np.column_stack([np.ones(len(U)), ctx["styles"][U]])
    me = ctx["me_formation"][U]
    poids = np.sqrt(np.where(np.isfinite(me) & (me > 0), me, np.nanmedian(me)))
    XtW = X.T * poids
    P = np.linalg.solve(XtW @ X, XtW)
    beta = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    return U, P, beta


def attribuer(res: dict, prep: dict) -> dict:
    """Décompositions quotidiennes et tableaux de réussite d'une simulation."""
    R, dates = prep["R"], prep["dates"]
    spx = prep["bm"]["spx"].to_numpy()
    rf = prep["bm"]["rf"].to_numpy()
    jours_f = sorted(prep["formations"])
    k, f_courant = -1, None
    dec, sel, expo, details = [], [], [], []
    for t, idx, w, r in res["lignes"]:
        while k + 1 < len(jours_f) and jours_f[k + 1] < t:
            k += 1
        ligne_dec = {"date": dates[t]}
        if k < 0 or len(idx) == 0:
            dec.append(ligne_dec)
            continue
        f = jours_f[k]
        assert f < t, "exposition prise à une formation qui ne précède pas la séance"
        ctx = prep["formations"][f]
        if f != f_courant:
            U, P, beta = _projecteur(ctx)
            f_courant = f
        mkt = spx[t] - rf[t]
        rU = R[t, U].astype(np.float64)
        ok = ~np.isnan(rU)
        y = np.where(ok, rU - rf[t] - beta[U] * mkt, 0.0)
        fac = P @ np.clip(y, -CLIP_RENDEMENT, CLIP_RENDEMENT)       # niveau, puis un rendement par style
        b_i, z_i = beta[idx], ctx["styles"][idx]
        net = float(w.sum())
        beta_livre = float(w @ b_i)
        x_livre = w @ z_i
        exces = float(w @ (r - rf[t]))
        c_mkt = beta_livre * mkt + net * fac[0]
        c_sty = x_livre * fac[1:]
        ligne_dec.update({"total_avant_couts": exces, "marche": c_mkt,
                          **dict(zip(STYLES, c_sty)), "propre": exces - c_mkt - c_sty.sum()})
        dec.append(ligne_dec)
        expo.append({"date": dates[t], "beta_ex_ante": beta_livre, "net": net,
                     **{f"expo_{s}": x for s, x in zip(STYLES, x_livre)},
                     **{f"facteur_{s}": x for s, x in zip(["niveau"] + STYLES, fac)}})
        # choix des titres contre dimensionnement ; la référence est écrêtée, car le fichier
        # quotidien 2026 contient des rendements absurdes (+159 900 % en une séance)
        r_U = float(np.clip(rU[ok], -CLIP_RENDEMENT, CLIP_RENDEMENT).mean())
        lig = {"date": dates[t], "exposition_nette": net * (r_U - rf[t])}
        for nom, m, sens in [("long", w > 0, 1.0), ("short", w < 0, -1.0)]:
            if not m.any():
                lig[f"selection_{nom}"] = lig[f"dimensionnement_{nom}"] = 0.0
                continue
            G = float(np.abs(w[m]).sum())
            r_jambe = float(r[m].mean())
            lig[f"selection_{nom}"] = sens * G * (r_jambe - r_U)
            lig[f"dimensionnement_{nom}"] = float(w[m] @ r[m]) - sens * G * r_jambe
        sel.append(lig)
        details.append(pd.DataFrame({"t": t, "k": k, "j": idx, "w": w, "c": w * r, "c_rel": w * (r - r_U)}))
    j = res["jour"]
    dec = pd.DataFrame(dec).set_index("date").fillna(0.0)
    dec["couts"] = j["r_net"] - j["r_brut"]
    dec["total_net"] = j["r_net"] - j["rf"]
    sel = pd.DataFrame(sel).set_index("date").reindex(dec.index).fillna(0.0)
    return {"decomposition": dec, "selection": sel, "expositions": pd.DataFrame(expo).set_index("date"),
            "reussite": reussite(pd.concat(details, ignore_index=True), prep)}


def reussite(d: pd.DataFrame, prep: dict) -> pd.DataFrame:
    """Taux de réussite et ratio gain/perte : par ligne-mois et par séjour, brut et contre l'univers."""
    d = d.sort_values(["j", "t"]).reset_index(drop=True)
    signe = np.sign(d["w"])
    rupture = (d["j"] != d["j"].shift()) | (d["t"] - d["t"].shift() != 1) | (signe != signe.shift())
    d["sejour"] = rupture.cumsum()
    lignes = []
    for base, cles in [("ligne-mois", ["k", "j"]), ("sejour", ["sejour"])]:
        g = d.groupby(cles).agg(w=("w", "first"), c=("c", "sum"), c_rel=("c_rel", "sum"), seances=("t", "size"))
        for jambe, sous in [("long", g[g["w"] > 0]), ("short", g[g["w"] < 0]), ("livre", g)]:
            ligne = {"base": base, "jambe": jambe, "n": len(sous), "seances_moyennes": sous["seances"].mean()}
            for suffixe, col in [("", "c"), ("_contre_univers", "c_rel")]:
                gain = sous[col] > 0
                ligne[f"taux_reussite{suffixe}"] = gain.mean()
                ligne[f"gain_sur_perte{suffixe}"] = sous.loc[gain, col].mean() / -sous.loc[~gain, col].mean()
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def resume(att: dict, res: dict) -> pd.DataFrame:
    """Une ligne par composante : moyenne annualisée, t, part du rendement moyen et de la variance."""
    dec, sel = att["decomposition"], att["selection"]
    total = dec["total_avant_couts"]
    j = res["jour"]
    mkt = (j["spx"] - j["rf"]).reindex(dec.index)
    lignes = []
    for groupe, df in [("facteurs", dec.drop(columns=["total_avant_couts", "total_net"])),
                       ("selection", sel)]:
        for col in df.columns:
            x = df[col]
            ligne = {"groupe": groupe, "composante": col,
                     "moyenne_%_an": 100 * 252 * x.mean(),
                     "t": x.mean() / x.std() * np.sqrt(len(x)) if x.std() > 0 else np.nan,
                     "part_du_rendement_moyen_avant_couts_%": 100 * x.mean() / total.mean(),
                     "part_de_variance_%": 100 * x.cov(total) / total.var() if col != "couts" else np.nan}
            if col == "propre":
                o = sm.OLS(x, sm.add_constant(mkt)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                ligne["beta_residuel_au_marche"] = o.params.iloc[1]
            lignes.append(ligne)
    for col in ["total_avant_couts", "total_net"]:
        x = dec[col]
        lignes.append({"groupe": "total", "composante": col, "moyenne_%_an": 100 * 252 * x.mean(),
                       "t": x.mean() / x.std() * np.sqrt(len(x)), "part_du_rendement_moyen_avant_couts_%": 100 * x.mean() / total.mean()})
    ex = att["expositions"]
    for col in ["beta_ex_ante", "net"] + [f"expo_{s}" for s in STYLES]:
        lignes.append({"groupe": "exposition_moyenne", "composante": col, "moyenne_%_an": np.nan,
                       "exposition_moyenne": ex[col].mean(), "exposition_min": ex[col].min(),
                       "exposition_max": ex[col].max()})
    return pd.DataFrame(lignes)


def ecrire(res: dict, prep: dict) -> pd.DataFrame:
    """Écrit sorties/attribution/<variante>/ et renvoie le résumé."""
    from .rapport import AQUA, BLEU, GRIS, ORANGE, VIOLET, ENCRE2
    d = C.SORTIES / "attribution" / res["nom"]
    d.mkdir(parents=True, exist_ok=True)
    att = attribuer(res, prep)
    att["decomposition"].to_csv(d / "decomposition.csv", date_format="%Y-%m-%d", float_format="%.8g")
    att["selection"].to_csv(d / "selection_dimensionnement.csv", date_format="%Y-%m-%d", float_format="%.8g")
    att["expositions"].to_csv(d / "expositions.csv", date_format="%Y-%m-%d", float_format="%.6g")
    att["reussite"].to_csv(d / "reussite.csv", index=False, float_format="%.4f")
    rs = resume(att, res)
    rs.insert(0, "variante", res["nom"])
    rs.to_csv(d / "resume.csv", index=False, float_format="%.4f")

    dec, sel = att["decomposition"], att["selection"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    couleurs = {"marche": GRIS, "taille": VIOLET, "value": AQUA, "momentum": ORANGE, "faible_vol": BLEU,
                "propre": ENCRE2}
    for col, coul in couleurs.items():
        ax[0].plot(dec.index, 100 * dec[col].cumsum(), color=coul, label=col,
                   lw=2.0 if col in ("propre", "faible_vol") else 1.2)
    ax[0].plot(dec.index, 100 * dec["couts"].cumsum(), color=ORANGE, ls="--", lw=1.0, label="costs")
    ax[0].axhline(0, color=GRIS, lw=0.8)
    ax[0].set_ylabel("Cumulative contribution, % of NAV")
    ax[0].set_title("Return decomposition: factors (built from the panel, point-in-time) vs specific")
    ax[0].legend(ncol=4, loc="upper left", fontsize=8)
    for col, coul in [("exposition_nette", GRIS), ("selection_long", BLEU), ("selection_short", ORANGE),
                      ("dimensionnement_long", AQUA), ("dimensionnement_short", VIOLET)]:
        ax[1].plot(sel.index, 100 * sel[col].cumsum(), color=coul, label=col.replace("_", " "))
    ax[1].axhline(0, color=GRIS, lw=0.8)
    ax[1].set_ylabel("Cumulative contribution, % of NAV")
    ax[1].set_title("Selection (equal-weight names vs universe) vs sizing (actual vs equal weights)")
    ax[1].legend(ncol=3, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "decomposition.png", dpi=150)
    plt.close(fig)
    return rs
