"""Diagnostics dans l'esprit de la revue Arcana (section 11) : à faire avant la finale.

- décroissance de l'alpha : écart long-short cumulé et IC de rang selon le
  nombre de séances après la formation (réponse empirique à la question de la
  fréquence de rééquilibrage, section 4) ;
- taux de réussite et ratio gain/perte, par jambe ;
- exposition à des facteurs simples construits sur le panel (taille, valeur,
  momentum, faible volatilité, qualité) et part du rendement qu'ils expliquent.

Les facteurs sont construits ici, point-in-time, sur l'univers vendable
(capitalisation ≥ 500 M$) : terciles à poids égaux, formés aux mêmes dates que
le portefeuille. Ce sont des approximations, pas les modèles Barra ou Axioma
qu'Arcana appliquera.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C
from . import donnees as D
from . import portefeuille as PF
from .rapport import AQUA, BLEU, GRIS, ORANGE, VIOLET

HORIZON = 63


def _jours_formation(prep):
    return sorted(prep["formations"].keys())


def decroissance_alpha(prep: dict, pp: C.ParamsPortefeuille) -> pd.DataFrame:
    """Écart moyen long - short (poids égaux, mêmes univers que la base) par séance après formation."""
    R = prep["R"]
    nT = R.shape[0]
    courbes, ics = [], []
    for f in _jours_formation(prep):
        ctx = prep["formations"][f]
        w, _ = PF.cibles(ctx, np.zeros(R.shape[1]), C.MANDAT.capital_initial, pp)
        lo, sh = w > 0, w < 0
        fin = min(f + HORIZON, nT - 1)
        bloc = np.nan_to_num(R[f + 1:fin + 1].astype(np.float64))
        if len(bloc) < HORIZON:
            continue
        cum = np.cumprod(1 + bloc, axis=0) - 1
        courbes.append(cum[:, lo].mean(1) - cum[:, sh].mean(1))
        # IC de rang du signal avec le rendement de chaque séance, sur l'univers éligible
        el = ~np.isnan(ctx["signal"]) & ctx["cote"] & (ctx["me_formation"] >= C.MANDAT.plancher_short_me)
        s = pd.Series(ctx["signal"][el]).rank().to_numpy()
        r = pd.DataFrame(bloc[:, el].T).rank().to_numpy()
        s_c = s - s.mean()
        r_c = r - r.mean(0)
        ics.append((s_c @ r_c) / np.sqrt((s_c ** 2).sum() * (r_c ** 2).sum(0)))
    c = np.array(courbes)
    ic = np.array(ics)
    return pd.DataFrame({
        "seance": np.arange(1, HORIZON + 1),
        "ecart_cumule_moyen": c.mean(0),
        "ecart_cumule_t": c.mean(0) / (c.std(0) / np.sqrt(len(c))),
        "ic_rang_du_jour": ic.mean(0),
        "ic_rang_du_jour_t": ic.mean(0) / (ic.std(0) / np.sqrt(len(ic))),
        "n_formations": len(c),
    })


def ecart_rang_signal(res: dict, prep: dict, pp: C.ParamsPortefeuille) -> float:
    """Écart moyen, aux formations, entre le rang du signal des longs et celui des shorts.

    Le signal est celui qui sert au classement (neutralisé si la neutralité est
    « facteurs »), classé sur l'univers de la formation. N'utilise aucun
    rendement : on peut le mesurer sur n'importe quelle période sans regarder
    la performance.
    """
    dates = prep["dates"]
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    ecarts = []
    for d, g in res["positions"].groupby("date"):
        ctx = prep["formations"][int(np.searchsorted(dates, d))]
        s = PF.neutraliser_signal(ctx["signal"], ctx) if pp.neutralite == "facteurs" else ctx["signal"]
        ok = ctx["univers"] & ~np.isnan(s)
        rang = np.full(len(s), np.nan)
        rang[ok] = pd.Series(s[ok]).rank(pct=True).to_numpy()
        idx, w = g["permno"].map(j_de).to_numpy(), g["poids"].to_numpy()
        ecarts.append(np.nanmean(rang[idx[w > 0]]) - np.nanmean(rang[idx[w < 0]]))
    return float(np.mean(ecarts))


def periodes_tenues(res: dict, prep: dict) -> pd.DataFrame:
    """Rendement de chaque ligne entre deux formations (achat-conservation, hors coûts)."""
    R = prep["R"]
    dates = prep["dates"]
    jours = _jours_formation(prep)
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    pos = res["positions"]
    lignes = []
    for k, f in enumerate(jours):
        g = pos[pos["date"] == dates[f]]
        if g.empty:
            continue
        fin = jours[k + 1] if k + 1 < len(jours) else int(np.searchsorted(dates, pd.Timestamp(C.FIN_OOS), side="right")) - 1
        idx = g["permno"].map(j_de).to_numpy()
        bloc = np.nan_to_num(R[f + 1:fin + 1][:, idx].astype(np.float64))
        rr = np.prod(1 + bloc, axis=0) - 1
        lignes.append(pd.DataFrame({"date": dates[f], "permno": g["permno"].values, "poids": g["poids"].values,
                                    "rendement": rr, "contribution": g["poids"].values * rr}))
    return pd.concat(lignes, ignore_index=True)


def reussite(per: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for nom, g in [("long", per[per["poids"] > 0]), ("short", per[per["poids"] < 0]), ("livre", per)]:
        gain = g["contribution"] > 0
        out[nom] = {
            "taux_reussite": gain.mean(),
            "gain_moyen_sur_perte_moyenne": g.loc[gain, "contribution"].mean() / -g.loc[~gain, "contribution"].mean(),
            "lignes_periodes": len(g),
        }
    return pd.DataFrame(out).T


def facteurs(prep: dict) -> pd.DataFrame:
    """Rendements quotidiens de facteurs simples (haut - bas tercile, poids égaux, me ≥ 500 M$)."""
    p = D.panel()[["permno", "eom", "me", "be_me", "ret_12_1", "ivol_capm_252d", "qmj", "market_equity"]]
    R = prep["R"]
    dates = prep["dates"]
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    jours = _jours_formation(prep)
    fin_oos = int(np.searchsorted(dates, pd.Timestamp(C.FIN_OOS), side="right"))
    defs = {"SMB": ("market_equity", -1), "HML": ("be_me", +1), "UMD": ("ret_12_1", +1),
            "BAS_VOL": ("ivol_capm_252d", -1), "QMJ": ("qmj", +1)}
    out = pd.DataFrame(index=dates[jours[0] + 1:fin_oos], columns=list(defs), dtype=float)
    for k, f in enumerate(jours):
        eom = (dates[f] - pd.offsets.MonthEnd(1)).normalize()
        g = p[(p["eom"] == eom) & (p["me"] >= C.MANDAT.plancher_short_me) & p["permno"].isin(j_de)]
        fin = jours[k + 1] if k + 1 < len(jours) else fin_oos - 1
        bloc = R[f + 1:fin + 1].astype(np.float64)
        for nom, (var, sens) in defs.items():
            x = g[["permno", var]].dropna()
            q = x[var].rank(pct=True) * sens if sens > 0 else (1 - x[var].rank(pct=True))
            haut = x.loc[q >= 2 / 3, "permno"].map(j_de).to_numpy()
            bas = x.loc[q <= 1 / 3, "permno"].map(j_de).to_numpy()
            # achat-conservation dans la période : poids égaux qui dérivent
            vh = np.nancumprod(1 + np.nan_to_num(bloc[:, haut]), axis=0).mean(1)
            vb = np.nancumprod(1 + np.nan_to_num(bloc[:, bas]), axis=0).mean(1)
            rh = np.diff(np.concatenate([[1.0], vh])) / np.concatenate([[1.0], vh[:-1]])
            rb = np.diff(np.concatenate([[1.0], vb])) / np.concatenate([[1.0], vb[:-1]])
            out.iloc[f + 1 - (jours[0] + 1):fin + 1 - (jours[0] + 1), list(defs).index(nom)] = rh - rb
    return out


def regression_facteurs(res: dict, fac: pd.DataFrame, colonne: str = "r_brut") -> pd.DataFrame:
    j = res["jour"]
    y = (j[colonne] - j["rf"]).reindex(fac.index)
    X = pd.concat([(j["spx"] - j["rf"]).reindex(fac.index).rename("MKT"), fac], axis=1)
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    o = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    t = pd.DataFrame({"coef": o.params, "t": o.tvalues})
    t.loc["const", "coef"] *= 252
    t = t.rename(index={"const": "alpha_annualise"})
    t.loc["R2", "coef"] = o.rsquared
    resid_share = 1 - o.rsquared
    t.loc["part_variance_idiosyncratique", "coef"] = resid_share
    return t


def capacite(prep: dict, pp: C.ParamsPortefeuille, navs=(0.5e9, 1e9, 2e9, 4e9, 8e9)) -> pd.DataFrame:
    """Nombre de titres éligibles par jambe selon la taille du fonds, à chaque formation.

    Le filtre de capacité monte avec la valeur liquidative : un fonds qui réussit
    réduit lui-même son univers (section 3.3).
    """
    lignes = []
    for f in _jours_formation(prep):
        ctx = prep["formations"][f]
        for nav in navs:
            _, info = PF.cibles(ctx, np.zeros(len(ctx["signal"])), nav, pp)
            lignes.append({"date": prep["dates"][f], "nav_Md$": nav / 1e9,
                           "eligibles_long": info["n_elig_long"], "eligibles_short": info["n_elig_short"]})
    return pd.DataFrame(lignes)


def ecrire(res: dict, prep: dict, pp: C.ParamsPortefeuille) -> dict:
    d = C.SORTIES / res["nom"] / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    dec = decroissance_alpha(prep, pp)
    dec.to_csv(d / "decroissance_alpha.csv", index=False, float_format="%.6f")
    per = periodes_tenues(res, prep)
    re = reussite(per)
    re.to_csv(d / "taux_reussite.csv", float_format="%.4f")
    fac = facteurs(prep)
    fac.to_csv(d / "facteurs_quotidiens.csv", float_format="%.8f")
    rf_b = regression_facteurs(res, fac, "r_brut")
    rf_b.to_csv(d / "regression_facteurs_avant_couts.csv", float_format="%.4f")
    cap = capacite(prep, pp)
    cap.groupby("nav_Md$")[["eligibles_long", "eligibles_short"]].agg(["min", "median"]).to_csv(d / "capacite.csv")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(dec["seance"], 100 * dec["ecart_cumule_moyen"], color=BLEU)
    ax[0].axvline(21, color=GRIS, lw=0.8, ls="--")
    ax[0].axhline(0, color=GRIS, lw=0.8)
    ax[0].set_title("Long minus short, cumulative, after formation")
    ax[0].set_xlabel("Trading days after formation (dashed: one month)")
    ax[0].set_ylabel("%")
    ic = dec["ic_rang_du_jour"].rolling(5, min_periods=1).mean()
    ax[1].plot(dec["seance"], ic, color=ORANGE)
    ax[1].axhline(0, color=GRIS, lw=0.8)
    ax[1].axvline(21, color=GRIS, lw=0.8, ls="--")
    ax[1].set_title("Daily rank IC by lag (5-day average)")
    ax[1].set_xlabel("Trading days after formation")
    fig.tight_layout()
    fig.savefig(d / "decroissance_alpha.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    cum = (1 + fac.fillna(0)).cumprod()
    for col, coul in zip(cum.columns, [BLEU, ORANGE, AQUA, VIOLET, GRIS]):
        ax.plot(cum.index, cum[col], color=coul, label=col, lw=1.2)
    ax.set_title("Simple factor returns built from the panel (shortable universe, equal-weighted terciles)")
    ax.legend(ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(d / "facteurs.png", dpi=150)
    plt.close(fig)
    return {"decroissance": dec, "reussite": re, "facteurs": rf_b, "periodes": per, "capacite": cap}
