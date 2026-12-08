"""Tableau standard (section 9.1), conventions (9.2), rotation (9.3), figures (9.4).

Tout chiffre du tableau vient d'un fichier de sortie : sorties/<nom>/tableau_9_1.csv.
Base de calcul : quotidienne (x252, racine de 252), sauf le bêta mensuel et la
pire perte mensuelle, calculés sur les rendements composés par mois civil.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config as C

# Palette de référence (skill dataviz, mode clair)
BLEU, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRIS, ENCRE, ENCRE2, FOND = "#8a8984", "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": FOND, "axes.facecolor": FOND, "savefig.facecolor": FOND,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": ENCRE2, "xtick.color": ENCRE2, "ytick.color": ENCRE2,
    "text.color": ENCRE, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "lines.linewidth": 1.6, "legend.frameon": False,
})


def _reg(y, x, lags):
    d = pd.concat([y, x], axis=1).dropna()
    o = sm.OLS(d.iloc[:, 0], sm.add_constant(d.iloc[:, 1])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return o.params.iloc[0], o.bse.iloc[0], o.params.iloc[1], o.bse.iloc[1]


def mensuel(r: pd.Series) -> pd.Series:
    return (1 + r).groupby(r.index.to_period("M")).prod() - 1


def stats_serie(r: pd.Series, j: pd.DataFrame) -> dict:
    """Statistiques de rendement d'une série quotidienne (stratégie ou référence)."""
    rf, b, spx = j["rf"], j["bench"], j["spx"]
    ans = len(r) / 252
    vl = (1 + r).cumprod()
    ex = r - rf
    act = r - b
    out = {
        "fin": C.MANDAT.capital_initial * vl.iloc[-1] / 1e9,
        "cumul": vl.iloc[-1] - 1,
        "moy_arith": r.mean() * 252,
        "tcac": vl.iloc[-1] ** (1 / ans) - 1,
        "vol": r.std() * np.sqrt(252),
        "sharpe": ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 1e-9 else np.nan,
        "ir": act.mean() / act.std() * np.sqrt(252) if act.std() > 1e-9 else np.nan,
        "te": act.std() * np.sqrt(252),
        "mdd": (vl / vl.cummax() - 1).min(),
        "pire_mois": mensuel(r).min(),
        "pire_jour": r.min(),
    }
    a, sa, be, sb = _reg(ex, spx - rf, 5)
    out.update({"alpha": a * 252, "alpha_se": sa * 252, "beta_j": be, "beta_j_se": sb})
    rm = mensuel(r)
    rfm = mensuel(rf)
    spm = mensuel(spx)
    _, _, bm_, sbm = _reg(rm - rfm, spm - rfm, 3)
    out.update({"beta_m": bm_, "beta_m_se": sbm})
    return out


def tableau(res: dict, res_prudent: dict | None = None) -> pd.DataFrame:
    j = res["jour"]
    ans = len(j) / 252
    s_net = stats_serie(j["r_net"], j)
    s_brut = stats_serie(j["r_brut"], j)
    s_b = stats_serie(j["bench"], j)
    s_m = stats_serie(j["spx"], j)
    rb = res["rebal"]
    prog = rb[rb["motif"] == "programme"]
    to_reb = prog["rotation"].mean()
    to_an_prog = to_reb * 12
    to_an_tout = rb["rotation"].sum() / ans
    sej = res["sejours"]
    hp = float((sej[:, 0] * sej[:, 1]).sum() / sej[:, 1].sum()) if len(sej) else np.nan
    hp_approx = j["brut"].mean() / to_an_tout * 252
    taille = (j["brut"] * j["nav"] / j["n"].where(j["n"] > 0)).mean() / 1e6
    me_short = np.concatenate([np.array(f["me_short"]) for f in res["formations"]])
    cout_tr = j["cout_trading"].sum() / ans
    cout_emp = j["emprunt"].sum() / ans

    def pct(x, d=2):
        return f"{100 * x:.{d}f}"

    def f2(x, d=2):
        return f"{x:.{d}f}"

    lignes = [
        ("Ending value of the endowment", "US$ billion", f2(s_net["fin"], 3), f2(s_brut["fin"], 3), f2(s_b["fin"], 3), f2(s_m["fin"], 3)),
        ("Cumulative return over the period", "%", pct(s_net["cumul"], 1), pct(s_brut["cumul"], 1), pct(s_b["cumul"], 1), pct(s_m["cumul"], 1)),
        ("Annualised return (arithmetic, daily mean x 252)", "% per year", pct(s_net["moy_arith"]), pct(s_brut["moy_arith"]), pct(s_b["moy_arith"]), pct(s_m["moy_arith"])),
        ("Annualised return (CAGR, ties to ending value)", "% per year", pct(s_net["tcac"]), pct(s_brut["tcac"]), pct(s_b["tcac"]), pct(s_m["tcac"])),
        ("Annualised volatility", "% per year", pct(s_net["vol"]), pct(s_brut["vol"]), pct(s_b["vol"]), pct(s_m["vol"])),
        ("Annualised alpha vs S&P 500", "% per year (+ s.e.)", f"{pct(s_net['alpha'])} ({pct(s_net['alpha_se'])})", f"{pct(s_brut['alpha'])} ({pct(s_brut['alpha_se'])})", "n/a", "n/a"),
        ("Beta vs S&P 500 - monthly", "coefficient (+ s.e.)", f"{f2(s_net['beta_m'])} ({f2(s_net['beta_m_se'])})", f"{f2(s_brut['beta_m'])} ({f2(s_brut['beta_m_se'])})", "n/a", "n/a"),
        ("Beta vs S&P 500 - daily", "coefficient (+ s.e.)", f"{f2(s_net['beta_j'])} ({f2(s_net['beta_j_se'])})", f"{f2(s_brut['beta_j'])} ({f2(s_brut['beta_j_se'])})", "n/a", "n/a"),
        ("Sharpe ratio", "annualised", f2(s_net["sharpe"]), f2(s_brut["sharpe"]), "n/a (excess return constant)", f2(s_m["sharpe"])),
        ("Information ratio vs T-bill + 4%", "annualised", f2(s_net["ir"]), f2(s_brut["ir"]), "n/a", f2(s_m["ir"])),
        ("Tracking error", "% per year", pct(s_net["te"]), pct(s_brut["te"]), "n/a", pct(s_m["te"])),
        ("Maximum drawdown", "%", pct(s_net["mdd"], 1), pct(s_brut["mdd"], 1), pct(s_b["mdd"], 1), pct(s_m["mdd"], 1)),
        ("Maximum one-month loss", "%", pct(s_net["pire_mois"], 1), pct(s_brut["pire_mois"], 1), pct(s_b["pire_mois"], 2), pct(s_m["pire_mois"], 1)),
        ("Maximum one-day loss", "%", pct(s_net["pire_jour"]), pct(s_brut["pire_jour"]), pct(s_b["pire_jour"], 3), pct(s_m["pire_jour"])),
        ("Positions held", "average / min / max", f"{j['n'].mean():.0f} / {j['n'].min()} / {j['n'].max()}", "same book", "n/a", "n/a"),
        ("Gross exposure", "average / maximum, % of capital", f"{pct(j['brut'].mean(), 0)} / {pct(j['brut'].max(), 0)}", "same book", "n/a", "n/a"),
        ("Net exposure", "average / min / max, % of capital", f"{pct(j['net'].mean(), 1)} / {pct(j['net'].min(), 1)} / {pct(j['net'].max(), 1)}", "same book", "n/a", "n/a"),
        ("One-way turnover", "% per rebalance and annualised", f"{pct(to_reb, 1)} / {pct(to_an_prog, 0)} (x12) ; {pct(to_an_tout, 0)} incl. drift trades", "same book", "n/a", "n/a"),
        ("Average holding period", "trading days", f"{hp:.0f} measured ; {hp_approx:.0f} approx. (gross / turnover)", "same book", "n/a", "n/a"),
        ("Average position size", "US$ million", f2(taille, 1), "same book", "n/a", "n/a"),
        ("Short book median market cap", "US$ million", f"{np.median(me_short):,.0f}", "same book", "n/a", "n/a"),
        ("Trading cost", "% of NAV per year", pct(cout_tr), "0", "n/a", "n/a"),
        ("Borrow cost", "% of NAV per year", pct(cout_emp), "0", "n/a", "n/a"),
        ("Information ratio, net of all costs", "annualised", f2(s_net["ir"]), "n/a", "n/a", "n/a"),
    ]
    if res_prudent is not None:
        jp = res_prudent["jour"]
        sp = stats_serie(jp["r_net"], jp)
        lignes.append(("Information ratio, net, flat borrow (50 bp large / 5% other)", "annualised", f2(sp["ir"]), "n/a", "n/a", "n/a"))
        lignes.append(("Borrow cost, flat borrow assumption", "% of NAV per year", pct(jp["emprunt"].sum() / (len(jp) / 252)), "n/a", "n/a", "n/a"))
    t = pd.DataFrame(lignes, columns=["Metric", "Units / basis", "Strategy (net of costs)",
                                      "Strategy (before costs)", "Benchmark (T-bill 3m + 4%)", "S&P 500 (SPY, context)"])
    return t


def _noms(res, prep, j_idx):
    noms = prep["noms"]
    out = []
    for j in j_idx:
        if j in noms.index and isinstance(noms.loc[j, "ticker"], str):
            out.append(f"{noms.loc[j, 'ticker']}")
        else:
            out.append(f"permno {int(prep['permnos'][j])}")
    return out


def figures(res: dict, prep: dict, dossier) -> list[str]:
    dossier.mkdir(parents=True, exist_ok=True)
    j = res["jour"]
    faits = []

    # 1. Rendement actif cumulé, S&P 500 en contexte
    fig, ax = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    vl_b = (1 + j["bench"]).cumprod()
    for col, coul, lab in [("r_brut", AQUA, "Before costs"), ("r_net", BLEU, "Net of costs")]:
        vl = (1 + j[col]).cumprod()
        ax[0].plot(j.index, 100 * (vl / vl_b - 1), color=coul, label=lab)
    ax[0].axhline(0, color=GRIS, lw=0.8)
    ax[0].set_ylabel("Cumulative active return, %")
    ax[0].set_title("Cumulative active return vs T-bill 3m + 4%")
    ax[0].legend(loc="upper left")
    for serie, coul, lab in [(j["r_net"], BLEU, "Strategy, net"), (j["bench"], GRIS, "Benchmark (T-bill + 4%)"),
                             (j["spx"], ORANGE, "S&P 500 (SPY), context")]:
        ax[1].plot(j.index, C.MANDAT.capital_initial * (1 + serie).cumprod() / 1e9, color=coul, label=lab)
    ax[1].set_ylabel("Value of US\\$1bn, US\\$ bn")
    ax[1].set_title("Growth of the endowment")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(dossier / "fig1_rendement_actif_cumule.png", dpi=150)
    plt.close(fig)
    faits.append("fig1_rendement_actif_cumule.png")

    # 2. Bêta glissant sur 252 séances
    ex = j["r_net"] - j["rf"]
    mx = j["spx"] - j["rf"]
    beta = ex.rolling(252).cov(mx) / mx.rolling(252).var()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(j.index, beta, color=BLEU)
    ax.axhline(0, color=GRIS, lw=0.8)
    ax.set_title("Rolling 252-day beta to the S&P 500 (daily returns, net)")
    ax.set_ylabel("Beta")
    fig.tight_layout()
    fig.savefig(dossier / "fig2_beta_glissant.png", dpi=150)
    plt.close(fig)
    faits.append("fig2_beta_glissant.png")

    # 3. Rendements par année civile
    an = j.groupby(j.index.year)[["r_brut", "r_net", "bench"]].apply(lambda d: (1 + d).prod() - 1)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(an))
    for k, (col, coul, lab) in enumerate([("r_brut", AQUA, "Before costs"), ("r_net", BLEU, "Net of costs"),
                                          ("bench", GRIS, "Benchmark")]):
        ax.bar(x + (k - 1) * 0.27, 100 * an[col], width=0.25, color=coul, label=lab)
    ax.set_xticks(x, [str(a) + (" (Jan-Aug)" if a == 2026 else "") for a in an.index])
    ax.axhline(0, color=GRIS, lw=0.8)
    ax.set_ylabel("%")
    ax.set_title("Calendar-year returns, before and after costs, vs benchmark")
    ax.legend(ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(dossier / "fig3_annees_civiles.png", dpi=150)
    plt.close(fig)
    faits.append("fig3_annees_civiles.png")

    # 4. Brut, net, nombre de lignes
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(j.index, 100 * j["brut"], color=BLEU, label="Gross")
    ax[0].plot(j.index, 100 * j["net"], color=ORANGE, label="Net")
    ax[0].axhline(200, color=GRIS, lw=0.8, ls="--")
    ax[0].axhline(50, color=GRIS, lw=0.8, ls=":")
    ax[0].axhline(-50, color=GRIS, lw=0.8, ls=":")
    ax[0].set_ylabel("% of capital")
    ax[0].set_title("Gross and net exposure (limits dashed)")
    ax[0].legend(loc="center right")
    ax[1].plot(j.index, j["n"], color=BLEU)
    ax[1].axhline(200, color=GRIS, lw=0.8, ls="--")
    ax[1].axhline(500, color=GRIS, lw=0.8, ls="--")
    ax[1].set_ylabel("Names held")
    ax[1].set_title("Position count (limits 200-500)")
    fig.tight_layout()
    fig.savefig(dossier / "fig4_expositions_lignes.png", dpi=150)
    plt.close(fig)
    faits.append("fig4_expositions_lignes.png")

    # 5. Dix plus gros et dix plus petits poids moyens
    pm = res["poids_moyen"]
    haut = np.argsort(-pm)[:10]
    bas = np.argsort(pm)[:10]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].barh(_noms(res, prep, haut)[::-1], 100 * pm[haut][::-1], color=BLEU)
    ax[0].set_title("Top 10 by average weight (long)")
    ax[1].barh(_noms(res, prep, bas)[::-1], 100 * pm[bas][::-1], color=ORANGE)
    ax[1].set_title("Bottom 10 by average weight (short)")
    for a in ax:
        a.set_xlabel("Average weight, % of NAV")
    fig.tight_layout()
    fig.savefig(dossier / "fig5_poids_moyens.png", dpi=150)
    plt.close(fig)
    faits.append("fig5_poids_moyens.png")

    # 6. Contributeurs au résultat
    c = res["contrib"]
    haut = np.argsort(-c)[:10]
    bas = np.argsort(c)[:10]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].barh(_noms(res, prep, haut)[::-1], c[haut][::-1] / 1e6, color=AQUA)
    ax[0].set_title("10 largest positive contributors")
    ax[1].barh(_noms(res, prep, bas)[::-1], c[bas][::-1] / 1e6, color=ORANGE)
    ax[1].set_title("10 largest negative contributors")
    for a in ax:
        a.set_xlabel("P&L before costs, US\\$ million")
    fig.tight_layout()
    fig.savefig(dossier / "fig6_contributeurs.png", dpi=150)
    plt.close(fig)
    faits.append("fig6_contributeurs.png")

    # 7. Livre short : capitalisation et volume
    me = np.concatenate([np.array(f["me_short"]) for f in res["formations"]])
    adv = np.concatenate([np.array(f["adv_short"]) for f in res["formations"]])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    bins = np.logspace(np.log10(300), np.log10(max(me.max(), 1e3)), 40)
    ax[0].hist(me, bins=bins, color=ORANGE, edgecolor=FOND, linewidth=0.5)
    ax[0].axvline(500, color=ENCRE, lw=1.2, ls="--")
    ax[0].text(0.98, 0.95, f"dashed: US\\$500m floor\nsmallest short at formation: {me.min():,.0f}m",
               transform=ax[0].transAxes, ha="right", va="top", fontsize=8, color=ENCRE2)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Market cap at formation, US\\$ million (log)")
    ax[0].set_title("Short book: market capitalisation")
    ax[1].hist(adv / 1e6, bins=np.logspace(np.log10(max(adv.min() / 1e6, 0.1)), np.log10(adv.max() / 1e6), 40),
               color=ORANGE, edgecolor=FOND, linewidth=0.5)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Average daily dollar volume, US\\$ million (log)")
    ax[1].set_title("Short book: dollar volume")
    fig.tight_layout()
    fig.savefig(dossier / "fig7_livre_short.png", dpi=150)
    plt.close(fig)
    faits.append("fig7_livre_short.png")

    # 8. Taille des lignes en jours de volume moyen
    jl = np.concatenate([np.array(f["jours_adv_long"]) for f in res["formations"]])
    js = np.concatenate([np.array(f["jours_adv_short"]) for f in res["formations"]])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    hi = max(np.nanmax(jl), np.nanmax(js)) * 1.02
    for a, d, coul, lab in [(ax[0], jl, BLEU, "Long leg"), (ax[1], js, ORANGE, "Short leg")]:
        a.hist(d[~np.isnan(d)], bins=np.linspace(0, hi, 40), color=coul, edgecolor=FOND, linewidth=0.5)
        a.set_title(f"{lab}: median {np.nanmedian(d):.3f} days, max {np.nanmax(d):.3f}")
        a.set_xlabel("Position size at formation, days of ADV")
    fig.tight_layout()
    fig.savefig(dossier / "fig8_taille_jours_adv.png", dpi=150)
    plt.close(fig)
    faits.append("fig8_taille_jours_adv.png")
    return faits


def en_markdown(t: pd.DataFrame) -> str:
    lignes = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    for _, r in t.iterrows():
        lignes.append("| " + " | ".join(str(x) for x in r.values) + " |")
    return "\n".join(lignes) + "\n"


def ecrire(res: dict, prep: dict, res_prudent: dict | None = None) -> pd.DataFrame:
    """Écrit tableau, figures, positions et séries dans sorties/<nom>/."""
    d = C.SORTIES / res["nom"]
    d.mkdir(parents=True, exist_ok=True)
    t = tableau(res, res_prudent)
    t.to_csv(d / "tableau_9_1.csv", index=False)
    (d / "tableau_9_1.md").write_text(en_markdown(t), encoding="utf-8")
    figures(res, prep, d)
    pos = res["positions"].copy()
    noms = prep["noms"].copy()
    noms.index = prep["permnos"][noms.index]
    pos["ticker"] = pos["permno"].map(noms["ticker"])
    pos.to_csv(d / "positions.csv", index=False, date_format="%Y-%m-%d")
    res["jour"].to_csv(d / "serie_quotidienne.csv", date_format="%Y-%m-%d", float_format="%.8g")
    res["rebal"].to_csv(d / "rebalancements.csv", index=False, date_format="%Y-%m-%d", float_format="%.6g")
    (d / "parametres.json").write_text(json.dumps(res["params"], indent=1), encoding="utf-8")
    return t
