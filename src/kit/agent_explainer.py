"""Explainer de f-271-SB (sujet, section 5.1, point 6) : ce qui a fait bouger le book, mois par mois, après coup.

    PYTHONPATH=src uv run python -m kit.agent_explainer calculer   # sélection des mois et dossiers, sans modèle
    PYTHONPATH=src uv run python -m kit.agent_explainer appeler    # un appel au modèle par mois retenu (cache)
    PYTHONPATH=src uv run python -m kit.agent_explainer rendre     # comptes rendus markdown, journal

Post-hoc, not used in any decision. Rien dans la chaîne n'appelle ce module et le book ne change pas. La règle de
déclenchement (sorties/agent_explainer/REGLE.md) a été poussée avant tout calcul : les 6 meilleurs et les 6 pires
mois du test en rendement net, plus les 4 mois de plus fort mouvement d'un secteur entre deux cibles (5 points au
moins). Pour chaque mois retenu, le code calcule les contributions par nom et par secteur, la rotation et ses
moteurs, et les changements d'exposition ; l'agent en tire 5 à 8 lignes en anglais, style lettre aux investisseurs.

Moteurs de la rotation : la prévision est une moyenne de Ridge linéaires (kit.ridge_moyenne), donc chaque prévision
se décompose exactement en contributions de ses 147 caractéristiques (contrôlé contre le signal de la chaîne). Pour
les titres échangés à la formation, Σ Δpoids × Δcontribution de la caractéristique k dit combien le mouvement de k
d'un mois à l'autre pousse dans le sens des ordres ; la part due au réapprentissage annuel du modèle est à part.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import agent_desk as AD
from . import config as C
from . import facteurs_f132 as FF
from . import modele as M
from . import plafond_f271 as PL
from . import positions as PO
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "agent_explainer"
CACHE = SORTIE / "cache" / "reponses.jsonl"
BUDGET_USD = 10.0
N_EXTREMES = 6                     # meilleurs et pires mois
N_EXPOSITION = 4                   # mois de plus fort mouvement sectoriel, hors extrêmes
SEUIL_SECTEUR = 0.05               # 5 points de VL
# Réponses Carbon Arc déjà téléchargées (T127, hors git) : lues sur place, jamais modifiées. Les nouvelles réponses de
# l'Explainer vont dans sorties/agent_explainer/carbon_arc/.
CARBON_ARC = Path(os.environ.get("AGENT_EXPLAINER_CARBON_ARC", C.SORTIES / "carbon_arc_explication" / "donnees"))
CARBON_ARC_NOUVEAUX = SORTIE / "carbon_arc"
STYLES_EN = ("Size", "Value", "Momentum", "Low volatility")
SECTEURS = PL.NOMS_GICS
ETIQUETTE = "Post-hoc account, written after the fact from realised returns; not used in any decision."
RAISONS_EN = {"best month": f"one of the {N_EXTREMES} best months of the 68-month test period",
              "worst month": f"one of the {N_EXTREMES} worst months of the 68-month test period",
              "largest sector swing": f"one of the {N_EXPOSITION} largest month-on-month swings in a sector's net "
                                      "exposure (at least 5 points of NAV)"}

# Descriptions courtes des caractéristiques JKP qui reviennent le plus ; les autres gardent leur nom.
CARACS_EN = {
    "ret_1_0": "1-month return (short-term reversal)", "ret_3_1": "3-1 month momentum", "ret_6_1": "6-1 month momentum",
    "ret_9_1": "9-1 month momentum", "ret_12_1": "12-1 month momentum", "ret_12_7": "12-7 month momentum",
    "ret_60_12": "long-term reversal", "resff3_12_1": "residual momentum 12-1", "resff3_6_1": "residual momentum 6-1",
    "seas_1_1an": "same-month seasonality", "seas_2_5an": "seasonality years 2-5", "prc_highprc_252d": "price to 52-week high",
    "be_me": "book to market", "at_me": "assets to market", "sale_me": "sales to price", "ni_me": "earnings yield",
    "ocf_me": "cash-flow yield", "fcf_me": "free-cash-flow yield", "div12m_me": "dividend yield", "ebitda_mev": "EBITDA to EV",
    "bev_mev": "book to EV", "debt_me": "debt to market", "netdebt_me": "net debt to market", "eqpo_me": "equity payout yield",
    "eqnpo_me": "net payout yield", "intrinsic_value": "intrinsic value to price", "rd_me": "R&D to market",
    "market_equity": "size (market cap)", "dolvol_126d": "dollar volume", "ami_126d": "Amihud illiquidity", "prc": "share price",
    "turnover_126d": "share turnover", "zero_trades_21d": "zero-trade days (1m)", "zero_trades_126d": "zero-trade days (6m)",
    "zero_trades_252d": "zero-trade days (12m)", "beta_60m": "market beta (60m)", "betabab_1260d": "frazzini-pedersen beta",
    "beta_dimson_21d": "Dimson beta (1m)", "betadown_252d": "downside beta", "rvol_21d": "realised volatility (1m)",
    "ivol_capm_21d": "idiosyncratic volatility (1m)", "ivol_capm_252d": "idiosyncratic volatility (12m)",
    "ivol_ff3_21d": "FF3 idiosyncratic volatility", "ivol_hxz4_21d": "HXZ idiosyncratic volatility",
    "rmax1_21d": "max daily return (1m)", "rmax5_21d": "top-5 daily returns (1m)", "rmax5_rvol_21d": "top-5 returns / vol",
    "rskew_21d": "return skewness (1m)", "iskew_capm_21d": "idiosyncratic skewness", "coskew_21d": "coskewness",
    "bidaskhl_21d": "high-low bid-ask spread", "gp_at": "gross profits to assets", "op_at": "operating profits to assets",
    "ope_be": "operating profits to book", "ni_be": "return on equity", "niq_be": "quarterly ROE", "niq_at": "quarterly ROA",
    "ocf_at": "operating cash flow to assets", "cop_at": "cash-based operating profitability", "qmj": "quality minus junk",
    "qmj_prof": "QMJ profitability", "qmj_growth": "QMJ growth", "qmj_safety": "QMJ safety", "f_score": "Piotroski F-score",
    "o_score": "Ohlson O-score", "z_score": "Altman Z-score", "niq_su": "earnings surprise", "saleq_su": "revenue surprise",
    "at_gr1": "asset growth", "sale_gr1": "sales growth", "sale_gr3": "3-year sales growth", "inv_gr1": "inventory growth",
    "capx_gr1": "capex growth", "emp_gr1": "employee growth", "noa_gr1a": "net operating asset growth",
    "oaccruals_at": "operating accruals", "taccruals_at": "total accruals", "chcsho_12m": "net share issuance (12m)",
    "netis_at": "net external financing", "eqnetis_at": "net equity issuance", "age": "firm age",
    "earnings_variability": "earnings variability", "corr_1260d": "market correlation (5y)", "kz_index": "Kaplan-Zingales index",
    "mispricing_mgmt": "mispricing (management)", "mispricing_perf": "mispricing (performance)", "tangibility": "asset tangibility",
    "eq_dur": "equity duration", "dolvol_var_126d": "dollar-volume variability", "turnover_var_126d": "turnover variability",
    "saleq_gr1": "quarterly sales growth", "cop_atl1": "cash-based operating profits to lagged assets",
    "dsale_drec": "sales growth minus receivables growth", "ni_inc8q": "consecutive quarters of earnings increases",
}


# --- 1. Rejeu, mois, contributions ------------------------------------------------------------------------------------

def mensuel(jour: pd.DataFrame) -> pd.DataFrame:
    """Rendement net du fonds, référence et coûts par mois civil."""
    j = jour.copy()
    j["mois"] = j.index.to_period("M")
    g = j.groupby("mois")
    return pd.DataFrame({"r_net": g["r_net"].apply(lambda r: float(np.prod(1 + r) - 1)),
                         "bench": g["bench"].apply(lambda r: float(np.prod(1 + r) - 1)),
                         "cout_trading": g["cout_trading"].sum(), "emprunt": g["emprunt"].sum(),
                         "nav_fin": g["nav"].last()})


def cibles_par_mois(releves: list[dict]) -> dict[pd.Period, dict]:
    """La cible de chaque formation (la dernière en cas de repli), rangée par mois civil."""
    par_seance = {}
    for r in releves:
        par_seance[int(r["ctx"]["seance"])] = r
    return {pd.Timestamp(r["ctx"]["date"]).to_period("M"): r for _, r in sorted(par_seance.items())}


def selection(mois: pd.DataFrame, cibles: dict) -> pd.DataFrame:
    """La règle de REGLE.md : 6 meilleurs, 6 pires, puis 4 plus forts mouvements sectoriels d'au moins 5 points."""
    t = mois.copy()
    t["rang_rendement"] = t["r_net"].rank(ascending=False, method="first").astype(int)
    periodes = sorted(cibles)
    mouvement, secteur = {}, {}
    for a, b in zip(periodes[:-1], periodes[1:]):
        sa = FF.nets_secteurs(cibles[a]["cible"], cibles[a]["ctx"]["secteur"])
        sb = FF.nets_secteurs(cibles[b]["cible"], cibles[b]["ctx"]["secteur"])
        ecarts = {g: sb.get(g, 0.0) - sa.get(g, 0.0) for g in set(sa) | set(sb)}
        g = max(ecarts, key=lambda k: (abs(ecarts[k]), -k))
        mouvement[b], secteur[b] = ecarts[g], SECTEURS.get(int(g), str(g))
    t["plus_grand_mouvement_secteur"] = pd.Series(mouvement)
    t["secteur_du_mouvement"] = pd.Series(secteur)
    n = len(t)
    t["raison"] = ""
    t.loc[t["rang_rendement"] <= N_EXTREMES, "raison"] = "best month"
    t.loc[t["rang_rendement"] > n - N_EXTREMES, "raison"] = "worst month"
    cand = t[(t["raison"] == "") & (t["plus_grand_mouvement_secteur"].abs() >= SEUIL_SECTEUR)]
    cand = cand.assign(_a=cand["plus_grand_mouvement_secteur"].abs()).sort_values(["_a"], ascending=False, kind="stable")
    t.loc[cand.index[:N_EXPOSITION], "raison"] = "largest sector swing"
    t["retenu"] = t["raison"] != ""
    return t


def contributions(lignes: list, dates: pd.DatetimeIndex, permnos: np.ndarray, mois: pd.Period) -> pd.DataFrame:
    """Somme des poids × rendements quotidiens par titre sur le mois (fraction de la VL), poids moyen, jours tenus."""
    parts = []
    for t, idx, w, r in lignes:
        if dates[t].to_period("M") == mois:
            parts.append(pd.DataFrame({"j": idx, "contrib": w * r, "poids": w}))
    if not parts:
        return pd.DataFrame(columns=["j", "permno", "contrib", "poids_moyen", "jours"])
    x = pd.concat(parts)
    g = x.groupby("j").agg(contrib=("contrib", "sum"), poids_moyen=("poids", "mean"), jours=("poids", "size"))
    g = g.reset_index()
    g["permno"] = permnos[g["j"].to_numpy()]
    return g


# --- 2. Décomposition de la prévision par caractéristique -------------------------------------------------------------

class Decomposeur:
    """Contributions de chaque caractéristique à la prévision Ridge moyennée de f-132 (celle que lit f-271)."""

    def __init__(self, fin_cibles: str = "2026-08"):
        self.cles, self.Z, self.mc, self.S = RM.contexte(fin_cibles)
        self.eom = pd.to_datetime(self.cles["eom"]).dt.normalize().to_numpy()
        self.noms = list(M.rangs_mensuels()[2])
        self._mods: dict[int, list] = {}

    def modeles(self, annee: int) -> list[dict]:
        """Les modèles de l'année cible (années a-2 à a, comme ridge_moyenne.previsions)."""
        if annee not in self._mods:
            self._mods[annee] = [RM.apprendre(self.S, a) for a in range(max(2017, annee - 2), annee + 1)]
        return self._mods[annee]

    def contributions(self, eom: pd.Timestamp, annee: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        """(permnos, matrice titres × caractéristiques, constante) pour la coupe eom, modèles de `annee`."""
        lignes = np.flatnonzero(self.eom == np.datetime64(pd.Timestamp(eom).normalize()))
        annee = annee if annee is not None else (pd.Timestamp(eom) + pd.offsets.MonthEnd(1)).year
        mods = self.modeles(annee)
        Zl = self.Z[lignes].astype(np.float64)
        P = np.mean([((Zl - m_["mu"]) / m_["sd"]) * m_["b"] for m_ in mods], axis=0)
        return self.cles["permno"].to_numpy()[lignes], P, float(np.mean([m_["ym"] for m_ in mods]))


def eom_de(date: pd.Timestamp) -> pd.Timestamp:
    """Fin du mois dont les prévisions servent à la formation de `date` (backtest.preparer)."""
    return (pd.Timestamp(date) - pd.offsets.MonthEnd(1)).normalize()


def aligner(permnos_ctx: np.ndarray, perm: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Matrice des contributions alignée sur l'index des titres de la chaîne (NaN pour un titre sans prévision)."""
    out = np.full((len(permnos_ctx), P.shape[1]), np.nan)
    pos = pd.Series(np.arange(len(permnos_ctx)), index=permnos_ctx)
    j = pos.reindex(perm).to_numpy()
    ok = ~np.isnan(j)
    out[j[ok].astype(int)] = P[ok]
    return out


def moteurs_rotation(dec: Decomposeur, r: dict, r_prec: dict, permnos: np.ndarray) -> dict:
    """Part de chaque caractéristique dans le mouvement des prévisions qui va dans le sens des ordres."""
    d, dp = pd.Timestamp(r["ctx"]["date"]), pd.Timestamp(r_prec["ctx"]["date"])
    e, ep = eom_de(d), eom_de(dp)
    a, ap = (e + pd.offsets.MonthEnd(1)).year, (ep + pd.offsets.MonthEnd(1)).year
    perm, P, k0 = dec.contributions(e, a)
    Pf = aligner(permnos, perm, P)
    # contrôle : la décomposition redonne la prévision de la chaîne
    s = r["ctx"]["signal"]
    ok = ~np.isnan(s) & ~np.isnan(Pf).any(axis=1)
    ecart = float(np.abs(Pf[ok].sum(axis=1) + k0 - s[ok]).max()) if ok.any() else np.nan
    if not ecart <= 1e-9:
        raise AssertionError(f"{d:%Y-%m-%d} : décomposition à {ecart:.2e} de la prévision de la chaîne")
    perm_p, Pp, _ = dec.contributions(ep, ap)
    Pp_ = aligner(permnos, perm_p, Pp)                          # mois précédent, ses modèles
    perm_x, Px, _ = dec.contributions(e, ap)
    Px_ = aligner(permnos, perm_x, Px)                          # ce mois-ci, modèles du mois précédent
    dw = r["cible"] - r["w_actuel"]
    deux = ~np.isnan(Pf).any(axis=1) & ~np.isnan(Pp_).any(axis=1) & (np.abs(dw) > 1e-9)
    mouvement = (Px_[deux] - Pp_[deux])                          # les caractéristiques ont bougé
    refit = (Pf[deux] - Px_[deux])                              # le modèle a été réappris (janvier)
    par_k = 1e4 * (dw[deux][:, None] * mouvement).sum(axis=0)
    total_refit = float(1e4 * np.sum(dw[deux] * refit.sum(axis=1)))
    positif = par_k[par_k > 0].sum()
    ordre = np.argsort(-par_k)[:5]
    return {"names_traded_with_two_forecasts": int(deux.sum()),
            "aligned_forecast_change_from_characteristics": float(par_k.sum()),
            "aligned_forecast_change_from_model_refit": total_refit,
            "top_drivers": [{"characteristic": dec.noms[k], "meaning": CARACS_EN.get(dec.noms[k], dec.noms[k]),
                             "share_of_positive_push_pct": round(100 * par_k[k] / positif, 1) if positif > 0 else None}
                            for k in ordre if par_k[k] > 0],
            "controle_decomposition": ecart}


# --- 3. Dossier d'un mois ---------------------------------------------------------------------------------------------

_IDS: dict[pd.Timestamp, pd.DataFrame] = {}


def noms(dates_formation, permnos_ids) -> pd.DataFrame:
    """Ticker et raison sociale connus à la fin du mois précédant la formation (positions.identifiants)."""
    morceaux = []
    for d in pd.to_datetime(pd.Series(list(dates_formation))).unique():
        d = pd.Timestamp(d)
        if d not in _IDS:
            _IDS[d] = PO.identifiants(pd.Series([d]))[["date", "permno", "ticker", "company_name"]]
        morceaux.append(_IDS[d])
    ids = pd.concat(morceaux)
    return ids[ids["permno"].isin(list(permnos_ids))]


def dossier_mois(mois: pd.Period, ligne: pd.Series, res: dict, livre: dict, lignes: list, cibles: dict,
                 dec: Decomposeur, extraits: dict | None = None) -> dict:
    """Ce que le code calcule pour un mois retenu, et la part que voit l'agent."""
    r = cibles[mois]
    ctx = r["ctx"]
    permnos = livre["permnos"]
    sect = ctx["secteur"]
    c = contributions(lignes, livre["dates"], permnos, mois)
    j = c["j"].to_numpy()
    c["secteur"] = [SECTEURS.get(int(g), str(g)) for g in sect[j]]
    c["jambe"] = np.where(c["poids_moyen"] > 0, "long", "short")
    ids = noms([ctx["date"]], c["permno"]).drop_duplicates("permno").set_index("permno")
    c["ticker"] = c["permno"].map(ids["ticker"]).fillna(c["permno"].astype(str))
    c["nom"] = c["permno"].map(ids["company_name"]).fillna("")
    bp = lambda x: round(1e4 * float(x), 1)
    def nom(x):
        return {"ticker": x["ticker"], "company": str(x["nom"]).title(), "side": x["jambe"], "sector": x["secteur"],
                "avg_weight_pct": round(100 * abs(x["poids_moyen"]), 2), "contribution_bp": bp(x["contrib"])}
    haut = [nom(x) for _, x in c.sort_values("contrib", ascending=False).head(5).iterrows()]
    bas = [nom(x) for _, x in c.sort_values("contrib").head(5).iterrows()]
    sec = (c.groupby(["secteur", "jambe"])["contrib"].sum().unstack(fill_value=0.0)
           .reindex(columns=["long", "short"], fill_value=0.0))
    sec["total"] = sec.sum(axis=1)
    sec = sec.reindex(sec["total"].abs().sort_values(ascending=False).index)
    secteurs = [{"sector": s, "long_bp": bp(v["long"]), "short_bp": bp(v["short"]), "total_bp": bp(v["total"])}
                for s, v in sec.head(6).iterrows()]
    jambes = c.groupby("jambe")["contrib"].sum()
    # rotation du mois, entrées et sorties à la formation
    jour = res["jour"]
    r_brut = float(np.prod(1 + jour.loc[jour.index.to_period("M") == mois, "r_brut"]) - 1)
    rb = res["rebal"]
    rb = rb[pd.to_datetime(rb["date"]).dt.to_period("M") == mois]
    periodes = sorted(cibles)
    i = periodes.index(mois)
    r_prec = cibles[periodes[i - 1]] if i > 0 else None
    w0, w1 = r["w_actuel"], r["cible"]
    entrees = np.flatnonzero((w0 == 0) & (w1 != 0))
    sorties = np.flatnonzero((w0 != 0) & (w1 == 0))
    retournes = np.flatnonzero((w0 != 0) & (w1 != 0) & (np.sign(w0) != np.sign(w1)))
    tout = noms([ctx["date"]], permnos[np.concatenate([entrees, sorties])]).drop_duplicates("permno").set_index("permno")
    def ligne_ordre(jx, w):
        p = permnos[jx]
        return {"ticker": tout["ticker"].get(p, str(p)), "sector": SECTEURS.get(int(sect[jx]), ""),
                "side": "long" if w > 0 else "short", "weight_pct": round(100 * abs(w), 2)}
    grosses_entrees = [ligne_ordre(jx, w1[jx]) for jx in entrees[np.argsort(-np.abs(w1[entrees]))][:5]]
    grosses_sorties = [ligne_ordre(jx, w0[jx]) for jx in sorties[np.argsort(-np.abs(w0[sorties]))][:5]]
    moteurs = moteurs_rotation(dec, r, r_prec, permnos) if r_prec is not None else None
    # expositions : secteurs de la cible contre la cible précédente, bêta et styles du livre dérivé contre la cible
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    st0, st1 = np.nan_to_num(ctx["styles"]).T @ w0, np.nan_to_num(ctx["styles"]).T @ w1
    n1 = FF.nets_secteurs(w1, sect)
    n0 = FF.nets_secteurs(r_prec["cible"], r_prec["ctx"]["secteur"]) if r_prec is not None else {}
    ch = sorted(({"sector": SECTEURS.get(int(g), str(g)), "previous_target_pct": round(100 * n0.get(g, 0.0), 1),
                  "new_target_pct": round(100 * n1.get(g, 0.0), 1),
                  "change_pts": round(100 * (n1.get(g, 0.0) - n0.get(g, 0.0)), 1)} for g in set(n0) | set(n1)),
                key=lambda x: -abs(x["change_pts"]))[:4]
    agent = {
        "label": ETIQUETTE,
        "month": str(mois), "why_this_month_was_selected": RAISONS_EN[ligne["raison"]],
        "fund": {"net_return_pct": round(100 * ligne["r_net"], 2), "benchmark_tbill_plus_4_pct": round(100 * ligne["bench"], 2),
                 "excess_over_benchmark_pct": round(100 * (ligne["r_net"] - ligne["bench"]), 2),
                 "rank_among_68_test_months": int(ligne["rang_rendement"]),
                 "trading_cost_bp": bp(ligne["cout_trading"]), "borrow_cost_bp": bp(ligne["emprunt"]),
                 "nav_end_usd_bn": round(float(ligne["nav_fin"]) / 1e9, 3)},
        "pnl_before_costs_bp_of_nav": {"long_book": bp(jambes.get("long", 0.0)), "short_book": bp(jambes.get("short", 0.0)),
                                       "interest_on_cash_and_compounding": bp(r_brut - float(c["contrib"].sum()))},
        "top_contributors": haut, "top_detractors": bas, "sectors": secteurs,
        "turnover": {"turnover_this_month_pct": round(100 * float(rb["rotation"].sum()), 1), "trading_days": int(len(rb)),
                     "names_entering": int(len(entrees)), "names_exiting": int(len(sorties)),
                     "names_switching_side": int(len(retournes)), "largest_entries": grosses_entrees,
                     "largest_exits": grosses_sorties,
                     "forecast_drivers_of_the_trades": None if moteurs is None else
                     {k: v for k, v in moteurs.items() if k != "controle_decomposition"}},
        "exposures": {"sector_net_changes_vs_previous_target": ch,
                      "ex_ante_beta_drifted_book_before_rebalance": round(float(w0 @ b), 3),
                      "ex_ante_beta_new_target": round(float(w1 @ b), 3),
                      "styles_drifted_book_before_rebalance": {s: round(float(v), 3) for s, v in zip(STYLES_EN, st0)},
                      "styles_new_target": {s: round(float(v), 3) for s, v in zip(STYLES_EN, st1)}},
    }
    if extraits:
        agent["carbon_arc_excerpts"] = extraits
    code = {"mois": str(mois), "raison": ligne["raison"], "date_formation": pd.Timestamp(ctx["date"]).strftime("%Y-%m-%d"),
            "controle_decomposition": None if moteurs is None else moteurs["controle_decomposition"],
            "somme_contributions": float(c["contrib"].sum()), "r_brut_mois": r_brut}
    return {"code": code, "agent": agent}


# --- 4. Carbon Arc : extraits déjà téléchargés --------------------------------------------------------------------------

def extraits_carbon_arc(tickers: list[str], annee: int, longueur: int = 2200) -> dict[str, dict]:
    """Réponse Carbon Arc gardée pour chaque ticker : d'abord celles de l'Explainer, puis celles de T127 (l'année du
    mois en priorité) ; la réponse brute, sans l'en-tête, coupée à `longueur` caractères."""
    out = {}
    for tk in tickers:
        fichiers = []
        for dossier in (CARBON_ARC_NOUVEAUX, CARBON_ARC / "mcp"):
            trouves = sorted(dossier.glob(f"*_{tk}_text_to_insight.md")) + sorted(dossier.glob(f"*_{tk}_*_text_to_insight.md"))
            fichiers += sorted(trouves, key=lambda f: str(annee) not in f.name)
        if not fichiers:
            continue
        texte = fichiers[0].read_text(encoding="utf-8")
        corps = texte.split("## Réponse brute", 1)[-1].strip()
        out[tk] = {"source": f"Carbon Arc text_to_insight answer, file {fichiers[0].name} (dated documents cited inside)",
                   "excerpt": corps[:longueur]}
    return out


# --- 5. Calcul, appels, rendu -----------------------------------------------------------------------------------------

def calculer(nouveaux_extraits: dict | None = None) -> list[dict]:
    SORTIE.mkdir(parents=True, exist_ok=True)
    lignes: list = []
    res, livre, releves = AD.rejouer_gel("test", lignes=lignes)
    mois = mensuel(res["jour"])
    cibles = cibles_par_mois(releves)
    t = selection(mois, cibles)
    t.to_csv(SORTIE / "selection.csv", index_label="mois")
    dec = Decomposeur("2026-08")
    retenus = t[t["retenu"]]
    pires = t[t["raison"] == "worst month"].sort_values("r_net").head(3).index
    out = []
    for m_, ligne in retenus.iterrows():
        d = dossier_mois(m_, ligne, res, livre, lignes, cibles, dec)
        if m_ in pires:                       # les 3 plus grosses pertes des 3 pires mois : ce qui explique la perte
            tk = [x["ticker"] for x in d["agent"]["top_detractors"][:3]]
            ex = extraits_carbon_arc(tk, m_.year)
            ex.update({k: v for k, v in (nouveaux_extraits or {}).items() if k in tk})
            d["agent"]["carbon_arc_excerpts"] = ex
            d["code"]["carbon_arc_cherches"] = tk
        out.append(d)
        print(f"{m_} {ligne['raison']:<22} net {100 * ligne['r_net']:+.2f} % ; contributions "
              f"{1e4 * d['code']['somme_contributions']:+.1f} pb contre r_brut {1e4 * d['code']['r_brut_mois']:+.1f} pb ; "
              f"décomposition {d['code']['controle_decomposition']}", flush=True)
    with (SORTIE / "dossiers.jsonl").open("w", encoding="utf-8") as h:
        for d in out:
            h.write(json.dumps(d, ensure_ascii=False) + "\n")
    return out


def lire_dossiers() -> list[dict]:
    return [json.loads(l) for l in (SORTIE / "dossiers.jsonl").read_text(encoding="utf-8").splitlines() if l]


CONSIGNES = """You write the monthly paragraph of a quarterly investor letter for a market-neutral US equity fund \
(long about 136 names, short about 135, roughly 190% gross, beta held near zero, every GICS sector capped at ±10% of \
NAV, rebalanced monthly in three tranches; the stock forecasts come from a ridge regression on 147 firm \
characteristics). This is a post-hoc account written after the month ended, from realised returns; it is not used in \
any decision.

You receive a dossier computed by code: the fund's net return and benchmark (3-month T-bill plus 4% a year), P&L by \
long and short book, top contributors and detractors, sector P&L, turnover with the names entering and leaving, the \
model characteristics whose month-on-month movement pushed in the direction of the trades, and how sector, beta and \
style exposures changed. Some months also carry dated Carbon Arc excerpts (company filings, earnings calls, news) \
about the largest contributors.

Write in English, one paragraph of 5 to 7 sentences and 100 to 130 words (5 to 8 printed lines), in the measured tone \
of an investor letter: what moved the book and why. Cover the result against the benchmark, which positions or sectors drove it, what drove the turnover \
and which exposures changed. You may name companies.

Rules:
- Use only facts and numbers from the dossier, with its rounding; you may add or subtract two numbers it contains. \
Do not compute other numbers.
- Do not add any outside knowledge about these companies or the market. The only company-specific narrative you may \
use comes from the Carbon Arc excerpts; attribute it ("according to Carbon Arc's filing and call archive") and keep \
to what they say.
- Contributions are in basis points of NAV before costs; a short position that rose contributes negatively.
- Describe forecast drivers as characteristics of the model, not as reasons the stocks moved, and name them by \
their plain-English meaning from the dossier, never by their code.
- Pick the few facts that matter most; do not list every number in the dossier.
- A company belongs to the sector the dossier gives for it; never put a company under another sector's total.
- No headings, no bullet points, no hype, no forward-looking promises.

Return JSON with: headline (at most 12 words), account (the paragraph, 100 to 130 words)."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["headline", "account"],
          "properties": {"headline": {"type": "string"}, "account": {"type": "string"}}}


def message(d: dict) -> str:
    return "Dossier for this month (JSON):\n" + json.dumps(d["agent"], ensure_ascii=False, indent=1)


def appeler() -> list[dict]:
    ds = lire_dossiers()
    taches = [{"consignes": CONSIGNES, "message": message(d), "schema": SCHEMA, "cache": CACHE, "budget_usd": BUDGET_USD,
               "meta": {"agent": "explainer", "date_formation": d["code"]["date_formation"], "mois": d["code"]["mois"],
                        "post_hoc": True}} for d in ds]
    out = AD.appeler_lot(taches)
    for e in out:
        print(e.get("mois"), e.get("erreur") or (e["reponse"]["headline"]), flush=True)
    print(f"dépense totale du cache : {AD.depense(CACHE):.2f} $ (équivalent API)")
    return out


def rendre() -> pd.DataFrame:
    cache = AD.lire_cache(CACHE)
    (SORTIE / "mois").mkdir(parents=True, exist_ok=True)
    lignes = []
    for d in lire_dossiers():
        a, c = d["agent"], d["code"]
        cle = AD.empreinte({"modele": AD.MODELE, "effort": AD.EFFORT, "consignes": CONSIGNES, "message": message(d),
                            "schema": SCHEMA})
        e = cache.get(cle)
        rep = e["reponse"] if e else {}
        texte = rep.get("account", "")
        rates = AD.chiffres_non_verifies(texte, a) if texte else []
        f = a["fund"]
        md = [f"# {c['mois']} : {rep.get('headline', '(no account yet)')}", "",
              f"*{ETIQUETTE}*", "",
              f"Selected as: {a['why_this_month_was_selected']}. Net return {f['net_return_pct']:+.2f}% against "
              f"{f['benchmark_tbill_plus_4_pct']:+.2f}% for the benchmark (rank {f['rank_among_68_test_months']} of 68).", "",
              texte, "",
              f"Model: {AD.MODELE} (training data cutoff {AD.COUPURE_ENTRAINEMENT}, released {AD.SORTIE_MODELE}); "
              f"route {e.get('route') if e else '-'}; cache key `{cle[:16]}`; dossier in `dossiers.jsonl`.",
              "" if not rates else f"Numbers not found in the dossier: {', '.join(rates)}"]
        (SORTIE / "mois" / f"{c['mois']}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        lignes.append({"mois": c["mois"], "raison": c["raison"], "date_formation": c["date_formation"],
                       "r_net_pct": f["net_return_pct"], "reference_pct": f["benchmark_tbill_plus_4_pct"],
                       "rang": f["rank_among_68_test_months"],
                       "long_bp": a["pnl_before_costs_bp_of_nav"]["long_book"],
                       "short_bp": a["pnl_before_costs_bp_of_nav"]["short_book"],
                       "rotation_pct": a["turnover"]["turnover_this_month_pct"],
                       "premier_moteur": (a["turnover"]["forecast_drivers_of_the_trades"] or {}).get("top_drivers", [{}])[0].get("characteristic", "") if a["turnover"]["forecast_drivers_of_the_trades"] else "",
                       "carbon_arc": ",".join(sorted((a.get("carbon_arc_excerpts") or {}).keys())),
                       "titre": rep.get("headline", ""), "compte_rendu": texte,
                       "lignes_mots": len(texte.split()), "chiffres_non_verifies": " ".join(rates),
                       "route": (e or {}).get("route"), "cout_usd": (e or {}).get("cout_usd"),
                       "cle_cache": cle if e else ""})
    t = pd.DataFrame(lignes)
    t.to_csv(SORTIE / "journal.csv", index=False)
    resume(t)
    (SORTIE / "exemples.md").write_text(exemples(t), encoding="utf-8")
    (SORTIE / "consignes.txt").write_text(CONSIGNES + "\n", encoding="utf-8")
    with (SORTIE / "prompts.jsonl").open("w", encoding="utf-8") as h:
        for x in t["cle_cache"]:
            if x:
                e = cache[x]
                h.write(json.dumps({"mois": e.get("mois"), "date_formation": e.get("date_formation"), "cle": x,
                                    "date_appel": e.get("date_appel"), "route": e.get("route"), "modele": e.get("modele"),
                                    "post_hoc": True, "consignes": "consignes.txt"
                                    if e["requete"]["consignes"] == CONSIGNES else e["requete"]["consignes"],
                                    "message": e["requete"]["message"]}, ensure_ascii=False) + "\n")
    return t


def resume(t: pd.DataFrame) -> dict:
    """Chiffres de synthèse cités par le README et le deck : mois retenus, appels, Carbon Arc."""
    cache = AD.lire_cache(CACHE)
    essais = [e for f in sorted((SORTIE / "cache").glob("essais_*.jsonl")) for e in AD.lire_cache(f).values()]
    reg = CARBON_ARC_NOUVEAUX / "registre.jsonl"
    ca = [json.loads(l) for l in reg.read_text(encoding="utf-8").splitlines() if l] if reg.exists() else []
    sel = pd.read_csv(SORTIE / "selection.csv")
    out = {"etiquette": ETIQUETTE, "modele": AD.MODELE, "effort": AD.EFFORT, "sortie_modele": AD.SORTIE_MODELE,
           "coupure_entrainement": AD.COUPURE_ENTRAINEMENT,
           "mois_du_test": int(len(sel)), "mois_retenus": int(len(t)),
           "par_raison": {k: int(v) for k, v in t["raison"].value_counts().items()},
           "mois_avec_mouvement_sectoriel_5pts": int((sel["plus_grand_mouvement_secteur"].abs() >= SEUIL_SECTEUR).sum()),
           "mots_min_max": [int(t["lignes_mots"].min()), int(t["lignes_mots"].max())],
           "comptes_rendus_avec_chiffre_introuvable": int((t["chiffres_non_verifies"].fillna("").astype(str) != "").sum()),
           "appels": {"reponses_au_cache": len(cache), "essais_de_prompt": len(essais),
                      "routes": sorted({e.get("route") for e in cache.values()}),
                      "cout_usd_equivalent_api": round(sum(e.get("cout_usd") or 0 for e in cache.values())
                                                       + sum(e.get("cout_usd") or 0 for e in essais), 3)},
           "carbon_arc": {"questions": len(ca), "facturees": sum(1 for x in ca if x.get("prix_jetons")),
                          "jetons": int(sum(x.get("prix_jetons") or 0 for x in ca)),
                          "reponses_reprises_de_T127": sorted({k for d in lire_dossiers()
                                                              for k, v in (d["agent"].get("carbon_arc_excerpts") or {}).items()
                                                              if "carbon_arc_explication" in v.get("source", "")
                                                              or not (CARBON_ARC_NOUVEAUX / v["source"].split("file ")[-1].split(" ")[0]).exists()})}}
    (SORTIE / "resume.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def exemples(t: pd.DataFrame, mois: tuple[str, ...] = ("2024-02", "2025-11")) -> str:
    """Deux comptes rendus pour la diapositive, recopiés du cache avec leur contexte chiffré (journal.csv)."""
    out = ["# Explainer : deux exemples pour la diapositive", "",
           f"*{ETIQUETTE}*", "",
           "Texte recopié tel quel depuis `cache/reponses.jsonl` (clé citée) ; chiffres de contexte lus dans "
           "`journal.csv` et `dossiers.jsonl`. Chaque nombre du texte se retrouve dans le dossier du mois.", ""]
    for m_ in mois:
        x = t[t["mois"] == m_].iloc[0]
        out += [f"## {m_} ({x['raison']}, rang {x['rang']} sur 68)", "",
                f"Net {x['r_net_pct']:+.2f} % contre {x['reference_pct']:+.2f} % pour la référence ; jambe longue "
                f"{x['long_bp']:+.1f} pb, jambe courte {x['short_bp']:+.1f} pb avant coûts ; rotation "
                f"{x['rotation_pct']:.1f} % ; Carbon Arc : {x['carbon_arc'] or 'aucun extrait'} ; clé `{x['cle_cache'][:16]}`.", "",
                f"**{x['titre']}**", "", f"> {x['compte_rendu']}", ""]
    return "\n".join(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["calculer", "appeler", "rendre"])
    x = a.parse_args()
    {"calculer": calculer, "appeler": appeler, "rendre": rendre}[x.etape]()
