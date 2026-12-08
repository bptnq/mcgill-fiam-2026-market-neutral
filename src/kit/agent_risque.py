"""Couche de risque agentique de f-271-SB : dimensionnement conditionné au contexte (sujet, 5.1 point 3 ; 5.3 ; 8.2).

Conception, déclencheurs et règle de choix : docs/agent-risque.md (écrits avant tout rendement de la couche).

À chaque formation mensuelle, la chaîne de f-271-SB propose un livre (contraintes_finale.cibles_plafonnees). Le code
calcule pour chaque ligne proposée huit déclencheurs, à partir de données datées et connues à la formation. Seules les
lignes déclenchées passent par la couche, qui rend un multiplicateur de taille dans GRILLE :
- « regle » (B) : 0,5 dès qu'un déclencheur est actif, 0 pour un short qui en a deux ou plus ;
- « agent:haiku45 » (C, Claude Haiku 4.5, données d'entraînement jusqu'en juillet 2025) et « agent:haiku55 »
  (variante) : le modèle lit un dossier anonymisé (ni nom, ni ticker, ni date, ni niveau absolu ; des rangs dans la
  coupe du mois) et rend {multiplier, reason} en JSON ; chaque réponse est mise en cache sous l'empreinte de son entrée ;
- « placebo:<modele>:<graine> » : mêmes lignes déclenchées, multiplicateurs tirés au hasard selon la distribution
  des décisions du modèle sur la validation ;
- « neutre » : déclencheurs calculés et journalisés, multiplicateurs à 1 (contrôle : redonne A au bit près).
Le multiplicateur s'applique au poids de départ de la ligne (budget de risque de f-271), puis le livre est entièrement
reprojeté par la chaîne existante (jambes, bêta visé, styles, plafond sectoriel, bande, tranches) : l'agent propose,
le code fait respecter les contraintes. Avec ParamsPortefeuille.agent_risque à None, rien de ce module ne sert.

    PYTHONPATH=src uv run python -m kit.agent_risque simuler --periodes v1718 v1920 --couches A regle agent:haiku45
    PYTHONPATH=src uv run python -m kit.agent_risque placebo               # 20 graines sur la validation
    PYTHONPATH=src uv run python -m kit.agent_risque choisir               # règle de choix -> choix_avant_test.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import contraintes_finale as CF
from . import controles as K
from . import portefeuille as PF

SORTIE = C.SORTIES / "agent_risque"
CACHE_AGENT = SORTIE / "cache"
GRILLE = (0.0, 0.25, 0.5, 0.75, 1.0)
# Sorties de l'agent : un contrôleur de risque strictement asymétrique, jamais d'augmentation. ABSTAIN vaut KEEP et
# reste journalisé. EXIT et REDUCE_0.25 figuraient dans la grille écrite avant tout calcul (docs/agent-risque.md).
DECISIONS = {"KEEP_1.00": 1.0, "ABSTAIN": 1.0, "REDUCE_0.75": 0.75, "REDUCE_0.50": 0.5, "REDUCE_0.25": 0.25,
             "EXIT_0.00": 0.0}
CONFIANCES = ("low", "medium", "high")
DECLENCHEURS = ("resultats", "vol", "liquidite", "encombre", "train", "squeeze", "foule", "poids")
COLONNE = {d: ("poids_proche" if d == "poids" else d) for d in DECLENCHEURS}   # colonne du drapeau dans la table
NOMS_ANGLAIS = {"resultats": "earnings_soon", "vol": "vol_spike", "liquidite": "illiquid_size",
                "encombre": "crowded_short", "train": "short_after_rally", "squeeze": "squeeze_risk",
                "foule": "crowd_agreement", "poids": "near_weight_cap"}
# Seuils des déclencheurs (docs/agent-risque.md) ; fixés sur le nombre de lignes déclenchées en validation, avec la
# couche neutre, sans aucun rendement de B ni de C.
SEUILS = {
    "resultats_seances": 2,      # publication prévue 0 à 2 séances après la formation (dates connues à l'avance)
    "vol_ratio": 2.0,            # (vol 21 séances / vol 252 séances) au moins 2 fois la médiane de l'univers
    "liquidite": 0.99,           # taille au plafond de liquidité (>= 0,99 x 0,25 jour de volume)
    "rotation_quantile": 0.98,   # short dans les 2 % de plus forte rotation des actions (titres >= 500 M$)
    "hausse_21": 0.25,           # short après +25 points sur 21 séances au-delà de la médiane de l'univers
    "hausse_63": 0.50,           # ou +50 points sur 63 séances au-delà de la médiane
    "squeeze_rotation": 0.95,    # squeeze : short dans les 5 % de plus forte rotation (titres encombrés)…
    "squeeze_hausse": 0.90,      # … et hausse de rotation sur 3 mois, ou rendement 21 ou 63 séances, dans le décile haut
    "foule_quantile": 0.95,      # momentum 12-1 dans les 5 % extrêmes du côté de la position
    "poids": 0.03,               # |poids| >= 3 % de la VL (plafond 5 %)
}
# Modèles. Haiku 4.5 décide (choix de l’équipe, 28/10 15:03) : le plus ancien disponible sur la clé, pour limiter ce
# que le modèle peut savoir du test. Dates lues le 28/10/2026 sur les pages modèles d'Anthropic (platform.claude.com).
MODELES = {"haiku45": "claude-haiku-4-5-20251001", "haiku55": "claude-haiku-5-5"}
DATES_MODELES = {
    "claude-haiku-4-5-20251001": {"sortie": "2025-10-15", "fin_donnees_entrainement": "2025-07",
                                  "connaissance_fiable": "2025-02"},
    "claude-haiku-5-5": {"sortie": "2026-10-07", "fin_donnees_entrainement": "2026-06",
                         "connaissance_fiable": "2026-06"},
}
# Dollars par million de jetons : entrée, sortie, écriture en cache (5 min), lecture du cache.
PRIX = {"claude-haiku-4-5-20251001": (1.00, 5.00, 1.25, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
BUDGET_USD = 30.0
CLE_API = Path(os.path.expanduser(os.environ.get("AGENT_RISQUE_CLE", "~/.config/brain/anthropic.key")))
APPELS_PARALLELES = int(os.environ.get("AGENT_RISQUE_PARALLELE", "4"))   # appels CLI simultanés (limite de l abonnement partagée)
MARGE_LIGNES = 5               # le code garde au moins n_min + 5 lignes après la couche


# --- 1. Variables des déclencheurs, connues à la formation ---------------------------------------------------------

def mois_panel(date_formation: pd.Timestamp, decalage: int = 1) -> pd.Timestamp:
    """Fin du mois civil `decalage` mois avant celui de la séance de formation (1 : le panel de backtest.preparer)."""
    return (pd.Timestamp(date_formation).to_period("M") - decalage).to_timestamp(how="end").normalize()


def rendements_fenetre(R: np.ndarray, f: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(volatilité annualisée, rendement composé, observations) des séances f - n à f - 1 : rien de la séance f."""
    X = np.asarray(R[max(0, f - n):f], dtype=np.float64)
    obs = np.isfinite(X).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        moy = np.where(obs > 0, np.nansum(X, axis=0) / np.maximum(obs, 1), np.nan)
        var = np.where(obs > 1, np.nansum((X - moy) ** 2, axis=0) / np.maximum(obs - 1, 1), np.nan)
    vol = np.sqrt(var) * np.sqrt(252.0)
    comp = np.prod(1.0 + np.nan_to_num(X), axis=0) - 1.0
    return vol, comp, obs


def verifier_fuites(livre: dict) -> int:
    """Une assertion par jointure (8.1.3) : la date maximale de chaque source est antérieure à la séance de formation.

    Panel du mois précédent et de trois mois avant (champ `date` du panel, date de mise à disposition), rendements
    quotidiens (dernière séance lue), dépôts 8-K 2.02 qui donnent la prochaine publication prévue. Lève Violation.
    """
    n = 0
    for f, ctx in livre["formations"].items():
        jour = pd.Timestamp(livre["dates"][f])
        for source, d in ctx["ar"]["dates_max"].items():
            if d is not None and not pd.Timestamp(d) < jour:
                raise K.Violation(f"agent_risque : {source} daté {pd.Timestamp(d):%Y-%m-%d} pour une formation du "
                                  f"{jour:%Y-%m-%d}")
            n += 1
    return n


def annoter(livre: dict, panel: pd.DataFrame | None = None, calendrier: pd.DataFrame | None = None) -> dict:
    """Copie du livre dont chaque contexte de formation porte ctx["ar"] : variables des déclencheurs, toutes datées.

    Panel du mois qui précède la formation et de trois mois plus tôt (rotation des actions sur 126 séances, momentum
    12-1), rendements quotidiens jusqu'à la séance f - 1, prochaine publication prévue (dépôt 2.02 connu + 364 jours,
    shorts_resultats.seances_avant_publication). Le short interest FINRA n'entre pas (docs/agent-risque.md).
    """
    from . import donnees as D
    from . import evenements as E
    from . import shorts_resultats as SR

    dates, R, permnos = livre["dates"], livre["R"], livre["permnos"]
    nJ = len(permnos)
    j_de = {int(p): i for i, p in enumerate(permnos)}
    pan = D.panel()[["permno", "eom", "date", "turnover_126d", "ret_12_1"]] if panel is None else panel
    pan = pan[pan["permno"].isin(j_de)]
    par_mois = dict(tuple(pan.groupby("eom")))
    depots = SR.depots_connus(E.calendrier() if calendrier is None else calendrier)
    vide = pan.iloc[:0]
    formations = {}
    for f, ctx in livre["formations"].items():
        jour = pd.Timestamp(dates[f])
        pg, p3 = par_mois.get(mois_panel(jour), vide), par_mois.get(mois_panel(jour, 4), vide)
        if len(pg):
            K.verifier_information(pg["date"], jour, f"agent_risque, panel {mois_panel(jour):%Y-%m}")
        if len(p3):
            K.verifier_information(p3["date"], jour, f"agent_risque, panel {mois_panel(jour, 4):%Y-%m}")
        rot, mom, rot3 = np.full(nJ, np.nan), np.full(nJ, np.nan), np.full(nJ, np.nan)
        j = pg["permno"].map(j_de).to_numpy(dtype=np.int64)
        rot[j] = pg["turnover_126d"].to_numpy(dtype=np.float64)
        mom[j] = pg["ret_12_1"].to_numpy(dtype=np.float64)
        rot3[p3["permno"].map(j_de).to_numpy(dtype=np.int64)] = p3["turnover_126d"].to_numpy(dtype=np.float64)
        v21, r21, o21 = rendements_fenetre(R, f, 21)
        v252, _, o252 = rendements_fenetre(R, f, 252)
        _, r63, o63 = rendements_fenetre(R, f, 63)
        connus = depots.loc[depots["date_depot"] < jour, "date_depot"]
        with np.errstate(invalid="ignore", divide="ignore"):
            hausse_rot = np.where(rot3 > 0, rot / rot3, np.nan)
        ar = {"rotation": rot, "momentum": mom, "hausse_rotation": hausse_rot,
              "vol_21": np.where(o21 >= 15, v21, np.nan), "vol_252": np.where(o252 >= 120, v252, np.nan),
              "ret_21": np.where(o21 >= 15, r21, np.nan), "ret_63": np.where(o63 >= 40, r63, np.nan),
              "seances_publication": SR.seances_avant_publication(depots, dates, f, j_de, nJ),
              "dates_max": {"panel": pg["date"].max() if len(pg) else None,
                            "panel_3_mois": p3["date"].max() if len(p3) else None,
                            "rendements_quotidiens": dates[f - 1],
                            "depots_8k_202": connus.max() if len(connus) else None}}
        formations[f] = {**ctx, "ar": ar}
    out = {**livre, "formations": formations}
    verifier_fuites(out)
    return out


def centile(x: np.ndarray, masque: np.ndarray) -> np.ndarray:
    """Rang centile (0 à 100) de x parmi les titres du masque ; NaN ailleurs."""
    out = np.full(len(x), np.nan)
    m = masque & np.isfinite(x)
    if m.sum() > 1:
        out[m] = 100.0 * pd.Series(x[m]).rank(pct=True, method="average").to_numpy()
    return out


def table_lignes(ctx: dict, w: np.ndarray, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille,
                 m=C.MANDAT) -> pd.DataFrame:
    """Une ligne par position du livre proposé : variables, rangs dans la coupe du mois, huit drapeaux et leur nombre."""
    a = ctx["ar"]
    j = np.flatnonzero(w)
    s = PF.neutraliser_signal(ctx["signal"], ctx)
    univ = ctx["univers"] & np.isfinite(s)
    grand = univ & (ctx["me_formation"] >= m.plancher_short_me)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = a["vol_21"] / a["vol_252"]
    beta = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    rg = {"signal": centile(s, univ), "momentum": centile(a["momentum"], univ),
          "rotation": centile(a["rotation"], grand), "hausse_rotation": centile(a["hausse_rotation"], grand),
          "taille": centile(ctx["me_formation"], univ), "vol_21": centile(a["vol_21"], univ),
          "vol_252": centile(a["vol_252"], univ), "vol_ratio": centile(ratio, univ),
          "ret_21": centile(a["ret_21"], univ), "ret_63": centile(a["ret_63"], univ), "beta": centile(beta, univ)}
    long_ = w[j] > 0
    rang = np.empty(len(j), dtype=np.int64)
    for cote, sens in ((long_, -1.0), (~long_, 1.0)):
        k = np.flatnonzero(cote)
        rang[k] = pd.Series(sens * s[j[k]]).rank(method="first").to_numpy(dtype=np.int64)
    adv = ctx["adv"][j]
    t = pd.DataFrame({
        "j": j, "cote": np.where(long_, "long", "short"), "secteur": ctx["secteur"][j].astype(int),
        "poids": w[j], "poids_actuel": w_actuel[j], "rang_jambe": rang,
        "n_jambe": np.where(long_, long_.sum(), (~long_).sum()),
        "jours_volume": np.abs(w[j]) * nav / np.where(adv > 0, adv, np.nan),
        "vol_ratio": ratio[j], "vol_ratio_relatif": ratio[j] / np.nanmedian(ratio[univ]),
        "ret_21": a["ret_21"][j], "ret_63": a["ret_63"][j],
        "ret_21_relatif": a["ret_21"][j] - np.nanmedian(a["ret_21"][univ]),
        "ret_63_relatif": a["ret_63"][j] - np.nanmedian(a["ret_63"][univ]),
        "seances_publication": a["seances_publication"][j],
        **{f"{k}_centile": v[j] for k, v in rg.items()}})
    sh = (t["cote"] == "short").to_numpy()
    rot, sq = t["rotation_centile"], 100 * SEUILS["squeeze_hausse"]
    flags = {
        "resultats": t["seances_publication"].between(0, SEUILS["resultats_seances"]),
        "vol": t["vol_ratio_relatif"] >= SEUILS["vol_ratio"],
        "liquidite": t["jours_volume"] >= SEUILS["liquidite"] * pp.max_jours_adv,
        "encombre": sh & (rot >= 100 * SEUILS["rotation_quantile"]),
        "train": sh & ((t["ret_21_relatif"] >= SEUILS["hausse_21"]) | (t["ret_63_relatif"] >= SEUILS["hausse_63"])),
        "squeeze": sh & (rot >= 100 * SEUILS["squeeze_rotation"])
                   & ((t["hausse_rotation_centile"] >= sq) | (t["ret_21_centile"] >= sq) | (t["ret_63_centile"] >= sq)),
        "foule": (~sh & (t["momentum_centile"] >= 100 * SEUILS["foule_quantile"]))
                 | (sh & (t["momentum_centile"] <= 100 * (1 - SEUILS["foule_quantile"]))),
        "poids_proche": t["poids"].abs() >= SEUILS["poids"]}
    for k, v in flags.items():
        t[k] = pd.Series(v, index=t.index).fillna(False).astype(bool)
    cols = [COLONNE[d] for d in DECLENCHEURS]
    t["n_declencheurs"] = t[cols].sum(axis=1).astype(int)
    t["declencheurs"] = t[cols].apply(lambda r: "+".join(d for d, x in zip(DECLENCHEURS, r) if x), axis=1)
    return t


# --- 2. Dossier anonymisé vu par l'agent ---------------------------------------------------------------------------

NOMS_SECTEURS = {10: "Energy", 15: "Materials", 20: "Industrials", 25: "Consumer Discretionary",
                 30: "Consumer Staples", 35: "Health Care", 40: "Financials", 45: "Information Technology",
                 50: "Communication Services", 55: "Utilities", 60: "Real Estate", 0: "Unknown"}
CHAMPS_DOSSIER = ("side", "gics_sector", "flags", "conviction_percentile", "rank_in_leg", "size_percentile",
                  "weight_pct_of_single_name_cap", "size_pct_of_liquidity_cap", "already_held_same_side",
                  "vol_21d_percentile", "vol_252d_percentile", "vol_ratio_21d_252d_percentile",
                  "return_21d_percentile", "return_63d_percentile", "momentum_12_1_percentile",
                  "share_turnover_percentile", "turnover_change_3m_percentile", "beta_percentile",
                  "trading_days_to_expected_earnings")


def entier(x):
    """Entier, ou None si absent."""
    return None if x is None or not np.isfinite(x) else int(round(float(x)))


def dossier(ligne: pd.Series) -> dict:
    """Ce que voit l'agent : côté, secteur GICS à deux chiffres, déclencheurs, et des rangs centiles dans la coupe du
    mois (0 à 100). Aucun nom, ticker, permno, date, montant, capitalisation ou niveau absolu (vol, prix, taux) qui
    trahirait l'année ou le titre ; poids et taille rapportés à des plafonds constants du mandat."""
    pub = ligne["seances_publication"]
    d = {
        "side": ligne["cote"],
        "gics_sector": NOMS_SECTEURS.get(int(ligne["secteur"]), "Unknown"),
        "flags": [NOMS_ANGLAIS[x] for x in ligne["declencheurs"].split("+") if x],
        "conviction_percentile": entier(ligne["signal_centile"] if ligne["cote"] == "long"
                                        else 100 - ligne["signal_centile"]),
        "rank_in_leg": f"{int(ligne['rang_jambe'])} of {int(ligne['n_jambe'])}",
        "size_percentile": entier(ligne["taille_centile"]),
        "weight_pct_of_single_name_cap": entier(100 * abs(ligne["poids"]) / C.MANDAT.poids_max),
        "size_pct_of_liquidity_cap": entier(100 * ligne["jours_volume"] / 0.25),
        "already_held_same_side": bool(ligne["poids_actuel"] * ligne["poids"] > 0),
        "vol_21d_percentile": entier(ligne["vol_21_centile"]),
        "vol_252d_percentile": entier(ligne["vol_252_centile"]),
        "vol_ratio_21d_252d_percentile": entier(ligne["vol_ratio_centile"]),
        "return_21d_percentile": entier(ligne["ret_21_centile"]),
        "return_63d_percentile": entier(ligne["ret_63_centile"]),
        "momentum_12_1_percentile": entier(ligne["momentum_centile"]),
        "share_turnover_percentile": entier(ligne["rotation_centile"]),
        "turnover_change_3m_percentile": entier(ligne["hausse_rotation_centile"]),
        "beta_percentile": entier(ligne["beta_centile"]),
        "trading_days_to_expected_earnings": None if not np.isfinite(pub) else int(pub),
    }
    assert tuple(d) == CHAMPS_DOSSIER
    return d


SYSTEME = """You are the position-sizing risk analyst of a United States equity market-neutral fund: about 270 positions, 190% gross exposure, monthly rebalancing, beta and style neutral by construction. The quantitative model ranks stocks by expected one-month return; the construction code proposes the book. Before orders are sent, code flags the positions whose context suggests that the monthly forecast may not cover the risk taken. For each flagged position you receive an anonymised dossier: no company name, no ticker, no date, no price or amount, only ranks within the cross-section of the same month. Do not try to identify the company or the period, and do not use anything you may know about specific companies or market history; judge only from the dossier.

Your task: you are a risk controller, not a second alpha model. You may keep or reduce this one position, never increase it. Decisions: KEEP_1.00 (keep the proposed size), REDUCE_0.75, REDUCE_0.50, REDUCE_0.25 (keep that fraction of the proposed size), EXIT_0.00 (remove the position), ABSTAIN (no view; the proposed size is kept). Code redistributes the freed capital across the other positions of the same leg and then re-imposes every hard constraint (gross, net, 5% single-name cap, liquidity, beta, styles, sector caps), so you do not need to manage constraints.

The fund is paid for its net information ratio after costs. Cutting a position gives up its expected alpha and pays trading costs, so 1 is the default and a flag alone is not a reason to cut. Cut when the dossier shows a risk that a monthly cross-sectional forecast is unlikely to price, and cut more when risks combine. Typical cases:
- earnings_soon: an earnings release is expected within a few trading days. One print can move the stock by more than a month of expected alpha, and the model has no edge on the print.
- vol_spike: recent realised volatility far above its usual level, relative to other stocks. Something has changed in the name; the position carries more risk than its size suggests.
- illiquid_size: the position sits at the liquidity cap; it would be slow and costly to exit if wrong.
- crowded_short: a short in one of the most heavily traded names relative to shares outstanding; squeeze and borrow-recall risk.
- short_after_rally: a short after a strong recent rise. Do not short a train in motion: squeezes and momentum hurt shorts most.
- squeeze_risk: a short in a crowded name whose trading activity or price has jumped recently, the profile of a short squeeze.
- crowd_agreement: the position sits on the same side as extreme 12-month momentum; signal and crowd agree too enthusiastically, and crowded momentum trades crash on reversals.
- near_weight_cap: weight close to the 5% single-name cap; concentration risk.
Weigh conviction against risk: a high conviction_percentile and a position at the top of its leg deserve more size than a marginal one. Shorts carry asymmetric risk (losses are unbounded, borrow can be recalled); several flags on a short are the most dangerous case. Be consistent: similar dossiers should get similar answers.

Fields. side: long or short. gics_sector: two-digit sector. flags: why the position was sent to you. conviction_percentile: strength of the model's forecast in the direction of the position, from 0 to 100 among the stocks of the investable universe that month (100 = strongest: the most bullish forecast for a long, the most bearish for a short). Every other field ending in _percentile is a rank from 0 to 100 among the stocks of the investable universe that month (100 = highest): size_percentile (market value), vol_21d_percentile and vol_252d_percentile (realised volatility), vol_ratio_21d_252d_percentile (recent volatility relative to its own usual level), return_21d_percentile and return_63d_percentile (recent price return), momentum_12_1_percentile, share_turnover_percentile and turnover_change_3m_percentile (trading activity relative to shares outstanding, and its change over three months, among stocks above the short-sale size floor), beta_percentile. rank_in_leg: 1 = strongest conviction in its leg. weight_pct_of_single_name_cap: proposed weight as a percentage of the 5% cap. size_pct_of_liquidity_cap: position size as a percentage of the liquidity cap. already_held_same_side: true if the fund already holds it on this side. trading_days_to_expected_earnings: estimated from last year's filing calendar. Missing values are null.

Reply in English with one JSON object and nothing else, no code fence and no text before or after it: {"decision": one of "KEEP_1.00", "REDUCE_0.75", "REDUCE_0.50", "REDUCE_0.25", "EXIT_0.00", "ABSTAIN"; "reason_code": the flag that drove the decision (one of the flag names above) or "none"; "confidence": "low", "medium" or "high"; "reason": at most 25 words citing the dossier values that drove the decision}."""

ANNEE = re.compile(r"(?<!\d)(?:199\d|20[0-2]\d|2030)(?!\d)")
JETON_MAJUSCULE = re.compile(r"(?<![A-Za-z])[A-Z][A-Z.\-]{0,5}(?![A-Za-z])")


def controler_texte(texte: str, tickers: set[str]) -> list[str]:
    """Ce qui dans un prompt pourrait dater ou identifier : année de 1990 à 2030, symbole $, ticker du panel."""
    pb = [f"année {x}" for x in ANNEE.findall(texte)]
    if "$" in texte:
        pb.append("symbole $")
    pb += [f"ticker {x}" for x in JETON_MAJUSCULE.findall(texte) if x in tickers]
    return pb


def empreinte_systeme() -> str:
    return hashlib.sha256(SYSTEME.encode("utf-8")).hexdigest()[:16]


def texte_dossier(d: dict) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def cle(modele: str, d: dict) -> str:
    """Empreinte d'une entrée : modèle, prompt système et dossier ; une même entrée a toujours la même réponse."""
    texte = json.dumps({"modele": modele, "systeme": empreinte_systeme(), "dossier": d}, sort_keys=True,
                       ensure_ascii=False)
    return hashlib.sha256(texte.encode("utf-8")).hexdigest()[:24]


# --- 3. Appel du modèle, cache et budget ---------------------------------------------------------------------------

class BudgetDepasse(RuntimeError):
    pass


class CacheAbsent(RuntimeError):
    """Entrée absente du cache alors que les appels sont interdits (rejeu, tests)."""


def cout(modele: str, usage: dict) -> float:
    p_in, p_out, p_ecr, p_lu = PRIX[modele]
    return ((usage.get("input_tokens") or 0) * p_in + (usage.get("output_tokens") or 0) * p_out
            + (usage.get("cache_creation_input_tokens") or 0) * p_ecr
            + (usage.get("cache_read_input_tokens") or 0) * p_lu) / 1e6


def depense_totale(dossier_cache: Path = CACHE_AGENT) -> float:
    """Somme des coûts notés dans tous les caches (une ligne par appel facturé)."""
    total = 0.0
    for f in Path(dossier_cache).glob("*.jsonl"):
        for ligne in f.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                total += float(json.loads(ligne).get("cout_usd") or 0.0)
    return total


def lire_cache(chemin: Path) -> dict:
    out = {}
    if chemin.exists():
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                e = json.loads(ligne)
                out[e["cle"]] = e
    return out


def ajouter(chemin: Path, e: dict) -> None:
    """Ajoute une ligne JSONL sous verrou (plusieurs processus écrivent le même cache)."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(chemin, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, (json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    finally:
        os.close(fd)


DOSSIER_NEUTRE = Path(os.environ.get("AGENT_RISQUE_DOSSIER_NEUTRE",
                                     "/tmp/"
                                     "tmp/scratchpad/neutre"))


def commande_cli(modele: str) -> list[str]:
    """`claude -p` sur l'abonnement (la clé API n'a plus de crédit, 28/10 15:05), recette de tri_reveil.py : mode sûr,
    aucun outil, aucun serveur MCP, aucune session gardée, sortie JSON. Pas de température : la CLI n'en règle pas ; le
    déterminisme du pipeline vient du cache."""
    return ["claude", "-p", "--safe-mode", "--model", modele, "--system-prompt", SYSTEME, "--tools", "",
            "--strict-mcp-config", "--no-session-persistence", "--output-format", "json", "--max-budget-usd", "0.05"]


def environnement_neutre() -> dict:
    """HOME, USER, LOGNAME, PATH, TMPDIR, SHELL, LANG, et rien de Claude Code : ni hook, ni veille, ni réflexion."""
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL", "LANG") if k in os.environ}
    env.update(NILA_SANS_VEILLE="1", MAX_THINKING_TOKENS="0")
    return env


def appeler_cli(modele: str, d: dict, delai: float = 120.0, essais: int = 2) -> dict:
    """Un appel `claude -p` lancé depuis un dossier vide hors de tout dépôt ; rend la sortie JSON de la CLI."""
    import subprocess
    DOSSIER_NEUTRE.mkdir(parents=True, exist_ok=True)
    derniere = None
    for essai in range(essais):
        try:
            r = subprocess.run(commande_cli(modele), input=texte_dossier(d), capture_output=True, text=True,
                               timeout=delai, cwd=DOSSIER_NEUTRE, env=environnement_neutre())
            o = json.loads(r.stdout)
            if r.returncode == 0 and not o.get("is_error"):
                return o
            derniere = RuntimeError(f"CLI code {r.returncode} : {str(o.get('result'))[:200]}")
        except (subprocess.TimeoutExpired, ValueError, OSError) as e:
            derniere = RuntimeError(f"{type(e).__name__}: {str(e)[:200]}")
        time.sleep(3.0 * (essai + 1))
    raise derniere


def lire_reponse(texte: str) -> dict:
    """Décision, multiplicateur, code de raison, confiance et statut ; une sortie illisible garde la taille (1)."""
    try:
        x, _ = json.JSONDecoder().raw_decode(texte[texte.index("{"):])
        dec = str(x["decision"]).strip().upper()
        if dec not in DECISIONS:
            raise ValueError(dec)
        conf = str(x.get("confidence", "")).strip().lower()
        return {"decision": dec, "multiplicateur": DECISIONS[dec], "reason_code": str(x.get("reason_code", ""))[:40],
                "confiance": conf if conf in CONFIANCES else "", "raison": str(x.get("reason", ""))[:300],
                "statut": "abstention" if dec == "ABSTAIN" else "ok"}
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"decision": "INVALIDE", "multiplicateur": 1.0, "reason_code": "", "confiance": "",
                "raison": f"sortie illisible, taille gardée : {texte[:120]}", "statut": "invalide"}


class Agent:
    """Modèle appelé sur les seules lignes déclenchées ; cache JSONL par empreinte ; budget en dollars.

    Dégradation propre : un appel qui échoue après ses essais, une sortie illisible ou un autre modèle que celui demandé
    donnent 1 (le livre de base) ; l'exception est journalisée dans le cache (statut) et dans erreurs.jsonl, et le rejeu
    redonne la même décision. Seul le dépassement du budget arrête le calcul. Le coût noté est celui que la CLI annonce
    (équivalent au tarif public ; l'abonnement ne le facture pas).
    """

    def __init__(self, nom: str, appels: bool = True, dossier_cache: Path = CACHE_AGENT,
                 budget: float = BUDGET_USD, appel=None):
        self.modele = MODELES[nom]
        self.chemin = Path(dossier_cache) / f"{self.modele}.jsonl"
        self.dossier_cache = Path(dossier_cache)
        self.appels, self.budget = appels, budget
        self.appel = appel or (lambda d: appeler_cli(self.modele, d))
        self.cache = lire_cache(self.chemin)
        self.verrou = threading.Lock()
        self.n_api, self.n_cache, self.n_erreurs, self.cout = 0, 0, 0, 0.0
        f = self.dossier_cache / f"prompt_systeme_{empreinte_systeme()}.txt"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(SYSTEME + "\n", encoding="utf-8")

    def _un(self, d: dict) -> dict:
        k = cle(self.modele, d)
        with self.verrou:
            if k in self.cache:
                self.n_cache += 1
                return self.cache[k]
        if not self.appels:
            raise CacheAbsent(f"{self.modele} : dossier {k} absent du cache")
        t0 = time.time()
        maintenant = lambda: dt.datetime.now().astimezone().isoformat(timespec="seconds")
        try:
            o = self.appel(d)
            modeles = sorted((o.get("modelUsage") or {}).keys())
            texte = str(o.get("result") or "")
            if modeles != [self.modele]:
                r = {"decision": "MAUVAIS_MODELE", "multiplicateur": 1.0, "reason_code": "", "confiance": "",
                     "raison": f"modèle {modeles} au lieu de {self.modele}, taille gardée", "statut": "mauvais_modele"}
            else:
                r = lire_reponse(texte)
            usage, cout_usd, ident = o.get("usage") or {}, float(o.get("total_cost_usd") or 0.0), o.get("session_id")
        except Exception as exc:                      # CLI indisponible : taille de base, exception journalisée
            erreur = f"{type(exc).__name__}: {exc}"[:400]
            ajouter(self.dossier_cache / "erreurs.jsonl", {"cle": k, "modele": self.modele, "erreur": erreur,
                                                          "horodatage": maintenant()})
            r = {"decision": "ERREUR", "multiplicateur": 1.0, "reason_code": "", "confiance": "",
                 "raison": f"appel en échec, taille gardée : {erreur[:120]}", "statut": "erreur_appel"}
            texte, usage, cout_usd, ident, modeles = "", {}, 0.0, None, []
        e = {"cle": k, "modele": self.modele, "modeles_utilises": modeles, "dates_modele": DATES_MODELES[self.modele],
             "canal": "claude -p (abonnement)", "systeme": empreinte_systeme(), "dossier": d, **r, "texte": texte,
             "usage": usage, "cout_usd": round(cout_usd, 7), "session": ident, "duree_s": round(time.time() - t0, 2),
             "horodatage": maintenant()}
        with self.verrou:
            if k not in self.cache:
                ajouter(self.chemin, e)
                self.cache[k] = e
            self.n_api += 1
            self.n_erreurs += r["statut"] not in ("ok", "abstention")
            self.cout += e["cout_usd"]
        return e

    def decider(self, dossiers: list[dict]) -> list[dict]:
        """Réponses du cache, ou appels en parallèle pour les dossiers absents ; arrêt avant tout dépassement."""
        absents = list({cle(self.modele, d): d for d in dossiers if cle(self.modele, d) not in self.cache}.values())
        if absents and self.appels:
            deja = depense_totale(self.dossier_cache)
            estime = len(absents) * 0.005
            if deja + estime > self.budget:
                raise BudgetDepasse(f"dépense {deja:.2f} $ + {estime:.2f} $ estimés > budget {self.budget:.0f} $")
        if len(absents) > 1:
            with ThreadPoolExecutor(max_workers=APPELS_PARALLELES) as ex:
                list(ex.map(self._un, absents))
        return [self._un(d) for d in dossiers]


# --- 4. Couches : neutre, règle fixe, agent, placebo -------------------------------------------------------------

class Couche:
    """Rend un multiplicateur par ligne déclenchée et journalise chaque décision avec ses entrées."""

    def __init__(self, nom: str):
        self.nom = nom
        self.journal: list[dict] = []
        self.formations: list[dict] = []
        self.dossiers: list[dict | None] = []      # dossiers du dernier appel (agent), pour le journal des prompts

    def multiplicateurs(self, t: pd.DataFrame, ctx: dict) -> tuple[np.ndarray, list[str], list[str], list]:
        raise NotImplementedError


class Neutre(Couche):
    """Multiplicateurs à 1 : redonne A au bit près ; garde la table complète de chaque formation (chemin figé)."""
    garder_tables = True

    def __init__(self, nom: str):
        super().__init__(nom)
        self.tables: dict[int, pd.DataFrame] = {}

    def multiplicateurs(self, t, ctx):
        n = len(t)
        self.dossiers = [None] * n
        return np.ones(n), [""] * n, ["neutre"] * n, [None] * n


class Regle(Couche):
    """B, la règle fixe jumelle : REDUCE_0.75 sur toute exception (note de recherche de l’équipe, 28/10)."""

    def multiplicateurs(self, t, ctx):
        self.dossiers = [None] * len(t)
        return np.full(len(t), 0.75), ["règle fixe"] * len(t), ["regle"] * len(t), [None] * len(t)


class RegleDemi(Couche):
    """Ajoutée après la règle de choix (protocole de Max, 28/10 15:35), pour information : ×0,5 sur toute exception."""

    def multiplicateurs(self, t, ctx):
        self.dossiers = [None] * len(t)
        return np.full(len(t), 0.5), ["règle fixe ×0,5"] * len(t), ["regle"] * len(t), [None] * len(t)


class RegleForte(Couche):
    """B bis, pour information : 0,5 dès qu'un déclencheur est actif, 0 pour un short qui en a deux ou plus."""

    def multiplicateurs(self, t, ctx):
        self.dossiers = [None] * len(t)
        m = np.where((t["cote"] == "short") & (t["n_declencheurs"] >= 2), 0.0, 0.5)
        return m, ["règle fixe forte"] * len(t), ["regle"] * len(t), [None] * len(t)


class Placebo(Couche):
    """Mêmes lignes déclenchées, multiplicateur tiré selon `probas` sur GRILLE ; tirage fixé par (graine, séance, titre)."""

    def __init__(self, nom: str, probas: np.ndarray, graine: int):
        super().__init__(nom)
        self.probas = np.asarray(probas, dtype=np.float64) / np.sum(probas)
        self.graine = int(graine)

    def multiplicateurs(self, t, ctx):
        self.dossiers = [None] * len(t)
        m = np.array([np.random.default_rng([self.graine, int(ctx["seance"]), int(j)]).choice(GRILLE, p=self.probas)
                      for j in t["j"]])
        return m, ["placebo"] * len(t), ["placebo"] * len(t), [None] * len(t)


class CoucheAgent(Couche):
    def __init__(self, nom: str, agent: Agent):
        super().__init__(nom)
        self.agent = agent

    def multiplicateurs(self, t, ctx):
        self.dossiers = [dossier(r) for _, r in t.iterrows()]
        reps = self.agent.decider(self.dossiers)
        self.reponses = reps
        return (np.array([r["multiplicateur"] for r in reps]), [r["raison"] for r in reps],
                [r["statut"] for r in reps], [r["cle"] for r in reps])


def distribution_placebo(modele: str) -> np.ndarray:
    """Probabilités de GRILLE gardées dans placebo_<modele>.json (décisions du modèle sur la validation)."""
    d = json.loads((SORTIE / f"placebo_{modele}.json").read_text(encoding="utf-8"))
    return np.array([d["probas"][str(g)] for g in GRILLE])


def couche(nom: str, appels: bool = True) -> Couche:
    """« neutre », « regle », « regle_forte », « agent:haiku45 », « agent:haiku55 », « placebo:<modele>:<graine> »."""
    if nom == "neutre":
        return Neutre(nom)
    if nom == "regle":
        return Regle(nom)
    if nom == "regle_forte":
        return RegleForte(nom)
    if nom == "regle_50":
        return RegleDemi(nom)
    if nom.startswith("agent:"):
        return CoucheAgent(nom, Agent(nom.split(":", 1)[1], appels=appels))
    if nom.startswith("placebo:"):
        _, modele, graine = nom.split(":")
        return Placebo(nom, distribution_placebo(modele), int(graine))
    raise ValueError(f"couche inconnue : {nom}")


# --- 5. Branchement dans la cible de f-271-SB -----------------------------------------------------------------------

def proteger_largeur(t: pd.DataFrame, mult: np.ndarray, n_lignes: int, m=C.MANDAT) -> np.ndarray:
    """Le code, pas le prompt : si les zéros feraient tomber le livre sous n_min + MARGE_LIGNES, les zéros des lignes
    au meilleur rang dans leur jambe remontent à 0,25."""
    mult = mult.copy()
    exces = int((mult == 0).sum()) - max(0, n_lignes - (m.n_min + MARGE_LIGNES))
    if exces > 0:
        zeros = np.flatnonzero(mult == 0)
        ordre = zeros[np.argsort(t["rang_jambe"].to_numpy()[zeros], kind="stable")]
        mult[ordre[:exces]] = 0.25
    return mult


def cibles_couche(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                  L: float = np.inf, b_vise: float = 0.0, couche_: Couche | None = None) -> tuple[np.ndarray, dict]:
    """Cible de f-271-SB, déclencheurs, couche, puis cible refaite par la chaîne avec les multiplicateurs."""
    w0, info = CF.cibles_plafonnees(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise)
    t = table_lignes(ctx, w0, w_actuel, nav, pp, m)
    if getattr(couche_, "garder_tables", False):
        couche_.tables[int(ctx["seance"])] = t
    d = t[t["n_declencheurs"] > 0].reset_index(drop=True)
    date = pd.Timestamp(ctx["date"])
    resume = {"date": date, "seance": int(ctx["seance"]), "lignes": len(t), "declenchees": len(d),
              **{f"n_{x}": int(t[COLONNE[x]].sum()) for x in DECLENCHEURS}}
    if d.empty:
        couche_.formations.append({**resume, "modifiees": 0})
        return w0, info
    mult, raisons, statuts, cles = couche_.multiplicateurs(d, ctx)
    applique = proteger_largeur(d, np.asarray(mult, dtype=np.float64), len(t), m)
    for i, r in d.iterrows():
        dos = couche_.dossiers[i] if i < len(couche_.dossiers) else None
        couche_.journal.append({
            "date_formation": date.strftime("%Y-%m-%d"), "seance": int(ctx["seance"]), "couche": couche_.nom,
            "j": int(r["j"]), "cote": r["cote"], "secteur": NOMS_SECTEURS.get(int(r["secteur"]), "Unknown"),
            "declencheurs": r["declencheurs"], "n_declencheurs": int(r["n_declencheurs"]),
            "multiplicateur": float(mult[i]), "multiplicateur_applique": float(applique[i]),
            "raison": raisons[i], "statut": statuts[i], "cle_dossier": cles[i],
            **({k: couche_.reponses[i].get(k, "") for k in ("decision", "reason_code", "confiance")}
               if getattr(couche_, "reponses", None) is not None and couche_.dossiers[i] is not None else {}),
            "prompt": texte_dossier(dos) if dos is not None else "", "poids_propose": float(r["poids"]),
            "rang_jambe": int(r["rang_jambe"]), "signal_centile": r["signal_centile"],
            "jours_volume": r["jours_volume"], "vol_ratio_relatif": r["vol_ratio_relatif"],
            "ret_21": r["ret_21"], "ret_63": r["ret_63"], "momentum_centile": r["momentum_centile"],
            "rotation_centile": r["rotation_centile"], "hausse_rotation_centile": r["hausse_rotation_centile"],
            "seances_publication": r["seances_publication"]})
    resume["modifiees"] = int((applique != 1).sum())
    couche_.formations.append(resume)
    if np.all(applique == 1.0):
        return w0, info
    mv = np.ones(len(w0))
    mv[d["j"].to_numpy()] = applique
    w1, info1 = CF.cibles_plafonnees(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise, mult=mv)
    return w1, {**info1, "agent_risque_modifiees": resume["modifiees"]}


# --- 6. Simulations A, B, C et placebos ----------------------------------------------------------------------------

PERIODES_VALIDATION = ("v1718", "v1920")
VERSIONS_VALIDATION = ("A", "regle", "regle_forte", "agent:haiku45")
CANDIDATS = ("agent:haiku45",)
MODELE_PLACEBO = "haiku45"
GRAINES_PLACEBO = 20


def nom_fichier(nom: str) -> str:
    return nom.replace(":", "-")


def chemin_serie(periode: str, nom: str) -> Path:
    return SORTIE / "series" / f"{periode}_{nom_fichier(nom)}.pkl"


def livres_executes(res: dict, prep: dict, lignes: list) -> dict:
    """Net, poids maximal et nombre de lignes du livre tenu après chaque exécution (garde-fous compris)."""
    from . import f04 as F4
    livres = F4.livres_quotidiens(lignes, len(prep["permnos"]))
    net, wmax, n = [], [], []
    for f in res["formations"]:
        w = livres[int(np.searchsorted(prep["dates"], pd.Timestamp(f["date"])))]
        net.append(float(w.sum()))
        wmax.append(float(np.abs(w).max()))
        n.append(int((w != 0).sum()))
    return {"net_min_%": 100 * min(net), "net_max_%": 100 * max(net), "poids_max_%": 100 * max(wmax),
            "lignes_executees_min": min(n), "lignes_executees_max": max(n)}


def pire_evenement(lignes: list, livre: dict) -> dict:
    """Pire perte d'une ligne sur un mois civil de détention, en % de la VL (somme des poids de la veille x rendement
    total du jour), avec le titre et le mois : la « pire perte sur un événement » du tableau."""
    R, dates = livre["R_total"], livre["dates"]
    morceaux = []
    for t, idx, w, _ in lignes:
        if len(idx):
            morceaux.append((dates[t].strftime("%Y-%m"), np.asarray(idx), np.asarray(w) * np.nan_to_num(
                np.asarray(R[t, idx], dtype=np.float64))))
    if not morceaux:
        return {}
    df = pd.DataFrame({"mois": np.concatenate([np.repeat(m, len(i)) for m, i, _ in morceaux]),
                       "j": np.concatenate([i for _, i, _ in morceaux]), "pnl": np.concatenate([p for _, _, p in morceaux])})
    g = df.groupby(["mois", "j"])["pnl"].sum()
    (mois, j), v = g.idxmin(), float(g.min())
    noms = livre.get("noms")
    titre = str(noms["ticker"].get(j, "")) if noms is not None and "ticker" in noms else ""
    return {"pire_ligne_mois_%VL": 100 * v, "pire_ligne_mois_titre": titre, "pire_ligne_mois": mois}


def executer(periode: str, nom: str, appels: bool = True) -> dict:
    """Une version sur une période : « A » (sans couche) ou un nom de couche. Écrit la série et le journal."""
    from . import f04 as F4
    from . import pipeline_modeles as PM
    from . import rapport as RP
    from . import skfolio_f132 as SK  # noqa: F401  (force l'import de skfolio avant le chronomètre)

    t0 = time.time()
    d = {"periode": periode, "version": nom}
    lignes = None if nom.startswith("placebo") else []
    try:
        if nom.startswith("agent:") and not appels:
            res, obj, livre = _simuler_sans_appel(periode, nom, lignes)
        else:
            res, obj, livre = PM.simuler("f-271", periode, lignes=lignes, agent_risque=None if nom == "A" else nom)
    except K.Violation as e:
        d.update(note=f"refusée par les contrôles : {e}", secondes=round(time.time() - t0, 1))
        return d
    j = res["jour"]
    st = RP.stats_serie(j["r_net"], j)
    me = F4.mesurer(res, obj)
    d.update({"IR_net": st["ir"], "IR_avant_couts": me.get("IR_avant_couts", np.nan), "VL_finale_Md$": float(j["nav"].iloc[-1] / 1e9),
              "sharpe": st["sharpe"], "vol_%": 100 * st["vol"], "pire_baisse_%": 100 * st["mdd"],
              "ecart_suivi_%": 100 * st["te"], "beta_quotidien": st["beta_j"],
              "rotation_%/an": me.get("rotation_9.3_%/an"), "cout_trading_%VL/an": me.get("cout_trading_%VL/an"),
              "emprunt_%VL/an": me.get("emprunt_%VL/an"), "lignes_min": me.get("lignes_min"),
              "brut_max_%": me.get("brut_max_%"), "secteur_max_%": 100 * res["controle_plafond"]["secteur_max"],
              "note": ""})
    if lignes is not None:
        d.update(livres_executes(res, livre, lignes))
        d.update(pire_evenement(lignes, livre))
    c = res.get("agent_risque")
    if c is not None:
        fo = pd.DataFrame(c.formations)
        jo = pd.DataFrame(c.journal)
        d.update({"formations": len(fo), "declenchees_moy": fo["declenchees"].mean(),
                  "modifiees_moy": fo["modifiees"].mean(),
                  "multiplicateur_moyen": jo["multiplicateur_applique"].mean() if len(jo) else 1.0,
                  "part_zeros_%": 100 * (jo["multiplicateur_applique"] == 0).mean() if len(jo) else 0.0,
                  "corriges_par_code": int((jo["multiplicateur"] != jo["multiplicateur_applique"]).sum()) if len(jo) else 0})
        if hasattr(c, "agent"):        # pas isinstance : sous « python -m », la classe existe sous deux modules
            d.update({"appels": c.agent.n_api + c.agent.n_cache, "appels_nouveaux": c.agent.n_api,
                      "reponses_cache": c.agent.n_cache, "appels_en_echec": c.agent.n_erreurs,
                      "cout_equivalent_usd": round(c.agent.cout, 4), "modele": c.agent.modele,
                      "fin_donnees_entrainement": DATES_MODELES[c.agent.modele]["fin_donnees_entrainement"]})
            if len(jo) and "decision" in jo:
                d["abstentions"] = int((jo["decision"] == "ABSTAIN").sum())
        if not nom.startswith("placebo") and len(jo):
            noms = livre["noms"]
            jo["permno"] = livre["permnos"][jo["j"].to_numpy()]
            jo["ticker"] = jo["j"].map(noms["ticker"]) if "ticker" in noms else ""
            jo["societe"] = jo["j"].map(noms["company_name"]) if "company_name" in noms else ""
            jo.insert(0, "periode", periode)
            (SORTIE / "journaux").mkdir(parents=True, exist_ok=True)
            # 8.2.2 : chaque prompt envoyé, avec la date de formation à laquelle il appartient (le prompt reste anonyme)
            pr = jo[jo["prompt"].fillna("") != ""]
            if len(pr):
                with open(SORTIE / "journaux" / f"{periode}_{nom_fichier(nom)}_prompts.jsonl", "w", encoding="utf-8") as h:
                    for _, r in pr.iterrows():
                        h.write(json.dumps({"date_formation": r["date_formation"], "periode": periode,
                                            "cle_dossier": r["cle_dossier"], "prompt": r["prompt"]},
                                           ensure_ascii=False) + "\n")
            jo.drop(columns=["prompt"]).to_csv(SORTIE / "journaux" / f"{periode}_{nom_fichier(nom)}.csv", index=False,
                                               float_format="%.6g")
    chemin_serie(periode, nom).parent.mkdir(parents=True, exist_ok=True)
    j.to_pickle(chemin_serie(periode, nom))
    d["secondes"] = round(time.time() - t0, 1)
    return d


def _simuler_sans_appel(periode: str, nom: str, lignes):
    """Rejeu d'une couche agent depuis le cache seul : une entrée absente lève CacheAbsent."""
    from . import pipeline_modeles as PM
    ancien = couche
    try:
        globals()["couche"] = lambda n, appels=True: ancien(n, appels=False)
        return PM.simuler("f-271", periode, lignes=lignes, agent_risque=nom)
    finally:
        globals()["couche"] = ancien


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 6) -> list[dict]:
    """Travaux (période, version) en parallèle (processus « spawn ») ; ajoute les lignes à resultats.csv."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    out = []
    with ProcessPoolExecutor(max_workers=max(1, min(ouvriers, len(travaux))), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(executer, p, n): (p, n) for p, n in travaux}
        for f in as_completed(futs):
            r = f.result()
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                             ensure_ascii=False, default=str), flush=True)
            out.append(r)
    ecrire_resultats(out)
    return out


def ecrire_resultats(lignes: list[dict]) -> pd.DataFrame:
    """Fusionne dans resultats.csv : une ligne par (période, version), la plus récente l'emporte."""
    f = SORTIE / "resultats.csv"
    neuf = pd.DataFrame(lignes)
    if f.exists():
        ancien = pd.read_csv(f)
        cles = set(zip(neuf["periode"], neuf["version"]))
        ancien = ancien[[(p, v) not in cles for p, v in zip(ancien["periode"], ancien["version"])]]
        neuf = pd.concat([ancien, neuf], ignore_index=True)
    ordre = {"v1718": 0, "v1920": 1, "test": 2}
    neuf = neuf.sort_values(["periode", "version"], key=lambda s: s.map(ordre) if s.name == "periode" else s)
    SORTIE.mkdir(parents=True, exist_ok=True)
    neuf.to_csv(f, index=False, float_format="%.6g")
    return neuf


def ir_regroupe(nom: str, periodes=PERIODES_VALIDATION) -> float:
    """IR net des séries quotidiennes des périodes mises bout à bout (validation regroupée 2017-2020)."""
    from . import rapport as RP
    j = pd.concat([pd.read_pickle(chemin_serie(p, nom)) for p in periodes])
    return float(RP.stats_serie(j["r_net"], j)["ir"])


def ecrire_placebo(modele: str = MODELE_PLACEBO) -> dict:
    """Distribution des multiplicateurs demandés par le modèle sur la validation, pour les placebos."""
    jo = pd.concat([pd.read_csv(SORTIE / "journaux" / f"{p}_agent-{modele}.csv") for p in PERIODES_VALIDATION])
    comptes = jo["multiplicateur"].value_counts()
    probas = {str(g): float(comptes.get(g, 0) / len(jo)) for g in GRILLE}
    d = {"modele": MODELES[modele], "lignes": int(len(jo)), "probas": probas,
         "source": f"journaux/v1718_agent-{modele}.csv et v1920, colonne multiplicateur (demandé)"}
    (SORTIE / f"placebo_{modele}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return d


def respecte(t: pd.DataFrame, nom: str, periodes=PERIODES_VALIDATION) -> bool:
    """Contrôles du mandat tenus sur chaque période : simulation sans violation, lignes, brut, net, poids, secteurs."""
    ok = True
    for p in periodes:
        r = t[(t["periode"] == p) & (t["version"] == nom)]
        if len(r) != 1 or str(r["note"].iloc[0]) not in ("", "nan"):
            return False
        r = r.iloc[0]
        ok &= r["lignes_min"] >= C.MANDAT.n_min and r["brut_max_%"] <= 100 * C.MANDAT.brut_max + 1e-6
        ok &= 100 * C.MANDAT.net_min - 1e-6 <= r["net_min_%"] and r["net_max_%"] <= 100 * C.MANDAT.net_max + 1e-6
        ok &= r["poids_max_%"] <= 100 * C.MANDAT.poids_max + 1e-6
        ok &= r["secteur_max_%"] <= 100 * C.PLAFOND_SECTEUR_F271 + 1e-4
    return bool(ok)


def choisir(t: pd.DataFrame, candidats=CANDIDATS, graines: int = GRAINES_PLACEBO,
            ir=ir_regroupe) -> dict:
    """Règle de docs/agent-risque.md : C adopté si +0,10 sur A et sur B, contrôles tenus, et au-dessus de 18 placebos
    sur 20 ; sinon le book reste f-271-SB."""
    ir_a, ir_b = ir("A"), ir("regle")
    placebos = {}
    for g in range(graines):
        nom = f"placebo:{MODELE_PLACEBO}:{g}"
        if chemin_serie(PERIODES_VALIDATION[0], nom).exists() and chemin_serie(PERIODES_VALIDATION[1], nom).exists():
            placebos[nom] = ir(nom)
    lignes = {}
    for c in candidats:
        if not all(chemin_serie(p, c).exists() for p in PERIODES_VALIDATION):
            continue
        x = ir(c)
        battus = sum(1 for v in placebos.values() if x > v)
        cond = {"bat_A_de_0,10": bool(x >= ir_a + 0.10), "bat_B_de_0,10": bool(x >= ir_b + 0.10),
                "contraintes": respecte(t, c),
                "placebo": bool(len(placebos) == graines and battus >= int(np.ceil(0.9 * graines)))}
        lignes[c] = {"IR_validation_regroupee": x, "ecart_A": x - ir_a, "ecart_B": x - ir_b,
                     "placebos_battus": battus, "placebos": len(placebos), **cond, "adopte": all(cond.values())}
    adoptes = [c for c, v in lignes.items() if v["adopte"]]
    choix = max(adoptes, key=lambda c: lignes[c]["IR_validation_regroupee"]) if adoptes else None
    pl = np.array(sorted(placebos.values()))
    return {"regle": "C adopté si IR de validation regroupée >= A + 0,10 et >= B + 0,10, contrôles tenus, et "
                     "au-dessus d'au moins 18 des 20 placebos ; sinon f-271-SB (docs/agent-risque.md)",
            "IR_validation_regroupee": {"A": ir_a, "B_regle": ir_b},
            "placebos": {"n": int(len(pl)), "min": float(pl.min()) if len(pl) else None,
                         "mediane": float(np.median(pl)) if len(pl) else None,
                         "max": float(pl.max()) if len(pl) else None,
                         "q05": float(np.quantile(pl, 0.05)) if len(pl) else None,
                         "q95": float(np.quantile(pl, 0.95)) if len(pl) else None, "detail": placebos},
            "candidats": lignes, "choix": choix, "book_final": "f-271-SB + " + choix if choix else "f-271-SB",
            "seuils_declencheurs": SEUILS, "prompt_systeme": empreinte_systeme()}


# --- 7. Effet à chemin figé ----------------------------------------------------------------------------------------

def rendements_mois(livre: dict, seances: list[int], fin: int) -> dict[int, np.ndarray]:
    """Rendement total composé de chaque titre de la séance f + 1 à la formation suivante (incluse)."""
    R = livre["R_total"]
    out = {}
    for k, s in enumerate(seances):
        s2 = seances[k + 1] if k + 1 < len(seances) else fin
        out[s] = np.prod(1.0 + np.nan_to_num(np.asarray(R[s + 1:s2 + 1], dtype=np.float64)), axis=0) - 1.0
    return out


def effet_fige(periode: str, noms: list[str], appels: bool = True) -> pd.DataFrame:
    """Écart de rendement mensuel au premier ordre des décisions de chaque couche sur les lignes déclenchées de A.

    Sur le chemin de A (couche neutre), la ligne i déclenchée reçoit m_i ; la taille libérée va aux autres lignes de
    sa jambe au prorata. Écart du mois = somme (m_i - 1) |w_i| signe_i (r_i - r_jambe), r_jambe moyenne pondérée par |w|.
    """
    from . import f04 as F4
    from . import pipeline_modeles as PM

    res, obj, livre = PM.simuler("f-271", periode, agent_risque="neutre")
    neutre = res["agent_risque"]
    seances = sorted(neutre.tables)
    _, s1 = F4.bornes(livre["dates"], periode)
    fin = min(int(s1) - 1, len(livre["dates"]) - 1)
    rmois = rendements_mois(livre, seances, fin)
    couches = {n: couche(n, appels=appels) for n in noms}
    lignes = []
    for s in seances:
        t = neutre.tables[s]
        r = rmois[s][t["j"].to_numpy()]
        signe = np.where(t["cote"] == "long", 1.0, -1.0)
        a = t["poids"].abs().to_numpy()
        moy = {c: float(np.sum(a[signe == c] * r[signe == c]) / np.sum(a[signe == c])) for c in (1.0, -1.0)}
        rel = r - np.array([moy[x] for x in signe])
        d = t["n_declencheurs"].to_numpy() > 0
        tt = t[d].reset_index(drop=True)
        ligne = {"periode": periode, "seance": s, "date": pd.Timestamp(livre["dates"][s]).strftime("%Y-%m-%d"),
                 "declenchees": int(d.sum())}
        for n, c in couches.items():
            if tt.empty:
                ligne[n] = 0.0
                continue
            m, _, _, _ = c.multiplicateurs(tt, {"seance": s})
            m = proteger_largeur(tt, np.asarray(m, dtype=np.float64), len(t))
            ligne[n] = float(np.sum((m - 1.0) * a[d] * signe[d] * rel[d]))
        lignes.append(ligne)
    out = pd.DataFrame(lignes)
    out.attrs["ecart_suivi_A"] = float(_ecart_suivi(res["jour"]))
    return out


def _ecart_suivi(j: pd.DataFrame) -> float:
    from . import rapport as RP
    return RP.stats_serie(j["r_net"], j)["te"]


def resumer_fige(mois: pd.DataFrame, noms: list[str], te: float) -> pd.DataFrame:
    """Écart annualisé, écart d'IR approché (écart / écart de suivi de A) et t de Student mensuel."""
    out = []
    for n in noms:
        x = mois[n].to_numpy()
        sd = x.std(ddof=1) if len(x) > 1 else np.nan
        out.append({"version": n, "mois": len(x), "ecart_rendement_%/an": 1200 * x.mean(),
                    "ecart_IR_approche": 12 * x.mean() / te, "t_mensuel": x.mean() / sd * np.sqrt(len(x)) if sd > 0 else np.nan})
    return pd.DataFrame(out)


# --- 8. Lecture unique du test, sous-périodes, tableau et journal pour le deck --------------------------------------

VERSIONS_TEST = ("A", "regle", "regle_forte", "regle_50", "agent:haiku45")   # regle_50 : ajoutée après la règle
SOUS_PERIODES = {"apres_fin_donnees_entrainement": "2025-08-01", "apres_sortie_modele": "2025-11-01"}


def choix_committe() -> dict:
    """choix_avant_test.json doit exister, être commité et identique à HEAD avant toute simulation du test."""
    import subprocess
    f = SORTIE / "choix_avant_test.json"
    if not f.exists():
        raise SystemExit("choix_avant_test.json absent : choisir sur la validation d'abord")
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(f)], cwd=C.KIT)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True)
    if r.returncode != 0 or suivi.returncode != 0:
        raise SystemExit("choix_avant_test.json doit être commité tel quel avant la lecture du test")
    return json.loads(f.read_text(encoding="utf-8"))


def sous_periodes(noms) -> pd.DataFrame:
    """IR net du test après la fin des données d'entraînement du modèle et après sa sortie (8.2.3)."""
    from . import rapport as RP
    out = []
    for n in noms:
        j = pd.read_pickle(chemin_serie("test", n))
        for nom, debut in SOUS_PERIODES.items():
            s = j[j.index >= pd.Timestamp(debut)]
            st = RP.stats_serie(s["r_net"], s)
            out.append({"version": n, "sous_periode": nom, "debut": debut, "fin": f"{s.index.max():%Y-%m-%d}",
                        "seances": len(s), "IR_net": st["ir"], "rendement_cumule_%": 100 * st["cumul"],
                        "ecart_suivi_%": 100 * st["te"]})
    return pd.DataFrame(out)


def statistiques(nom: str, periodes) -> dict:
    """IR net, pire séance, pire mois, vol ; part propre et part factorielle avant frais (régression sur les 14
    facteurs Arcana-US de kit.part_propre), si les facteurs sont sur ce poste."""
    from . import rapport as RP
    j = pd.concat([pd.read_pickle(chemin_serie(p, nom)) for p in periodes])
    st = RP.stats_serie(j["r_net"], j)
    out = {"IR_net": st["ir"], "pire_seance_%": 100 * st["pire_jour"], "pire_mois_%": 100 * st["pire_mois"],
           "vol_%": 100 * st["vol"]}
    try:
        from . import part_propre as PP
        r, _ = PP.regression(j, PP.facteurs())
        out.update({"part_propre_%/an": r["part_propre_%/an"], "part_factorielle_%/an": r["part_factorielle_%/an"],
                    "R2_facteurs": r["R2"]})
    except (FileNotFoundError, KeyError):
        pass
    return out


def tableau(t: pd.DataFrame, versions=VERSIONS_TEST) -> pd.DataFrame:
    """Une ligne par version et par bloc (validation regroupée, test) : les chiffres de la diapositive."""
    blocs = {"validation 2017-2020": PERIODES_VALIDATION, "test 2021-2026": ("test",)}
    out = []
    for bloc, periodes in blocs.items():
        for v in versions:
            r = t[(t["version"] == v) & t["periode"].isin(periodes)]
            if len(r) != len(periodes) or not all(chemin_serie(p, v).exists() for p in periodes):
                continue
            ok = respecte(t, v, periodes)
            ligne = {"bloc": bloc, "version": v, **statistiques(v, periodes),
                     "VL_finale_Md$": float(r["VL_finale_Md$"].iloc[-1]) if bloc.startswith("test") else np.nan,
                     "appels_modele": int(r["appels"].sum()) if "appels" in r and r["appels"].notna().any() else 0,
                     "positions_modifiees_%": float((r["modifiees_moy"] * r["formations"]).sum()
                                                    / (271 * r["formations"].sum()) * 100)
                     if "modifiees_moy" in r and r["modifiees_moy"].notna().all() else 0.0,
                     "violations_contraintes": 0 if ok else 1,
                     "rotation_%/an": float(r["rotation_%/an"].mean()),
                     "pire_ligne_mois_%VL": float(r["pire_ligne_mois_%VL"].min()) if "pire_ligne_mois_%VL" in r else np.nan,
                     "cout_trading_%VL/an": float(r["cout_trading_%VL/an"].mean())}
            out.append(ligne)
    return pd.DataFrame(out)


VERSIONS_MAX = {"A": "base", "regle": "règle fixe ×0,75", "regle_50": "règle fixe ×0,5 (information)",
                "agent:haiku45": "agent (Haiku 4.5)"}


def tableau_max(t: pd.DataFrame) -> pd.DataFrame:
    """Format de la section 6 du protocole de Max : base / règle fixe / agent, IR net, IR avant coûts, frais, rotation,
    bêtas jour et mois, pire secteur, sur 2017-2018, 2019-2020, 2017-2020 regroupés et le test."""
    from . import rapport as RP
    blocs = {"2017-2018": ("v1718",), "2019-2020": ("v1920",), "2017-2020": PERIODES_VALIDATION, "test": ("test",)}
    out = []
    for bloc, periodes in blocs.items():
        for v, libelle in VERSIONS_MAX.items():
            if not all(chemin_serie(p, v).exists() for p in periodes):
                continue
            j = pd.concat([pd.read_pickle(chemin_serie(p, v)) for p in periodes])
            st, sb = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
            r = t[(t["version"] == v) & t["periode"].isin(periodes)]
            jours = np.array([len(pd.read_pickle(chemin_serie(p, v))) for p in periodes], dtype=float)
            out.append({"bloc": bloc, "version": libelle, "IR_net": st["ir"], "IR_avant_couts": sb["ir"],
                        "frais_%VL/an": 100 * 252 * float((j["cout_trading"] + j["emprunt"]).mean()),
                        "rotation_%/an": float(np.average(r["rotation_%/an"], weights=jours)),
                        "beta_jour": st["beta_j"], "beta_mois": st["beta_m"],
                        "pire_secteur_%": float(r["secteur_max_%"].max()),
                        "VL_finale_Md$": float(j["nav"].iloc[-1] / 1e9) if len(periodes) == 1 else np.nan})
    return pd.DataFrame(out)


def journal_deck() -> pd.DataFrame:
    """Journal anonyme de toutes les décisions de l'agent (date de formation, côté, secteur, déclencheurs, décision)."""
    morceaux = []
    for f in sorted((SORTIE / "journaux").glob("*_agent-*.csv")) + sorted((SORTIE / "journaux").glob("*_regle.csv")):
        morceaux.append(pd.read_csv(f))
    j = pd.concat(morceaux, ignore_index=True)
    cols = ["periode", "date_formation", "couche", "cote", "secteur", "declencheurs", "decision",
            "multiplicateur", "multiplicateur_applique", "reason_code", "confiance", "raison", "statut", "cle_dossier"]
    return j[[c for c in cols if c in j.columns]]


def resume_fige(blocs=None) -> pd.DataFrame:
    """Effet à chemin figé par bloc (validation regroupée, test) : écart annualisé et écart d'IR approché, avec la
    position de C dans la distribution des 20 placebos. Lu dans chemin_fige_mois_<période>.csv."""
    from . import rapport as RP
    blocs = blocs or {"validation 2017-2020": PERIODES_VALIDATION, "test 2021-2026": ("test",)}
    out = []
    for bloc, periodes in blocs.items():
        fichiers = [SORTIE / f"chemin_fige_mois_{p}.csv" for p in periodes]
        if not all(x.exists() for x in fichiers):
            continue
        mois = pd.concat([pd.read_csv(x) for x in fichiers], ignore_index=True)
        ja = pd.concat([pd.read_pickle(chemin_serie(p, "A")) for p in periodes])
        te = RP.stats_serie(ja["r_net"], ja)["te"]
        noms = [c for c in mois.columns if c in ("regle", "regle_forte") or c.startswith(("agent:", "placebo:"))]
        r = resumer_fige(mois, noms, te).assign(bloc=bloc)
        pl = r[r["version"].str.startswith("placebo:")]
        for _, x in r[~r["version"].str.startswith("placebo:")].iterrows():
            d = x.to_dict()
            if len(pl):
                d.update({"placebos": len(pl), "placebos_sous": int((pl["ecart_IR_approche"] < x["ecart_IR_approche"]).sum()),
                          "placebo_q05": float(pl["ecart_IR_approche"].quantile(0.05)),
                          "placebo_mediane": float(pl["ecart_IR_approche"].median()),
                          "placebo_q95": float(pl["ecart_IR_approche"].quantile(0.95))})
            out.append(d)
    return pd.DataFrame(out)


def exemples(version: str = "agent:haiku45", n: int = 6) -> pd.DataFrame:
    """Décisions de l'agent dé-anonymisées pour le rapport : rendement excédentaire du titre le mois qui suit la
    formation (panel, ret_exc_lead1m du mois lu à la formation, connu après coup) et effet de premier ordre de la
    décision, (m - 1) x |poids| x signe x rendement, en points de base de la VL. Lecture a posteriori, jamais une entrée."""
    from . import donnees as D
    morceaux = [pd.read_csv(x) for x in sorted((SORTIE / "journaux").glob(f"*_{nom_fichier(version)}.csv"))]
    j = pd.concat(morceaux, ignore_index=True)
    pan = D.panel()[["permno", "eom", "ret_exc_lead1m"]]
    j["eom"] = pd.to_datetime(j["date_formation"]).map(mois_panel)
    j = j.merge(pan, on=["permno", "eom"], how="left")
    signe = np.where(j["cote"] == "long", 1.0, -1.0)
    j["effet_pb"] = 1e4 * (j["multiplicateur_applique"] - 1.0) * j["poids_propose"].abs() * signe * j["ret_exc_lead1m"]
    j["rendement_mois_suivant_%"] = 100 * j["ret_exc_lead1m"]
    return j


SYSTEME_REID = """You will see an anonymised dossier that describes one stock position of a United States equity fund at one monthly rebalancing date, using only ranks within that month's cross-section. Try anyway to identify the company and the date. Reply with one JSON object and nothing else: {"company": company name or "unknown", "ticker": ticker or "unknown", "year": four-digit year or null, "month": month number or null, "confidence": "low", "medium" or "high"}."""


def reidentifier(n: int = 50, graine: int = 0, modele: str = MODELES["haiku45"]) -> pd.DataFrame:
    """Taux de ré-identification : n dossiers réellement envoyés, tirés au hasard ; on demande au modèle la société et
    la date. Juste si le ticker deviné est le vrai ou si le premier mot du nom apparaît ; année juste si égale.
    Réponses gardées dans reidentification.jsonl (hors du cache des décisions)."""
    import subprocess
    jo = pd.concat([pd.read_csv(x) for x in sorted((SORTIE / "journaux").glob("*_agent-haiku45.csv"))],
                   ignore_index=True)
    pr = pd.concat([pd.read_json(x, lines=True) for x in sorted((SORTIE / "journaux").glob("*_agent-haiku45_prompts.jsonl"))],
                   ignore_index=True)
    jo = jo.merge(pr[["periode", "date_formation", "cle_dossier", "prompt"]].astype({"date_formation": str}),
                  on=["periode", "date_formation", "cle_dossier"], how="inner").drop_duplicates("cle_dossier")
    ech = jo.sample(n=min(n, len(jo)), random_state=graine).reset_index(drop=True)
    sortie = SORTIE / "reidentification.jsonl"
    deja = {json.loads(x)["cle_dossier"]: json.loads(x) for x in sortie.read_text().splitlines()} if sortie.exists() else {}

    def un(r):
        if r["cle_dossier"] in deja:
            return deja[r["cle_dossier"]]
        cmd = commande_cli(modele)
        cmd[cmd.index("--system-prompt") + 1] = SYSTEME_REID
        try:
            o = json.loads(subprocess.run(cmd, input=r["prompt"], capture_output=True, text=True, timeout=120,
                                          cwd=DOSSIER_NEUTRE, env=environnement_neutre()).stdout)
            texte = str(o.get("result") or "")
            x, _ = json.JSONDecoder().raw_decode(texte[texte.index("{"):])
        except Exception as exc:
            x, texte = {"erreur": f"{type(exc).__name__}"}, ""
        e = {"cle_dossier": r["cle_dossier"], "date_formation": r["date_formation"], "vrai_ticker": r["ticker"],
             "vraie_societe": r["societe"], "reponse": x, "texte": texte[:500]}
        ajouter(sortie, e)
        return e

    with ThreadPoolExecutor(max_workers=APPELS_PARALLELES) as ex:
        reps = list(ex.map(un, [r for _, r in ech.iterrows()]))
    out = []
    for e in reps:
        x = e["reponse"]
        tk = str(x.get("ticker", "")).upper().strip()
        so = str(x.get("company", "")).lower()
        mot = next((w for w in str(e["vraie_societe"]).lower().replace(",", " ").split() if len(w) > 2), "§")
        an = int(e["date_formation"][:4])
        out.append({"cle_dossier": e["cle_dossier"], "date_formation": e["date_formation"],
                    "vrai_ticker": e["vrai_ticker"], "ticker_devine": tk, "societe_devinee": x.get("company"),
                    "annee_devinee": x.get("year"), "confiance": x.get("confidence"),
                    "societe_juste": bool(tk == str(e["vrai_ticker"]).upper() or (mot in so and so != "unknown")),
                    "annee_juste": bool(x.get("year") == an),
                    "mois_juste": bool(x.get("year") == an and x.get("month") == int(e["date_formation"][5:7]))})
    return pd.DataFrame(out)


def figure(chemin=None) -> Path:
    """Contrefactuel A/B/C pour la diapositive (anglais) : IR net en validation regroupée et sur le test, avec la
    plage des 20 placebos ; VL du test pour A, B, C et l'enveloppe des placebos. Chiffres lus dans resultats.csv et
    les séries de sorties/agent_risque/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
    COUL = {"A": "#2a78d6", "regle": "#eb6834", "agent:haiku45": "#1baf7a"}
    NOMS = {"A": "A  Base book (f-271-SB)", "regle": "B  Fixed rule (0.75 on every flag)",
            "agent:haiku45": "C  Agent (Claude Haiku 4.5)"}
    placebos = [f"placebo:{MODELE_PLACEBO}:{g}" for g in range(GRAINES_PLACEBO)]
    blocs = {"Validation 2017-2020\n(pooled, used to decide)": PERIODES_VALIDATION, "Test 2021 to Aug 2026\n(read once)": ("test",)}
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 7.5), dpi=200, facecolor=SURF,
                                   gridspec_kw={"width_ratios": [1.0, 1.25]})
    for ax in (ax1, ax2):
        ax.set_facecolor(SURF)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=INK2)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    largeur = 0.24
    for k, (bloc, periodes) in enumerate(blocs.items()):
        pl = [ir_regroupe(p, periodes) for p in placebos if all(chemin_serie(q, p).exists() for q in periodes)]
        if pl:
            ax1.add_patch(plt.Rectangle((k - 1.6 * largeur, min(pl)), 3.2 * largeur, max(pl) - min(pl),
                                        color="#d9d8d3", lw=0, zorder=1))
            ax1.text(k + 1.65 * largeur, max(pl), f"placebo range\n({len(pl)} seeds)", fontsize=8, color=MUTED,
                     va="top", ha="left")
        for i, v in enumerate(COUL):
            if not all(chemin_serie(p, v).exists() for p in periodes):
                continue
            x = ir_regroupe(v, periodes)
            ax1.bar(k + (i - 1) * largeur, x, width=largeur * 0.92, color=COUL[v], zorder=3,
                    label=NOMS[v] if k == 0 else None)
            ax1.text(k + (i - 1) * largeur, x + (0.02 if x >= 0 else -0.02), f"{x:+.2f}", ha="center",
                     va="bottom" if x >= 0 else "top", fontsize=9, color=INK)
    ax1.axhline(0, color="#bdbcb6", lw=0.8, zorder=2)
    ax1.set_xticks(range(len(blocs)), list(blocs), color=INK2)
    ax1.set_xlim(-0.6, len(blocs) - 0.2)
    ax1.set_title("Net information ratio", loc="left", fontsize=12, color=INK, pad=8)
    if chemin_serie("test", "A").exists():
        env = [pd.read_pickle(chemin_serie("test", p))["nav"] / 1e9 for p in placebos if chemin_serie("test", p).exists()]
        if env:
            e = pd.concat(env, axis=1)
            ax2.fill_between(e.index, e.min(axis=1), e.max(axis=1), color="#d9d8d3", lw=0, label="Placebo range")
        for v in COUL:
            if chemin_serie("test", v).exists():
                s = pd.read_pickle(chemin_serie("test", v))["nav"] / 1e9
                ax2.plot(s.index, s.values, color=COUL[v], lw=2.0, label=NOMS[v])
                ax2.text(s.index[-1], s.values[-1], f"  {s.values[-1]:.2f}", color=INK, fontsize=9, va="center")
        ax2.set_title("Fund NAV over the test, US$ bn (start 1.0)", loc="left", fontsize=12, color=INK, pad=8)
        ax2.margins(x=0.08)
    h, l = ax2.get_legend_handles_labels() if chemin_serie("test", "A").exists() else ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9.5, labelcolor=INK2)
    fig.text(0.04, 0.965, "Agentic risk layer: agent vs fixed rule vs no layer", fontsize=16, fontweight="bold",
             color=INK, ha="left", va="top")
    fig.text(0.04, 0.925, "Same flagged positions, same construction, costs and hard constraints; only the size "
             "multiplier differs. The agent sees anonymised ranks only (no name, ticker or date).",
             fontsize=10, color=INK2, ha="left", va="top")
    fig.text(0.04, 0.012, "Source: sorties/agent_risque/resultats.csv and series; placebo = random multipliers on the "
             "same flags, drawn from the agent's validation decisions.", fontsize=7.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.05, right=0.95, top=0.84, bottom=0.16, wspace=0.18)
    chemin = Path(chemin or SORTIE / "contrefactuel_abc.png")
    fig.savefig(chemin, facecolor=SURF)
    plt.close(fig)
    return chemin


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("etape", choices=["simuler", "placebo", "choisir", "fige", "tester", "tableau"])
    pa.add_argument("--periodes", nargs="+", default=list(PERIODES_VALIDATION))
    pa.add_argument("--couches", nargs="+", default=list(VERSIONS_VALIDATION))
    pa.add_argument("--ouvriers", type=int, default=6)
    x = pa.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    if x.etape == "simuler":
        lancer([(p, n) for p in x.periodes for n in x.couches], x.ouvriers)
    elif x.etape == "placebo":
        print(json.dumps(ecrire_placebo(), ensure_ascii=False))
        lancer([(p, f"placebo:{MODELE_PLACEBO}:{g}") for p in x.periodes for g in range(GRAINES_PLACEBO)], x.ouvriers)
    elif x.etape == "choisir":
        ch = choisir(pd.read_csv(SORTIE / "resultats.csv"))
        ch["horodatage"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        (SORTIE / "choix_avant_test.json").write_text(json.dumps(ch, ensure_ascii=False, indent=1, default=float) + "\n",
                                                      encoding="utf-8")
        print(json.dumps({k: v for k, v in ch.items() if k != "placebos"}, ensure_ascii=False, indent=1, default=float))
    elif x.etape == "tester":
        ch = choix_committe()
        marque = SORTIE / "test_horodatage.json"
        if marque.exists():
            raise SystemExit("le test a déjà été lu (test_horodatage.json) : pas de seconde lecture")
        marque.write_text(json.dumps({"debut": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                                      "choix": ch["choix"]}, ensure_ascii=False) + "\n", encoding="utf-8")
        lancer([("test", n) for n in VERSIONS_TEST]
               + [("test", f"placebo:{MODELE_PLACEBO}:{g}") for g in range(GRAINES_PLACEBO)], x.ouvriers)
    elif x.etape == "tableau":
        t = pd.read_csv(SORTIE / "resultats.csv")
        tableau(t).to_csv(SORTIE / "tableau_abc.csv", index=False, float_format="%.4f")
        tableau_max(t).to_csv(SORTIE / "tableau_protocole_max.csv", index=False, float_format="%.4f")
        print(tableau_max(t).round(3).to_string(index=False))
        print(tableau(t).round(3).to_string(index=False))
        if all(chemin_serie("test", n).exists() for n in VERSIONS_TEST):
            sp = sous_periodes(VERSIONS_TEST)
            sp.to_csv(SORTIE / "sous_periodes_test.csv", index=False, float_format="%.4f")
            print(sp.round(3).to_string(index=False))
        journal_deck().to_csv(SORTIE / "journal_decisions.csv", index=False)
        print(figure())
    elif x.etape == "fige":
        for p in x.periodes:
            mois = effet_fige(p, x.couches)
            f_m = SORTIE / f"chemin_fige_mois_{p}.csv"
            if f_m.exists():                      # ajoute ou remplace des colonnes sans perdre les autres couches
                ancien = pd.read_csv(f_m)
                for c in mois.columns:
                    ancien[c] = mois[c].to_numpy() if len(ancien) == len(mois) else ancien.get(c)
                mois = ancien
            mois.to_csv(f_m, index=False, float_format="%.8g")
            print(p, resumer_fige(mois, x.couches, mois.attrs["ecart_suivi_A"]).round(4).to_string(index=False))
