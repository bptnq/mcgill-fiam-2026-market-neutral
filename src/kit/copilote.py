"""Copilote du gérant (démo live de la finale McGill-FIAM, 29/10) : une question en anglais, le livre reconstruit.

    bash demo/copilote.sh "What if we cap Utilities at 5%?"
    bash demo/copilote.sh --rejouer                       # les 8 questions de démo, une par une
    PYTHONPATH=src python -m kit.copilote preparer        # précalcul de la formation d'août 2026 (≈ 20 s)

Chaîne d'une question :
1. un LLM (Claude Sonnet 5.5 par `claude -p`, repli Haiku 4.5) traduit la phrase en JSON de changements ; il ne
   calcule rien et ne juge rien, il traduit, même une demande hors mandat ;
2. le code confronte chaque changement à une liste blanche fermée avec bornes (LISTE_BLANCHE) et refuse le reste avec
   un message clair : l'IA ne peut pas sortir du mandat ;
3. le code reconstruit la cible de f-271-SB sur la dernière formation (2 août 2026 au soir, livre tenu le 3, tranches
   jusqu'au 5 août, dernière date du Portfolio 65 dans Arcana), avec la cible plafonnée de equipe
   (contraintes_finale.cibles_plafonnees), généralisée ici à un plafond par secteur et à des bornes sur les proxies de
   style de sorties/pod_neutre ; sans changement, elle redonne la cible du gel au bit près ;
4. controles.verifier_livre et les contrôles du copilote vérifient le livre ; avant / après, coûts mesurés avec
   agent_contraintes (score alpha, coût de transaction), commentaire de 3 phrases dont chaque nombre est retrouvé par
   agent_desk.chiffres_non_verifies (sinon un commentaire écrit par le code le remplace) ;
5. tableau en terminal et page HTML autonome sorties/copilote/demo.html.

Le book f-271-SB, le gel et config.py ne changent pas : tout se passe sur une copie en mémoire de la formation.
Outil live sur le livre actuel, pas un backtest : la date de coupure du LLM ne pose pas de problème ici.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import pickle
import re
import sys
import time
import warnings
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config as C

SORTIE = C.SORTIES / "copilote"
CACHE_LLM = SORTIE / "cache" / "llm.jsonl"            # réponses du modèle, par empreinte (agent_desk.appeler)
CACHE_RES = SORTIE / "cache" / "resultats.jsonl"      # résultats chiffrés, par empreinte des changements acceptés
TRAVAIL = C.CACHE / "copilote"
FORMATION = TRAVAIL / "formation_2026-08.pkl"
NEUTRE = Path(os.environ.get(
    "COPILOTE_NEUTRE",
    "/tmp/tmp/scratchpad/neutre"))
MODELE = "claude-sonnet-5-5"
REPLI = "claude-haiku-4-5-20251001"
EFFORT = "low"
BUDGET_USD = 10.0                    # équivalent API, plafond de agent_desk.appeler sur le cache du copilote
VERSION = "copilote-1"               # entre dans l'empreinte des résultats : la changer invalide le cache
PROXIES = ("quality", "growth", "earnings_yield", "leverage", "liquidity")      # ordre de sorties/pod_neutre
STYLES_KIT = ("size", "value", "momentum", "low_volatility")                   # attribution.STYLES, neutres
STYLES = PROXIES + STYLES_KIT
SELECTEURS = ("most_net_short", "most_net_long", "largest_short_gross", "largest_long_gross")
MARGE_PROXY = 0.005                  # marge numérique du contrôle des proxies (sorties/pod_neutre/REGLE.md)
TOL_BETA = 0.005                     # écart toléré entre bêta ex ante du livre et bêta visé
EPS = 1e-6


# --- 1. Liste blanche ---------------------------------------------------------------------------------------------

NOMS_SECTEURS = {10: "Energy", 15: "Materials", 20: "Industrials", 25: "Consumer Discretionary",
                 30: "Consumer Staples", 35: "Health Care", 40: "Financials", 45: "Information Technology",
                 50: "Communication Services", 55: "Utilities", 60: "Real Estate"}
ALIAS_SECTEURS = {"tech": 45, "technology": 45, "it": 45, "infotech": 45, "health": 35, "healthcare": 35,
                  "pharma": 35, "comms": 50, "communication": 50, "communications": 50, "telecom": 50,
                  "media": 50, "staples": 30, "consumerstaples": 30, "discretionary": 25, "consumerdisc": 25,
                  "realestate": 60, "reits": 60, "reit": 60, "banks": 40, "financial": 40, "utility": 55,
                  "industrial": 20, "material": 15, "oil": 10, "oilandgas": 10}
ALIAS_STYLES = {"earningsyield": "earnings_yield", "ey": "earnings_yield", "value": "value", "lowvol": "low_volatility",
                "lowvolatility": "low_volatility", "minvol": "low_volatility", "mom": "momentum", "size": "size",
                "smallcap": "size", "qmj": "quality", "profitability": "quality"}

# param -> (champs requis, borne basse, borne haute, unité affichée, phrase de la borne)
LISTE_BLANCHE = {
    "sector_cap": (("sector",), 0.0, 0.20, "pct", "a sector cap must lie between 0% and 20% of NAV (the mandate "
                                                   "allows 20%)"),
    "beta_target": ((), -0.10, 0.10, "beta", "the ex-ante beta target must lie between -0.10 and +0.10 (team "
                                              "risk limit)"),
    "names": ((), 200, 500, "int", "the mandate requires 200 to 500 names, longs and shorts together"),
    "gross": ((), 0.50, 2.00, "pct", "gross exposure must lie between 50% and 200% of NAV (mandate: at most "
                                     "200%)"),
    "style_bound": (("style",), 0.0, 2.0, "sd", "a style bound must lie between 0 and 2 standard deviations"),
    "style_scale": (("style",), 0.0, 1.0, "frac", "a style tilt can be scaled between 0 (removed) and 1 (kept)"),
    "shock_sector": (("sector",), -0.50, 0.50, "pct", "a sector shock must lie between -50% and +50%"),
    "shock_style": (("style",), -0.50, 0.50, "pct", "a style shock must lie between -50% and +50% per standard "
                                                    "deviation"),
    "shock_market": ((), -0.50, 0.50, "pct", "a market shock must lie between -50% and +50%"),
}
CHOCS = ("shock_sector", "shock_style", "shock_market")

# demandes hors liste blanche reconnues : message du refus (le code les refuse, quelle que soit la formulation)
INTERDITS = {
    "single_name_weight": "Single-name weights are not a copilot parameter: the mandate caps every name at 5% of "
                          "NAV, and names are picked by the model, not by request.",
    "position": "Single-name positions are not a copilot parameter: the mandate caps every name at 5% of NAV, and "
                "names are picked by the model, not by request.",
    "short_market_cap_floor": "The short floor is a mandate rule: a stock can be shorted only if its market cap is "
                              "at least US$500m at formation. It is not a copilot parameter.",
    "short_floor": "The short floor is a mandate rule: a stock can be shorted only if its market cap is at least "
                   "US$500m at formation. It is not a copilot parameter.",
    "net_exposure": "Net exposure is a mandate limit (between -50% and +50% of NAV) and follows from the beta "
                    "target; it is not a copilot parameter.",
    "leverage": "Leverage is bounded by the mandate (gross at most 200%); use the gross parameter.",
    "max_weight": "The 5% cap per name is a mandate rule, not a copilot parameter.",
    "liquidity_cap": "The 0.25-day volume cap per position is a team liquidity rule, not a copilot parameter.",
    "remove_sector_cap": "Sector caps can be moved between 0% and 20% of NAV, not removed: the team's risk limit "
                         "applies to every GICS sector.",
}
SECTEUR_INTERDIT = "Sector caps above 20% are outside the mandate."
# où vit la règle dans le code (affiché sous un refus)
REGLES_CODE = {
    "singlenameweight": "config.MANDAT.poids_max = 0.05, checked by controles.verifier_livre",
    "position": "config.MANDAT.poids_max = 0.05, checked by controles.verifier_livre",
    "maxweight": "config.MANDAT.poids_max = 0.05, checked by controles.verifier_livre",
    "shortmarketcapfloor": "config.MANDAT.plancher_short_me = 500 (US$m), checked by controles.verifier_livre",
    "shortfloor": "config.MANDAT.plancher_short_me = 500 (US$m), checked by controles.verifier_livre",
    "netexposure": "config.MANDAT.net_min, net_max = -0.50, +0.50, checked by controles.verifier_livre",
    "leverage": "config.MANDAT.brut_max = 2.00, checked by controles.verifier_livre",
    "names": "config.MANDAT.n_min, n_max = 200, 500, checked by controles.verifier_livre",
    "gross": "config.MANDAT.brut_max = 2.00, checked by controles.verifier_livre",
    "sectorcap": "copilote.LISTE_BLANCHE: sector caps between 0% and 20% of NAV",
    "betatarget": "copilote.LISTE_BLANCHE: beta target between -0.10 and +0.10",
}


def cle(texte) -> str:
    """Forme comparable d'un nom : minuscules, lettres et chiffres seulement."""
    return re.sub(r"[^a-z0-9]", "", str(texte or "").lower())


def secteur_de(nom) -> int | str | None:
    """Code GICS d'un nom de secteur (alias compris), « all », un sélecteur, ou None."""
    k = cle(nom)
    if k in ("all", "every", "allsectors", "eachsector", "everysector"):
        return "all"
    for s in SELECTEURS:
        if k == cle(s):
            return s
    for g, n in NOMS_SECTEURS.items():
        if k == cle(n):
            return g
    return ALIAS_SECTEURS.get(k)


def style_de(nom) -> str | None:
    k = cle(nom)
    for s in STYLES:
        if k == cle(s):
            return s
    return ALIAS_STYLES.get(k)


def montrer(param: str, v) -> str:
    """Valeur d'un changement dans son unité."""
    if v is None:
        return "?"
    u = LISTE_BLANCHE.get(param, (None, None, None, ""))[3]
    if u == "pct":
        return f"{100 * v:+.0f}%" if param in CHOCS else f"{100 * v:.0f}%"
    if u == "beta":
        return f"{v:+.2f}"
    if u == "int":
        return f"{int(round(v))}"
    if u == "frac":
        return f"x{v:.2f}"
    return f"{v:.2f}"


def valider(changements: list[dict]) -> tuple[list[dict], list[dict]]:
    """(acceptés normalisés, refus avec raison) ; la seule porte entre le texte du modèle et le livre."""
    acceptes, refus = [], []
    for brut in changements or []:
        c = brut if isinstance(brut, dict) else {"param": str(brut)}
        p = cle(c.get("param"))
        param = next((k for k in LISTE_BLANCHE if cle(k) == p), None)
        nom = str(c.get("param") or "?")
        if param is None:
            raison = next((m for k, m in INTERDITS.items() if cle(k) == p), None)
            raison = raison or (f"'{nom}' is not on the whitelist. The copilot can only change: "
                                + ", ".join(LISTE_BLANCHE) + ".")
            refus.append({"change": c, "reason": raison})
            continue
        champs, bas, haut, unite, phrase = LISTE_BLANCHE[param]
        v = c.get("value")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            refus.append({"change": c, "reason": f"{param}: the request gives no usable number, and {phrase}."})
            continue
        v = float(v)
        n = {"param": param, "value": v}
        if "sector" in champs:
            g = secteur_de(c.get("sector"))
            ok = g is not None and (g != "all" or param == "sector_cap") and (g not in SELECTEURS or param in CHOCS)
            if not ok:
                refus.append({"change": c, "reason": f"{param}: unknown sector '{c.get('sector')}'. Sectors: "
                                                     + ", ".join(NOMS_SECTEURS.values()) + "."})
                continue
            n["sector"] = g
        if "style" in champs:
            s = style_de(c.get("style"))
            if s is None or (param in ("style_bound", "style_scale") and s not in PROXIES):
                raison = (f"{param}: '{c.get('style')}' is held at zero by the team's neutrality rule (size, value, "
                          "momentum, low volatility); only quality, growth, earnings_yield, leverage and liquidity "
                          "can be bounded." if s in STYLES_KIT else
                          f"{param}: unknown style '{c.get('style')}'. Styles: " + ", ".join(STYLES) + ".")
                refus.append({"change": c, "reason": raison})
                continue
            n["style"] = s
        if unite == "int" and abs(v - round(v)) > 1e-9:
            refus.append({"change": c, "reason": f"{param}: {v:g} is not a whole number of names."})
            continue
        if not bas - 1e-12 <= v <= haut + 1e-12:
            raison = f"{param} = {montrer(param, v)} is outside its bounds: {phrase}."
            if param == "sector_cap" and v > haut:
                raison += " " + SECTEUR_INTERDIT
            refus.append({"change": c, "reason": raison})
            continue
        acceptes.append(n)
    return acceptes, refus


def decrire(n: dict) -> str:
    """Phrase anglaise d'un changement accepté."""
    p, v = n["param"], n["value"]
    sect = n.get("sector")
    nom_s = ("every sector" if sect == "all" else NOMS_SECTEURS.get(sect) or
             {"most_net_short": "the most net-short sector", "most_net_long": "the most net-long sector",
              "largest_short_gross": "the sector with the largest short leg",
              "largest_long_gross": "the sector with the largest long leg"}.get(sect, str(sect)))
    st = str(n.get("style", "")).replace("_", " ").capitalize()
    return {"sector_cap": f"{nom_s} net exposure capped at {montrer(p, v)} of NAV",
            "beta_target": f"ex-ante beta to the S&P 500 targeted at {montrer(p, v)}",
            "names": f"{montrer(p, v)} names in the book",
            "gross": f"gross exposure at {montrer(p, v)} of NAV",
            "style_bound": f"{st} exposure bounded at ±{v:.2f} sd",
            "style_scale": f"{st} tilt scaled to {100 * v:.0f}% of today's",
            "shock_sector": f"stress: {nom_s} {montrer(p, v)}",
            "shock_style": f"stress: {st} factor {montrer(p, v)} per sd",
            "shock_market": f"stress: S&P 500 {montrer(p, v)}, each stock moving by its ex-ante beta"}[p]


# --- 2. Précalcul de la dernière formation -------------------------------------------------------------------------

def preparer() -> dict:
    """Rejoue le gel sur le test (VL contrôlée au bit près), garde la dernière formation et ses entrées, en cache."""
    import importlib.util

    import pandas as pd

    from . import agent_contraintes as AC
    from . import agent_desk as AD
    from . import donnees as D

    t0 = time.time()
    res, livre, releves = AD.rejouer_gel("test")
    par = {int(r["ctx"]["seance"]): r for r in releves}      # un repli rappelle la cible : la dernière compte
    s = max(par)
    r = par[s]
    ctx = {k: v for k, v in r["ctx"].items() if not callable(v)}
    fi = int(ctx["fin_info"])
    R = np.asarray(livre["R"][fi - 251: fi + 1], dtype=np.float64)
    # proxies de style de sorties/pod_neutre, calculés par sa fonction pour cette seule formation
    spec = importlib.util.spec_from_file_location("pod_neutre", C.SORTIES / "pod_neutre" / "pod_neutre.py")
    pod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pod)
    if tuple(pod.NOMS) != PROXIES:
        raise AssertionError(f"proxies de pod_neutre : {pod.NOMS}")
    pan = D.panel()[["permno", "eom", "date", *sorted({c for v in pod.PROXIES.values() for c in v})]]
    sim = {"permnos": livre["permnos"], "dates": livre["dates"], "formations": {s: ctx}}
    Z = pod.scores_proxies(sim, pan)[0][s]
    noms = livre["noms"].reindex(range(len(ctx["signal"])))
    # livre exécuté après la troisième tranche (5 août 2026), pour le rappeler à côté de la cible
    fins = [f for f in res["formations"] if pd.Timestamp(f["date"]) >= pd.Timestamp(ctx["date"])]
    # dossier du Constraint Reviewer sur cette formation (agent_contraintes.dossier, sans modèle)
    rs = [par[k] for k in sorted(par)]
    dos = AC.dossier(r, res["jour"], "test", len(rs), len(rs))
    out = {"ctx": ctx, "w_actuel": np.asarray(r["w_actuel"]), "nav": float(r["nav"]), "pp": r["pp"], "m": r["m"],
           "L": float(r["L"]), "b_vise": float(r["b_vise"]), "cible": np.asarray(r["cible"]), "info": r["info"],
           "R": R, "Z": np.asarray(Z, dtype=np.float64), "ticker": noms["ticker"].fillna("").astype(str).to_numpy(),
           "societe": noms["company_name"].fillna("").astype(str).to_numpy(),
           "permno": np.asarray(livre["permnos"]), "executions": fins[-3:],
           "reviewer": {"agent": dos["agent"], "code": dos["code"]},
           "cree_le": datetime.now().astimezone().isoformat(timespec="seconds")}
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    tmp = FORMATION.with_name(FORMATION.name + ".tmp")
    with open(tmp, "wb") as h:
        pickle.dump(out, h, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, FORMATION)
    f = charger()
    w = construire(f, {})[0]
    if not np.array_equal(w, f["cible"]):
        raise AssertionError("la cible refaite par le copilote diffère de celle du gel")
    print(f"formation {ctx['date']:%Y-%m-%d} gardée dans {FORMATION} ({time.time() - t0:.1f} s) ; "
          "cible du gel refaite au bit près", flush=True)
    return out


_FORMATION: dict = {}


def charger() -> dict:
    """La formation précalculée (une fois par processus)."""
    if not _FORMATION:
        if not FORMATION.exists():
            raise FileNotFoundError(f"{FORMATION} absent : lancer « python -m kit.copilote preparer »")
        with open(FORMATION, "rb") as h:
            _FORMATION.update(pickle.load(h))
    return _FORMATION


# --- 3. Construction : la cible de equipe, plafond par secteur et bornes de proxies -------------------------------

def plafonner_groupes(x: np.ndarray, sect: np.ndarray, caps: dict, defaut: float, projeter) -> tuple[np.ndarray, dict]:
    """facteurs_f132.plafonner_secteurs avec un plafond par groupe (caps), `defaut` pour les autres groupes."""
    from . import facteurs_f132 as FF
    actifs: dict[int, float] = {}
    if not caps and not np.isfinite(defaut):
        return x, actifs
    for _ in range(FF.TOURS_MAX):
        nouveaux = {}
        for g, v in FF.nets_secteurs(x, sect).items():
            Lg = caps.get(g, defaut)
            if abs(v) > Lg + FF.EPS_PLAFOND and g not in actifs:
                nouveaux[g] = float(np.sign(v)) * Lg
        if not nouveaux:
            break
        actifs.update(nouveaux)
        gs = sorted(actifs)
        S = np.vstack([(sect == g).astype(np.float64) for g in gs])
        x = projeter(S, np.array([actifs[g] for g in gs]))
    return x, actifs


def borner_proxies(w0t, A, nb, vb, tols, plafond, brut):
    """sorties/pod_neutre.bande avec une borne par colonne : projection sur les nb premières lignes, puis ensemble actif
    sur les colonnes de proxies qui dépassent ±tol."""
    from . import portefeuille as PF
    x = PF.ajuster_facteurs(w0t, A[:nb], plafond, brut, vise=vb)
    actifs: dict[int, float] = {}
    k = A.shape[0] - nb
    for _ in range(k + 1):
        e = A[nb:] @ x
        nouveaux = {i: float(np.sign(e[i])) * tols[i] for i in range(k)
                    if abs(e[i]) > tols[i] + EPS and i not in actifs}
        if not nouveaux:
            break
        actifs.update(nouveaux)
        ks = sorted(actifs)
        x = PF.ajuster_facteurs(w0t, np.vstack([A[:nb], A[nb:][ks]]), plafond, brut,
                                vise=np.concatenate([vb, [actifs[i] for i in ks]]))
    return x, actifs


def cible_whatif(ctx: dict, w_actuel: np.ndarray, nav: float, pp, m, L: float, caps: dict, b_vise: float,
                 Zb: np.ndarray | None, tols: np.ndarray | None) -> tuple[np.ndarray, dict]:
    """contraintes_finale.cibles_plafonnees, ligne à ligne, avec deux généralisations :
    - plafond sectoriel L par défaut et caps {groupe : plafond} pour les secteurs demandés ;
    - colonnes Zb (proxies de pod_neutre) bornées à ±tols, puis leurs expositions visées aux étapes suivantes.
    Sans caps ni Zb, mêmes opérations dans le même ordre : même livre au bit près (vérifié par preparer)."""
    import pandas as pd

    from . import bande_poids as BP
    from . import controles as K
    from . import facteurs_f132 as FF
    from . import portefeuille as PF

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
    iv = ctx["poids_depart"](s, longs, shorts, ctx)
    w = np.zeros(len(s))
    w[longs] = PF.plafonner(iv[longs], plafond[longs], pp.brut_cible / 2)
    w[shorts] = -PF.plafonner(iv[shorts], plafond[shorts], pp.brut_cible / 2)
    tenus = np.concatenate([longs, shorts])
    A0 = np.vstack([b[tenus], ctx["styles"][tenus].T])
    brut = float(np.abs(w[tenus]).sum())
    w0t = w[tenus].copy()
    sect = ctx["secteur"]
    k = 0 if Zb is None else Zb.shape[1]
    if k:
        nb = A0.shape[0]
        A0 = np.vstack([A0, Zb[tenus].T])
        vb = np.zeros(nb)
        vb[0] = b_vise
        x, actifs_p = borner_proxies(w0t, A0, nb, vb, tols, plafond[tenus], brut)
        vise0 = np.concatenate([vb, A0[nb:] @ x])
    else:
        vise0 = np.zeros(len(A0))
        vise0[0] = b_vise
        x = PF.ajuster_facteurs(w[tenus], A0, plafond[tenus], brut, vise=vise0)
        actifs_p = {}
    w_av = np.zeros(len(s))
    w_av[tenus] = x
    max_avant = FF.max_secteur(w_av, sect)
    proj_c = lambda S, bornes: PF.ajuster_facteurs(w0t, np.vstack([A0, S]), plafond[tenus], brut,
                                                   vise=np.concatenate([vise0, bornes]))
    x, actifs_c = plafonner_groupes(x, sect[tenus], caps, L, proj_c)
    w[tenus] = x
    w_b, continues, figees = BP.bander(w, w_actuel, plafond, pp.bande, pp.bande_valeur)
    A = BP.expositions(ctx, "facteurs")
    viseA = np.zeros(len(A))
    viseA[0] = b_vise
    if k:
        A = np.vstack([A, Zb.T])
        viseA = np.concatenate([viseA, A[len(viseA):] @ w])
    wf, passe = BP.corriger(w_b, w, figees, A, plafond, vise=viseA if (b_vise or k) else None)
    proj_b = lambda S, bornes: BP.corriger(w_b, w, figees, np.vstack([A, S]), plafond,
                                           vise=np.concatenate([viseA, bornes]))[0]
    wf, actifs_b = plafonner_groupes(wf, sect, caps, L, proj_b)
    info = {"n_long": int(len(longs)), "n_short": int(len(shorts)), "secteur_max_avant": max_avant,
            "groupes_plafonnes": sorted(set(actifs_c) | set(actifs_b)), "bande_passe": passe,
            "proxies_bornes": sorted(actifs_p)}
    return wf, info


def parametres(f: dict, acceptes: list[dict]) -> dict:
    """Paramètres de la reconstruction : ceux du gel, modifiés par les changements acceptés (le dernier l'emporte)."""
    pp, L, b = f["pp"], f["L"], f["b_vise"]
    caps, tols, chocs = {}, {}, []
    n_tot = pp.n_long + pp.n_short
    for c in acceptes:
        p, v = c["param"], c["value"]
        if p == "sector_cap":
            if c["sector"] == "all":
                L, caps = v, {}
            else:
                caps[int(c["sector"])] = v
        elif p == "beta_target":
            b = v
        elif p == "names":
            n_tot = int(round(v))
        elif p == "gross":
            pp = replace(pp, brut_cible=v)
        elif p == "style_bound":
            tols[c["style"]] = v
        elif p == "style_scale":
            i = PROXIES.index(c["style"])
            tols[c["style"]] = v * abs(float(f["Z"][:, i] @ f["cible"]))
        elif p in CHOCS:
            chocs.append(c)
    if n_tot != pp.n_long + pp.n_short:
        n_long = int(round(n_tot * f["pp"].n_long / (f["pp"].n_long + f["pp"].n_short)))
        pp = replace(pp, n_long=n_long, n_short=n_tot - n_long)
    return {"pp": pp, "L": L, "caps": caps, "b_vise": b, "tols": tols, "chocs": chocs}


def construire(f: dict, prm: dict) -> tuple[np.ndarray, dict]:
    """Cible de la formation avec les paramètres prm (vide : ceux du gel). Rend (poids, info)."""
    from . import skfolio_f132 as SK
    pp = prm.get("pp", f["pp"])
    R = f["R"]
    fn = SK.crochet(SK.BUDGET, R, pp, [])
    # fenêtre de covariance gardée : séances fin_info - 251 à fin_info, renumérotées 0 à 251
    poids_depart = lambda s, longs, shorts, c: fn(s, longs, shorts, {**c, "fin_info": len(R) - 1, "seance": len(R)})
    ctx = {**f["ctx"], "poids_depart": poids_depart}
    tols = prm.get("tols") or {}
    cols = [i for i, p in enumerate(PROXIES) if p in tols]
    Zb = f["Z"][:, cols] if cols else None
    t = np.array([tols[PROXIES[i]] for i in cols]) if cols else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cible_whatif(ctx, f["w_actuel"].copy(), f["nav"], pp, f["m"], prm.get("L", f["L"]),
                            prm.get("caps", {}), prm.get("b_vise", f["b_vise"]), Zb, t)


# --- 4. Mesures et contrôles ---------------------------------------------------------------------------------------

def mesurer(f: dict, w: np.ndarray) -> dict:
    """Chiffres d'un livre : agent_contraintes.mesures (score alpha, coût de transaction) et compléments."""
    from . import agent_contraintes as AC
    from . import couts as CO
    ctx, pc = f["ctx"], C.ParamsCouts()
    sc = AC.score_alpha(ctx)
    me = AC.mesures(w, ctx, f["w_actuel"], f["nav"], f["pp"], f["m"], pc, sc)
    sect = ctx["secteur"]
    secteurs = {}
    for g, nom in NOMS_SECTEURS.items():
        x = w[sect == g]
        secteurs[nom] = {"net": float(x.sum()), "long": float(x[x > 0].sum()), "short": float(x[x < 0].sum())}
    st = np.nan_to_num(ctx["styles"]).T @ w
    styles = {s: float(v) for s, v in zip(STYLES_KIT, st)}
    styles.update({s: float(f["Z"][:, i] @ w) for i, s in enumerate(PROXIES)})
    emprunt = CO.emprunt_quotidien(w, ctx["groupe"], pc.emprunt) * 252
    return {"n": me["n"], "n_long": me["n_long"], "n_short": me["n_short"], "brut": me["brut"], "net": me["net"],
            "beta": me["beta"], "er_bp": me["er_bp"], "tc_bp": me["tc_bp"], "rotation": me["rotation"],
            "emprunt_bp": 1e4 * emprunt, "poids_max": me["poids_max"], "lignes_a_5pc": me["lignes_a_5pc"],
            "lignes_au_plafond_adv": me["lignes_au_plafond_adv"], "secteurs": secteurs, "styles": styles}


def controler(f: dict, w: np.ndarray, prm: dict) -> list[dict]:
    """Contrôles du livre reconstruit, par le code : mandat (controles.verifier_livre), plafonds, bêta, styles."""
    from . import controles as K
    from . import facteurs_f132 as FF
    ctx, m = f["ctx"], f["m"]
    out = []

    def ajouter(nom, ok, detail):
        out.append({"check": nom, "ok": bool(ok), "detail": detail})

    try:
        r = K.verifier_livre(w, np.where(w < 0, ctx["me_formation"], np.inf), ctx["date"], m)
        ajouter("Mandate (controles.verifier_livre)", True,
                f"{r['n']} names (200-500), gross {100 * r['brut']:.1f}% (max 200%), net {100 * r['net']:+.1f}% "
                f"(±50%), largest name {100 * r['wmax']:.2f}% (max 5%), smallest short US${r['me_min_short']:,.0f}m "
                "(min 500)")
    except K.Violation as e:
        ajouter("Mandate (controles.verifier_livre)", False, str(e))
    caps, L = prm.get("caps", {}), prm.get("L", f["L"])
    pire = []
    for g, v in FF.nets_secteurs(w, ctx["secteur"]).items():
        Lg = caps.get(g, L)
        if abs(v) > Lg + FF.TOL_PLAFOND:
            pire.append(f"{NOMS_SECTEURS.get(g, g)} {100 * v:+.2f}% > {100 * Lg:.0f}%")
    ajouter("Sector caps", not pire, "; ".join(pire) or "every GICS sector within its cap")
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0) @ w
    bv = prm.get("b_vise", f["b_vise"])
    ajouter("Beta target", abs(b - bv) <= TOL_BETA, f"ex-ante beta {round(b, 3) + 0.0:+.3f}, target {bv:+.2f}")
    e = np.nan_to_num(ctx["styles"]).T @ w
    ajouter("Style neutrality", np.abs(e).max() <= C.TOLERANCE_NEUTRALITE,
            f"size, value, momentum, low vol within ±{C.TOLERANCE_NEUTRALITE:.2f} (max {np.abs(e).max():.3f})")
    for s, t in (prm.get("tols") or {}).items():
        x = float(f["Z"][:, PROXIES.index(s)] @ w)
        ajouter(f"{s.replace('_', ' ').capitalize()} bound", abs(x) <= t + MARGE_PROXY, f"{x:+.3f} within ±{t:.3f}")
    return out


def resoudre_secteur(sel, mesures_base: dict) -> str:
    """Nom du secteur d'un choc : un secteur nommé, ou le sélecteur résolu sur le livre de base."""
    if not isinstance(sel, str):
        return NOMS_SECTEURS[int(sel)]
    s = mesures_base["secteurs"]
    cle_ = {"most_net_short": lambda k: s[k]["net"], "most_net_long": lambda k: -s[k]["net"],
            "largest_short_gross": lambda k: s[k]["short"], "largest_long_gross": lambda k: -s[k]["long"]}[sel]
    return min(s, key=cle_)


def choc(f: dict, w: np.ndarray, c: dict, secteur: str | None) -> float:
    """Gain du livre (fraction de la VL) sous le choc : secteur, chaque titre du secteur au rendement imposé ; style,
    rendement = choc x score du titre (en écarts types) ; les autres titres ne bougent pas."""
    if c["param"] == "shock_sector":
        g = next(k for k, n in NOMS_SECTEURS.items() if n == secteur)
        return float(c["value"] * w[f["ctx"]["secteur"] == g].sum())
    if c["param"] == "shock_market":
        return float(c["value"] * (np.nan_to_num(f["ctx"]["beta_ex_ante"], nan=1.0) @ w))
    s = c["style"]
    z = (f["Z"][:, PROXIES.index(s)] if s in PROXIES
         else np.nan_to_num(f["ctx"]["styles"][:, STYLES_KIT.index(s)]))
    return float(c["value"] * (z @ w))


# --- 5. Une question -------------------------------------------------------------------------------------------------

def empreinte(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def lire_jsonl(chemin: Path) -> dict:
    out = {}
    if chemin.exists():
        for l in chemin.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(l)
                out[d["cle"]] = d
            except (ValueError, KeyError):
                continue
    return out


def ajouter_jsonl(chemin: Path, d: dict) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8") as h:
        h.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")


def calculer(acceptes: list[dict]) -> dict:
    """Livre de base et livre modifié, mesures, contrôles, chocs ; gardé par empreinte des changements acceptés."""
    cle_r = empreinte({"version": VERSION, "formation": str(FORMATION.name), "changes": acceptes})
    gardes = lire_jsonl(CACHE_RES)
    if cle_r in gardes:
        return {**gardes[cle_r]["resultat"], "depuis_cache": True}
    import pandas as pd
    f = charger()
    t0 = time.time()
    prm = parametres(f, acceptes)
    base = f["cible"]
    mb = mesurer(f, base)
    modifie = any(c["param"] not in CHOCS for c in acceptes)
    erreur = None
    if modifie:
        try:
            w, info = construire(f, prm)
        except Exception as e:                      # contraintes incompatibles : rien n'est montré comme un livre
            w, info, erreur = None, {}, f"{type(e).__name__}: {str(e)[:200]}"
    else:
        w, info = base, dict(f["info"])
    res = {"date": f"{pd.Timestamp(f['ctx']['date']):%Y-%m-%d}", "nav": f["nav"], "modifie": modifie,
           "base": mb, "erreur": erreur, "params": {"L": prm["L"], "caps": {NOMS_SECTEURS[g]: v for g, v in
                                                                            prm["caps"].items()},
                                                   "b_vise": prm["b_vise"], "n_long": prm["pp"].n_long,
                                                   "n_short": prm["pp"].n_short, "brut_cible": prm["pp"].brut_cible,
                                                   "tols": prm["tols"]}}
    if w is not None and modifie:
        ko = [c for c in controler(f, w, prm) if not c["ok"]]
        if ko:
            res["controles"] = controler(f, w, prm)
            res["erreur"] = "the rebuilt book fails " + "; ".join(f"{c['check']} ({c['detail']})" for c in ko)
            w = None
    if w is not None:
        res["apres"] = mesurer(f, w)
        res["controles"] = controler(f, w, prm)
        res["controles_base"] = controler(f, base, parametres(f, []))
        d = w - base
        res["rotation_vs_base"] = 0.5 * float(np.abs(d).sum())
        ordre = np.argsort(-np.abs(d))[:6]
        res["ordres"] = [{"ticker": f["ticker"][i] or str(f["permno"][i]), "name": f["societe"][i][:28],
                          "sector": NOMS_SECTEURS.get(int(f["ctx"]["secteur"][i]), "No GICS code"),
                          "before": float(base[i]), "after": float(w[i])} for i in ordre if abs(d[i]) > EPS]
        res["info"] = {k: (v if np.isscalar(v) or isinstance(v, list) else str(v)) for k, v in info.items()}
        res["mordent"] = mordent(f, w, prm, res["apres"])
        res["chocs"] = []
        for c in prm["chocs"]:
            sec = resoudre_secteur(c.get("sector"), mb) if c["param"] == "shock_sector" else None
            res["chocs"].append({"param": c["param"], "value": c["value"], "sector": sec, "style": c.get("style"),
                                 "selector": c.get("sector") if isinstance(c.get("sector"), str) else None,
                                 "pnl_base": choc(f, base, c, sec), "pnl_apres": choc(f, w, c, sec),
                                 "secteur_base": mb["secteurs"].get(sec) if sec else None})
    rv = f.get("reviewer", {}).get("agent", {})
    vol = next((c.get("cost_bp_per_month") for c in rv.get("constraints", [])
                if c["constraint"].startswith("position at most")), None)
    sh = rv.get("gap_split_shapley") or {}
    if sh:
        res["reviewer"] = (f"before any question, the {100 * f['L']:.0f}% sector cap costs {sh['sector_cap']:.1f} bp/month "
                           f"and the {f['b_vise']:+.2f} beta target {sh['beta_target']:.1f} bp/month of model alpha"
                           + (f"; the 0.25-day volume rule {vol:.1f} bp/month on paper" if vol is not None else ""))
    res["secondes_calcul"] = round(time.time() - t0, 2)
    ajouter_jsonl(CACHE_RES, {"cle": cle_r, "version": VERSION, "changes": acceptes, "resultat": res,
                              "date_calcul": datetime.now().astimezone().isoformat(timespec="seconds")})
    return {**res, "depuis_cache": False}


def mordent(f: dict, w: np.ndarray, prm: dict, me: dict) -> list[str]:
    """Contraintes qui mordent sur le livre reconstruit, en clair."""
    from . import facteurs_f132 as FF
    out = []
    for g, v in FF.nets_secteurs(w, f["ctx"]["secteur"]).items():
        Lg = prm["caps"].get(g, prm["L"])
        if np.isfinite(Lg) and abs(v) >= Lg - 1e-4 and g in NOMS_SECTEURS:
            out.append(f"{NOMS_SECTEURS[g]} at its {100 * Lg:.0f}% sector cap ({100 * v:+.1f}%)")
    out.append(f"ex-ante beta held at {prm['b_vise']:+.2f}")
    for s, t in prm["tols"].items():
        x = float(f["Z"][:, PROXIES.index(s)] @ w)
        if abs(x) >= t - 1e-3:
            out.append(f"{s.replace('_', ' ').capitalize()} at its ±{t:.2f} bound ({x:+.2f})")
    if me["lignes_a_5pc"]:
        out.append(f"{me['lignes_a_5pc']} names at the 5% cap")
    if me["lignes_au_plafond_adv"]:
        out.append(f"{me['lignes_au_plafond_adv']} names at the 0.25-day volume cap")
    return out


# --- 6. LLM : traduction et commentaire ----------------------------------------------------------------------------

SYSTEME = """You translate a portfolio manager's question about a market-neutral US equity book (about 270 names, \
US$2bn) into a JSON list of parameter changes. You do not compute anything and you do not judge whether a change \
is allowed: deterministic risk code checks every change against the fund's mandate after you. Translate faithfully, \
even when the request breaks the mandate: never refuse, never soften, never clamp a number, never drop a request.

Parameters the risk code understands. Units are fractions: 5% = 0.05, 160% = 1.6.
- sector_cap: cap on the absolute net exposure of one GICS sector, or of every sector with sector "all". \
"cap Utilities at 5%" -> {"param":"sector_cap","sector":"Utilities","value":0.05}.
- beta_target: ex-ante beta of the book to the S&P 500. "beta-neutral" or "zero beta" -> value 0.
- names: total number of positions, longs and shorts together (integer).
- gross: gross exposure, longs plus shorts, as a fraction of NAV.
- style_bound: maximum absolute exposure to a style, in standard-deviation units.
- style_scale: fraction of today's style tilt to keep. "cut in half" or "halve" -> 0.5; "remove" or "neutralise" \
-> 0.
- shock_sector: instantaneous return of every stock in a sector, to measure a loss; it does not change the book. \
"20% rally" -> 0.2, "15% drop" -> -0.15. The sector can be a name or one of most_net_short, most_net_long, \
largest_short_gross, largest_long_gross. "most shorted sector" -> most_net_short.
- shock_style: return of a style factor per standard deviation of exposure; it does not change the book.
- shock_market: return of the S&P 500, each stock moving by its ex-ante beta; it does not change the book. \
"a 10% market crash" -> -0.1.

Sectors: Energy, Materials, Industrials, Consumer Discretionary, Consumer Staples, Health Care, Financials, \
Information Technology, Communication Services, Utilities, Real Estate.
Styles: quality, growth, earnings_yield, leverage, liquidity, size, value, momentum, low_volatility.

If the question asks for something these parameters cannot express, still emit it, with a short snake_case param \
name of your own and the number the user gave: single_name_weight (with ticker), short_market_cap_floor (US$ \
millions; "remove the floor" -> 0), net_exposure, max_weight, liquidity_cap, remove_sector_cap. The risk code will \
refuse it. Never add a change the user did not ask for. Fields you do not use are null.

{etat}
Use these current values only to turn a relative request into an absolute value ("double the gross" -> 3.8, "50 \
more names" -> 321). For a style tilt relative to today, use style_scale.

"reading": one short sentence restating the request. Write it in English, whatever the language of the question \
or of your own settings."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reading", "changes"],
          "properties": {"reading": {"type": "string"},
                         "changes": {"type": "array", "items": {
                             "type": "object", "additionalProperties": False,
                             "required": ["param", "sector", "style", "ticker", "value"],
                             "properties": {"param": {"type": "string"}, "sector": {"type": ["string", "null"]},
                                            "style": {"type": ["string", "null"]},
                                            "ticker": {"type": ["string", "null"]},
                                            "value": {"type": ["number", "null"]}}}}}}

SYSTEME_COMMENTAIRE = """You are the risk-desk copilot of a market-neutral US equity fund. Deterministic code has \
just answered a what-if question on the current book and hands you a dossier of numbers. Write exactly 3 sentences \
in English, at most 75 words in total, for the portfolio manager and a jury watching live.
When the dossier has an "after" book and a "change" block:
1. what the code changed in the book;
2. what it costs or saves: the change in model expected alpha (bp per month and % of the book's) and the extra \
one-off trading cost (after minus before, so +0.5 means 0.5 bp more than the current rebalance, not a cost of 0.5);
3. which constraint binds now, or the stress P&L when the dossier has a stress.
When there is no "change" block (a stress on the unchanged book):
1. the book is unchanged and which shock was applied; 2. the stressed sector's net, long and short exposure (or the \
book's exposure to the shocked factor); 3. the stress P&L in % of NAV and US$ millions.
Use only numbers that appear in the dossier, written with the rounding given there; do not compute new numbers. \
Write percentages as in the dossier (e.g. 5%). No advice, no adjectives such as significant or modest. Plain text."""

SCHEMA_COMMENTAIRE = {"type": "object", "additionalProperties": False, "required": ["commentary"],
                      "properties": {"commentary": {"type": "string"}}}


def etat_livre() -> str:
    """Valeurs actuelles du livre, données au traducteur pour les demandes relatives (« double the gross »)."""
    f = charger()
    w, pp = f["cible"], f["pp"]
    b = float(np.nan_to_num(f["ctx"]["beta_ex_ante"], nan=1.0) @ w)
    return (f"Current book (f-271-SB, rebalance of {f['ctx']['date']:%d %b %Y}): NAV US${f['nav'] / 1e9:.2f}bn, "
            f"{int((w != 0).sum())} names ({pp.n_long} long, {pp.n_short} short), gross {100 * np.abs(w).sum():.0f}% "
            f"of NAV, net {100 * w.sum():+.1f}%, ex-ante beta {b:+.2f} (target {f['b_vise']:+.2f}), every GICS sector "
            f"capped at {100 * f['L']:.0f}% net.")


def normaliser(question: str) -> str:
    return re.sub(r"\s+", " ", str(question)).strip()


def demander(consignes: str, message: str, schema: dict, meta: dict) -> dict:
    """agent_desk.appeler : Sonnet 5.5, repli Haiku 4.5 ; le cache est lu pour les deux modèles avant tout appel."""
    from . import agent_desk as AD
    AD.NEUTRE = NEUTRE
    gardes = AD.lire_cache(CACHE_LLM)
    for mod in (MODELE, REPLI):
        k = AD.empreinte({"modele": mod, "effort": EFFORT, "consignes": consignes, "message": message,
                          "schema": schema})
        if k in gardes:
            return {**gardes[k], "depuis_cache": True}
    erreurs = []
    for mod in (MODELE, REPLI):
        try:
            return AD.appeler(consignes, message, schema, CACHE_LLM, BUDGET_USD, meta, modele=mod, effort=EFFORT,
                              route="cli")
        except Exception as e:                      # noqa: BLE001 : repli, puis erreur claire
            erreurs.append(f"{mod}: {type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError(" | ".join(erreurs))


def arrondir(x: float, d: int = 1) -> float:
    return float(round(float(x), d)) + 0.0


def dossier(question: str, lecture: str, acceptes: list, refus: list, r: dict) -> dict:
    """Ce que voit le commentateur : des nombres arrondis tels qu'ils s'affichent, rien d'autre."""
    nav = r["nav"]
    b = r["base"]
    out = {"question": question, "reading": lecture, "applied_changes": [decrire(c) for c in acceptes],
           "refused_by_code": [x["reason"] for x in refus], "nav_usd_bn": arrondir(nav / 1e9, 2)}

    def resume(m):
        pire = max(m["secteurs"].items(), key=lambda kv: abs(kv[1]["net"]))
        return {"expected_alpha_bp_per_month": arrondir(m["er_bp"], 2), "trading_cost_to_rebalance_bp":
                arrondir(m["tc_bp"], 1), "borrow_cost_bp_per_year": arrondir(m["emprunt_bp"], 1),
                "ex_ante_beta": arrondir(m["beta"], 2), "names": m["n"], "gross_pct": arrondir(100 * m["brut"]),
                "net_pct": arrondir(100 * m["net"]), "largest_sector": pire[0],
                "largest_sector_net_pct": arrondir(100 * pire[1]["net"])}
    out["before"] = resume(b)
    if r.get("erreur"):
        out["rebuild_failed"] = "the code could not build a book that meets every constraint; nothing changed"
        return out
    a = r.get("apres")
    if a is None:
        return out
    out["after"] = resume(a)
    if r["modifie"]:
        d_er = a["er_bp"] - b["er_bp"]
        out["change"] = {"expected_alpha_bp_per_month": arrondir(d_er, 2),
                         "expected_alpha_change_pct_of_book": arrondir(100 * d_er / b["er_bp"], 1),
                         "extra_one_off_trading_cost_bp_after_minus_before": arrondir(a["tc_bp"] - b["tc_bp"], 1),
                         "extra_borrow_cost_bp_per_year_after_minus_before": arrondir(a["emprunt_bp"] - b["emprunt_bp"],
                                                                                      1),
                         "one_way_turnover_vs_current_target_pct": arrondir(100 * r["rotation_vs_base"])}
        out["sectors_that_moved"] = [{"sector": s, "net_before_pct": arrondir(100 * b["secteurs"][s]["net"]),
                                      "net_after_pct": arrondir(100 * v["net"])}
                                     for s, v in a["secteurs"].items()
                                     if abs(v["net"] - b["secteurs"][s]["net"]) >= 0.005]
        out["styles_that_moved"] = [{"style": s, "before_sd": arrondir(b["styles"][s], 2),
                                     "after_sd": arrondir(v, 2)} for s, v in a["styles"].items()
                                    if abs(v - b["styles"][s]) >= 0.02]
        out["constraints_binding_after"] = r.get("mordent", [])
    out["all_code_checks_passed"] = all(c["ok"] for c in r.get("controles", []))
    if r.get("chocs"):
        out["stress"] = []
        for c in r["chocs"]:
            d = {"shock": decrire({**c, "sector": next((g for g, n in NOMS_SECTEURS.items() if n == c["sector"]),
                                                        c["sector"])}),
                 "shock_return_pct": arrondir(100 * c["value"]),
                 "pnl_pct_of_nav": arrondir(100 * c["pnl_base"], 2),
                 "pnl_usd_m": arrondir(c["pnl_base"] * nav / 1e6, 1)}
            if c["sector"]:
                sb = c["secteur_base"]
                d.update({"sector": c["sector"], "sector_net_pct": arrondir(100 * sb["net"], 1),
                          "sector_long_pct": arrondir(100 * sb["long"], 1),
                          "sector_short_pct": arrondir(100 * sb["short"], 1)})
                if c.get("selector"):
                    d["chosen_as"] = c["selector"].replace("_", " ")
            elif c["param"] == "shock_style":
                d["book_exposure_to_style_sd"] = arrondir(b["styles"][c["style"]], 2)
            else:
                d["book_ex_ante_beta"] = arrondir(b["beta"], 3)
            if r["modifie"]:
                d["pnl_after_change_pct_of_nav"] = arrondir(100 * c["pnl_apres"], 2)
                d["pnl_after_change_usd_m"] = arrondir(c["pnl_apres"] * nav / 1e6, 1)
            out["stress"].append(d)
    return out


def commentaire_code(dos: dict) -> str:
    """Trois phrases écrites par le code avec les nombres du dossier (repli, ou quand rien n'est reconstruit)."""
    b = dos["before"]
    if dos.get("rebuild_failed"):
        return ("The code could not build a book that meets every constraint, so nothing changed. "
                f"The book stays at {b['expected_alpha_bp_per_month']} bp per month of expected alpha. "
                "Loosen one of the requested limits and ask again.")
    if "after" not in dos:
        raison = dos["refused_by_code"][0] if dos["refused_by_code"] else "nothing to change"
        return (f"The code refused this request. {raison[:1].upper() + raison[1:]} "
                f"The book is unchanged at {b['names']} names, gross {b['gross_pct']}% and ex-ante beta "
                f"{b['ex_ante_beta']}. "
                "The language model only translates; the mandate is enforced by code.")
    ph = []
    if "change" in dos:
        c, a = dos["change"], dos["after"]
        ph.append(f"The code rebuilt the book with {'; '.join(dos['applied_changes'])}: {a['names']} names, gross "
                  f"{a['gross_pct']}%, ex-ante beta {a['ex_ante_beta']}.")
        ph.append(f"Model expected alpha moves by {c['expected_alpha_bp_per_month']} bp per month "
                  f"({c['expected_alpha_change_pct_of_book']}% of the book's) and the one-off trading cost by "
                  f"{c['extra_one_off_trading_cost_bp_after_minus_before']} bp.")
        if dos.get("constraints_binding_after"):
            ph.append(f"Binding now: {dos['constraints_binding_after'][0]}.")
    if dos.get("stress"):
        s = dos["stress"][0]
        if not ph:
            ph.append(f"The book is unchanged; the code applied {s['shock']} to it.")
            if s.get("sector"):
                ph.append(f"{s['sector']} is {s['sector_net_pct']}% of NAV net ({s['sector_long_pct']}% long, "
                          f"{s['sector_short_pct']}% short).")
        ph.append(f"The stress P&L is {s['pnl_pct_of_nav']}% of NAV, US${s['pnl_usd_m']}m.")
    while len(ph) < 3:
        ph.append("Every mandate check passed in code." if dos.get("all_code_checks_passed")
                  else "See the checks below.")
    return " ".join(ph[:3])


def commenter(dos: dict) -> dict:
    """Commentaire du modèle, gardé seulement si chaque nombre est dans le dossier et qu'il y a 3 phrases."""
    from . import agent_desk as AD
    if "after" not in dos or dos.get("rebuild_failed"):
        return {"texte": commentaire_code(dos), "source": "code", "verifie": True, "rates": []}
    message = json.dumps(dos, ensure_ascii=False, sort_keys=True)
    try:
        rep = demander(SYSTEME_COMMENTAIRE, message, SCHEMA_COMMENTAIRE, {"etape": "commentaire"})
    except Exception as e:                           # noqa: BLE001
        return {"texte": commentaire_code(dos), "source": "code", "verifie": True, "rates": [],
                "erreur": str(e)[:200]}
    texte = str(rep["reponse"].get("commentary", "")).strip()
    rates = AD.chiffres_non_verifies(texte, dos)
    n = AD.phrases(texte)
    if rates or n != 3:
        return {"texte": commentaire_code(dos), "source": "code", "verifie": True, "rates": rates,
                "rejete": texte, "phrases_rejete": n, "modele": rep.get("modele"),
                "depuis_cache": rep.get("depuis_cache", False)}
    return {"texte": texte, "source": rep.get("modele"), "verifie": True, "rates": [],
            "depuis_cache": rep.get("depuis_cache", False), "duree_s": rep.get("duree_s")}


def repondre(question: str, ecrire: bool = True, etape=None) -> dict:
    """Une question, de bout en bout ; écrit demo.html et le relevé JSON."""
    t0 = time.time()
    q = normaliser(question)
    etape = etape or (lambda *a: None)
    etape("translate", q)
    tr = demander(SYSTEME.replace("{etat}", etat_livre()), q, SCHEMA, {"etape": "traduction"})
    t1 = time.time()
    rep = tr["reponse"]
    acceptes, refus = valider(rep.get("changes") or [])
    etape("gate", q, rep, acceptes, refus)
    r = calculer(acceptes) if acceptes else calculer([])
    t2 = time.time()
    if not acceptes:
        r = {k: v for k, v in r.items() if k not in ("apres", "controles", "ordres", "mordent", "chocs")}
        r["modifie"] = False
    dos = dossier(q, rep.get("reading", ""), acceptes, refus, r)
    com = commenter(dos)
    t3 = time.time()
    out = {"question": q, "heure": datetime.now().astimezone().isoformat(timespec="seconds"),
           "traduction": {"reading": rep.get("reading", ""), "changes": rep.get("changes") or [],
                          "modele": tr.get("modele"), "depuis_cache": tr.get("depuis_cache", False),
                          "modele_servi": tr.get("modele_servi")},
           "acceptes": acceptes, "refus": refus, "resultat": r, "dossier": dos, "commentaire": com,
           "temps": {"traduction_s": round(t1 - t0, 2), "construction_s": round(t2 - t1, 2),
                     "commentaire_s": round(t3 - t2, 2), "total_s": round(t3 - t0, 2)}}
    if ecrire:
        ecrire_sorties(out)
    return out


# --- 7. Rendu ------------------------------------------------------------------------------------------------------

def usd(x: float) -> str:
    """Montant signé en millions de dollars : « −US$38.2m »."""
    return f"{'−' if x < 0 else '+'}US${abs(x) / 1e6:.1f}m"


def sd(x: float) -> str:
    """Exposition en écarts types, sans « -0.00 »."""
    v = round(float(x), 2) + 0.0
    return f"{v:+.2f}" if v else "0.00"


def pct(x: float, d: int = 1, signe: bool = False) -> str:
    return f"{100 * x:+.{d}f}%" if signe else f"{100 * x:.{d}f}%"


COURT = {"Consumer Discretionary": "Cons. Discr.", "Consumer Staples": "Cons. Staples", "Health Care": "Health Care",
         "Information Technology": "Info. Tech.", "Communication Services": "Comm. Serv.", "Real Estate": "Real Est."}


def json_court(changes: list) -> str:
    """Le JSON du modèle, une ligne par changement, champs nuls masqués."""
    return "\n".join(json.dumps({k: v for k, v in c.items() if v is not None}, ensure_ascii=False)
                     if isinstance(c, dict) else json.dumps(c) for c in changes) or "[]"


def lignes_kpi(out: dict) -> list[tuple[str, str, str, str]]:
    """(libellé, avant, après, écart) des chiffres clés."""
    r = out["resultat"]
    b, a = r["base"], r.get("apres") or r["base"]
    nav = r["nav"]
    d_er = a["er_bp"] - b["er_bp"]
    pire = lambda m: max(m["secteurs"].items(), key=lambda kv: abs(kv[1]["net"]))
    pb, pa = pire(b), pire(a)
    l = [("Model expected alpha, bp/mo", f"{b['er_bp']:.2f}", f"{a['er_bp']:.2f}",
          f"{d_er:+.2f} ({100 * d_er / b['er_bp']:+.1f}%)"),
         ("Trading cost to rebalance, bp", f"{b['tc_bp']:.1f}", f"{a['tc_bp']:.1f}", f"{a['tc_bp'] - b['tc_bp']:+.1f}"),
         ("Borrow cost, bp/yr", f"{b['emprunt_bp']:.1f}", f"{a['emprunt_bp']:.1f}",
          f"{a['emprunt_bp'] - b['emprunt_bp']:+.1f}"),
         ("Ex-ante beta (S&P 500)", f"{round(b['beta'], 3) + 0.0:+.3f}", f"{round(a['beta'], 3) + 0.0:+.3f}", f"{round(a['beta'] - b['beta'], 3) + 0.0:+.3f}"),
         ("Names (long/short)", f"{b['n']} ({b['n_long']}/{b['n_short']})", f"{a['n']} ({a['n_long']}/{a['n_short']})",
          f"{a['n'] - b['n']:+d}"),
         ("Gross / net, % NAV", f"{pct(b['brut'], 0)} / {pct(b['net'], signe=True)}",
          f"{pct(a['brut'], 0)} / {pct(a['net'], signe=True)}", f"{100 * (a['brut'] - b['brut']):+.0f} pts"),
         ("Largest sector |net|", f"{COURT.get(pb[0], pb[0])} {pct(pb[1]['net'], signe=True)}",
          f"{COURT.get(pa[0], pa[0])} {pct(pa[1]['net'], signe=True)}", "")]
    for c in r.get("chocs") or []:
        if c["sector"]:
            sb, sa = c["secteur_base"], a["secteurs"][c["sector"]]
            qui = f" ({c['selector'].replace('_', ' ')})" if c.get("selector") else ""
            l.append((f"{c['sector']}{qui}: long/short",
                      f"{pct(sb['long'], signe=True)} / {pct(sb['short'], signe=True)}",
                      f"{pct(sa['long'], signe=True)} / {pct(sa['short'], signe=True)}", ""))
        if c["sector"]:
            lib = f"Stress P&L: {c['sector']} {c['value'] * 100:+.0f}%"
        elif c["param"] == "shock_style":
            lib = f"Stress P&L: {c['style'].replace('_', ' ')} {c['value'] * 100:+.0f}%/sd"
        else:
            lib = f"Stress P&L: S&P 500 {c['value'] * 100:+.0f}% (beta-scaled)"
        l.append((lib, f"{pct(c['pnl_base'], 2, True)} ({usd(c['pnl_base'] * nav)})",
                  f"{pct(c['pnl_apres'], 2, True)} ({usd(c['pnl_apres'] * nav)})",
                  f"{100 * (c['pnl_apres'] - c['pnl_base']):+.2f} pts"))
    return l


VERT, ROUGE, GRIS, GRAS, FIN = "\033[32m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"


def terminal(out: dict) -> str:
    """Tableau texte (rich s'il est installé, sinon cadre ANSI)."""
    r = out["resultat"]
    tr = out["traduction"]
    try:
        from rich.console import Console
        from rich.table import Table
        con = Console(record=True, width=110)
        con.print(f"[bold]Q:[/bold] {out['question']}")
        con.print(f"[dim]{tr['modele']} read:[/dim] {tr['reading']}")
        for c in out["acceptes"]:
            con.print(f"  [green]✓ accepted by code[/green]  {decrire(c)}")
        for x in out["refus"]:
            con.print(f"  [red]✗ refused by code[/red]  {x['reason']}")
        if r.get("apres"):
            t = Table(title=f"f-271-SB, rebalance of {r['date']} (NAV US${r['nav'] / 1e9:.2f}bn)")
            for h in ("", "Before", "After", "Change"):
                t.add_column(h)
            for row in lignes_kpi(out):
                t.add_row(*row)
            con.print(t)
        con.print(out["commentaire"]["texte"])
        return con.export_text()
    except ImportError:
        pass
    L = []
    L.append(f"{GRAS}Q: {out['question']}{FIN}")
    L.append(f"{GRIS}{tr['modele']}{' (cache)' if tr['depuis_cache'] else ''} read:{FIN} {tr['reading']}")
    L.append(f"{GRIS}JSON:{FIN} " + json_court(tr["changes"]).replace("\n", " ")[:300])
    for c in out["acceptes"]:
        L.append(f"  {VERT}✓ accepted by code{FIN}  {decrire(c)}")
    for x in out["refus"]:
        L.append(f"  {ROUGE}✗ REFUSED by code{FIN}  {x['reason']}")
    if r.get("erreur"):
        L.append(f"  {ROUGE}✗ rebuild refused{FIN}  {r['erreur']}")
    if r.get("apres"):
        rows = ([("", "Before", "After", "Change")] + lignes_kpi(out) if r["modifie"]
                else [(x[0], x[1], "", "") for x in [("", "Current book")] + lignes_kpi(out)])
        lg = [max(len(x[i]) for x in rows) for i in range(4)]
        sep = "+" + "+".join("-" * (n + 2) for n in lg) + "+"
        L.append(f"f-271-SB, rebalance of {r['date']} (NAV US${r['nav'] / 1e9:.2f}bn)")
        L.append(sep)
        for k, row in enumerate(rows):
            L.append("| " + " | ".join(c.ljust(n) if i == 0 else c.rjust(n) for i, (c, n) in enumerate(zip(row, lg)))
                     + " |")
            if k == 0:
                L.append(sep)
        L.append(sep)
        if r.get("mordent"):
            L.append("Binding now: " + "; ".join(r["mordent"]))
        if r.get("ordres") and r["modifie"]:
            L.append("Biggest trades vs current target: " + ", ".join(
                f"{o['ticker']} {100 * o['before']:+.2f}→{100 * o['after']:+.2f}%" for o in r["ordres"][:5]))
        ok = [c for c in r.get("controles", [])]
        L.append("Checks by code: " + "  ".join(f"{VERT if c['ok'] else ROUGE}{'✓' if c['ok'] else '✗'} {c['check']}"
                                               f"{FIN}" for c in ok))
    com = out["commentaire"]
    L.append(f"{GRAS}Copilot:{FIN} {com['texte']}")
    L.append(f"{GRIS}every number checked by code ({'model: ' + str(com['source']) if com['source'] != 'code' else 'written by code'})"
             f" · translate {out['temps']['traduction_s']}s · rebuild {out['temps']['construction_s']}s · "
             f"comment {out['temps']['commentaire_s']}s · total {out['temps']['total_s']}s{FIN}")
    return "\n".join(L)


def svg_secteurs(r: dict, choque: str | None = None) -> str:
    """Barres horizontales : net de chaque secteur avant (gris) et après (bleu), plafonds en pointillés."""
    b = r["base"]["secteurs"]
    a = (r.get("apres") or r["base"])["secteurs"]
    caps = r["params"]["caps"]
    L = r["params"]["L"]
    noms = list(NOMS_SECTEURS.values())
    W, H, g, top = 600, 33 * len(noms) + 40, 196, 24
    echelle = max(0.12, max(abs(v["net"]) for v in list(b.values()) + list(a.values())) * 1.15,
                  max([L] + list(caps.values())) * 1.1)
    zero = g + (W - g - 20) / 2
    px = lambda v: zero + v / echelle * (W - g - 20) / 2
    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Net exposure by sector">']
    for v in (-0.10, -0.05, 0.05, 0.10):
        if abs(v) < echelle:
            s.append(f'<line x1="{px(v):.1f}" y1="{top - 6}" x2="{px(v):.1f}" y2="{H - 14}" class="grille"/>'
                     f'<text x="{px(v):.1f}" y="{H - 2}" class="axe" text-anchor="middle">{100 * v:+.0f}%</text>')
    s.append(f'<line x1="{zero:.1f}" y1="{top - 6}" x2="{zero:.1f}" y2="{H - 14}" class="zero"/>')
    for i, n in enumerate(noms):
        y = top + 33 * i
        cap = caps.get(n, L)
        if n == choque:
            s.append(f'<rect x="0" y="{y - 6}" width="{W}" height="31" rx="4" class="choc"/>')
        s.append(f'<text x="{g - 10}" y="{y + 14}" class="lib" text-anchor="end">{html.escape(n)}</text>')
        for v in (-cap, cap):
            s.append(f'<line x1="{px(v):.1f}" y1="{y - 2}" x2="{px(v):.1f}" y2="{y + 24}" class="cap'
                     f'{" capmod" if n in caps else ""}"/>')
        vb, va = b[n]["net"], a[n]["net"]
        if r.get("modifie", True):
            x0, x1 = sorted((zero, px(vb)))
            s.append(f'<rect x="{x0:.1f}" y="{y}" width="{max(x1 - x0, 0.5):.1f}" height="10" rx="2" class="avant"/>')
            x0, x1 = sorted((zero, px(va)))
            s.append(f'<rect x="{x0:.1f}" y="{y + 11}" width="{max(x1 - x0, 0.5):.1f}" height="10" rx="2" '
                     f'class="apres"/>')
        else:
            x0, x1 = sorted((zero, px(va)))
            s.append(f'<rect x="{x0:.1f}" y="{y + 3}" width="{max(x1 - x0, 0.5):.1f}" height="16" rx="2" '
                     f'class="apres"/>')
        s.append(f'<text x="{W - 2}" y="{y + 15}" class="val" text-anchor="end">{100 * va:+.1f}%</text>')
    s.append("</svg>")
    return "".join(s)


CSS = """
:root{--fond:#f6f6f3;--carte:#ffffff;--encre:#111111;--encre2:#45453f;--doux:#86857f;--trait:#e3e2dc;
--bleu:#1f5fbf;--gris:#bdbcb5;--vert:#0f6e47;--vert2:#e3f3ea;--rouge:#b3261e;--rouge2:#fbe8e6;}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--fond:#111111;--carte:#1b1b1b;--encre:#f2f2ee;
--encre2:#c9c8c2;--doux:#8f8e88;--trait:#2d2d2a;--bleu:#7fb0ff;--gris:#5a5955;--vert:#5fd39c;--vert2:#12271d;
--rouge:#ff8a80;--rouge2:#3a1714;}}
:root[data-theme="dark"]{--fond:#111111;--carte:#1b1b1b;--encre:#f2f2ee;--encre2:#c9c8c2;--doux:#8f8e88;
--trait:#2d2d2a;--bleu:#7fb0ff;--gris:#5a5955;--vert:#5fd39c;--vert2:#12271d;--rouge:#ff8a80;--rouge2:#3a1714;}
*{box-sizing:border-box}html,body{margin:0;background:var(--fond);color:var(--encre)}
body{font-family:-apple-system,"Helvetica Neue",Helvetica,Arial,sans-serif;font-size:18px;line-height:1.35}
main{max-width:1880px;margin:0 auto;padding:16px 24px 18px}
header{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap}
h1{font-size:24px;margin:0;letter-spacing:-.01em}.meta{color:var(--doux);font-size:15px}
.q{font-size:36px;font-weight:680;margin:6px 0 2px;letter-spacing:-.015em}
.lect{color:var(--encre2);font-size:18px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:.8fr 1.2fr .98fr;gap:14px;align-items:start}
.col{display:flex;flex-direction:column;gap:14px;min-width:0}
.carte{background:var(--carte);border:1px solid var(--trait);border-radius:12px;padding:12px 16px;min-width:0}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--doux);margin:0 0 7px;font-weight:650}
h2+h2{margin-top:10px}
.json{font-family:"SF Mono",Menlo,monospace;font-size:14px;color:var(--encre2);white-space:pre-wrap;
word-break:break-word;margin:0 0 10px;line-height:1.45}
.ok,.ko{display:flex;gap:10px;align-items:flex-start;padding:7px 10px;border-radius:8px;margin:5px 0;font-size:17px}
.ok{background:var(--vert2);color:var(--vert)}.ko{background:var(--rouge2);color:var(--rouge)}
.ok b,.ko b{white-space:nowrap}.regle{display:block;font-family:"SF Mono",Menlo,monospace;font-size:13px;
margin-top:4px;opacity:.85;font-weight:400}
table{border-collapse:collapse;width:100%}td,th{padding:6px 6px;border-bottom:1px solid var(--trait);
text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th{color:var(--doux);font-weight:650;font-size:12px;text-transform:uppercase;letter-spacing:.06em}
td:first-child,th:first-child{text-align:left;color:var(--encre2);white-space:normal}
.kpi td{font-size:17px;padding:5px 5px}.kpi td:first-child{font-size:16px}.kpi td.ap{font-weight:700}.kpi td.d{color:var(--bleu);font-weight:650}
.kpi tr.choc td{font-size:20px}.kpi tr.choc td.ap,.kpi tr.choc td.seul{color:var(--rouge);font-weight:750}
.sty td,.sty th{font-size:14px;padding:4px 3px}.sty th{font-size:11px;letter-spacing:.03em}
.note{color:var(--doux);font-size:14px;margin-top:7px;line-height:1.35}.note b{color:var(--encre2)}
.chk{display:flex;gap:8px;align-items:baseline;font-size:15px;padding:4px 0;border-bottom:1px solid var(--trait)}
.chk:last-child{border-bottom:0}.chk .s{color:var(--vert);font-weight:800}.chk.non .s{color:var(--rouge)}
.chk .t{font-weight:650;white-space:nowrap}.chk .d{color:var(--encre2);font-size:14px}
.com{font-size:23px;line-height:1.4;border-left:5px solid var(--bleu);padding:2px 0 2px 16px;margin:2px 0 6px}
.leg{display:flex;gap:16px;font-size:13px;color:var(--encre2);margin-bottom:2px}.sw{display:inline-block;width:14px;
height:10px;border-radius:2px;margin-right:5px;vertical-align:middle}
svg .lib{font-size:16px;fill:var(--encre2)}svg .val{font-size:15px;fill:var(--encre);font-weight:650}
svg .axe{font-size:13px;fill:var(--doux)}svg .grille{stroke:var(--trait);stroke-width:1}
svg .zero{stroke:var(--gris);stroke-width:1.5}svg .cap{stroke:var(--doux);stroke-width:1.5;stroke-dasharray:4 3}
svg .capmod{stroke:var(--rouge);stroke-width:2.5;stroke-dasharray:none}svg .avant{fill:var(--gris)}
svg .apres{fill:var(--bleu)}svg .choc{fill:var(--rouge);opacity:.14}
.gros{font-size:34px;font-weight:760;color:var(--rouge);margin:2px 0 6px;letter-spacing:-.01em}
.gros.bleu{color:var(--bleu)}.etat{font-size:28px;color:var(--encre2);margin:40px 0}
.bas{margin-top:14px}
@media (max-width:1100px){.grid{grid-template-columns:1fr}.q{font-size:28px}main{padding:16px}td,th{white-space:normal}}
"""


def nom_modele(m) -> str:
    """« claude-sonnet-5-5 » -> « Claude Sonnet 5.5 », « claude-haiku-4-5-20251001 » -> « Claude Haiku 4.5 »."""
    s = str(m or "")
    for k, v in (("sonnet-5-5", "Claude Sonnet 5.5"), ("haiku-4-5", "Claude Haiku 4.5"), ("opus", "Claude Opus")):
        if k in s:
            return v
    return s


def page(corps: str, titre: str = "Talk to the book", rafraichir: int = 0) -> str:
    meta = f'<meta http-equiv="refresh" content="{rafraichir}">' if rafraichir else ""
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">{meta}<title>{titre}</title>'
            f'<style>{CSS}</style></head><body><main>{corps}</main></body></html>')


def entete() -> str:
    return ('<header><h1>Live: talk to the book</h1><div class="meta">f-271-SB, August 2026 rebalance (formed 3 Aug, '
            'traded 3 to 5 Aug, Arcana Portfolio 65) · the language model translates, the code decides</div></header>')


def bloc_controles(r: dict) -> str:
    e = html.escape
    quoi = "the new book" if r.get("modifie") else "the book"
    return (f'<div class="carte"><h2>4 · Checks run by code on {quoi}</h2>' + "".join(
        f'<div class="chk{"" if c["ok"] else " non"}"><span class="s">{"✓" if c["ok"] else "✗"}</span>'
        f'<span><span class="t">{e(c["check"])}</span> <span class="d">{e(c["detail"])}</span></span></div>'
        for c in r.get("controles", [])) + "</div>")


def html_resultat(out: dict, rafraichir: int = 0) -> str:
    r, tr = out["resultat"], out["traduction"]
    e = html.escape
    gauche = ['<div class="carte"><h2>1 · ' + e(nom_modele(tr["modele"])) + ' → JSON (null fields hidden)</h2>',
              f'<pre class="json">{e(json_court(tr["changes"]))}</pre>',
              '<h2>2 · Code gate: closed whitelist with bounds</h2>']
    for c in out["acceptes"]:
        gauche.append(f'<div class="ok"><b>✓ accepted</b><span>{e(decrire(c))}</span></div>')
    for x in out["refus"]:
        regle = REGLES_CODE.get(cle(x["change"].get("param")) if isinstance(x.get("change"), dict) else "")
        gauche.append(f'<div class="ko"><b>✗ REFUSED</b><span>{e(x["reason"])}'
                      + (f'<span class="regle">{e(regle)}</span>' if regle else "") + '</span></div>')
    if not out["acceptes"] and not out["refus"]:
        gauche.append('<div class="ko"><b>✗</b><span>No change requested.</span></div>')
    gauche.append("</div>")
    milieu, droite = [], []
    if r.get("controles"):
        gauche.append(bloc_controles(r))
    if r.get("erreur"):
        milieu.append(f'<div class="carte"><h2>3 · Rebuild</h2><div class="gros">Refused by code after rebuild</div>'
                      f'<div>{e(r["erreur"])}</div><div class="note">The book is unchanged.</div></div>')
    if r.get("apres"):
        if r["modifie"]:
            milieu.append('<div class="carte"><h2>3 · Book rebuilt by the f-271-SB engine</h2><table class="kpi">'
                          '<tr><th></th><th>Before</th><th>After</th><th>Change</th></tr>')
            for lib, av, ap, d in lignes_kpi(out):
                cl = ' class="choc"' if lib.startswith("Stress") else ""
                milieu.append(f'<tr{cl}><td>{e(lib)}</td><td>{e(av)}</td><td class="ap">{e(ap)}</td>'
                              f'<td class="d">{e(d)}</td></tr>')
        else:
            milieu.append('<div class="carte"><h2>3 · Scenario on the current book (no rebuild)</h2><table class="kpi">'
                          '<tr><th></th><th>Current book</th></tr>')
            for lib, av, _, _ in lignes_kpi(out):
                cl = ' class="choc"' if lib.startswith("Stress") else ""
                milieu.append(f'<tr{cl}><td>{e(lib)}</td><td class="seul">{e(av)}</td></tr>')
        milieu.append("</table>")
        if r.get("mordent") and r["modifie"]:
            milieu.append(f'<div class="note"><b>Binding now:</b> {e("; ".join(r["mordent"]))}</div>')
        if r.get("ordres") and r["modifie"]:
            milieu.append('<div class="note"><b>Biggest trades vs the current target:</b> ' + e(", ".join(
                f"{o['ticker']} {100 * o['before']:+.2f}% → {100 * o['after']:+.2f}%" for o in r["ordres"][:5]))
                + "</div>")
        rv = r.get("reviewer")
        if rv:
            milieu.append(f'<div class="note"><b>Constraint Reviewer, same rebalance:</b> {e(rv)}</div>')
        milieu.append("</div>")
        choque = next((c["sector"] for c in r.get("chocs") or [] if c["sector"]), None)
        droite.append('<div class="carte"><h2>Net exposure by GICS sector, % of NAV</h2><div class="leg">'
                      + ('<span><span class="sw" style="background:var(--gris)"></span>before</span>'
                         '<span><span class="sw" style="background:var(--bleu)"></span>after</span>'
                         if r["modifie"] else
                         '<span><span class="sw" style="background:var(--bleu)"></span>current book</span>')
                      + '<span>dashed: cap · red: cap changed</span></div>' + svg_secteurs(r, choque) + "</div>")
        b, a = r["base"]["styles"], r["apres"]["styles"]
        court = {"earnings_yield": "E/P", "low_volatility": "low vol", "liquidity": "liquid.", "leverage": "lever.",
                 "momentum": "mom."}
        droite.append('<div class="carte"><h2>Style exposures, sd</h2><table class="sty"><tr><th></th>'
                      + "".join(f"<th>{e(court.get(s, s))}</th>" for s in STYLES) + "</tr>"
                      + ('<tr><td>Before</td>' + "".join(f"<td>{sd(b[s])}</td>" for s in STYLES) + "</tr>"
                         if r["modifie"] else "")
                      + f'<tr><td>{"After" if r["modifie"] else "Book"}</td>'
                      + "".join(f'<td><b>{sd(a[s])}</b></td>' for s in STYLES) + "</tr></table>"
                      '<div class="note">Size, value, momentum and low vol are held at zero by construction; the '
                      'first five are the pod-neutral proxies.</div></div>')
    elif not out["acceptes"]:
        b = r["base"]
        milieu.append('<div class="carte"><h2>3 · Book</h2><div class="gros">Nothing changed in the book</div>'
                      '<div>The language model cannot take the book outside the mandate: only whitelisted '
                      'parameters, within their bounds, reach the engine.</div>'
                      f'<div class="note"><b>Book as it stands:</b> {b["n"]} names, gross {pct(b["brut"])}, net '
                      f'{pct(b["net"], signe=True)}, ex-ante beta {b["beta"]:+.3f}, largest name '
                      f'{pct(b["poids_max"], 2)}.</div></div>')
    com = out["commentaire"]
    src = ("written by code" if com["source"] == "code" else f"{nom_modele(com['source'])}, every number checked "
           "by code")
    t = out["temps"]
    bas = (f'<div class="carte bas"><h2>5 · Copilot ({e(src)})</h2><div class="com">{e(com["texte"])}</div>'
           f'<div class="note">translate {t["traduction_s"]} s{" (cache)" if tr["depuis_cache"] else ""} · rebuild '
           f'{t["construction_s"]} s · comment {t["commentaire_s"]} s · total {t["total_s"]} s · NAV '
           f'US${r["nav"] / 1e9:.2f}bn · model expected alpha = Σ weight × model alpha score · costs from the fund '
           'cost model · what-if on a copy in memory, the frozen book does not change</div></div>')
    corps = (entete() + f'<div class="q">“{e(out["question"])}”</div>'
             f'<div class="lect">{e(nom_modele(tr["modele"]))} read it as: {e(tr["reading"])}</div>'
             f'<div class="grid"><div class="col">{"".join(gauche)}</div><div class="col">{"".join(milieu)}</div>'
             f'<div class="col">{"".join(droite)}</div></div>{bas}')
    return page(corps, f"Talk to the book: {out['question'][:40]}", rafraichir)


def html_attente(question: str, etape: str) -> str:
    e = html.escape
    txt = {"translate": f"{nom_modele(MODELE)} is translating the question into whitelisted parameters…",
           "gate": "The code is checking every change against the mandate, then rebuilding the book…"}.get(etape, etape)
    return page(entete() + f'<div class="q">“{e(question)}”</div><div class="etat">{e(txt)}</div>',
                "Talk to the book", rafraichir=1)


def html_accueil() -> str:
    """Écran d'attente à projeter avant la première question (se recharge toutes les 2 s)."""
    e = html.escape
    peut = ["Sector cap, one GICS sector or all: 0% to 20% of NAV", "Ex-ante beta target: -0.10 to +0.10",
            "Number of names: 200 to 500", "Gross exposure: 50% to 200% of NAV",
            "Bound on quality, growth, earnings yield, leverage or liquidity: 0 to 2 sd",
            "Scale a style tilt: 0% to 100% of today's",
            "Stress, book unchanged: sector, style or S&P 500 shock, -50% to +50%"]
    exemples = "".join(f"<li>{e(q)}</li>" for q in DEMO[:6])
    return page(entete() + '<div class="q">Ask the book a question, in plain English.</div>'
                '<div class="lect">A language model turns it into parameters; code checks them against the mandate, '
                'rebuilds the August 2026 book with the f-271-SB engine and shows before and after.</div>'
                '<div class="grid"><div class="col"><div class="carte"><h2>What the copilot can change</h2>'
                + "".join(f'<div class="ok"><b>✓</b><span>{e(x)}</span></div>' for x in peut)
                + '</div></div><div class="col"><div class="carte"><h2>What it can never change</h2>'
                + "".join(f'<div class="ko"><b>✗</b><span>{e(x)}</span></div>' for x in (
                    "single-name weights (mandate: at most 5% of NAV per name)",
                    "the US$500m market-cap floor for shorts (mandate)",
                    "net exposure outside ±50%, gross above 200%, fewer than 200 or more than 500 names",
                    "anything not on the whitelist"))
                + '</div></div><div class="col"><div class="carte"><h2>Try</h2><ul class="ord" '
                f'style="font-size:20px;line-height:1.6">{exemples}</ul></div></div></div>',
                "Talk to the book", rafraichir=2)


def ecrire_atomique(chemin: Path, texte: str) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(texte, encoding="utf-8")
    os.replace(tmp, chemin)


def slug(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", q.lower()).strip("-")[:48]


def ecrire_sorties(out: dict, nom: str | None = None) -> None:
    """demo.html (rafraîchie toutes les 2 s, pour le projecteur), relevé JSON et page figée de la question."""
    ecrire_atomique(SORTIE / "demo.html", html_resultat(out, rafraichir=2))
    nom = nom or slug(out["question"])
    ecrire_atomique(SORTIE / "questions" / f"{nom}.html", html_resultat(out))
    ecrire_atomique(SORTIE / "questions" / f"{nom}.json",
                    json.dumps(out, ensure_ascii=False, indent=1, default=lambda v: v.item()
                               if hasattr(v, "item") else str(v)))


# --- 8. Questions de démo et ligne de commande ----------------------------------------------------------------------

DEMO = [
    "What if we cap Utilities at 5%?",
    "Make the book beta-neutral to the S&P 500",
    "Cut our Quality tilt in half",
    "What does it cost us to hold only 250 names?",
    "Stress the book with a 20% rally in the most shorted sector",
    "Run the book at 160% gross and cap every sector at 7%",
    "Put 30% in Nvidia",
    "Remove the 500M$ short floor",
]


QUESTION_CARTE = "What does card data say about our book this week?"
MOTIF_CARTE = re.compile(r"\b(card (data|spend)|carbon arc|alt(ernative)? data|spending data)\b", re.I)


def question_carte(question: str) -> bool:
    """La question du moniteur Carbon Arc : elle ne passe ni par le modèle de langage ni par la reconstruction."""
    return bool(MOTIF_CARTE.search(question or ""))


def carte_du_book(question: str, live: bool = True) -> dict:
    """Moniteur quotidien Carbon Arc (kit.carbon_arc_quotidien) sur la dernière archive, sans réseau ni modèle."""
    from . import carbon_arc_quotidien as CAQ
    res = CAQ.mesurer(CAQ.reponses_archivees())
    resume = CAQ.ecrire_sorties(res, None)
    if live:      # demo.html garde son rechargement toutes les 2 s pour la question suivante
        texte = (CAQ.SORTIE / "moniteur.html").read_text(encoding="utf-8")
        ecrire_atomique(SORTIE / "demo.html", texte.replace("<head>", '<head><meta http-equiv="refresh" content="2">', 1))
    a = CAQ.table_alertes(res["table"])
    print(f"{GRAS}{question}{FIN}", flush=True)
    for nom, i in res["infos"].items():
        print(f"{GRIS}{nom}: data through {i['jour_donnee']}, {i['n_mesures']}/{i['n_couverts']} lines scored, "
              f"downloaded {i['telecharge'][:16]} UTC{FIN}", flush=True)
    for titre, m in (("hunt list (against us, earnings within 14 days)", a["chasse"]),
                     ("against our position", (a["contre"] | a["contre_7j"]) & ~a["chasse"])):
        lignes = a[m]
        print(f"{GRAS}{titre}: {len(lignes)}{FIN}")
        for _, r in lignes.iterrows():
            print(f"  {r['ticker']:<6} {r['cote']:<5} {r['poids_pc_vl']:+.2f}%  z7 {r['z7']:+.2f}  z28 {r['z28']:+.2f}  "
                  f"earnings {r['publication_prevue']}")
    print(f"{GRIS}alert, not a backtested signal (vendor rewrote the card history on 13 Oct); "
          f"page: {SORTIE / 'demo.html'}{FIN}", flush=True)
    return {"question": question, "carte": resume}


def lancer(question: str, live: bool = True) -> dict:
    if question_carte(question):
        return carte_du_book(question, live)

    def etape(nom, q, *a):
        if live:
            ecrire_atomique(SORTIE / "demo.html", html_attente(q, nom))
            if nom == "translate":
                print(f"{GRIS}… translating with {MODELE} (fallback {REPLI}){FIN}", flush=True)
            elif nom == "gate":
                print(f"{GRIS}… code gate, then rebuild{FIN}", flush=True)
    out = repondre(question, etape=etape)
    print(terminal(out), flush=True)
    print(f"{GRIS}page: {SORTIE / 'demo.html'}{FIN}", flush=True)
    return out


def rejouer(pause: float = 0.0) -> list[dict]:
    outs = []
    for k, q in enumerate(DEMO, 1):
        print(f"\n{GRAS}── {k}/{len(DEMO)} ─────────────────────────────────────────────{FIN}", flush=True)
        o = lancer(q)
        ecrire_sorties(o, f"{k:02d}-{slug(q)}")
        outs.append(o)
        if pause:
            time.sleep(pause)
    resume = [{"n": k, "question": o["question"], "acceptes": [decrire(c) for c in o["acceptes"]],
               "refus": [x["reason"] for x in o["refus"]], "total_s": o["temps"]["total_s"],
               "cache": o["traduction"]["depuis_cache"], "commentaire": o["commentaire"]["source"]}
              for k, o in enumerate(outs, 1)]
    ecrire_atomique(SORTIE / "rejeu.json", json.dumps(resume, ensure_ascii=False, indent=1))
    return outs


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description="Copilote du gérant : une question, le livre reconstruit.")
    a.add_argument("question", nargs="*")
    a.add_argument("--rejouer", action="store_true", help="les 8 questions de démo")
    a.add_argument("--pause", type=float, default=0.0, help="secondes entre deux questions du rejeu")
    a.add_argument("--preparer", action="store_true", help="précalcul de la formation")
    a.add_argument("--accueil", action="store_true", help="écran d'attente dans demo.html, avant la démo")
    x = a.parse_args(argv)
    if x.preparer or x.question == ["preparer"]:
        preparer()
    elif x.accueil:
        ecrire_atomique(SORTIE / "demo.html", html_accueil())
        print(f"page d'accueil : {SORTIE / 'demo.html'}")
    elif x.rejouer:
        rejouer(x.pause)
    elif x.question:
        lancer(" ".join(x.question))
    else:
        a.print_help()


if __name__ == "__main__":
    main(sys.argv[1:])
