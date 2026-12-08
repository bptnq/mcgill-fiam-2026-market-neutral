"""Constraint Reviewer de f-271-SB (sujet, section 5.1, point 1) : ce qui mord, de combien, le remède et son coût.

    PYTHONPATH=src uv run python -m kit.agent_contraintes calculer   # livres et dossiers, sans modèle
    PYTHONPATH=src uv run python -m kit.agent_contraintes appeler    # un appel au modèle par formation (cache)
    PYTHONPATH=src uv run python -m kit.agent_contraintes rendre     # journal, exemples, figure

Rien dans la chaîne n'appelle ce module et le book ne change pas. À chaque formation du gel (test et validation),
le code rejoue la cible de equipe (contraintes_finale.cibles_plafonnees) avec les mêmes entrées que la chaîne
(contexte, livre courant, VL) en relâchant une contrainte à la fois :

- livre proposé : sans plafond sectoriel ni bêta visé (L infini, b* = 0), mêmes paramètres par ailleurs ;
- livre final : f-271-SB tel que la chaîne l'a tenu (plafond 10 %, b* = +0,04) ;
- un livre par contrainte du mandat relâchée seule : plafond de 5 %, 0,25 jour de volume, plancher de 500 M$ pour
  les shorts, neutralité des quatre styles.

Rendement attendu d'un livre : Σ poids × prévision du modèle (rendement excédentaire du mois suivant), en points de
base par mois. L'écart entre livre proposé et livre final se partage entre plafond et bêta visé par la valeur de
Shapley (moyenne des deux ordres), qui somme exactement à l'écart. Les contraintes du mandat sont mesurées une à une
contre le livre final ; ces coûts ne s'additionnent pas. Coût de transaction : modèle de kit.couts, du livre courant
au livre cible, avant l'étalement en trois tranches.

L'agent reçoit un dossier chiffré sans date ni ticker (secteurs nommés) et rend en JSON 3 à 5 phrases en anglais.
Il explique ; il ne décide rien.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import agent_desk as AD
from . import config as C
from . import couts as CO
from . import facteurs_f132 as FF
from . import plafond_f271 as PL
from . import portefeuille as PF

SORTIE = C.SORTIES / "agent_contraintes"
CACHE = SORTIE / "cache" / "reponses.jsonl"
BUDGET_USD = 15.0
PERIODES = ("test", "v1920", "v1718")
STYLES_EN = ("Size", "Value", "Momentum", "Low volatility")
SECTEURS = PL.NOMS_GICS
EPS = 1e-6                          # écart de poids en dessous duquel deux livres sont identiques
SEUIL_BP = 0.05                     # coût (pb/mois) en dessous duquel une contrainte ne mord pas en pratique
FENETRE_BETA = 126                  # séances pour le bêta réalisé glissant, avant la formation


# --- 1. Mesures d'un livre -------------------------------------------------------------------------------------------

def score_alpha(ctx: dict) -> np.ndarray:
    """Prévision neutralisée sur le bêta ex ante et les styles (portefeuille.neutraliser_signal) : le score sur lequel
    la cible classe et pèse les titres. Un titre sans prévision compte 0."""
    return np.nan_to_num(PF.neutraliser_signal(ctx["signal"], ctx), nan=0.0)


def rendement_attendu(w: np.ndarray, score: np.ndarray) -> float:
    """Σ poids × score (rendement excédentaire prévu du mois suivant), en points de base par mois."""
    return float(1e4 * np.sum(w * score))


def cout_transaction(w: np.ndarray, w0: np.ndarray, ctx: dict, nav: float, pc: C.ParamsCouts) -> float:
    """Coût de passer de w0 à w d'un seul ordre par titre (kit.couts), en points de base de la VL."""
    montant = np.abs(w - w0) * nav
    adv = np.nan_to_num(ctx["adv"], nan=0.0)
    vol = np.where(np.isnan(ctx["vol"]), 0.03, ctx["vol"])
    return float(1e4 * np.sum(CO.cout_ordres(montant, adv, vol, ctx["groupe"], pc)) / nav)


def nets_secteurs(w: np.ndarray, sect: np.ndarray) -> dict[str, float]:
    return {SECTEURS.get(int(g), str(g)): v for g, v in FF.nets_secteurs(w, sect).items()}


def plafond_ligne(ctx: dict, nav: float, pp, m) -> np.ndarray:
    """min(5 %, max_jours_adv × ADV / VL), comme la cible."""
    return np.minimum(m.poids_max, pp.max_jours_adv * np.nan_to_num(ctx["adv"], nan=0.0) / nav)


def mesures(w: np.ndarray, ctx: dict, w0: np.ndarray, nav: float, pp, m, pc, score: np.ndarray) -> dict:
    """Chiffres d'un livre : taille, expositions, rendement attendu, rotation et coût depuis le livre courant."""
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    st = np.nan_to_num(ctx["styles"]) .T @ w
    nets = nets_secteurs(w, ctx["secteur"])
    pire = max(nets.items(), key=lambda kv: abs(kv[1])) if nets else ("", 0.0)
    pl = plafond_ligne(ctx, nav, pp, m)
    tenu = w != 0
    au_5 = tenu & (np.abs(w) >= m.poids_max - EPS)
    au_adv = tenu & (pl < m.poids_max - EPS) & (np.abs(w) >= pl - EPS)
    return {"n": int(tenu.sum()), "n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()),
            "brut": float(np.abs(w).sum()), "net": float(w.sum()), "beta": float(w @ b),
            "styles": {s: float(v) for s, v in zip(STYLES_EN, st)}, "secteurs": nets,
            "secteur_max": pire[0], "secteur_max_net": float(pire[1]), "poids_max": float(np.abs(w).max(initial=0)),
            "lignes_a_5pc": int(au_5.sum()), "lignes_au_plafond_adv": int(au_adv.sum()),
            "er_bp": rendement_attendu(w, score), "er_brut_bp": rendement_attendu(w, np.nan_to_num(ctx["signal"])),
            "rotation": 0.5 * float(np.abs(w - w0).sum()),
            "tc_bp": cout_transaction(w, w0, ctx, nav, pc)}


# --- 2. Livres d'une formation ---------------------------------------------------------------------------------------

def sans_styles(ctx: dict) -> dict:
    """Contexte où les styles ne contraignent plus le livre ; le signal reste neutralisé sur les styles (mêmes noms)."""
    s = PF.neutraliser_signal(ctx["signal"], ctx)
    return {**ctx, "signal": s, "styles": np.zeros_like(ctx["styles"])}


def livres(r: dict, cible=None) -> dict[str, dict]:
    """Livres de la formation r (relevé de agent_desk.rejouer_gel) : {nom: {"w": poids} ou {"erreur": texte}}."""
    f = cible or AD.cibles_origine()
    ctx, w0, nav, pp, m, L, b = r["ctx"], r["w_actuel"], r["nav"], r["pp"], r["m"], r["L"], r["b_vise"]
    variantes = {
        "propose": (ctx, pp, m, np.inf, 0.0),
        "cible_pleine": (ctx, replace(pp, bande_valeur=1.0), m, np.inf, 0.0),   # sans la bande d'échange partiel
        "plafond_seul": (ctx, pp, m, L, 0.0),
        "beta_seul": (ctx, pp, m, np.inf, b),
        "libre_5pc": (ctx, pp, replace(m, poids_max=1.0), L, b),
        "libre_adv": (ctx, replace(pp, max_jours_adv=1e9), m, L, b),
        "libre_plancher": (ctx, pp, replace(m, plancher_short_me=0.0), L, b),
        "libre_styles": (sans_styles(ctx), pp, m, L, b),
        "plafond_plus_1pt": (ctx, pp, m, L + 0.01, b),
    }
    out = {"final": {"w": r["cible"]}}
    for nom, (c, p, mm, LL, bb) in variantes.items():
        try:
            out[nom] = {"w": f(c, w0.copy(), nav, p, mm, L=LL, b_vise=bb)[0]}
        except Exception as e:                       # une contrainte relâchée peut rendre la cible infaisable
            out[nom] = {"erreur": f"{type(e).__name__}: {str(e)[:160]}"}
    return out


def beta_realise(jour: pd.DataFrame, date: pd.Timestamp, n: int = FENETRE_BETA) -> float | None:
    """Bêta quotidien du fonds contre le S&P 500 sur les n séances avant la formation (exclue)."""
    h = jour.loc[jour.index < date, ["r_net", "spx"]].dropna().tail(n)
    if len(h) < 20 or h["spx"].var() == 0:
        return None
    return float(np.cov(h["r_net"], h["spx"])[0, 1] / h["spx"].var())


# --- 3. Dossier de la formation --------------------------------------------------------------------------------------

def arr(x: float, d: int = 1) -> float:
    return float(round(x, d))


def dossier(r: dict, jour: pd.DataFrame, periode: str, k: int, n_formations: int) -> dict:
    """Tout ce que le code sait de la formation : livres, contraintes, coûts ; et la part que voit l'agent."""
    ctx, w0, nav, pp, m, L, b = r["ctx"], r["w_actuel"], r["nav"], r["pp"], r["m"], r["L"], r["b_vise"]
    pc = C.ParamsCouts()
    date = pd.Timestamp(ctx["date"])
    lv = livres(r)
    sc = score_alpha(ctx)
    me = {nom: (mesures(v["w"], ctx, w0, nav, pp, m, pc, sc) if "w" in v else v) for nom, v in lv.items()}
    me["courant"] = mesures(w0, ctx, w0, nav, pp, m, pc, sc)
    er = {nom: v.get("er_bp") for nom, v in me.items()}
    # Shapley sur (plafond sectoriel, bêta visé) : moyenne des deux ordres, somme exacte de l'écart
    c_sect = 0.5 * ((er["propose"] - er["plafond_seul"]) + (er["beta_seul"] - er["final"]))
    c_beta = 0.5 * ((er["propose"] - er["beta_seul"]) + (er["plafond_seul"] - er["final"]))
    t_sect = 0.5 * ((me["plafond_seul"]["tc_bp"] - me["propose"]["tc_bp"]) + (me["final"]["tc_bp"] - me["beta_seul"]["tc_bp"]))
    t_beta = 0.5 * ((me["beta_seul"]["tc_bp"] - me["propose"]["tc_bp"]) + (me["final"]["tc_bp"] - me["plafond_seul"]["tc_bp"]))
    wf, wp = lv["final"]["w"], lv["propose"]["w"]
    sect = ctx["secteur"]
    # secteurs du livre proposé au-delà du plafond
    depasse = [{"sector": s, "net_proposed_pct": arr(100 * v), "net_final_pct": arr(100 * me["final"]["secteurs"].get(s, 0.0)),
                "excess_over_cap_pts": arr(100 * (abs(v) - L))}
               for s, v in sorted(me["propose"]["secteurs"].items(), key=lambda kv: -abs(kv[1])) if abs(v) > L + EPS]
    pleine = ([{"sector": s, "net_pct": arr(100 * v)} for s, v in sorted(me["cible_pleine"]["secteurs"].items(),
                                                                       key=lambda kv: -abs(kv[1])) if abs(v) > L + EPS]
              if "secteurs" in me["cible_pleine"] else None)
    # d'où vient l'écart de rendement attendu, secteur par secteur
    s_ = sc
    par_secteur = []
    for g in np.unique(sect[(wf != 0) | (wp != 0)]):
        i = sect == g
        d = float(1e4 * np.sum((wp[i] - wf[i]) * s_[i]))
        par_secteur.append({"sector": SECTEURS.get(int(g), str(g)), "expected_return_lost_bp": arr(d, 2),
                            "net_proposed_pct": arr(100 * wp[i].sum()), "net_final_pct": arr(100 * wf[i].sum())})
    par_secteur = sorted(par_secteur, key=lambda x: -abs(x["expected_return_lost_bp"]))[:5]

    def relache(nom: str) -> dict:
        v = me[nom]
        if "erreur" in v:
            return {"cost_bp_per_month": None, "note": "relaxing it alone makes the target infeasible"}
        diff = float(np.abs(lv[nom]["w"] - wf).max())
        return {"cost_bp_per_month": arr(v["er_bp"] - er["final"], 2), "changes_book": bool(diff > EPS),
                "relaxing_it_adds_transaction_cost_bp": arr(v["tc_bp"] - me["final"]["tc_bp"], 2)}

    styles_libres = me["libre_styles"].get("styles", {})
    libre_pl = lv["libre_plancher"].get("w")
    shorts_petits = (int(((libre_pl < 0) & ((ctx["me_formation"] < m.plancher_short_me)
                                            | (ctx["me_eom"] < m.plancher_short_me))).sum())
                     if libre_pl is not None else None)
    entrees_adv = (int(((lv["libre_adv"]["w"] != 0) & (wf == 0)).sum()) if "w" in lv["libre_adv"] else None)
    f = me["final"]
    contraintes = [
        {"constraint": f"GICS sector net exposure capped at ±{100 * L:.0f}% of NAV (team risk limit)",
         "binds": bool(depasse), "sectors_over_cap_in_proposed_book": depasse,
         "sectors_over_cap_in_full_rebalance_target": pleine,
         "remedy_applied_by_code": "breaching sectors pinned at the cap, rest of the book re-solved for the smallest "
                                   "change that keeps beta and styles on target",
         "cost_bp_per_month": arr(c_sect, 2), "remedy_adds_transaction_cost_bp": arr(t_sect, 2),
         "cap_one_point_looser_recovers_bp_per_month": (arr(me["plafond_plus_1pt"]["er_bp"] - er["final"], 2)
                                                         if "er_bp" in me["plafond_plus_1pt"] else None)},
        {"constraint": f"ex-ante book beta targeted at {b:+.2f} instead of 0 (team choice, offsets a negative "
                       "realised beta)", "binds": bool(b != 0.0),
         "beta_proposed": arr(me["propose"]["beta"], 3), "beta_final": arr(f["beta"], 3),
         "remedy_applied_by_code": "book re-solved for the smallest change that hits the beta target",
         "cost_bp_per_month": arr(c_beta, 2), "remedy_adds_transaction_cost_bp": arr(t_beta, 2)},
        {"constraint": "four style exposures (Size, Value, Momentum, Low volatility) held at zero; checked tolerance "
                       f"±{C.TOLERANCE_NEUTRALITE:.2f}", "style_exposure_if_unconstrained":
             {s: arr(v, 3) for s, v in styles_libres.items()},
         "kind": "team neutrality rule",
         "binds": bool(styles_libres and max(abs(v) for v in styles_libres.values()) > EPS),
         "exceeds_tolerance_if_unconstrained": bool(styles_libres and max(abs(v) for v in styles_libres.values())
                                                      > C.TOLERANCE_NEUTRALITE), **relache("libre_styles")},
        {"constraint": "5% of NAV maximum weight per name (mandate)", "names_at_5pct_in_final_book": f["lignes_a_5pc"],
         "largest_weight_if_unconstrained_pct": arr(100 * me["libre_5pc"].get("poids_max", np.nan), 2),
         "binds": bool(f["lignes_a_5pc"] > 0 or me["libre_5pc"].get("poids_max", 0.0) > m.poids_max + EPS),
         **relache("libre_5pc")},
        {"constraint": f"position at most {pp.max_jours_adv:g} days of average daily volume (team liquidity rule)",
         "names_at_volume_cap_in_final_book": f["lignes_au_plafond_adv"],
         "names_added_if_unconstrained": entrees_adv,
         "binds": bool(f["lignes_au_plafond_adv"] > 0 or (entrees_adv or 0) > 0), **relache("libre_adv")},
        {"constraint": f"shorts only if market cap ≥ US${m.plancher_short_me:.0f}m at formation (mandate)",
         "small_caps_shorted_if_unconstrained": shorts_petits,
         "binds": bool((shorts_petits or 0) > 0), **relache("libre_plancher")},
        {"constraint": f"{C.MANDAT.n_min} to {C.MANDAT.n_max} names (mandate)", "names_final": f["n"],
         "binds": bool(f["n"] <= C.MANDAT.n_min or f["n"] >= C.MANDAT.n_max)},
        {"constraint": f"gross exposure at most {100 * C.MANDAT.brut_max:.0f}% (mandate)",
         "gross_final_pct": arr(100 * f["brut"]), "binds": bool(f["brut"] >= C.MANDAT.brut_max - 1e-3)},
        {"constraint": f"net exposure within ±{100 * C.MANDAT.net_max:.0f}% (mandate)",
         "net_final_pct": arr(100 * f["net"]), "binds": bool(abs(f["net"]) >= C.MANDAT.net_max - 1e-3)},
    ]

    def resume(v: dict) -> dict:
        return {"names": v["n"], "long": v["n_long"], "short": v["n_short"], "gross_pct": arr(100 * v["brut"]),
                "net_pct": arr(100 * v["net"]), "ex_ante_beta": arr(v["beta"], 3),
                "largest_sector": v["secteur_max"], "largest_sector_net_pct": arr(100 * v["secteur_max_net"]),
                "expected_return_bp_per_month": arr(v["er_bp"], 2)}

    br = beta_realise(jour, date)
    agent = {
        "rebalance": f"{k} of {n_formations}",
        "how_the_book_trades": "the full rebalance target is not traded in one go: names already held move only half "
                               "of the way to their target (trading band), so the proposed and final books below "
                               "include that band; the full rebalance target is shown only for the sector cap",
        "units": "weights in % of NAV; expected return = sum of weight x alpha score, where the alpha score is the "
                 "model's predicted next-month excess return with its beta and style components removed (the score "
                 "the book is built on), in basis points per month; transaction cost from the fund's cost model, bp "
                 "of NAV, for trading from the current book to the target in one go",
        "current_book": {**resume(me["courant"]), "realised_beta_last_126_days": None if br is None else arr(br, 3)},
        "proposed_book_without_sector_cap_or_beta_target": {**resume(me["propose"]),
                                                             "turnover_from_current_pct": arr(100 * me["propose"]["rotation"]),
                                                             "transaction_cost_bp": arr(me["propose"]["tc_bp"], 2)},
        "final_book": {**resume(f), "turnover_from_current_pct": arr(100 * f["rotation"]),
                       "transaction_cost_bp": arr(f["tc_bp"], 2)},
        "expected_return_gap_proposed_minus_final_bp_per_month": arr(er["propose"] - er["final"], 2),
        "gap_split_shapley": {"sector_cap": arr(c_sect, 2), "beta_target": arr(c_beta, 2)},
        "transaction_cost_induced_by_sector_cap_and_beta_target_bp": arr(f["tc_bp"] - me["propose"]["tc_bp"], 2),
        "sectors_driving_the_gap": par_secteur,
        "constraints": contraintes,
        "note": "mandate constraints (styles, 5% cap, volume cap, short floor) are each measured by relaxing that "
                "constraint alone from the final book; their costs are not additive with each other or with the "
                "sector/beta split. A negative cost means the constraint did not lower expected return this month. "
                "Transaction-cost fields: positive means more trading cost, negative means less.",
    }
    code = {"date": date.strftime("%Y-%m-%d"), "periode": periode, "rang": k, "nav": nav,
            "apres_coupure_modele": date.strftime("%Y-%m") > AD.COUPURE_ENTRAINEMENT,
            "er": er, "er_prevision_brute": {n: v.get("er_brut_bp") for n, v in me.items()},
            "tc": {n: v.get("tc_bp") for n, v in me.items()},
            "erreurs": {n: v["erreur"] for n, v in me.items() if "erreur" in v},
            "cout_secteur_bp": c_sect, "cout_beta_bp": c_beta, "tc_secteur_bp": t_sect, "tc_beta_bp": t_beta,
            "secteur_max_propose": me["propose"]["secteur_max"], "secteur_max_propose_net": me["propose"]["secteur_max_net"],
            "info_cible": {k_: v for k_, v in r["info"].items() if np.isscalar(v)}}
    return {"code": code, "agent": agent}


def calculer(periodes=PERIODES) -> list[dict]:
    """Rejoue le gel sur chaque période, contrôle la VL, écrit un dossier par formation dans dossiers.jsonl."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = []
    for periode in periodes:
        res, _, releves = AD.rejouer_gel(periode)
        par_seance = {}
        for r in releves:                      # un repli de cibler_avec_repli rappelle la cible : la dernière compte
            par_seance[int(r["ctx"]["seance"])] = r
        rs = [par_seance[s] for s in sorted(par_seance)]
        if len(rs) != len(res["formations"]) // 3 and len(rs) != len({pd.Timestamp(x["date"]).to_period("M") for x in res["formations"]}):
            raise AssertionError(f"{periode} : {len(rs)} cibles relevées")
        for k, r in enumerate(rs, 1):
            d = dossier(r, res["jour"], periode, k, len(rs))
            out.append(d)
            print(f"{periode} {d['code']['date']} écart {d['agent']['expected_return_gap_proposed_minus_final_bp_per_month']:+.2f} pb "
                  f"(secteur {d['code']['cout_secteur_bp']:+.2f}, bêta {d['code']['cout_beta_bp']:+.2f})", flush=True)
    with (SORTIE / "dossiers.jsonl").open("w", encoding="utf-8") as h:
        for d in out:
            h.write(json.dumps(d, ensure_ascii=False) + "\n")
    return out


def lire_dossiers() -> list[dict]:
    return [json.loads(l) for l in (SORTIE / "dossiers.jsonl").read_text(encoding="utf-8").splitlines() if l]


# --- 4. L'agent ------------------------------------------------------------------------------------------------------

CONSIGNES = """You are the pre-trade constraint reviewer of a market-neutral US equity fund (US$1bn at launch, about \
270 names, rebalanced monthly in three tranches). Before each rebalance, deterministic code hands you a dossier: the \
current book, the book the model proposes before the team's sector cap and beta target, the final book after every \
constraint, and for each constraint whether it binds, by how much, the remedy the code applied, and what that remedy \
costs in model-expected return and in transaction cost.

Every number in the dossier was computed by code from data dated on or before the rebalance. You see no dates and no \
tickers, only sectors. You explain; you do not decide. The final book is already fixed by code and will not change \
whatever you write.

Write in English, 3 to 5 sentences and at most 120 words, for the portfolio manager:
- which constraint binds, and by how much (for the sector cap, name the sector and its net exposure before and after);
- what the cheapest remedy is: among the binding constraints, the one whose remedy costs the least expected return, \
or, when only one binds materially, how cheap or expensive its remedy is (the dossier gives what loosening the \
sector cap by one point would recover);
- what the remedies cost in expected return (basis points per month) and in transaction cost.

Rules:
- Use only numbers that appear in the dossier, with the rounding given. Do not compute new numbers, except that you \
may add or subtract two numbers that appear in the dossier.
- Costs below 0.05 bp per month are negligible: say the constraint is nearly free rather than quoting tiny numbers.
- A constraint whose 'binds' field is false does not bind; do not describe it as binding.
- The sector cap, the beta target, style neutrality and the 0.25-day volume rule are team choices; the 5% cap, the \
short floor, the name count, gross and net are mandate rules. Say which is which when it matters.
- The volume rule always binds and always shows a large paper cost, because relaxing it would let the book into \
illiquid names; always set that cost against the extra transaction cost relaxing it would add, and do not call it \
the cheapest remedy.
- No preamble, no hedging, no recommendations to change the book.

Return JSON with: binding_constraints (short names of the constraints that bind materially), main_constraint, \
cheapest_remedy (one short phrase), remedy_cost_bp_per_month (number, the expected-return cost of the cheapest \
remedy as given in the dossier), explanation (the 3 to 5 sentences, in English)."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["binding_constraints", "main_constraint", "cheapest_remedy", "remedy_cost_bp_per_month",
                       "explanation"],
          "properties": {"binding_constraints": {"type": "array", "items": {"type": "string"}},
                         "main_constraint": {"type": "string"}, "cheapest_remedy": {"type": "string"},
                         "remedy_cost_bp_per_month": {"type": "number"}, "explanation": {"type": "string"}}}


REPARATION = ("\n\nFormat check by code: your previous explanation for this dossier had {n} sentences. Write the "
              "explanation again in 3 to 5 sentences, same rules.")
PHRASES_MIN, PHRASES_MAX = 3, 5


def message(d: dict, n_phrases: int | None = None) -> str:
    """Le dossier ; avec n_phrases, la demande de réparation d'un texte hors format (une seule fois)."""
    m = "Dossier for this rebalance (JSON):\n" + json.dumps(d["agent"], ensure_ascii=False, indent=1)
    return m if n_phrases is None else m + REPARATION.format(n=n_phrases)


def cle(d: dict, n_phrases: int | None = None) -> str:
    return AD.empreinte({"modele": AD.MODELE, "effort": AD.EFFORT, "consignes": CONSIGNES,
                         "message": message(d, n_phrases), "schema": SCHEMA})


def hors_format(texte: str) -> bool:
    return not PHRASES_MIN <= AD.phrases(texte) <= PHRASES_MAX


def appeler(periodes=PERIODES, limite: int | None = None) -> list[dict]:
    """Un appel par formation (test d'abord), lu dans le cache quand il y est ; journal des prompts daté."""
    ds = [d for p in periodes for d in lire_dossiers() if d["code"]["periode"] == p]
    if limite:
        ds = ds[:limite]
    taches = [{"consignes": CONSIGNES, "message": message(d), "schema": SCHEMA, "cache": CACHE, "budget_usd": BUDGET_USD,
               "meta": {"agent": "constraint_reviewer", "date_formation": d["code"]["date"],
                        "periode": d["code"]["periode"]}} for d in ds]
    out = AD.appeler_lot(taches)
    for e in out:
        if "erreur" in e:
            print(f"{e.get('date_formation')} ÉCHEC {e['erreur']}", flush=True)
        else:
            print(f"{e['date_formation']} {'cache' if e['depuis_cache'] else e['route']} {e.get('cout_usd', 0):.4f} $ : "
                  f"{e['reponse']['explanation'][:110]}", flush=True)
    with (SORTIE / "echecs.jsonl").open("a", encoding="utf-8") as h:
        for e in out:
            if "erreur" in e:
                h.write(json.dumps(e, ensure_ascii=False) + "\n")
    # le code contrôle le format : un texte hors des 3 à 5 phrases est redemandé une fois, l'original reste au cache
    par_date = {d["code"]["date"]: d for d in ds}
    a_reparer = [(par_date[e["date_formation"]], AD.phrases(e["reponse"]["explanation"])) for e in out
                 if "erreur" not in e and hors_format(e["reponse"]["explanation"])]
    if a_reparer:
        rep = AD.appeler_lot([{"consignes": CONSIGNES, "message": message(d, n), "schema": SCHEMA, "cache": CACHE,
                               "budget_usd": BUDGET_USD,
                               "meta": {"agent": "constraint_reviewer", "date_formation": d["code"]["date"],
                                        "periode": d["code"]["periode"], "reparation_de_phrases": n}}
                              for d, n in a_reparer])
        for e in rep:
            print(f"réparation {e.get('date_formation')} : "
                  f"{e.get('erreur') or AD.phrases(e['reponse']['explanation'])} phrases", flush=True)
    print(f"dépense totale du cache : {AD.depense(CACHE):.2f} $ (équivalent API)")
    return out


# --- 5. Rendu --------------------------------------------------------------------------------------------------------

def journal() -> pd.DataFrame:
    """Une ligne par formation : contraintes qui mordent, coûts, texte de l'agent et contrôles du texte."""
    cache = AD.lire_cache(CACHE)
    lignes = []
    for d in lire_dossiers():
        a, c = d["agent"], d["code"]
        k = cle(d)
        e = cache.get(k)
        repare = None
        if e and hors_format(e["reponse"]["explanation"]):
            k2 = cle(d, AD.phrases(e["reponse"]["explanation"]))
            if k2 in cache:
                repare, k, e = e, k2, cache[k2]
        rep = e["reponse"] if e else {}
        mord = [x["constraint"].split(";")[0].split(" (")[0] for x in a["constraints"] if x.get("binds")]
        sect = a["constraints"][0]["sectors_over_cap_in_proposed_book"]
        cout = lambda i: a["constraints"][i].get("cost_bp_per_month")
        texte = rep.get("explanation", "")
        lignes.append({
            "date": c["date"], "periode": c["periode"], "apres_coupure_modele": c["apres_coupure_modele"],
            "contraintes_qui_mordent": " | ".join(mord),
            "secteurs_au_dela_du_plafond": "; ".join(f"{s['sector']} {s['net_proposed_pct']:+.1f}%→{s['net_final_pct']:+.1f}%"
                                                    for s in sect),
            "secteur_max_propose": c["secteur_max_propose"], "secteur_max_propose_net_pct": round(100 * c["secteur_max_propose_net"], 2),
            "er_propose_bp": round(c["er"]["propose"], 3), "er_final_bp": round(c["er"]["final"], 3),
            "ecart_bp": a["expected_return_gap_proposed_minus_final_bp_per_month"],
            "cout_plafond_secteur_bp": cout(0), "cout_beta_vise_bp": cout(1), "cout_styles_bp": cout(2),
            "cout_plafond_5pc_bp": cout(3), "cout_volume_bp": cout(4), "cout_plancher_short_bp": cout(5),
            "plafond_plus_1pt_rend_bp": a["constraints"][0]["cap_one_point_looser_recovers_bp_per_month"],
            "volume_relache_tc_ajoute_bp": a["constraints"][4].get("relaxing_it_adds_transaction_cost_bp"),
            "lie_secteur": a["constraints"][0]["binds"], "lie_beta": a["constraints"][1]["binds"],
            "lie_styles": a["constraints"][2]["binds"], "lie_5pc": a["constraints"][3]["binds"],
            "lie_volume": a["constraints"][4]["binds"], "lie_plancher": a["constraints"][5]["binds"],
            "lie_lignes": a["constraints"][6]["binds"], "lie_brut": a["constraints"][7]["binds"],
            "lie_net": a["constraints"][8]["binds"],
            "tc_final_bp": a["final_book"]["transaction_cost_bp"],
            "tc_induit_bp": a["transaction_cost_induced_by_sector_cap_and_beta_target_bp"],
            "rotation_finale_pct": a["final_book"]["turnover_from_current_pct"],
            "n_lignes": a["final_book"]["names"], "brut_pct": a["final_book"]["gross_pct"], "net_pct": a["final_book"]["net_pct"],
            "beta_realise_126j": a["current_book"]["realised_beta_last_126_days"],
            "agent_contrainte_principale": rep.get("main_constraint", ""), "agent_remede": rep.get("cheapest_remedy", ""),
            "agent_cout_remede_bp": rep.get("remedy_cost_bp_per_month"),
            "agent_texte": texte, "agent_phrases": AD.phrases(texte) if texte else None,
            "chiffres_non_verifies": " ".join(AD.chiffres_non_verifies(texte, a)) if texte else "",
            "texte_avant_reparation": repare["reponse"]["explanation"] if repare else "",
            "route": (e or {}).get("route"),
            "cout_usd": ((e or {}).get("cout_usd") or 0) + ((repare or {}).get("cout_usd") or 0),
            "cle_cache": k if e else "",
            "erreurs_relachement": "; ".join(f"{k}: {v}" for k, v in c["erreurs"].items()),
        })
    return pd.DataFrame(lignes)


def ecrire_journal() -> pd.DataFrame:
    t = journal()
    t.to_csv(SORTIE / "journal.csv", index=False)
    (SORTIE / "consignes.txt").write_text(CONSIGNES + "\n", encoding="utf-8")   # le prompt système, identique partout
    with (SORTIE / "prompts.jsonl").open("w", encoding="utf-8") as h:     # 8.2.2 : chaque prompt et sa date de formation
        for e in AD.lire_cache(CACHE).values():
            h.write(json.dumps({"date_formation": e.get("date_formation"), "periode": e.get("periode"),
                                "reparation_de_phrases": e.get("reparation_de_phrases"),
                                "cle": e["cle"], "date_appel": e.get("date_appel"), "route": e.get("route"),
                                "modele": e.get("modele"), "consignes": "consignes.txt"
                                if e["requete"]["consignes"] == CONSIGNES else e["requete"]["consignes"],
                                "message": e["requete"]["message"]}, ensure_ascii=False) + "\n")
    return t


LIGNES_FIG = [("lie_secteur", "Sector cap ±10% (team)"), ("lie_beta", "Beta target +0.04 (team)"),
              ("lie_styles", "Style neutrality (team)"), ("lie_volume", "≤0.25 day of volume (team)"),
              ("lie_plancher", "Short floor US$500m (mandate)"), ("lie_5pc", "5% max weight (mandate)"),
              ("lie_lignes", "200–500 names (mandate)"), ("lie_brut", "Gross ≤200% (mandate)"),
              ("lie_net", "Net within ±50% (mandate)")]


def figure(t: pd.DataFrame, chemin: Path) -> None:
    """Diapositive en anglais : coût mensuel du plafond et du bêta visé (barres), et ce qui mord chaque mois (bande)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
    BLEU, ORANGE, GRIS = "#2a78d6", "#eb6834", "#a8a7a1"
    t = t[t["periode"] == "test"].copy()
    t["date"] = pd.to_datetime(t["date"])
    t = t.sort_values("date").reset_index(drop=True)
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig = plt.figure(figsize=(13.33, 7.5), dpi=200, facecolor=SURF)
    ax = fig.add_axes([0.20, 0.47, 0.70, 0.33], facecolor=SURF)
    bx = fig.add_axes([0.20, 0.10, 0.70, 0.30], facecolor=SURF, sharex=ax)
    largeur = 22.0                                     # jours, une barre par formation mensuelle
    s, b_ = t["cout_plafond_secteur_bp"].to_numpy(), t["cout_beta_vise_bp"].to_numpy()
    # barres empilées dans chaque sens : positifs vers le haut, négatifs vers le bas, 2 px d'écart entre segments
    bas_p, bas_n = np.zeros(len(t)), np.zeros(len(t))
    for vals, coul, nom in ((s, BLEU, "Sector cap ±10%"), (b_, ORANGE, "Beta target +0.04")):
        pos, neg = np.clip(vals, 0, None), np.clip(vals, None, 0)
        ax.bar(t["date"], pos, width=largeur, bottom=bas_p, color=coul, edgecolor=SURF, linewidth=0.6, label=nom, zorder=3)
        ax.bar(t["date"], neg, width=largeur, bottom=bas_n, color=coul, edgecolor=SURF, linewidth=0.6, zorder=3)
        bas_p, bas_n = bas_p + pos, bas_n + neg
    ax.axhline(0, color="#bdbcb6", lw=0.9, zorder=2)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.grid(axis="x", visible=False)
    for c in ("top", "right", "left"):
        ax.spines[c].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0, colors=INK2, labelsize=9, labelbottom=False)
    ax.set_ylabel("bp per month", color=INK2, fontsize=9)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2, handlelength=1.0, handleheight=0.8)
    for txt in leg.get_texts():
        txt.set_color(INK2)
    i = int(np.argmax(t["ecart_bp"].to_numpy()))
    ax.annotate(f"{t.loc[i, 'date']:%b %Y}: {t.loc[i, 'ecart_bp']:+.2f} bp\n{t.loc[i, 'secteurs_au_dela_du_plafond'].split(';')[0]}",
                xy=(t.loc[i, "date"], bas_p[i]), xytext=(-12, 8), textcoords="offset points", ha="right", va="bottom",
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    # bande : qui mord, chaque mois
    n = len(LIGNES_FIG)
    for r, (col, nom) in enumerate(LIGNES_FIG):
        y = n - 1 - r
        coul = BLEU if col == "lie_secteur" else ORANGE if col == "lie_beta" else GRIS
        lie = t[col].astype(bool).to_numpy()
        bx.bar(t["date"][lie], 0.78, width=largeur, bottom=y - 0.39, color=coul, edgecolor=SURF, linewidth=0.6)
        bx.bar(t["date"][~lie], 0.78, width=largeur, bottom=y - 0.39, color="#f1f0ec", edgecolor=SURF, linewidth=0.6)
        bx.text(1.01, y, f"{lie.sum()} of {len(t)}", transform=bx.get_yaxis_transform(), va="center", ha="left",
                fontsize=8.5, color=INK2)
    bx.set_yticks(range(n))
    bx.set_yticklabels([nom for _, nom in LIGNES_FIG][::-1], fontsize=8.5, color=INK2)
    bx.set_ylim(-0.6, n - 0.4)
    bx.xaxis.set_major_locator(mdates.YearLocator())
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    bx.tick_params(length=0, colors=INK2, labelsize=9)
    bx.grid(False)
    for c in ("top", "right", "left", "bottom"):
        bx.spines[c].set_visible(False)
    bx.text(1.01, n - 0.3, "binds", transform=bx.get_yaxis_transform(), va="bottom", ha="left", fontsize=8.5,
            color=MUTED)
    med_v = float(np.median(t["cout_volume_bp"])); med_tc = float(np.median(t["volume_relache_tc_ajoute_bp"]))
    fig.text(0.04, 0.955, "Which constraint binds, month by month", fontsize=17, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.04, 0.905, "Constraint Reviewer on f-271-SB, test period Jan 2021 to Aug 2026, 68 monthly rebalances. "
             "Bars: expected return given up by the team's sector cap and beta target (proposed book minus final "
             "book, Shapley split),\nin bp per month of the alpha score the book is built on; below zero, the "
             f"constraint cost nothing that month. Average total {t['ecart_bp'].mean():+.2f} bp per month.",
             fontsize=9.5, color=INK2, ha="left", va="top", linespacing=1.4)
    fig.text(0.04, 0.02, f"The volume rule binds every month: relaxing it alone adds a median {med_v:.1f} bp per month "
             f"of paper alpha but {med_tc:.0f} bp of trading cost. Mandate rules measured by relaxing each alone. "
             "Source: sorties/agent_contraintes/journal.csv.", fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(chemin, facecolor=SURF)
    plt.close(fig)


def exemples(t: pd.DataFrame, dates: tuple[str, ...] = ("2025-11-03", "2026-04-01", "2024-09-03")) -> str:
    """Trois cas forts pour la diapositive, tirés du journal et des dossiers (aucun chiffre tapé à la main)."""
    ds = {d["code"]["date"]: d for d in lire_dossiers()}
    out = ["# Constraint Reviewer : trois exemples pour la diapositive", "",
           "Chaque chiffre vient de `journal.csv` (colonnes citées) ou de `dossiers.jsonl` ; le texte de l'agent est "
           "recopié tel quel depuis le cache (`cache/reponses.jsonl`, clé citée). L'agent ne voit ni la date ni les "
           "tickers.", ""]
    for date in dates:
        x = t[t["date"] == date].iloc[0]
        a = ds[date]["agent"]
        sect = a["constraints"][0]
        pleine = "; ".join(f"{s['sector']} {s['net_pct']:+.1f}%" for s in sect["sectors_over_cap_in_full_rebalance_target"])
        out += [f"## {date}", "",
                f"- Secteurs au-delà de ±10 % : cible pleine (avant la bande d'échange) {pleine} ; livre proposé → "
                f"livre final {x['secteurs_au_dela_du_plafond']}.",
                f"- Rendement attendu : proposé {x['er_propose_bp']:.2f} pb/mois, final {x['er_final_bp']:.2f} ; écart "
                f"{x['ecart_bp']:+.2f} pb dont plafond {x['cout_plafond_secteur_bp']:+.2f} et bêta visé "
                f"{x['cout_beta_vise_bp']:+.2f} (Shapley) ; un point de plafond en plus rendrait "
                f"{x['plafond_plus_1pt_rend_bp']:+.2f} pb.",
                f"- Coût de transaction induit par plafond et bêta visé : {x['tc_induit_bp']:+.2f} pb ; règle de volume : "
                f"{x['cout_volume_bp']:+.2f} pb/mois d'alpha sur le papier contre {x['volume_relache_tc_ajoute_bp']:+.2f} "
                f"pb de coût de transaction si on la relâchait.",
                f"- Agent ({AD.MODELE}, clé `{x['cle_cache'][:16]}`) : contrainte principale « {x['agent_contrainte_principale']} », "
                f"remède le moins cher « {x['agent_remede']} » ({x['agent_cout_remede_bp']} pb/mois).", "",
                f"> {x['agent_texte']}", ""]
    return "\n".join(out)


def resume(t: pd.DataFrame) -> dict:
    """Chiffres de synthèse cités par le README et le deck, par période ; coûts des appels."""
    out = {"modele": AD.MODELE, "effort": AD.EFFORT, "sortie_modele": AD.SORTIE_MODELE,
           "coupure_entrainement": AD.COUPURE_ENTRAINEMENT, "coupure_connaissance": AD.COUPURE_CONNAISSANCE}
    for periode, g in t.groupby("periode"):
        lie = lambda c: int(g[c].astype(str).eq("True").sum())
        out[periode] = {
            "formations": int(len(g)), "apres_coupure_modele": int(g["apres_coupure_modele"].astype(str).eq("True").sum()),
            "ecart_moyen_bp": round(float(g["ecart_bp"].mean()), 3),
            "plafond_secteur_moyen_bp": round(float(g["cout_plafond_secteur_bp"].mean()), 3),
            "beta_vise_moyen_bp": round(float(g["cout_beta_vise_bp"].mean()), 3),
            "plafond_secteur_negatif_mois": int((g["cout_plafond_secteur_bp"] < 0).sum()),
            "ecart_max_bp": round(float(g["ecart_bp"].max()), 2), "ecart_max_date": str(g.loc[g["ecart_bp"].idxmax(), "date"]),
            "er_final_moyen_bp": round(float(g["er_final_bp"].mean()), 2),
            "tc_induit_moyen_bp": round(float(g["tc_induit_bp"].mean()), 3),
            "styles_moyen_bp": round(float(g["cout_styles_bp"].mean()), 3),
            "volume_alpha_papier_median_bp": round(float(g["cout_volume_bp"].median()), 2),
            "volume_tc_ajoute_median_bp": round(float(g["volume_relache_tc_ajoute_bp"].median()), 1),
            "plancher_short_moyen_bp": round(float(g["cout_plancher_short_bp"].mean()), 3),
            "mois_ou_ca_mord": {c: lie(c) for c in ("lie_secteur", "lie_beta", "lie_styles", "lie_volume", "lie_plancher",
                                                   "lie_5pc", "lie_lignes", "lie_brut", "lie_net")},
            "secteur_le_plus_souvent_au_plafond": g["secteur_max_propose"].value_counts().index[0],
            "secteur_au_plafond_mois": int(g["secteur_max_propose"].value_counts().iloc[0])}
    cache = AD.lire_cache(CACHE)
    essais = [l for f in sorted((SORTIE / "cache").glob("essais_*.jsonl")) for l in AD.lire_cache(f).values()]
    out["appels"] = {"reponses_au_cache": len(cache), "reparations_de_phrases": sum(1 for e in cache.values()
                                                                                   if e.get("reparation_de_phrases")),
                     "essais_de_prompt": len(essais), "routes": sorted({e.get("route") for e in cache.values()}),
                     "cout_usd_equivalent_api": round(sum(e.get("cout_usd") or 0 for e in cache.values())
                                                      + sum(e.get("cout_usd") or 0 for e in essais), 3),
                     "textes_hors_3_a_5_phrases": int(((t["agent_phrases"] < 3) | (t["agent_phrases"] > 5)).sum()),
                     "textes_avec_chiffre_introuvable": int((t["chiffres_non_verifies"].fillna("").astype(str) != "").sum())}
    (SORTIE / "resume.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def rendre() -> pd.DataFrame:
    t = ecrire_journal()
    figure(t, SORTIE / "which_constraint_binds.png")
    (SORTIE / "exemples.md").write_text(exemples(t), encoding="utf-8")
    resume(t)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["calculer", "appeler", "rendre"])
    a.add_argument("--periodes", nargs="+", default=list(PERIODES))
    a.add_argument("--limite", type=int)
    x = a.parse_args()
    if x.etape == "calculer":
        calculer(x.periodes)
    elif x.etape == "appeler":
        appeler(x.periodes, x.limite)
    else:
        rendre()
