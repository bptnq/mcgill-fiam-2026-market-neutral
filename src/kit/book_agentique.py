"""f-271-AG : le book agentique de production. Règle écrite avant tout calcul : sorties/book_agentique/REGLE.md.

À chaque formation mensuelle, une pile d'étages branchables travaille dans la boucle du portefeuille : chaque agent
propose une modification bornée autour de la base déterministe de f-271-SB, le code tranche et refait respecter toutes
les contraintes. Un étage en panne (appel en échec, sortie illisible, contrôle refusé) ne fait rien pour la formation
et la panne est journalisée. Tous les drapeaux à faux : la chaîne du gel, VL identique au bit près (contrôlé).

Étages branchés ici (les autres sont des emplacements en attente, voir ETAGES) :
- 3 données : correction des radiations (kit.sorties_de_cote, comptabilité) et Anomaly Agent (décisions de
  sorties/agent_anomalies/, variante C : cut 50 % ou exit pour le mois, réduction seulement) ;
- 4 taille : Risk Governor (kit.agent_risque, couche agent:haiku45, réduction seulement) ;
- 5 alertes : red team (sorties/red_team/, répétition r1) et grappes de la taxonomie apprise
  (sorties/taxonomie_apprise/) deviennent des entrées du dossier du Risk Governor, sans décision directe ;
- 6 ordres : tri des ordres A2 (copie de la branche agents-risque, sorties/book_agentique/composants/) ;
- 7 construction : code de f-271-SB, relevé de chaque formation pour le Constraint Reviewer (kit.agent_contraintes) ;
- après le mois : contributions de l'Explainer, au journal.

    PYTHONPATH=src uv run python -m kit.book_agentique controle                 # drapeaux à faux = gel, au bit près
    PYTHONPATH=src uv run python -m kit.book_agentique valider --piles ...      # 2017-2018 et 2019-2020
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import contraintes_finale as CF
from . import controles as K
from . import f04 as F4
from . import facteurs_f132 as FF
from . import lot_construction as LC
from . import plafond_f271 as PL
from . import rythmes as RY

SORTIE = C.SORTIES / "book_agentique"
TRAVAIL = C.CACHE / "book_agentique"
PERIODES_VALIDATION = ("v1718", "v1920")
MODELE_LLM = "claude-haiku-4-5-20251001"
DATES_LLM = {"sortie": "2025-10-15", "connaissance_fiable": "2025-02", "fin_donnees_entrainement": "2025-07"}

# Huit étages (REGLE.md, section 2). Disponible : code et règle de l'auteur sur origin/main ou agents-risque.
ETAGES = {
    "1_allocation": {"composant": "CIO agentique (sorties/cio_agentique/)", "drapeaux": ("cio",)},
    "2_signal": {"composant": "score hybride V2 (sorties/llm_gerant/), réseau latent si adopté", "drapeaux": ("signal",)},
    "3_donnees": {"composant": "correction des radiations (kit.sorties_de_cote) + Anomaly Agent",
                  "drapeaux": ("radiations", "anomalies")},
    "4_taille": {"composant": "meta-labeling (sorties/meta_labeling/) + Risk Governor (kit.agent_risque)",
                 "drapeaux": ("meta_labeling", "risk_governor")},
    "5_alertes": {"composant": "red team + taxonomie apprise, entrées du Risk Governor",
                  "drapeaux": ("alertes_red_team", "alertes_taxonomie")},
    "6_ordres": {"composant": "tri des ordres A2 (agents-risque) + comité multi-agents (sorties/comite_agents/)",
                 "drapeaux": ("tri_ordres", "comite")},
    "7_construction": {"composant": "code de f-271-SB + Constraint Reviewer", "drapeaux": ("revue",)},
    "8_apres_mois": {"composant": "boucle fermée sur les plafonds (sorties/boucle_fermee/)", "drapeaux": ("boucle",)},
}
EN_ATTENTE = ("cio", "meta_labeling")     # composants absents du harnais (boucle 16:19, signal V2 16:32, comité 16:34)


@dataclass(frozen=True)
class Pile:
    """Une composition de la pile ; chaque drapeau branche un étage, faux partout = f-271-SB."""
    nom: str
    radiations: bool = False
    anomalies: bool = False
    risk_governor: bool = False
    alertes_red_team: bool = False
    alertes_taxonomie: bool = False
    tri_ordres: bool = False
    revue: bool = True                 # relevé des formations pour le Constraint Reviewer, sans effet sur le livre
    cio: bool = False
    signal: bool = False
    meta_labeling: bool = False
    comite: bool = False
    boucle: bool = False
    signal_mode: str = "v2"            # « v2 » (LLM), « jumeau » (même univers, sans LLM), « hasard » (u permuté)
    boucle_plafond_max: float = 0.15   # 0.10 : la boucle ne peut que resserrer (plafond dur de 10 % de la fiche)

    def __post_init__(self):
        absents = [d for d in EN_ATTENTE if getattr(self, d)]
        if absents:
            raise ValueError(f"étages en attente, composant absent : {absents}")
        # sans Risk Governor (amendement 2), les alertes sont seulement journalisées

    def actifs(self) -> list[str]:
        return [d for d in ("signal", "radiations", "anomalies", "risk_governor", "alertes_red_team",
                            "alertes_taxonomie", "comite", "tri_ordres", "boucle") if getattr(self, d)]


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def maintenant() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ecrire_json(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False,
                              default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
    os.replace(tmp, chemin)


def propre(v):
    """Valeur sérialisable en JSON (numpy, NaN, Timestamp)."""
    if isinstance(v, dict):
        return {str(k): propre(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [propre(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    return v


# --- Journal des décisions (piste d'audit) -------------------------------------------------------------------------

class Journal:
    """Une ligne par décision d'agent et par formation : étage, agent, entrée anonyme, sortie, décision du code."""

    def __init__(self, pile: str, periode: str):
        self.pile, self.periode = pile, periode
        self.lignes: list[dict] = []

    def ajouter(self, etage: str, agent: str, date_formation, **champs) -> None:
        self.lignes.append(propre({"pile": self.pile, "periode": self.periode, "etage": etage, "agent": agent,
                                   "date_formation": pd.Timestamp(date_formation).strftime("%Y-%m-%d"),
                                   **champs}))

    def ecrire(self, chemin: Path) -> None:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        tmp = chemin.with_name(chemin.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as h:
            for x in self.lignes:
                h.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tmp, chemin)


# --- Étage 2 : score hybride V2 (sorties/llm_gerant/) ------------------------------------------------------------------

def signal_hybride(livre: dict, periode: str, journal: Journal, mode: str = "v2") -> dict:
    """V2 de sorties/llm_gerant/ (formule de l'auteur, signaux()) : sur l'univers présenté P_t de chaque formation,
    signal = rang centile du score du modèle + 0,1 x centile du LLM dans son lot ; l'agent ne fait que départager à
    l'intérieur des déciles du modèle (0,1 = un décile). Hors de P_t, NaN comme chez l'auteur. Une formation sans
    scores garde le signal du modèle (repli). Les scores sont ceux de l'auteur (cache/llm_gerant/scores_<période>.pkl),
    indépendants du livre."""
    import pickle
    f = C.CACHE / "llm_gerant" / f"scores_{periode}.pkl"
    if not f.exists():
        for fo, ctx in livre["formations"].items():
            journal.ajouter("2_signal", "llm_pm_v2", livre["dates"][fo], statut="repli", raison=f"{f.name} absent")
        return livre
    with open(f, "rb") as h:
        sc = pickle.load(h)
    perm = np.asarray(livre["permnos"])
    if not np.array_equal(perm[sc["j"].to_numpy()], sc["permno"].to_numpy()):
        raise AssertionError("scores de llm_gerant : indices j différents de ceux de la préparation")
    par_f = {int(x): g for x, g in sc.groupby("seance")}
    nJ = len(perm)
    formations = {}
    for fo, ctx in livre["formations"].items():
        g = par_f.get(int(fo))
        if g is None:
            journal.ajouter("2_signal", "llm_pm_v2", livre["dates"][fo], statut="repli", raison="formation sans scores")
            formations[fo] = ctx
            continue
        j = g["j"].to_numpy()
        modele = np.asarray(ctx["signal"], float)[j]
        rc = ((pd.Series(modele).rank(method="average") - 0.5) / len(modele)).to_numpy()
        s_ = np.full(nJ, np.nan)
        if mode == "v2":
            u = g["u"].to_numpy()
        elif mode == "jumeau":                        # même univers présenté, score du modèle seul (aucun départage)
            u = np.zeros(len(j))
        elif mode == "hasard":                        # u du LLM permuté au hasard dans chaque lot, graine fixe
            u = np.empty(len(j))
            for lot, ix in g.reset_index(drop=True).groupby("lot").groups.items():
                ix = np.asarray(ix)
                u[ix] = np.random.default_rng([20261028, int(fo), int(lot)]).permutation(g["u"].to_numpy()[ix])
        else:
            raise ValueError(mode)
        s_[j] = rc + 0.1 * u
        dec_m = np.floor(10 * rc).clip(0, 9)
        rang_v2 = pd.Series(s_[j]).rank().to_numpy()
        rang_m = pd.Series(rc).rank().to_numpy()
        journal.ajouter("2_signal", f"llm_pm_{mode}", livre["dates"][fo], statut="applique",
                        modele=MODELE_LLM if mode == "v2" else "aucun",
                        univers_presente=int(len(j)), lots=int(g["lot"].nunique()),
                        correlation_rang_avec_modele=float(np.corrcoef(rang_v2, rang_m)[0, 1]),
                        part_titres_qui_changent_de_rang_de_plus_de_5_pct=float(np.mean(np.abs(rang_v2 - rang_m)
                                                                                         > 0.05 * len(j))),
                        deciles_du_modele_inchanges=True if np.all(np.floor(10 * rc) == dec_m) else False)
        formations[fo] = {**ctx, "signal": s_}
    return {**livre, "formations": formations}


# --- Étage 3 : Anomaly Agent ---------------------------------------------------------------------------------------

def decisions_anomalies(periode: str, permnos: np.ndarray) -> dict[int, dict[int, dict]]:
    """{séance de formation : {j : décision}} : la recommandation retenue de l'agent (médiane de trois tirages),
    produite par son auteur sur les lignes en anomalie de f-271-SB (sorties/agent_anomalies/)."""
    dos = C.SORTIES / "agent_anomalies"
    a = pd.read_csv(dos / "anomalies.csv")
    d = pd.read_csv(dos / "decisions.csv")
    m = a.merge(d[["id", "recommandation_retenue", "multiplicateur", "classification_majoritaire", "unanime",
                   "raison_tirage0"]], on="id", how="inner", validate="one_to_one")
    m = m[m["periode"] == periode]
    j_de = {int(p): i for i, p in enumerate(permnos)}
    out: dict[int, dict[int, dict]] = {}
    for _, x in m.iterrows():
        j = j_de.get(int(x["permno"]))
        if j is None:
            continue
        out.setdefault(int(x["seance"]), {})[j] = {
            "id": x["id"], "multiplicateur": float(x["multiplicateur"]), "recommandation": x["recommandation_retenue"],
            "classification": x["classification_majoritaire"], "unanime": bool(x["unanime"]),
            "raison": str(x["raison_tirage0"])[:300], "cote": x["cote"], "multiple": float(x["multiple"])}
    return out


# --- Étage 5 : alertes, entrées du Risk Governor ---------------------------------------------------------------------

TEXTE_ALERTE = {
    "red_team_line": "red_team: an adversarial reviewer named this position as one of the pockets most likely to "
                     "break the book this month",
    "red_team_sector": "red_team: an adversarial reviewer named this position's sector as one of the pockets most "
                       "likely to break the book this month; the position is among the largest on the side of the "
                       "sector's net exposure",
    "red_team_size": "red_team: an adversarial reviewer named this position's size decile as one of the pockets most "
                     "likely to break the book this month; the position is among the largest on the side of that "
                     "pocket's net exposure",
    "learned_cluster": "learned_cluster: this position belongs to a data-driven cluster of co-moving stocks whose net "
                       "exposure exceeds 5% of capital, and it is among the largest positions on that side",
}
N_PAR_POCHE = 5
SEUIL_GRAPPE = 0.05


def designations_red_team() -> dict[str, list[str]]:
    """{"periode:seance" : poches désignées par l'agent, répétition r1} (sorties/red_team/reponses.jsonl)."""
    out = {}
    for ligne in (C.SORTIES / "red_team" / "reponses.jsonl").read_text(encoding="utf-8").splitlines():
        if not ligne.strip():
            continue
        x = json.loads(ligne)
        if x["repetition"] == "r1":
            out[x["mois"]] = [s["pocket"] for s in x["reponse"]["scenarios"]] if x.get("reponse") else []
    return out


def codes_secteurs_red_team() -> dict[str, int]:
    """Code anonyme S1..S11 -> code GICS (permutation de l'auteur, jamais montrée au modèle)."""
    c = json.loads((C.SORTIES / "red_team" / "codes_secteurs.json").read_text(encoding="utf-8"))
    return {v: int(k) for k, v in c.items()}


def plus_grosses(w: np.ndarray, masque: np.ndarray, n: int = N_PAR_POCHE) -> list[int]:
    """Les n plus grosses lignes du masque du côté de son exposition nette (les deux côtés si le net est nul)."""
    j = np.flatnonzero(masque & (w != 0))
    if not len(j):
        return []
    net = float(w[j].sum())
    if net != 0:
        j = j[np.sign(w[j]) == np.sign(net)]
    ordre = j[np.argsort(-np.abs(w[j]), kind="stable")]
    return [int(x) for x in ordre[:n]]


def alertes_red_team(poches: list[str], ctx: dict, w: np.ndarray, codes: dict[str, int]) -> tuple[dict, list]:
    """{j : [clés d'alerte]} et poches non traduites, pour le livre proposé w (20 plus grosses lignes : L01..L20)."""
    out: dict[int, list[str]] = {}
    ignorees = []
    tenus = np.flatnonzero(w)
    top = tenus[np.argsort(-np.abs(w[tenus]), kind="stable")][:20]
    for p in poches:
        genre, _, code = p.partition(":")
        if genre == "line" and code.startswith("L") and code[1:].isdigit() and int(code[1:]) <= len(top):
            out.setdefault(int(top[int(code[1:]) - 1]), []).append("red_team_line")
        elif genre == "sector" and code in codes:
            for j in plus_grosses(w, ctx["secteur"] == codes[code]):
                out.setdefault(j, []).append("red_team_sector")
        elif genre == "size" and code.startswith("D") and code[1:].isdigit():
            k = int(code[1:])
            me = np.asarray(ctx["me_formation"], dtype=np.float64)
            u = np.asarray(ctx["univers"], dtype=bool) & np.isfinite(me)
            bornes = np.nanquantile(me[u], np.linspace(0, 1, 11))
            dec = np.clip(np.searchsorted(bornes, me, side="right"), 1, 10)
            for j in plus_grosses(w, u & (dec == k)):
                out.setdefault(j, []).append("red_team_size")
        else:
            ignorees.append(p)
    return out, ignorees


def alertes_grappes(grappe: np.ndarray, w: np.ndarray) -> tuple[dict, list]:
    """{j : ["learned_cluster"]} pour les grappes apprises dont |net| > 5 % de la VL ; et ces grappes (id, net)."""
    out: dict[int, list[str]] = {}
    lourdes = []
    for g in np.unique(grappe[(w != 0) & (grappe > 0)]):
        m = grappe == g
        net = float(w[m].sum())
        if abs(net) > SEUIL_GRAPPE:
            lourdes.append((int(g), net))
            for j in plus_grosses(w, m):
                out.setdefault(j, []).append("learned_cluster")
    return out, lourdes


class Alertes:
    """Traduit, à chaque formation, les sorties de la red team et du moniteur de grappes en alertes par ligne."""

    def __init__(self, periode: str, red_team: bool, taxonomie: bool, journal: Journal):
        self.periode, self.journal = periode, journal
        self.rt = designations_red_team() if red_team else None
        self.codes = codes_secteurs_red_team() if red_team else None
        self.grappes = None
        if taxonomie:
            import pickle
            with open(C.CACHE / "taxonomie_apprise" / f"grappes_{periode}.pkl", "rb") as h:
                self.grappes = pickle.load(h)

    def __call__(self, ctx: dict, w: np.ndarray) -> dict[int, list[str]]:
        f = int(ctx["seance"])
        out: dict[int, list[str]] = {}
        if self.rt is not None:
            poches = self.rt.get(f"{self.periode}:{f}")
            if poches is None:
                self.journal.ajouter("5_alertes", "red_team", ctx["date"], statut="repli", raison="aucune réponse")
            else:
                a, ign = alertes_red_team(poches, ctx, w, self.codes)
                for j, v in a.items():
                    out.setdefault(j, []).extend(v)
                tenus = np.flatnonzero(w)
                top = tenus[np.argsort(-np.abs(w[tenus]), kind="stable")][:20]
                self.journal.ajouter("5_alertes", "red_team", ctx["date"], statut="ok", poches=poches,
                                     poches_non_traduites=ign, lignes_alertees=len(a), seance=f,
                                     poids_L01_L20=[float(w[j]) for j in top])
        if self.grappes is not None:
            g = self.grappes.get(f)
            if g is None:
                self.journal.ajouter("5_alertes", "taxonomie", ctx["date"], statut="repli", raison="grappes absentes")
            else:
                a, lourdes = alertes_grappes(np.asarray(g["grappe"]), w)
                for j, v in a.items():
                    out.setdefault(j, []).extend(v)
                self.journal.ajouter("5_alertes", "taxonomie", ctx["date"], statut="ok", grappes_lourdes=lourdes,
                                     lignes_alertees=len(a))
        return {j: sorted(set(v)) for j, v in out.items()}


# --- Étage 4 : Risk Governor, avec les alertes en entrée -------------------------------------------------------------

def couche_risk_governor(appels: bool = True, alertes: Alertes | None = None, tickers: set | None = None):
    """Couche agent:haiku45 de kit.agent_risque ; cache de l'auteur lu, nouvelles réponses dans TRAVAIL."""
    from . import agent_risque as AR

    class AgentAG(AR.Agent):
        def __init__(self):
            super().__init__("haiku45", appels=appels, dossier_cache=TRAVAIL / "risk_governor")
            auteur = AR.lire_cache(AR.CACHE_AGENT / f"{self.modele}.jsonl")
            self.cache = {**auteur, **self.cache}
            self.n_bloques = 0

        def decider(self, dossiers):
            """Relit le cache commun avant d'appeler : plusieurs piles tournent en parallèle sur les mêmes dossiers."""
            with self.verrou:
                for k, e in AR.lire_cache(self.chemin).items():
                    self.cache.setdefault(k, e)
            return super().decider(dossiers)

    class CoucheAG(AR.CoucheAgent):
        """Dossier de l'auteur ; clé « alerts » ajoutée seulement si une alerte existe ; contrôle d'intégrité du texte
        (année, symbole $, ticker du panel) avant tout appel : un dossier refusé garde la taille (repli)."""

        def multiplicateurs(self, t, ctx):
            dossiers = []
            for _, r in t.iterrows():
                d = AR.dossier(r)
                al = r.get("alertes") if "alertes" in t else None
                if al:
                    d["alerts"] = [TEXTE_ALERTE[a] for a in al]
                dossiers.append(d)
            bloques = [bool(AR.controler_texte(AR.texte_dossier(d), tickers or set())) for d in dossiers]
            self.dossiers = dossiers
            envoyes = [d for d, b in zip(dossiers, bloques) if not b]
            reps = iter(self.agent.decider(envoyes)) if envoyes else iter(())
            out = []
            for d, b in zip(dossiers, bloques):
                if b:
                    self.agent.n_bloques += 1
                    out.append({"multiplicateur": 1.0, "raison": "dossier refusé par le contrôle d'intégrité",
                                "statut": "bloque_integrite", "cle": AR.cle(self.agent.modele, d), "decision": "",
                                "reason_code": "", "confiance": ""})
                else:
                    out.append(next(reps))
            self.reponses = out
            return (np.array([r["multiplicateur"] for r in out]), [r["raison"] for r in out],
                    [r["statut"] for r in out], [r["cle"] for r in out])

    c = CoucheAG("agent:haiku45", AgentAG())
    c.alertes = alertes
    return c


def cibles_couche_alertes(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                          L: float = np.inf, b_vise: float = 0.0, couche_=None) -> tuple[np.ndarray, dict]:
    """agent_risque.cibles_couche, plus les alertes de l'étage 5 : une ligne alertée passe par le Risk Governor même
    sans déclencheur, et son dossier porte la clé « alerts ». Sans alerte, identique à cibles_couche."""
    from . import agent_risque as AR

    w0, info = CF.cibles_plafonnees(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise)
    t = AR.table_lignes(ctx, w0, w_actuel, nav, pp, m)
    al = couche_.alertes(ctx, w0) if couche_.alertes is not None else {}
    t["alertes"] = [al.get(int(j), []) for j in t["j"]]
    d = t[(t["n_declencheurs"] > 0) | t["alertes"].map(bool)].reset_index(drop=True)
    date = pd.Timestamp(ctx["date"])
    resume = {"date": date, "seance": int(ctx["seance"]), "lignes": len(t), "declenchees": len(d),
              "alertees": int(t["alertes"].map(bool).sum()),
              "alertees_seules": int((t["alertes"].map(bool) & (t["n_declencheurs"] == 0)).sum()),
              **{f"n_{x}": int(t[AR.COLONNE[x]].sum()) for x in AR.DECLENCHEURS}}
    if d.empty:
        couche_.formations.append({**resume, "modifiees": 0})
        return w0, info
    mult, raisons, statuts, cles = couche_.multiplicateurs(d, ctx)
    applique = AR.proteger_largeur(d, np.asarray(mult, dtype=np.float64), len(t), m)
    for i, r in d.iterrows():
        dos = couche_.dossiers[i]
        couche_.journal.append({
            "date_formation": date.strftime("%Y-%m-%d"), "seance": int(ctx["seance"]), "couche": couche_.nom,
            "j": int(r["j"]), "cote": r["cote"], "secteur": AR.NOMS_SECTEURS.get(int(r["secteur"]), "Unknown"),
            "declencheurs": r["declencheurs"], "n_declencheurs": int(r["n_declencheurs"]), "alertes": r["alertes"],
            "multiplicateur": float(mult[i]), "multiplicateur_applique": float(applique[i]),
            "raison": raisons[i], "statut": statuts[i], "cle_dossier": cles[i],
            **{k: couche_.reponses[i].get(k, "") for k in ("decision", "reason_code", "confiance")},
            "prompt": AR.texte_dossier(dos), "poids_propose": float(r["poids"]), "rang_jambe": int(r["rang_jambe"])})
    resume["modifiees"] = int((applique != 1).sum())
    couche_.formations.append(resume)
    if np.all(applique == 1.0):
        return w0, info
    mv = np.ones(len(w0))
    mv[d["j"].to_numpy()] = applique
    w1, info1 = CF.cibles_plafonnees(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise, mult=mv)
    return w1, {**info1, "agent_risque_modifiees": resume["modifiees"]}


def cibles_avec_alertes_journal(ctx: dict, w_actuel: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT,
                                L=np.inf, b_vise: float = 0.0, base=None, alertes=None, journal=None, noms=None,
                                **kw) -> tuple[np.ndarray, dict]:
    """Cible de la chaîne inchangée ; les alertes de la red team et des grappes sont calculées sur le livre proposé et
    journalisées ligne par ligne, sans toucher aux poids (amendement 2)."""
    w, info = base(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise, **kw)
    al = alertes(ctx, w)
    tic = (lambda j: str(noms["ticker"].get(j, ""))) if noms is not None and "ticker" in noms else (lambda j: "")
    for j, cles in sorted(al.items()):
        journal.ajouter("5_alertes", "alerte_ligne", ctx["date"], statut="journal", j=int(j), ticker=tic(j),
                        cote="long" if w[j] > 0 else "short", poids=float(w[j]), alertes=cles,
                        secteur=PL.NOMS_GICS.get(int(ctx["secteur"][j]), str(ctx["secteur"][j])))
    return w, info


def journaliser_couche(couche, journal: Journal) -> None:
    """Décisions du Risk Governor au journal commun, une ligne par ligne examinée."""
    for e in couche.journal:
        borne = e["multiplicateur_applique"] != e["multiplicateur"]
        statut = e["statut"] if e["statut"] not in ("ok", "abstention") else ("borne" if borne else "applique")
        journal.ajouter("4_taille", "risk_governor", e["date_formation"], modele=MODELE_LLM, cle=e["cle_dossier"],
                        entree=e["prompt"], sortie={"decision": e.get("decision"), "raison": e["raison"],
                                                    "confiance": e.get("confiance"), "reason_code": e.get("reason_code")},
                        multiplicateur_propose=e["multiplicateur"], multiplicateur_applique=e["multiplicateur_applique"],
                        declencheurs=e["declencheurs"], alertes=e.get("alertes", []), cote=e["cote"],
                        secteur=e["secteur"], statut=statut, j=e["j"])


# --- Créneaux d'appel communs à tous les processus du harnais ---------------------------------------------------------

CRENEAUX_LLM = 4
VERROUS_LLM = TRAVAIL / "verrous_llm"


class CreneauLLM:
    """Un des CRENEAUX_LLM verrous de fichier : au plus 4 appels au modèle en même temps, tous processus et tous étages
    du harnais confondus (tri des ordres, boucle fermée, comité, Constraint Reviewer)."""

    def __enter__(self):
        import fcntl
        VERROUS_LLM.mkdir(parents=True, exist_ok=True)
        while True:
            for i in range(CRENEAUX_LLM):
                fh = open(VERROUS_LLM / f"creneau_{i}", "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fh = fh
                    return self
                except OSError:
                    fh.close()
            time.sleep(0.3)

    def __exit__(self, *a):
        import fcntl
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def avec_creneau(f):
    def g(*a, **k):
        with CreneauLLM():
            return f(*a, **k)
    g.__wrapped__ = f
    return g


# --- Étage 6 : tri des ordres (copie de la branche agents-risque) ---------------------------------------------------

def module_tri():
    """Module du tri des ordres copié de agents-risque (commit 032c70b), chargé depuis sorties/book_agentique/."""
    chemin = SORTIE / "composants" / "agent_tri_ordres_032c70b.py"
    nom = "book_agentique_tri_ordres"
    if nom in sys.modules:
        return sys.modules[nom]
    spec = importlib.util.spec_from_file_location(nom, chemin)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nom] = mod
    spec.loader.exec_module(mod)
    mod.appel = avec_creneau(mod.appel)          # créneaux communs (au plus 4 appels en même temps)
    return mod


# --- Étage 6 bis : comité multi-agents (sorties/comite_agents/comite.py, ligne C de l'auteur) ------------------------

def module_comite():
    """Module du comité chargé depuis sorties/comite_agents/ ; réponses de l'auteur recopiées une fois dans TRAVAIL,
    nouvelles réponses et verrous des créneaux là aussi."""
    import shutil
    nom = "book_agentique_comite"
    if nom in sys.modules:
        return sys.modules[nom]
    spec = importlib.util.spec_from_file_location(nom, C.SORTIES / "comite_agents" / "comite.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nom] = mod
    spec.loader.exec_module(mod)
    dst = TRAVAIL / "comite" / "appels.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        if mod.APPELS.exists():
            shutil.copyfile(mod.APPELS, dst)
        else:
            dst.touch()
    mod.APPELS = dst
    mod.VERROUS = VERROUS_LLM            # créneaux communs à tout le harnais
    mod.CRENEAUX = CRENEAUX_LLM
    return mod


# --- Étage 7 : relevé de chaque formation (Constraint Reviewer) -------------------------------------------------------

class Releveur:
    """Enveloppe du cibleur de formation : garde (contexte, livre courant, VL, cible finale) pour le Constraint
    Reviewer, sans rien changer à la cible."""

    def __init__(self, cibler, pp, L: float, b: float):
        self.cibler, self.pp, self.L, self.b = cibler, pp, L, b
        self.releves: dict[int, dict] = {}

    def __call__(self, ctx, w, nav, pp):
        avant = np.array(w, dtype=np.float64, copy=True)
        cible, info = self.cibler(ctx, w, nav, pp)
        self.releves[int(ctx["seance"])] = {"ctx": ctx, "w_actuel": avant, "nav": float(nav), "pp": pp,
                                            "m": C.MANDAT, "L": float(self.L), "b_vise": float(self.b),
                                            "cible": np.array(cible, copy=True), "info": dict(info)}
        return cible, info


# --- Étage 8 : boucle fermée sur les plafonds sectoriels (kit.boucle_fermee) ---------------------------------------

def module_boucle():
    """kit.boucle_fermee, réponses de l'auteur recopiées une fois dans TRAVAIL ; les nouvelles y vont aussi."""
    import shutil
    from . import boucle_fermee as BF
    dst, ech = TRAVAIL / "boucle" / "appels.jsonl", TRAVAIL / "boucle" / "echecs.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        if BF.CACHE_LLM.exists():
            shutil.copyfile(BF.CACHE_LLM, dst)
        else:
            dst.touch()
    if not ech.exists():
        if BF.ECHECS_LLM.exists():
            shutil.copyfile(BF.ECHECS_LLM, ech)
        else:
            ech.touch()
    if not hasattr(BF.appeler, "__wrapped__"):
        BF.appeler.__defaults__ = (dst, ech)
        BF.appeler = avec_creneau(BF.appeler)    # decider_agent appelle le nom du module : créneaux communs
    return BF


def boucle_ag(BF, periode: str, lignes: list, b: float, cibler_base, plafond_max: float = 0.15):
    """La boucle de l'auteur (ligne « agent ») dont la cible passe par la chaîne de la pile (Risk Governor compris) :
    l'agent propose les plafonds du mois, le code les applique ou revient à 10 % partout (repli de l'auteur)."""

    class BoucleAG(BF.Boucle):
        def cible(self, ctx, w_actuel, nav, pp, m, demande):
            f = cibler_base
            if plafond_max < max([demande.defaut, *demande.caps.values()]):    # plafond dur : la boucle ne relève rien
                demande = BF.Plafonds({g: min(c, plafond_max) for g, c in demande.caps.items()}, demande.defaut)
            if demande.uniforme():
                w, info = f(ctx, w_actuel, nav, pp, m, L=demande, b_vise=self.b)
                return w, info, demande, None
            try:
                w, info = f(ctx, w_actuel.copy(), nav, pp, m, L=demande, b_vise=self.b)
                ex = BF.depassement(w, ctx["secteur"], demande)
                if ex > FF.TOL_PLAFOND:
                    raise K.Violation(f"plafond du mois dépassé de {ex:.4f}")
                K.verifier_neutralite(w, ctx, pp.neutralite, ctx["date"])
                K.verifier_livre(w, np.where(w < 0, ctx["me_formation"], np.inf), ctx["date"], m)
                return w, info, demande, None
            except K.Violation as e:
                base = BF.Plafonds({})
                w, info = f(ctx, w_actuel.copy(), nav, pp, m, L=base, b_vise=self.b)
                return w, info, base, str(e)[:200]

    return BoucleAG(BF.AGENT, periode, lignes, b, None, dossiers=True)


# --- Construction : tranches de f-271-SB avec les bornes de l'Anomaly Agent ----------------------------------------

class EtaleAG(PL.EtalePlafond):
    """Tranches de f-271-SB (kit.plafond_f271) ; les lignes sur lesquelles l'Anomaly Agent a décidé sont bornées pour le
    mois (|w| <= multiplicateur x poids tenu avant la formation ; hold : 1, pas de hausse), tenues fixes pendant la reprojection (bêta visé, styles,
    plafond sectoriel). Sans décision, identique à EtalePlafond (même logique que sorties/agent_anomalies/)."""

    def __init__(self, *a, decisions: dict | None = None, journal: Journal | None = None, **k):
        super().__init__(*a, **k)
        self.decisions = decisions or {}
        self.journal_ag = journal
        self.w_avant = None
        self.bornees: list[tuple] = []          # (séance de formation, séance, lignes bornées, brut retiré)
        self.plafonds_de: dict[int, object] = {}  # séance d'exécution -> plafond(s) sectoriel(s) du mois

    def regle(self, ctx, w, nav, pp):
        if ctx["formation"]:
            self.w_avant = np.asarray(w, dtype=np.float64).copy()
        wn, info = super().regle(ctx, w, nav, pp)
        if info.get("execution", True):
            self.plafonds_de[int(ctx["seance"])] = self.L
        if not info.get("execution", True) or not self.decisions:
            return wn, info
        dec = self.decisions.get(int(self.ctx_f["seance"]))
        if not dec:
            return wn, info
        borne = np.full(len(wn), np.inf)
        for j, x in dec.items():           # comme l'auteur : « hold » borne aussi la ligne à son poids tenu (pas de hausse)
            borne[j] = x["multiplicateur"] * abs(self.w_avant[j])
        touche = np.abs(wn) > borne + 1e-15
        if not touche.any():
            return wn, info
        wz = wn.copy()
        wz[touche] = np.sign(wn[touche]) * borne[touche]
        sect = self.ctx_f["secteur"]
        radie = (ctx["seance"] > self.derniere) if self.exclure else np.zeros(len(wz), dtype=bool)
        fixes = touche | radie | ((wz < 0) & LC.sous_plancher(ctx))
        pl = F4.plafond_lignes(ctx, nav, pp)
        vise = FF.zeros_si_none(self.vise, len(self.A))
        wz = F4.equilibrer(wz, fixes, self.A, pl, vise=vise)
        proj = lambda S, bornes: F4.equilibrer(wz, fixes, np.vstack([self.A, S]), pl,
                                               vise=np.concatenate([vise, bornes]))
        wz, _ = FF.plafonner_secteurs(wz, sect, self.L, proj)
        apres = FF.max_secteur(wz, sect)
        if np.isfinite(self.L) and apres > self.L + FF.TOL_PLAFOND:
            raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : après Anomaly Agent, secteur net {apres:.4f}")
        self.bornees.append((int(self.ctx_f["seance"]), int(ctx["seance"]), int(touche.sum()),
                             float(np.abs(wn - wz)[touche].sum())))
        return wz, info


# --- Simulation d'une pile ------------------------------------------------------------------------------------------

def preparer(periode: str, radiations: bool) -> tuple[dict, dict]:
    """Préparation de f-271 (prévision de f-132) ; avec la correction des radiations de kit.sorties_de_cote."""
    from . import pipeline_modeles as PM
    prep = PM.preparer("f-271", periode)
    tables = {}
    if radiations:
        from . import sorties_de_cote as SC
        prep, tables["radiations"], tables["distributions"] = SC.corriger(prep, F4.PERIODES[periode][0],
                                                                            F4.PERIODES[periode][1])
    return prep, tables


def simuler(periode: str, pile: Pile, lignes: list | None = None, appels: bool = True) -> dict:
    """La chaîne de f-271-SB (pipeline_modeles.simuler, plafond et bêta visé de config.py) avec les étages de la pile.

    Rend {res, obj, livre, journal, couche, tri, releveur, tables}.
    """
    from . import moteur_rythmes as MR
    from . import pipeline_modeles as PM
    from . import skfolio_f132 as SK

    pp = PM.params_f271(agent_risque=None)
    L, b = PL.plafond(pp), PL.beta_vise(pp)
    if L is None:
        raise ValueError("le book agentique suit f-271-SB : il faut config.PLAFOND_SECTEUR_F271")
    journal = Journal(pile.nom, periode)
    prep, tables = preparer(periode, pile.radiations)
    livre = SK.avec_crochet({**prep, "exclure_radies": PM.EXCLURE_RADIES_F271}, SK.BUDGET, pp, [])
    if pile.signal:
        livre = signal_hybride(livre, periode, journal, pile.signal_mode)
    couche, comite = None, None
    if pile.risk_governor:
        from . import agent_risque as AR
        livre = AR.annoter(livre)
        noms = livre.get("noms")
        tickers = set(noms["ticker"].dropna().astype(str)) if noms is not None and "ticker" in noms else set()
        alertes = (Alertes(periode, pile.alertes_red_team, pile.alertes_taxonomie, journal)
                   if (pile.alertes_red_team or pile.alertes_taxonomie) else None)
        couche = couche_risk_governor(appels, alertes, tickers)
        cib = (partial(AR.cibles_couche, L=L, b_vise=b, couche_=couche) if alertes is None
               else partial(cibles_couche_alertes, L=L, b_vise=b, couche_=couche))
    else:
        base_cible = CF.cibles_plafonnees
        comite = None
        if pile.comite:
            CM = module_comite()
            comite = CM.Comite("C", periode)
            base_cible = partial(CM.cibles_comite, decideur=comite, carac=CM.caracteristiques(livre),
                                 derniere=livre["derniere"])
        cib = partial(base_cible, L=L, b_vise=b)
        if pile.alertes_red_team or pile.alertes_taxonomie:      # amendement 2 : alertes au journal, sans action
            cib = partial(cibles_avec_alertes_journal, base=base_cible,
                          alertes=Alertes(periode, pile.alertes_red_team, pile.alertes_taxonomie, journal),
                          journal=journal, noms=livre.get("noms"), L=L, b_vise=b)
    relevees = lignes if lignes is not None else []
    boucle, BF = None, None
    if pile.boucle:
        BF = module_boucle()
        base_cib = cib.func if isinstance(cib, partial) else cib
        kw = {k: v for k, v in (cib.keywords if isinstance(cib, partial) else {}).items() if k not in ("L", "b_vise")}
        # la boucle fixe L (plafonds du mois) et b_vise ; les autres arguments de l'étage précédent sont gardés
        boucle = boucle_ag(BF, periode, relevees, b, partial(base_cib, **kw), pile.boucle_plafond_max)
        cib = boucle
    p = {**livre, "formations": {f: {**ctx, "cibles": cib} for f, ctx in livre["formations"].items()}}
    base = SK.cibler_avec_repli([])
    tri = None
    if pile.tri_ordres:
        TO = module_tri()
        tri = TO.Tri("A2", periode, p["formations"], p["permnos"])
        tri.base = base
        cibler = tri
    else:
        cibler = base
    releveur = Releveur(cibler, pp, L, b)
    s0, s1 = F4.bornes(p["dates"], periode)
    mensuel = LC.formations_periode(p)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    dec = decisions_anomalies(periode, p["permnos"]) if pile.anomalies else {}
    obj = EtaleAG(F4.TRANCHES, p["derniere"], releveur, p.get("exclure_radies", False), b, decisions=dec,
                  journal=journal)
    obj.couche = couche
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    from contextlib import nullcontext
    from unittest import mock
    patch = mock.patch.object(FF, "plafonner_secteurs", BF.plafonner_secteurs) if BF is not None else nullcontext()
    with patch:
        res = MR.simuler(p, [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], pp, C.ParamsCouts(),
                         nom=SK.BUDGET, fin=F4.PERIODES[periode][1], rendement_total=True, lignes=relevees)
        if boucle is not None and boucle.formations:
            boucle.finaliser(boucle.formations[-1])
    res["dates"] = p["dates"]
    if BF is None:
        res["controle_plafond"] = PL.controler_livres(res, p, relevees, obj)
    else:                                  # obj.L ne garde que les plafonds du dernier mois : borne large ici,
        L_fin = obj.L                      # puis contrôle exact du plafond de chaque mois, secteur par secteur
        obj.L = float(BF.LARGE)
        try:
            res["controle_plafond"] = PL.controler_livres(res, p, relevees, obj)
        finally:
            obj.L = L_fin
    if BF is not None:                     # plafond du mois, secteur par secteur, sur chaque livre exécuté
        livres = F4.livres_quotidiens(relevees, len(p["permnos"]))
        ex = 0.0
        for fo in res["formations"]:
            t = int(np.searchsorted(p["dates"], pd.Timestamp(fo["date"])))
            ex = max(ex, BF.depassement(livres[t], obj.secteur_de[t], obj.plafonds_de.get(t, L)))
        res["controle_plafond"]["depassement_plafond_du_mois"] = ex
        if ex > FF.TOL_PLAFOND:
            raise K.Violation(f"livre exécuté au-delà du plafond du mois de {ex:.4f}")
    return {"res": res, "obj": obj, "livre": p, "journal": journal, "couche": couche, "tri": tri,
            "releveur": releveur, "tables": tables, "decisions_anomalies": dec, "boucle": boucle, "comite": comite}


# --- Mesures, interventions, journal ---------------------------------------------------------------------------------

def mesures(sortie: dict, lignes: list) -> dict:
    """Mesures d'une simulation : IR net et avant coûts, VL, vol, pire baisse, pire mois, frais, rotation, bêtas,
    pire secteur, largeur et contrôles des livres exécutés."""
    from . import rapport as RP
    res, obj, p = sortie["res"], sortie["obj"], sortie["livre"]
    j = res["jour"]
    st = RP.stats_serie(j["r_net"], j)
    me = F4.mesurer(res, obj)
    ctrl = res["controle_plafond"]
    ans = len(j) / 252
    livres = F4.livres_quotidiens(lignes, len(p["permnos"]))
    n_lignes, nets = [], []
    for f in res["formations"]:
        w = livres[int(np.searchsorted(p["dates"], pd.Timestamp(f["date"])))]
        K.verifier_livre(w, np.full(len(w), np.inf), pd.Timestamp(f["date"]))   # mandat sur chaque livre exécuté
        n_lignes.append(int((w != 0).sum()))
        nets.append(float(w.sum()))
    return {"IR_net": float(st["ir"]), "IR_avant_couts": float(RP.stats_serie(j["r_brut"], j)["ir"]),
            "VL_finale_Md$": float(j["nav"].iloc[-1] / 1e9), "vol_%": 100 * float(st["vol"]),
            "pire_baisse_%": 100 * float(st["mdd"]), "pire_mois_%": 100 * float(st["pire_mois"]),
            "frais_%VL/an": 100 * float(j["cout_trading"].sum() + j["emprunt"].sum()) / ans,
            "cout_trading_%VL/an": 100 * float(j["cout_trading"].sum()) / ans,
            "emprunt_%VL/an": 100 * float(j["emprunt"].sum()) / ans,
            "rotation_%/an": float(me["rotation_9.3_%/an"]), "beta_jour": float(st["beta_j"]),
            "beta_mois": float(st["beta_m"]), "pire_secteur_%": 100 * float(ctrl["secteur_max"]),
            "secteurs_min": int(ctrl["secteurs_detenus_min"]), "livres": int(ctrl["livres"]),
            "lignes_min": min(n_lignes), "lignes_max": max(n_lignes), "net_min_%": 100 * min(nets),
            "net_max_%": 100 * max(nets), "jours": int(len(j))}


def interventions(sortie: dict) -> dict:
    """Taux d'intervention de chaque étage : part des formations où sa décision change le livre."""
    res = sortie["res"]
    n = len({pd.Timestamp(f["date"]).to_period("M") for f in res["formations"]})
    out = {"formations": n}
    if sortie["decisions_anomalies"]:
        fo = {b[0] for b in sortie["obj"].bornees}
        out["anomalies_formations_avec_decision"] = len(sortie["decisions_anomalies"])
        out["anomalies_formations_modifiees"] = len(fo)
        out["anomalies_taux_%"] = 100 * len(fo) / n
        out["anomalies_lignes_bornees"] = len({(b[0], b[2]) for b in sortie["obj"].bornees})
    c = sortie["couche"]
    if c is not None:
        fo = pd.DataFrame(c.formations).drop_duplicates("seance", keep="last")
        jo = pd.DataFrame(c.journal)
        out["rg_formations_modifiees"] = int((fo["modifiees"] > 0).sum())
        out["rg_taux_%"] = 100 * float((fo["modifiees"] > 0).mean())
        out["rg_lignes_examinees"] = int(len(jo))
        out["rg_lignes_reduites"] = int((jo["multiplicateur_applique"] < 1).sum()) if len(jo) else 0
        out["rg_multiplicateur_moyen"] = float(jo["multiplicateur_applique"].mean()) if len(jo) else 1.0
        out["rg_appels_nouveaux"] = int(c.agent.n_api)
        out["rg_reponses_cache"] = int(c.agent.n_cache)
        out["rg_pannes"] = int(c.agent.n_erreurs)
        out["rg_bloques_integrite"] = int(getattr(c.agent, "n_bloques", 0))
        if "alertees" in fo:
            al = jo[jo["alertes"].map(bool)] if "alertes" in jo else jo.iloc[:0]
            out["alertes_lignes"] = int(len(al))
            out["alertes_lignes_seules"] = int(fo["alertees_seules"].sum())
            out["alertes_lignes_reduites"] = int((al["multiplicateur_applique"] < 1).sum()) if len(al) else 0
            fa = set(al.loc[al["multiplicateur_applique"] < 1, "seance"]) if len(al) else set()
            out["alertes_taux_%"] = 100 * len(fa) / n
    t = sortie["tri"]
    if t is not None:
        jt = [x for x in t.journal if "decision" in x]
        retraits = [x for x in jt if x["decision"] and not str(x["statut"]).startswith("repli")]
        out["tri_formations_modifiees"] = len({x["formation"] for x in retraits})
        out["tri_taux_%"] = 100 * out["tri_formations_modifiees"] / n
        out["tri_ordres_retires"] = int(sum(len(x["decision"]) for x in retraits))
        out["tri_appels_nouveaux"] = int(t.appels)
        out["tri_replis"] = int(sum(str(x["statut"]).startswith("repli") for x in jt))
    cm = sortie.get("comite")
    if cm is not None:
        fo = {}
        for x in cm.formations:                       # un repli de cibler_avec_repli rappelle la cible : la dernière compte
            fo[x["seance"]] = x
        modif = [x for x in fo.values() if (x["lignes"]["k_applique"] != 1.0).any()]
        out["comite_formations_modifiees"] = len(modif)
        out["comite_taux_%"] = 100 * len(modif) / n
        out["comite_replis"] = sum(str(x["statut"]).startswith("repli") for x in fo.values())
        out["comite_lignes_reduites"] = int(sum((x["lignes"]["k_applique"] != 1.0).sum() for x in fo.values()))
    al = [x for x in sortie["journal"].lignes if x.get("agent") == "alerte_ligne"]
    if al:
        out["alertes_lignes_journalisees"] = len(al)
        out["alertes_formations"] = len({x["date_formation"] for x in al})
    bo = sortie.get("boucle")
    if bo is not None:
        fo = [r for r in bo.formations if r["k"] > 0]
        out["boucle_formations_modifiees"] = sum(bool(r.get("applique")) for r in fo)
        out["boucle_taux_%"] = 100 * out["boucle_formations_modifiees"] / n
        out["boucle_replis"] = sum(bool(r.get("repli_code")) or r["meta"].get("motif") in ("panne", "réponse invalide")
                                   for r in fo)
    if sortie["tables"].get("radiations") is not None:
        r = sortie["tables"]["radiations"]
        out["radiations_corrigees"] = int(r["classe"].isin(["fusion", "performance"]).sum())
    return out


def journaliser(sortie: dict, lignes: list) -> Journal:
    """Complète le journal : Anomaly Agent, Risk Governor, tri des ordres, contributions de l'Explainer."""
    jl, p = sortie["journal"], sortie["livre"]
    dates = p["dates"]
    noms = p.get("noms")
    tic = (lambda j: str(noms["ticker"].get(j, ""))) if noms is not None and "ticker" in noms else (lambda j: "")
    bornees = {}
    for fo, s, n, retire in sortie["obj"].bornees:
        bornees.setdefault(fo, []).append({"seance": s, "lignes": n, "brut_retire": retire})
    for fo, dec in sortie["decisions_anomalies"].items():
        for j, x in dec.items():
            effet = bornees.get(fo, [])
            statut = "applique" if effet else "sans_effet"
            jl.ajouter("3_donnees", "anomaly_agent", dates[fo], modele=MODELE_LLM, entree={"id": x["id"]},
                       sortie={"recommandation": x["recommandation"], "classification": x["classification"],
                               "raison": x["raison"], "unanime": x["unanime"]},
                       multiplicateur=x["multiplicateur"], statut=statut, cote=x["cote"], ticker=tic(j), j=int(j),
                       tranches_bornees=effet)
    if sortie["couche"] is not None:
        journaliser_couche(sortie["couche"], jl)
    if sortie["tri"] is not None:
        fo_sorted = sorted(sortie["tri"].signaux)
        for x in sortie["tri"].journal:
            if "decision" not in x:
                continue
            jl.ajouter("6_ordres", "tri_ordres", dates[fo_sorted[x["formation"] - 1]], modele=x.get("modele"),
                       cle=x["empreinte"], entree=x["entrees"], sortie=x["decision"],
                       ordres_retires=len(x["decision"]) if not str(x["statut"]).startswith("repli") else 0,
                       statut=x["statut"])
    cm = sortie.get("comite")
    if cm is not None:
        fo = {}
        for x in cm.formations:
            fo[x["seance"]] = x
        for x in fo.values():
            lg = x["lignes"]
            jl.ajouter("6_ordres", "comite", x["date"], modele=MODELE_LLM, cles=x.get("cles"), entree=x.get("dossier"),
                       sortie=(x.get("reponses") or {}).get("pm"), statut=x["statut"], erreur=x.get("erreur"),
                       actions=lg["action"].value_counts().to_dict(),
                       lignes_modifiees=int((lg["k_applique"] != 1.0).sum()),
                       detail=[{"j": int(r["j"]), "ticker": tic(int(r["j"])), "action": r["action"],
                                "k_applique": float(r["k_applique"]), "w_actuel_%": float(r["w_now"]),
                                "w_modele_%": float(r["w_target"]), "w_final_%": float(r["w_final"]),
                                "motif_code": r["motif_code"]} for _, r in lg.iterrows()],
                       rotation_modele=x["rotation_modele"], rotation_comite=x["rotation_variante"])
    bo = sortie.get("boucle")
    if bo is not None:
        BF = __import__("kit.boucle_fermee", fromlist=["ETIQUETTE"])
        G = dict(BF.ETIQUETTE)
        seances = [r["seance"] for r in bo.formations]
        fin = int(lignes[-1][0]) if lignes else seances[-1]
        for i, r in enumerate(bo.formations):
            if r["k"] == 0:
                continue
            if "cible_10" in r and "cible" in r:      # effet au premier ordre des plafonds du mois (méthode de l'auteur)
                ef = BF.effet_premier_ordre(r, p["R_total"], seances[i + 1] if i + 1 < len(seances) else fin)
                r["effet"] = {"total_%VL": 100 * ef["total"],
                              "par_secteur_%VL": {PL.NOMS_GICS.get(g, g): 100 * v for g, v in ef["par_groupe"].items()}}
            statut = ("repli" if r["meta"].get("motif") in ("panne", "réponse invalide") or r.get("repli_code")
                      else ("applique" if r.get("applique") else "sans_changement"))
            jl.ajouter("8_apres_mois", "boucle_fermee", r["date"], modele=MODELE_LLM, cle=r["meta"].get("cle"),
                       entree=r.get("dossier"), sortie={"plafonds_demandes": {G.get(g, g): c for g, c in r["demande"].items()},
                                                        "raison": r["meta"].get("reason"),
                                                        "lecon": r["meta"].get("lesson")},
                       plafonds_appliques={PL.NOMS_GICS.get(g, g): c for g, c in (r.get("applique") or {}).items()},
                       repli_code=r.get("repli_code"), statut=statut, effet_premier_ordre=r.get("effet"))
    # Explainer, après chaque mois : contributions par secteur et plus grosses lignes (code, sans modèle)
    R = p["R_total"]
    sect_de = {}
    for s, r in sortie["releveur"].releves.items():
        sect_de[s] = r["ctx"]["secteur"]
    fs = np.array(sorted(sect_de))
    par_mois: dict[pd.Period, list] = {}
    for t, idx, w, _ in lignes:
        if len(idx):
            par_mois.setdefault(dates[t].to_period("M"), []).append((t, np.asarray(idx), np.asarray(w)
                                                                      * np.nan_to_num(np.asarray(R[t, idx]))))
    for mois, morceaux in sorted(par_mois.items()):
        t0 = morceaux[0][0]
        k = int(np.searchsorted(fs, t0, side="right") - 1)
        sect = sect_de[int(fs[max(k, 0)])]
        jj = np.concatenate([m[1] for m in morceaux])
        pnl = np.concatenate([m[2] for m in morceaux])
        g = pd.Series(pnl).groupby(jj).sum()
        gs = pd.Series(pnl).groupby(np.asarray(sect)[jj]).sum()
        top = g.sort_values()
        jl.ajouter("8_apres_mois", "explainer", mois.to_timestamp(), statut="ok",
                   **{"pnl_mois_%VL": 100 * float(pnl.sum()),
                      "secteurs_%VL": {PL.NOMS_GICS.get(int(s), str(s)): round(100 * float(v), 4)
                                       for s, v in gs.items()}},
                   pires_lignes=[{"ticker": tic(int(j)), "%VL": round(100 * float(v), 4)} for j, v in top.head(3).items()],
                   meilleures_lignes=[{"ticker": tic(int(j)), "%VL": round(100 * float(v), 4)}
                                      for j, v in top.tail(3)[::-1].items()])
    return jl


def releves_revue(sortie: dict) -> list[dict]:
    """Dossiers du Constraint Reviewer (kit.agent_contraintes.dossier) pour chaque formation de la pile."""
    from . import agent_contraintes as AC
    rs = [sortie["releveur"].releves[s] for s in sorted(sortie["releveur"].releves)]
    out = []
    for k, r in enumerate(rs, 1):
        try:
            out.append(AC.dossier(r, sortie["res"]["jour"], sortie["journal"].periode, k, len(rs)))
        except Exception as e:                       # le relevé n'est qu'un commentaire : une panne ne touche rien
            out.append({"erreur": f"{type(e).__name__}: {str(e)[:200]}", "date": str(r["ctx"]["date"])})
    return out


# --- Certificat de run --------------------------------------------------------------------------------------------

def empreinte_fichier(chemin: Path) -> str | None:
    if not chemin.exists():
        return None
    h = hashlib.sha256()
    with open(chemin, "rb") as fh:
        for bloc in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()[:16]


def version_code() -> dict:
    racine = C.KIT
    try:
        rev = subprocess.run(["git", "-C", str(racine), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        sale = subprocess.run(["git", "-C", str(racine), "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        rev, sale = "", ""
    fichiers = [Path(__file__), SORTIE / "composants" / "agent_tri_ordres_032c70b.py", C.SORTIES / "agent_risque" / "cache"
                / f"{MODELE_LLM}.jsonl", C.SORTIES / "agent_anomalies" / "decisions.csv",
                C.SORTIES / "red_team" / "reponses.jsonl", C.SORTIES / "comite_agents" / "comite.py",
                C.SORTIES.parent / "src" / "kit" / "boucle_fermee.py", C.SORTIES.parent / "src" / "kit" / "sorties_de_cote.py"]
    return {"commit": rev, "modifs_suivies_non_commitees": bool(sale), "python": platform.python_version(),
            "empreintes": {str(f.relative_to(racine)) if f.is_relative_to(racine) else str(f): empreinte_fichier(f)
                           for f in fichiers}}


def preuve_point_dans_le_temps(sortie: dict) -> dict:
    """Assertions vérifiées : aucune donnée datée après la séance de formation n'entre dans une décision."""
    p = sortie["livre"]
    n = 0
    for f, ctx in p["formations"].items():
        if "ar" in ctx:
            for source, d in ctx["ar"]["dates_max"].items():
                if d is not None:
                    assert pd.Timestamp(d) < pd.Timestamp(p["dates"][f]), (source, d, p["dates"][f])
                    n += 1
    return {"assertions_dates_risk_governor": n,
            "signal_v2": "scores structured-blind de sorties/llm_gerant/ : caractéristiques du dernier mois clos "
                         "(date du panel contrôlée), identifiants tirés au hasard, aucune date ni nom",
            "comite": "dossier des 20 plus grands ordres : centiles du panel du dernier mois clos "
                      "(controles.verifier_information), aucune date ni nom",
            "boucle": "diagnostic des séances de la formation précédente à fin_info = f - 1 (kit.boucle_fermee)",
            "anomalies": "décisions de l'auteur, preuves datées <= séance f-1 (sorties/agent_anomalies/controle_fuite.json)",
            "red_team": "désignations sur le livre cible de la formation, connu à la formation (sorties/red_team/REGLE.md)",
            "taxonomie": "grappes sur les 252 séances f-252 à f-1 (sorties/taxonomie_apprise/taxonomie.py)",
            "tri_ordres": "ordres de la formation, rangs du score de la formation et de la précédente",
            "prevision": "f-132 walk-forward de config.decoupage, panel du dernier mois clos"}


def certificat(pile: Pile, periode: str, sortie: dict, m: dict, iv: dict, debut: str, secondes: float) -> dict:
    return propre({"pile": asdict(pile), "periode": periode, "debut": debut, "fin": maintenant(),
                   "secondes": round(secondes, 1), "code": version_code(),
                   "donnees": {**{f.name: {"octets": f.stat().st_size, "modifie": datetime.fromtimestamp(
                                   f.stat().st_mtime).isoformat(timespec="seconds")} for f in (C.CHARS, C.DSF_CSV)
                                   if f.exists()}, "periode": list(F4.PERIODES[periode]),
                               "note": "fichiers officiels de la release donnees-officielles (empreintes vérifiées "
                                       "par scripts/recuperer_donnees.sh) ; taille et date ici"},
                   "point_dans_le_temps": preuve_point_dans_le_temps(sortie),
                   "modele_llm": {"id": MODELE_LLM, **DATES_LLM, "canal": "claude -p (abonnement), structured-blind"},
                   "appels": {k: v for k, v in iv.items() if "appels" in k or "cache" in k},
                   "replis": {k: v for k, v in iv.items() if "repli" in k or "panne" in k or "bloque" in k},
                   "controles": {"mandat_et_plafond_sur_chaque_livre": True, "livres": m["livres"],
                                 "pire_secteur_%": m["pire_secteur_%"], "lignes_min": m["lignes_min"],
                                 "net_min_%": m["net_min_%"], "net_max_%": m["net_max_%"]},
                   "revue_humaine": "simulée : chaque proposition bornée est appliquée comme si le gérant l'avait "
                                    "approuvée ; le journal liste ce qu'il aurait eu à approuver"})


# --- Exécution d'une pile sur une période ---------------------------------------------------------------------------

def exporter_positions(sortie: dict, lignes: list, pile: str) -> None:
    """Mêmes fichiers que pipeline_modeles.tout pour f-271 : positions brutes des livres exécutés, positions de fin de
    cycle et fichier d'import Arcana (68 dates), contrôlés contre le livre simulé ; hors git (TRAVAIL/runs)."""
    from . import pipeline_modeles as PM
    res, p = sortie["res"], sortie["livre"]
    pos, livres = PM.positions_executees(res, p, lignes)
    pos.to_csv(chemin(pile, "test", "positions_brutes.csv"), index=False)
    fin = F4.positions_arcana(res, p, livres)
    fin.to_csv(chemin(pile, "test", "positions_68_fins_de_cycle.csv"), index=False)
    up = PM.upload_arcana(fin, res, p, livres)
    if up["Date"].nunique() != 68:
        raise AssertionError(f"{pile} : {up['Date'].nunique()} dates Arcana au lieu de 68")
    up.to_csv(chemin(pile, "test", "arcana_upload.csv"), index=False)


def chemin(pile: str, periode: str, quoi: str) -> Path:
    return TRAVAIL / "runs" / f"{pile}_{periode}_{quoi}"


def executer(pile: Pile, periode: str, appels: bool = True) -> dict:
    """Simule, mesure, journalise ; écrit série, journal, relevés du Reviewer et certificat dans TRAVAIL/runs."""
    t0, debut = time.time(), maintenant()
    d = {"pile": pile.nom, "periode": periode, "etages": "+".join(pile.actifs()) or "aucun"}
    lignes: list = []
    try:
        s = simuler(periode, pile, lignes, appels)
    except K.Violation as e:
        d.update(note=f"refusée par les contrôles : {e}", controles_ok=False, secondes=round(time.time() - t0, 1))
        ecrire_json(d, chemin(pile.nom, periode, "mesures.json"))
        return d
    try:
        m = mesures(s, lignes)
        ok = True
    except K.Violation as e:
        m, ok = {}, False
        d["note"] = f"livre exécuté refusé : {e}"
    iv = interventions(s)
    d.update(m, controles_ok=ok, **iv)
    jl = journaliser(s, lignes)
    jl.ecrire(chemin(pile.nom, periode, "journal.jsonl.gz"))
    s["res"]["jour"].to_pickle(chemin(pile.nom, periode, "jour.pkl"))
    if pile.revue:
        rv = releves_revue(s)
        with gzip.open(chemin(pile.nom, periode, "revue.jsonl.gz"), "wt", encoding="utf-8") as h:
            for x in rv:
                h.write(json.dumps(propre(x), ensure_ascii=False) + "\n")
    if periode == "test" and ok:             # positions du gel éventuel : 204 livres exécutés, 68 fins de cycle, Arcana
        exporter_positions(s, lignes, pile.nom)
    d["secondes"] = round(time.time() - t0, 1)
    ecrire_json(certificat(pile, periode, s, m, iv, debut, time.time() - t0), chemin(pile.nom, periode, "certificat.json"))
    ecrire_json(propre(d), chemin(pile.nom, periode, "mesures.json"))
    return d


def _travail(nom_pile: str, periode: str, appels: bool, paralleles: int) -> dict:
    os.environ["AGENT_RISQUE_PARALLELE"] = str(max(1, paralleles))
    return executer(PILES[nom_pile], periode, appels)


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 4, appels: bool = True, llm_total: int = 4,
           par: int | None = None) -> list[dict]:
    """Travaux (pile, période) en parallèle, processus « spawn » ; au plus llm_total appels au modèle en même temps
    (par : appels simultanés du Risk Governor dans chaque processus)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    n = max(1, min(ouvriers, len(travaux)))
    par = par or max(1, llm_total // n)
    out = []
    with ProcessPoolExecutor(max_workers=n, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(_travail, pl, pe, appels, par): (pl, pe) for pl, pe in travaux}
        for f in as_completed(futs):
            pl, pe = futs[f]
            try:
                r = f.result()
            except Exception as e:                    # une pile en panne n'arrête pas le lot ; la panne est notée
                r = {"pile": pl, "periode": pe, "note": f"panne : {type(e).__name__}: {str(e)[:300]}"}
            trace(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()},
                             ensure_ascii=False, default=str))
            out.append(r)
    return out


# --- Regroupement de la validation (mesure du registre) -------------------------------------------------------------

def regrouper(pile: str, periodes=PERIODES_VALIDATION) -> dict:
    """2017-2018 et 2019-2020 simulés à part puis joints bout à bout (mesure du registre)."""
    from . import rapport as RP
    ms = [json.loads(chemin(pile, p, "mesures.json").read_text(encoding="utf-8")) for p in periodes]
    if any("IR_net" not in x for x in ms):
        return {"pile": pile, "periode": "2017-2020", "note": "; ".join(x.get("note", "") for x in ms)}
    jours = [pd.read_pickle(chemin(pile, p, "jour.pkl")) for p in periodes]
    j = pd.concat(jours)
    st, sb = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    poids = [x["jours"] for x in ms]
    ans = len(j) / 252
    out = {"pile": pile, "periode": "2017-2020", "IR_net": float(st["ir"]), "IR_avant_couts": float(sb["ir"]),
           "VL_finale_Md$": float(np.prod([x["VL_finale_Md$"] for x in ms])), "vol_%": 100 * float(st["vol"]),
           # pire baisse : la pire des deux périodes, chacune partie de 1 Md$ (convention du registre)
           "pire_baisse_%": min(x["pire_baisse_%"] for x in ms), "pire_mois_%": 100 * float(st["pire_mois"]),
           "frais_%VL/an": 100 * float(j["cout_trading"].sum() + j["emprunt"].sum()) / ans,
           "rotation_%/an": float(np.average([x["rotation_%/an"] for x in ms], weights=poids)),
           "beta_jour": float(st["beta_j"]), "beta_mois": float(st["beta_m"]),
           "pire_secteur_%": max(x["pire_secteur_%"] for x in ms), "livres": sum(x["livres"] for x in ms),
           "controles_ok": all(x.get("controles_ok", False) for x in ms), "jours": int(len(j))}
    for k in ms[0]:
        if k.endswith("_formations_modifiees") or k in ("formations",) or k.endswith("_lignes") \
                or k.endswith("_appels_nouveaux") or k.endswith("_cache") or k.endswith("_pannes") \
                or k.endswith("_replis") or k.endswith("_retires") or k.endswith("_reduites") \
                or k.endswith("_bornees") or k.endswith("_examinees") or k.endswith("_seules") \
                or k.endswith("_integrite") or k.endswith("_journalisees") or k == "alertes_formations" \
                or k == "radiations_corrigees":
            out[k] = sum(int(x.get(k, 0) or 0) for x in ms)
    for k in [k for k in ms[0] if k.endswith("_taux_%")]:
        base = k.replace("_taux_%", "_formations_modifiees")
        if base in out and out.get("formations"):
            out[k] = 100 * out[base] / out["formations"]
    if "alertes_taux_%" in ms[0]:
        out["alertes_taux_%"] = float(np.average([x["alertes_taux_%"] for x in ms], weights=[x["formations"] for x in ms]))
    return out


# --- Les piles ------------------------------------------------------------------------------------------------------

def _piles() -> dict[str, Pile]:
    """Compositions mesurées (amendement 2 : le Risk Governor n'est plus un étage de décision ; les alertes sont
    journalisées). « complete » : tous les étages disponibles ; « iso_* » : f-271-SB plus un étage ; « abl_* » : la pile
    complète moins un étage ; « rep_* » : reprises des auteurs, sans correction des radiations."""
    r = True       # correction des radiations : comptabilité commune à toutes les lignes comparées (amendement 1)
    # amendement 4 : l'Anomaly Agent n'est plus un étage mensuel (l’équipe, 16:39) ; il reste mesuré isolé
    tout = dict(signal=True, radiations=r, alertes_red_team=True, alertes_taxonomie=True,
                comite=True, tri_ordres=True, boucle=True)
    sans = lambda *ks: {k: v for k, v in tout.items() if k not in ks}
    p = [
        Pile("SB_gel"),                                                   # contrôle : VL du gel au bit près
        Pile("SB", radiations=r),
        Pile("iso_signal", radiations=r, signal=True),
        Pile("iso_anomalies", radiations=r, anomalies=True),
        Pile("iso_alertes", radiations=r, alertes_red_team=True, alertes_taxonomie=True),   # journal seul : = SB
        Pile("iso_tri", radiations=r, tri_ordres=True),
        Pile("iso_comite", radiations=r, comite=True),
        Pile("iso_boucle", radiations=r, boucle=True),
        Pile("complete", **tout),
        Pile("abl_signal", **sans("signal")),
        Pile("abl_tri", **sans("tri_ordres")),
        Pile("abl_comite", **sans("comite")),
        Pile("abl_boucle", **sans("boucle")),
        # demandes du coordinateur de 20:22 : jumeau de V2 sans LLM, complète avec ce jumeau, boucle bornée à 10 %
        Pile("iso_jumeau", radiations=r, signal=True, signal_mode="jumeau"),
        Pile("iso_hasard", radiations=r, signal=True, signal_mode="hasard"),
        Pile("complete_jumeau", **{**tout, "signal_mode": "jumeau"}),
        Pile("complete_10", **{**tout, "boucle_plafond_max": 0.10}),
        # information : le Risk Governor retiré (amendement 2), et ses alertes en entrée
        Pile("iso_rg", radiations=r, risk_governor=True),
        Pile("iso_rg_alertes", radiations=r, risk_governor=True, alertes_red_team=True, alertes_taxonomie=True),
        # reprises des auteurs, sans correction des radiations
        Pile("rep_rg", risk_governor=True),
        Pile("rep_tri", tri_ordres=True),
        Pile("rep_anomalies", anomalies=True),
        Pile("rep_boucle", boucle=True),
        Pile("rep_signal", signal=True),
        Pile("rep_comite", comite=True),
    ]
    return {x.nom: x for x in p}


PILES = _piles()
_UTILE = SORTIE / "pile_utile.json"          # écrite par sorties/book_agentique/rapport.py après les étages isolés
if _UTILE.exists():
    PILES["utile"] = Pile(**json.loads(_UTILE.read_text(encoding="utf-8")))


def pile_utile(effets: dict[str, float], seuil: float = -0.02) -> Pile:
    """Pile utile (REGLE.md, section 5, amendement 2) : les étages dont l'effet isolé sur l'IR net de validation vaut
    au moins seuil ; les alertes, journalisées sans effet sur le livre, sont dans les deux versions."""
    return Pile("utile", radiations=True, signal=effets.get("iso_signal", -np.inf) >= seuil,
                alertes_red_team=True, alertes_taxonomie=True,
                comite=effets.get("iso_comite", -np.inf) >= seuil,
                tri_ordres=effets.get("iso_tri", -np.inf) >= seuil,
                boucle=effets.get("iso_boucle", -np.inf) >= seuil)


def tester(piles: list[str], ouvriers: int = 4, par: int = 1) -> list[dict]:
    """Lecture unique du test 2021-2026 (REGLE.md, section 8) : refuse sans choix.json commité, ou si un témoin
    hors git montre une lecture déjà faite."""
    temoin = TRAVAIL / "test_lu.json"
    if temoin.exists():
        raise RuntimeError(f"test déjà lu : {temoin.read_text(encoding='utf-8')[:300]}")
    choix = SORTIE / "choix.json"
    suivi = subprocess.run(["git", "-C", str(C.KIT), "ls-files", "--error-unmatch", str(choix)], capture_output=True)
    propre_ = subprocess.run(["git", "-C", str(C.KIT), "diff", "--quiet", "HEAD", "--", str(choix)])
    if not choix.exists() or suivi.returncode or propre_.returncode:
        raise RuntimeError("choix.json absent, non suivi ou modifié depuis le dernier commit : pas de lecture du test")
    rev = subprocess.run(["git", "-C", str(C.KIT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    debut = maintenant()
    ecrire_json({"debut": debut, "piles": piles, "commit_du_choix": rev}, temoin)
    out = lancer([(pl, "test") for pl in piles], ouvriers, True, par=par)
    ecrire_json({"debut": debut, "fin": maintenant(), "piles": piles, "commit_du_choix": rev,
                 "resultats": [{k: r.get(k) for k in ("pile", "IR_net", "VL_finale_Md$", "note")} for r in out]},
                temoin)
    ecrire_json(json.loads(temoin.read_text(encoding="utf-8")), SORTIE / "test_horodatage.json")
    return out


def controle() -> list[dict]:
    """Drapeaux à faux : VL identique au gel publié (sorties/rendu_f271/serie_<période>.csv) au bit près."""
    out = []
    for periode in ("v1718", "v1920", "test"):
        lignes: list = []
        s = simuler(periode, PILES["SB_gel"], lignes)
        ref = pd.read_csv(C.SORTIES / "rendu_f271" / f"serie_{periode}.csv", index_col=0, parse_dates=True)
        nav = s["res"]["jour"]["nav"]
        egal = len(nav) == len(ref) and np.array_equal(nav.to_numpy(), ref["nav"].to_numpy())
        out.append({"periode": periode, "VL_identique_au_gel": bool(egal), "VL_finale": float(nav.iloc[-1])})
        trace(json.dumps(out[-1]))
        if not egal:
            raise AssertionError(f"{periode} : le harnais drapeaux à faux ne redonne pas le gel")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["controle", "valider", "regrouper", "tester", "commenter"])
    ap.add_argument("--piles", nargs="*", default=[])
    ap.add_argument("--periodes", nargs="*", default=list(PERIODES_VALIDATION))
    ap.add_argument("--ouvriers", type=int, default=4)
    ap.add_argument("--sans-appels", action="store_true")
    ap.add_argument("--par", type=int, default=None, help="appels simultanés du Risk Governor par processus")
    a = ap.parse_args(argv)
    if a.etape == "controle":
        ecrire_json(controle(), TRAVAIL / "controle_gel.json")
    elif a.etape == "valider":
        lancer([(pl, pe) for pl in a.piles for pe in a.periodes], a.ouvriers, not a.sans_appels, par=a.par)
    elif a.etape == "tester":
        tester(a.piles, a.ouvriers, a.par or 1)
    elif a.etape == "commenter":
        for pl in a.piles:
            for pe in a.periodes:
                out = commenter_revue(pl, pe)
                trace(f"{pl} {pe} : {sum(x.get('statut') == 'ok' or 'reponse' in x for x in out)} commentaires sur {len(out)}")
    else:
        for pl in a.piles:
            trace(json.dumps(regrouper(pl), ensure_ascii=False))



# --- Étage 7 : commentaire du Constraint Reviewer, par Haiku 4.5 (après la simulation, sans effet sur le livre) ------

def _appel_revue(consignes: str, message: str, schema: dict, delai: float = 180.0) -> tuple[dict, dict]:
    """Un appel `claude -p` (Haiku 4.5, sortie JSON contrainte par le schéma), depuis le dossier neutre."""
    from . import agent_risque as AR
    AR.DOSSIER_NEUTRE.mkdir(parents=True, exist_ok=True)
    cmd = ["claude", "-p", "--safe-mode", "--model", MODELE_LLM, "--system-prompt", consignes, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
           "--json-schema", json.dumps(schema), "--max-budget-usd", "0.10"]
    p = subprocess.run(cmd, input=message, capture_output=True, text=True, cwd=str(AR.DOSSIER_NEUTRE),
                       env=AR.environnement_neutre(), timeout=delai)
    o = json.loads(p.stdout)
    if p.returncode or o.get("is_error") or not isinstance(o.get("structured_output"), dict):
        raise RuntimeError(f"CLI code {p.returncode} : {str(o.get('result'))[:200]}")
    if sorted((o.get("modelUsage") or {}).keys()) != [MODELE_LLM]:
        raise RuntimeError(f"modèle servi : {sorted((o.get('modelUsage') or {}).keys())}")
    return o["structured_output"], {"cout_usd": float(o.get("total_cost_usd") or 0.0), "session": o.get("session_id")}


def commenter_revue(pile: str, periode: str, paralleles: int = 4) -> list[dict]:
    """Commentaire de chaque formation (consignes et dossier de kit.agent_contraintes), cache par empreinte ; une
    panne laisse la formation sans commentaire. Ajoute les lignes de l'étage 7 au journal de la pile."""
    from concurrent.futures import ThreadPoolExecutor
    from . import agent_contraintes as AC
    from . import agent_risque as AR
    src = chemin(pile, periode, "revue.jsonl.gz")
    with gzip.open(src, "rt", encoding="utf-8") as h:
        ds = [json.loads(x) for x in h if x.strip()]
    cache_f = TRAVAIL / "revue" / f"{MODELE_LLM}.jsonl"
    cache = AR.lire_cache(cache_f)

    def un(d):
        if "agent" not in d:
            return {"date": d.get("date"), "statut": "repli", "raison": d.get("erreur", "dossier absent")}
        msg = AC.message(d)
        k = hashlib.sha256(json.dumps({"m": MODELE_LLM, "c": AC.CONSIGNES, "msg": msg}, sort_keys=True)
                           .encode("utf-8")).hexdigest()[:24]
        if k in cache:
            return {**cache[k], "depuis_cache": True}
        try:
            with CreneauLLM():
                rep, meta = _appel_revue(AC.CONSIGNES, msg, AC.SCHEMA)
            e = {"cle": k, "date": d["code"]["date"], "periode": periode, "reponse": rep, **meta, "statut": "ok",
                 "horodatage": maintenant()}
            AR.ajouter(cache_f, e)
            return e
        except Exception as exc:                     # noqa: BLE001 — un commentaire manquant ne touche pas le livre
            return {"cle": k, "date": d["code"]["date"], "statut": "repli", "raison": f"{type(exc).__name__}: {exc}"[:300]}

    with ThreadPoolExecutor(max_workers=paralleles) as ex:
        out = list(ex.map(un, ds))
    jf = chemin(pile, periode, "journal.jsonl.gz")
    with gzip.open(jf, "rt", encoding="utf-8") as h:
        lignes = [json.loads(x) for x in h if x.strip()]
    lignes = [x for x in lignes if x.get("etage") != "7_construction"]
    for d, e in zip(ds, out):
        code = d.get("code", {})
        lignes.append(propre({"pile": pile, "periode": periode, "etage": "7_construction", "agent": "constraint_reviewer",
                              "date_formation": code.get("date", e.get("date")), "modele": MODELE_LLM,
                              "cle": e.get("cle"), "entree": d.get("agent"), "sortie": e.get("reponse"),
                              "statut": e.get("statut"), "raison": e.get("raison"),
                              "chiffres_du_code": {k: code.get(k) for k in ("cout_secteur_bp", "cout_beta_bp")}}))
    tmp = jf.with_name(jf.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as h:
        for x in lignes:
            h.write(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, jf)
    return out


if __name__ == "__main__":
    main()
