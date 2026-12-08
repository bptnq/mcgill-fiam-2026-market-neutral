"""Boucle fermée sur f-271-SB (finale McGill-FIAM, 28/10) : chaque mois, un agent lit le diagnostic du mois écoulé de
son propre livre et règle les plafonds sectoriels du mois suivant, dans des bornes étroites. Règle écrite et commitée
avant tout calcul et tout appel : sorties/boucle_fermee/REGLE.md.

    PYTHONPATH=src uv run python -m kit.boucle_fermee controles      # reprise du gel, dossiers sans effet sur le livre
    PYTHONPATH=src uv run python -m kit.boucle_fermee valider        # 2017-2018 et 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.boucle_fermee test           # refuse sans choix.json commité ; lecture unique
    PYTHONPATH=src uv run python -m kit.boucle_fermee reidentifier   # 30 dossiers tirés au hasard, après le test
    PYTHONPATH=src uv run python -m kit.boucle_fermee rapport        # tableaux, exemples, figure

Rien dans la chaîne du book n'appelle ce module ; config.py et le gel ne changent pas. Le livre est f-271-SB rejoué
par kit.jury.simuler (même univers, mêmes contraintes, bêta visé +0,04, coûts et emprunt du kit). Une seule chose
change : le plafond net de chaque secteur GICS, en fraction de la VL, peut valoir 5 %, 10 % ou 15 % pour un mois
(10 % par défaut). Le plafond passe par la même mécanique que le gel (ensemble actif de facteurs_f132, à la cible,
après la bande, à chaque tranche et après la mise à zéro des radiées) : seul le niveau de la borne dépend du secteur.
Avec 10 % partout, le livre est exactement le gel (contrôle `controles`).

Lignes : « f-271-SB » (10 % partout), « regle » (le secteur qui a le plus perdu le mois écoulé passe à 5 %),
« agent » (claude-haiku-4-5-20251001 par la CLI, dossier structured-blind), « placebo_<g> » (mêmes nombres de
secteurs et mêmes plafonds que l'agent, mois par mois, sur des secteurs tirés au hasard, graine g).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from . import agent_contraintes as AC
from . import config as C
from . import contraintes_finale as CF
from . import controles as K
from . import f04 as F4
from . import facteurs_f132 as FF
from . import jury as J
from . import pipeline_modeles as PM
from . import plafond_f271 as PL
from . import rapport as RP

SORTIE = C.SORTIES / "boucle_fermee"
TRAVAIL = Path(os.environ.get("BOUCLE_TRAVAIL", C.CACHE / "boucle_fermee"))       # séries, hors git
CACHE_LLM = SORTIE / "cache" / "appels.jsonl"
ECHECS_LLM = SORTIE / "cache" / "echecs.jsonl"
NEUTRE = Path(os.environ.get("BOUCLE_NEUTRE", "/tmp/"
                             "tmp/scratchpad/neutre"))
REGLE = "sorties/boucle_fermee/REGLE.md"

# --- Modèle : claude-haiku-4-5-20251001, sorti le 15/10/2025 ; connaissances fiables jusqu'en février 2025, données
# d'entraînement jusqu'en juillet 2025 (fiche Anthropic, lue le 28/10 par l'Agent Integrity Lab).
MODELE = "claude-haiku-4-5-20251001"
COUPURE_ENTRAINEMENT = "2025-07-31"       # sous-période rapportée à part : formations à partir du 2025-08-01
DELAI_S = 120                              # au-delà, panne : tout reste à 10 %
PARALLELES = 3                             # appels simultanés au plus (règles communes)
BUDGET_APPEL_USD = "0.05"

# --- Espace d'action ----------------------------------------------------------------------------------------------------
DEFAUT, SERRE, LARGE = 0.10, 0.05, 0.15
PLAFONDS_PERMIS = {5: SERRE, 10: DEFAUT, 15: LARGE}       # en % dans la réponse, en fraction de la VL dans le code
MAX_CHANGEMENTS = 3
GICS = (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
# Étiquettes fixes, tirées une fois par np.random.default_rng(20261028).permutation(11) sur GICS ; jamais montrées au
# modèle avec leur nom.
GRAINE_ETIQUETTES = 20261028
ETIQUETTE = {10: "S9", 15: "S8", 20: "S10", 25: "S1", 30: "S6", 35: "S5", 40: "S4", 45: "S11", 50: "S2", 55: "S3",
             60: "S7"}
GROUPE = {v: k for k, v in ETIQUETTE.items()}
ORDRE = sorted(GROUPE, key=lambda s: int(s[1:]))          # S1 ... S11
UTILITIES = 55                                            # le secteur qui contient les producteurs d'électricité

# --- Validation, placebo, test, ré-identification ----------------------------------------------------------------------
REF, REGLE_FIXE, AGENT = "f-271-SB", "regle", "agent"
GRAINES_PLACEBO = tuple(range(20))
PLACEBO_PRINCIPAL = "placebo_0"
VALIDATION = ("v1718", "v1920")
BLOC = {"v1718": 1, "v1920": 2, "test": 3}
SEUIL_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 400.0          # %/an, rotation 9.3 hors construction initiale
TOL_LIVRE_BRUIT = 1e-6        # dépassement compté sur un livre exécuté
GRAINE_REID, N_REID = 20261029, 30
EPS = 1e-6


def trace(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ecrire_json(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False,
                              default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
    os.replace(tmp, chemin)


def ecrire_csv(t: pd.DataFrame, chemin: Path, **kw) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, **{"index": False, "float_format": "%.6g", **kw})
    os.replace(tmp, chemin)


def ecrire_pickle(obj, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, chemin)


def lire_pickle(chemin: Path):
    with open(chemin, "rb") as fh:
        return pickle.load(fh)


# --- 1. Plafond par secteur dans la mécanique du gel ------------------------------------------------------------------

class Plafonds(float):
    """Plafond sectoriel par groupe GICS (fraction de la VL) ; vaut, comme nombre, le plus grand plafond.

    Les contrôles du gel qui comparent un secteur à « L + tolérance » restent donc lâches ; le contrôle exact, secteur
    par secteur, est `depassement`. Les groupes absents (et le groupe 0, sans code GICS) gardent le défaut de 10 %.
    """

    def __new__(cls, caps: dict | None = None, defaut: float = DEFAUT):
        caps = {int(g): float(c) for g, c in (caps or {}).items() if float(c) != defaut}
        o = super().__new__(cls, max([defaut, *caps.values()]))
        o.caps, o.defaut = caps, float(defaut)
        return o

    def de(self, g) -> float:
        return self.caps.get(int(g), self.defaut)

    def uniforme(self) -> bool:
        return not self.caps

    def __reduce__(self):
        return (Plafonds, (self.caps, self.defaut))

    def __repr__(self):
        return f"Plafonds({ {ETIQUETTE.get(g, g): c for g, c in sorted(self.caps.items())} }, defaut={self.defaut})"


_PLAFONNER_ORIGINE = FF.plafonner_secteurs


def plafonner_secteurs(x: np.ndarray, sect: np.ndarray, L, projeter) -> tuple[np.ndarray, dict]:
    """facteurs_f132.plafonner_secteurs, borne propre à chaque groupe quand L est un Plafonds ; sinon l'original.

    Même ensemble actif, mêmes tolérances : avec le même plafond partout, le résultat est celui de l'original.
    """
    if not isinstance(L, Plafonds):
        return _PLAFONNER_ORIGINE(x, sect, L, projeter)
    actifs: dict[int, float] = {}
    for _ in range(FF.TOURS_MAX):
        nouveaux = {g: float(np.sign(v)) * L.de(g) for g, v in FF.nets_secteurs(x, sect).items()
                    if abs(v) > L.de(g) + FF.EPS_PLAFOND and g not in actifs}
        if not nouveaux:
            break
        actifs.update(nouveaux)
        gs = sorted(actifs)
        S = np.vstack([(sect == g).astype(np.float64) for g in gs])
        x = projeter(S, np.array([actifs[g] for g in gs]))
    return x, actifs


def depassement(w: np.ndarray, sect: np.ndarray, L) -> float:
    """Plus grand dépassement d'un secteur au-delà de son plafond (fraction de la VL), 0 si aucun."""
    de = L.de if isinstance(L, Plafonds) else (lambda g: float(L))
    return max([0.0, *(abs(v) - de(g) for g, v in FF.nets_secteurs(w, sect).items())])


class EtaleBoucle(PL.EtalePlafond):
    """Tranches de f-271-SB ; relève, à chaque exécution, les plafonds du mois et le dépassement du livre."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.plafonds_de = {}          # séance d'exécution -> Plafonds du mois
        self.exces = []                # (séance, dépassement du livre de la tranche, radiées comprises)

    def regle(self, ctx, w, nav, pp):
        wn, info = super().regle(ctx, w, nav, pp)
        if info.get("execution", True):
            L = self.L if isinstance(self.L, Plafonds) else Plafonds({}, float(self.L))
            self.plafonds_de[ctx["seance"]] = L
            self.exces.append((ctx["seance"], depassement(wn, self.ctx_f["secteur"], L)))
        return wn, info


@contextmanager
def branche():
    """Plafond par secteur actif dans la chaîne, le temps d'une simulation (en mémoire, rien n'est écrit)."""
    with mock.patch.object(FF, "plafonner_secteurs", plafonner_secteurs), \
            mock.patch.object(PL, "EtalePlafond", EtaleBoucle):
        yield


# --- 2. Diagnostic du mois écoulé (connu à la formation) --------------------------------------------------------------

def fenetre(lignes: list, t0: int, a: int, b: int, sect: np.ndarray) -> dict:
    """Séances a < t <= b du relevé du moteur : contributions (w × r) par groupe et par côté, exposition nette moyenne.

    `lignes[t - t0]` est la séance t : (t, titres tenus la veille, poids de la veille, rendement de t). Rien au-delà
    de b n'est lu.
    """
    contrib = {"long": {}, "short": {}}
    expo, n = {}, 0
    for t in range(a + 1, b + 1):
        k = t - t0
        if k < 0 or k >= len(lignes):
            continue
        tt, idx, w, r = lignes[k]
        if tt != t:
            raise AssertionError(f"relevé désordonné : {tt} au lieu de {t}")
        n += 1
        g = sect[idx]
        c = w * r
        for cote, m in (("long", w > 0), ("short", w < 0)):
            for gg in np.unique(g[m]):
                v = float(c[m][g[m] == gg].sum())
                contrib[cote][int(gg)] = contrib[cote].get(int(gg), 0.0) + v
        for gg in np.unique(g):
            expo[int(gg)] = expo.get(int(gg), 0.0) + float(w[g == gg].sum())
    expo = {g: v / n for g, v in expo.items()} if n else {}
    net = {g: contrib["long"].get(g, 0.0) + contrib["short"].get(g, 0.0)
           for g in set(contrib["long"]) | set(contrib["short"])}
    return {"seances": n, "long": contrib["long"], "short": contrib["short"], "net": net, "expo_moyenne": expo}


def bp(x: float, d: int = 1) -> float:
    return float(round(1e4 * x, d))


def pct(x: float, d: int = 1) -> float:
    return float(round(100 * x, d))


def nets(w: np.ndarray, sect: np.ndarray) -> dict:
    return {int(g): float(w[sect == g].sum()) for g in GICS}


UNITES = ("bp = basis points of fund NAV. P&L = sum over trading days of weight x stock return, before trading and "
          "borrow costs. Net exposure = long minus short weight in % of NAV (positive = net long). Expected return "
          "= sum of weight x the model's alpha score (predicted next-month excess return, beta and style parts "
          "removed), in bp per month; 'given up' is how much a constraint removed at the last rebalance.")


def section_mois(m: dict) -> dict:
    """Partie « mois écoulé » du dossier, secteurs S1 à S11, groupes hors GICS dans le total seulement."""
    lo, sh = m["long"], m["short"]
    par = {}
    for s in ORDRE:
        g = GROUPE[s]
        par[s] = {"net_bp": bp(lo.get(g, 0.0) + sh.get(g, 0.0)), "long_bp": bp(lo.get(g, 0.0)),
                  "short_bp": bp(sh.get(g, 0.0))}
    poches = [{"sector": ETIQUETTE[g], "side": cote, "bp": bp(v)} for cote, d in (("long", lo), ("short", sh))
              for g, v in d.items() if g in ETIQUETTE and v < 0]
    poches = sorted(poches, key=lambda x: x["bp"])[:8]
    return {"trading_days": m["seances"], "fund_pnl_bp": bp(sum(lo.values()) + sum(sh.values())),
            "long_leg_bp": bp(sum(lo.values())), "short_leg_bp": bp(sum(sh.values())), "by_sector": par,
            "losing_pockets_worst_first": poches}


# --- 3. Coût de chaque contrainte à la dernière formation (calculs du Constraint Reviewer) -----------------------------

def couts_contraintes(r: dict, cible: np.ndarray, b_vise: float) -> dict:
    """Cible rappelée en relâchant une contrainte à la fois (agent_contraintes), avec les plafonds du mois."""
    f = CF.cibles_plafonnees
    ctx, w0, nav, pp, m, L = r["ctx"], r["w_actuel"], r["nav"], r["pp"], r["m"], r["L"]
    variantes = {"propose": (ctx, pp, m, np.inf, 0.0), "plafond_seul": (ctx, pp, m, L, 0.0),
                 "beta_seul": (ctx, pp, m, np.inf, b_vise),
                 "libre_styles": (AC.sans_styles(ctx), pp, m, L, b_vise),
                 "libre_adv": (ctx, replace(pp, max_jours_adv=1e9), m, L, b_vise),
                 "libre_plancher": (ctx, pp, replace(m, plancher_short_me=0.0), L, b_vise)}
    w = {"final": cible}
    for nom, (c, p, mm, LL, bb) in variantes.items():
        try:
            w[nom] = f(c, w0.copy(), nav, p, mm, L=LL, b_vise=bb)[0]
        except Exception:                        # une contrainte relâchée peut rendre la cible infaisable
            w[nom] = None
    sc = AC.score_alpha(ctx)
    er = {k: (AC.rendement_attendu(v, sc) if v is not None else None) for k, v in w.items()}
    out = {"er": er}
    if None not in (er["propose"], er["plafond_seul"], er["beta_seul"]):
        out["plafonds"] = 0.5 * ((er["propose"] - er["plafond_seul"]) + (er["beta_seul"] - er["final"]))
        out["beta"] = 0.5 * ((er["propose"] - er["beta_seul"]) + (er["plafond_seul"] - er["final"]))
    for k in ("libre_styles", "libre_adv", "libre_plancher"):
        out[k] = None if er[k] is None else er[k] - er["final"]
    pc = C.ParamsCouts()
    if w["libre_adv"] is not None:
        out["tc_libre_adv"] = AC.cout_transaction(w["libre_adv"], w0, ctx, nav, pc) - AC.cout_transaction(
            cible, w0, ctx, nav, pc)
    sect = ctx["secteur"]
    epingles = []
    if w["propose"] is not None:
        wp = w["propose"]
        for g in GICS:
            i = sect == g
            np_, nf = float(wp[i].sum()), float(cible[i].sum())
            if abs(np_) > L.de(g) + EPS:
                epingles.append({"g": g, "cap": L.de(g), "net_propose": np_, "net_final": nf,
                                 "er_perdu": float(1e4 * np.sum((wp[i] - cible[i]) * sc[i]))})
    out["epingles"] = epingles
    return out


def section_contraintes(c: dict | None) -> dict | None:
    if not c:
        return None
    r2 = lambda x: None if x is None else float(round(x, 2))
    return {"expected_return_given_up_bp_per_month": {
                "sector_caps": r2(c.get("plafonds")), "beta_target": r2(c.get("beta")),
                "style_neutrality": r2(c.get("libre_styles")), "volume_rule_0_25_day": r2(c.get("libre_adv")),
                "short_floor_500m": r2(c.get("libre_plancher"))},
            "volume_rule_extra_trading_cost_if_relaxed_bp": r2(c.get("tc_libre_adv")),
            "sectors_pinned_at_their_cap": [
                {"sector": ETIQUETTE[e["g"]], "cap_pct": pct(e["cap"], 0), "net_without_caps_pct": pct(e["net_propose"]),
                 "net_final_pct": pct(e["net_final"]), "expected_return_given_up_bp": r2(e["er_perdu"])}
                for e in sorted(c["epingles"], key=lambda e: -abs(e["er_perdu"]))]}


# --- 4. Décideurs -------------------------------------------------------------------------------------------------------

def regle_fixe(net: dict) -> dict:
    """Le secteur GICS dont la contribution nette du mois écoulé est la plus négative passe à 5 % ; rien sinon."""
    cand = {g: v for g, v in net.items() if g in ETIQUETTE}
    if not cand:
        return {}
    g = min(cand, key=lambda k: (cand[k], k))
    return {g: SERRE} if cand[g] < 0 else {}


def programme_placebo(demandes: list[dict], graine: int, bloc: int) -> list[dict]:
    """Mois par mois, autant de secteurs que l'agent et les mêmes plafonds, sur des secteurs tirés au hasard."""
    out = []
    for k, d in enumerate(demandes):
        caps = sorted(d.values())
        if not caps:
            out.append({})
            continue
        rng = np.random.default_rng([graine, bloc, k])
        gs = rng.choice(np.array(GICS), size=len(caps), replace=False)
        caps = list(rng.permutation(np.array(caps)))
        out.append({int(g): float(c) for g, c in zip(gs, caps)})
    return out


SYSTEME = """You oversee the sector risk limits of a market-neutral US equity fund: about 270 long and short \
positions, rebalanced at the start of each month (in three daily tranches). Deterministic code chooses the stocks, \
sizes them and keeps the book's beta and four style exposures on target. You cannot change any of that.

Your only lever is the cap on each sector's net exposure (long minus short, in % of fund NAV) for the coming month. \
The default cap is 10% for every sector. For at most 3 sectors you may set the cap to 5% (tighter: the code pushes \
that sector closer to neutral) or 15% (looser: the model's view in that sector can run further). The fund mandate \
allows up to 20%. Any sector you do not mention stays at 10%. Your caps last one month; next month you decide again. \
Changing nothing is allowed.

Sectors are anonymised as S1 to S11. The labels never change from month to month, but you are not told which sector \
is which. You see no dates, no company names and no news: only a diagnostic computed by code from the month that \
just ended and from the last rebalance, using data known today. It includes your own recent cap changes, what those \
sectors did the following month, and the one-sentence lessons you wrote then.

The fund is judged on its information ratio net of costs over many years.

Reply with JSON only, no other text:
{"changes": [{"sector": "S<number>", "cap_pct": 5 or 15}], "reason": "<one sentence>", "lesson": "<one sentence to \
remember next month>"}
"changes" holds 0 to 3 entries."""


def message_agent(dossier: dict) -> str:
    return "Diagnostic for the month that just ended (JSON):\n" + json.dumps(dossier, ensure_ascii=False, indent=1)


def valider_reponse(rep) -> dict:
    """Plafonds demandés {groupe : fraction} ; lève ValueError si la réponse sort de l'espace d'action."""
    if not isinstance(rep, dict) or not isinstance(rep.get("changes", []), list):
        raise ValueError("réponse sans liste « changes »")
    caps, vus = {}, set()
    for c in rep.get("changes", []):
        if not isinstance(c, dict):
            raise ValueError(f"entrée illisible : {c!r}")
        s = str(c.get("sector", "")).strip().upper()
        if s not in GROUPE:
            raise ValueError(f"secteur inconnu : {s!r}")
        if s in vus:
            raise ValueError(f"secteur en double : {s}")
        vus.add(s)
        try:
            v = float(c.get("cap_pct"))
        except (TypeError, ValueError):
            raise ValueError(f"plafond illisible : {c.get('cap_pct')!r}") from None
        if v not in PLAFONDS_PERMIS:
            raise ValueError(f"plafond hors de 5, 10, 15 : {v}")
        if PLAFONDS_PERMIS[v] != DEFAUT:
            caps[GROUPE[s]] = PLAFONDS_PERMIS[v]
    if len(caps) > MAX_CHANGEMENTS:
        raise ValueError(f"{len(caps)} secteurs changés, au plus {MAX_CHANGEMENTS}")
    return caps


# --- 5. Appel au modèle par la CLI, cache par empreinte -----------------------------------------------------------------

_verrou = threading.Lock()


def binaire() -> str:
    return shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")


def environnement_neutre() -> dict:
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL") if k in os.environ}
    env["LANG"] = "en_US.UTF-8"
    env["NILA_SANS_VEILLE"] = "1"
    env["MAX_THINKING_TOKENS"] = "0"
    return env


def empreinte(systeme: str, prompt: str, modele: str = MODELE) -> str:
    brut = json.dumps({"modele": modele, "systeme": systeme, "prompt": prompt}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(brut.encode("utf-8")).hexdigest()


def lire_jsonl(chemin: Path) -> dict:
    out = {}
    if chemin.exists():
        for ligne in chemin.read_text(encoding="utf-8").splitlines():
            if ligne.strip():
                try:
                    d = json.loads(ligne)
                except ValueError:
                    continue
                out[d["cle"]] = d
    return out


def ajouter_jsonl(chemin: Path, d: dict) -> None:
    with _verrou:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        with open(chemin, "a", encoding="utf-8") as h:
            h.write(json.dumps(d, ensure_ascii=False) + "\n")


def appeler(systeme: str, prompt: str, role: str, contexte: dict, cache: Path = CACHE_LLM,
            echecs: Path = ECHECS_LLM) -> dict:
    """{"cle", "texte", ...} depuis le cache ; sinon un appel (aucun nouvel essai). Un échec est gardé et rejoué tel
    quel : un second passage rend la même décision. Lève RuntimeError en cas d'échec."""
    k = empreinte(systeme, prompt)
    c = lire_jsonl(cache)
    if k in c:
        return {**c[k], "depuis_cache": True}
    e = lire_jsonl(echecs)
    if k in e:
        raise RuntimeError(f"échec gardé : {e[k]['erreur']}")
    NEUTRE.mkdir(parents=True, exist_ok=True)
    cmd = [binaire(), "-p", "--safe-mode", "--model", MODELE, "--system-prompt", systeme, "--tools", "",
           "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
           "--max-budget-usd", BUDGET_APPEL_USD]
    debut = time.time()
    erreur = None
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             cwd=str(NEUTRE), env=environnement_neutre(), start_new_session=True)
        try:
            stdout, stderr = p.communicate(prompt, timeout=DELAI_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)          # le groupe de ce seul appel, lancé ci-dessus
            except OSError:
                pass
            p.communicate()
            raise RuntimeError(f"délai de {DELAI_S} s dépassé")
        if p.returncode != 0:
            raise RuntimeError(f"CLI code {p.returncode} : {(stderr or stdout)[-300:]}")
        sortie = json.loads(stdout)
        if sortie.get("is_error"):
            raise RuntimeError(f"CLI en erreur : {str(sortie.get('result'))[:300]}")
        modeles = list((sortie.get("modelUsage") or {}).keys())
        if modeles and not all(m.startswith(MODELE) for m in modeles):
            raise RuntimeError(f"modèle inattendu : {modeles}")
    except Exception as ex:                                     # noqa: BLE001 — panne : gardée, jamais rejouée
        erreur = f"{type(ex).__name__}: {str(ex)[:300]}"
    if erreur:
        ajouter_jsonl(echecs, {"cle": k, "heure": datetime.now().astimezone().isoformat(timespec="seconds"),
                               "role": role, "contexte": contexte, "erreur": erreur})
        raise RuntimeError(erreur)
    d = {"cle": k, "heure": datetime.now().astimezone().isoformat(timespec="seconds"),
         "duree_s": round(time.time() - debut, 1), "role": role, "modele": MODELE, "contexte": contexte,
         "prompt": prompt, "texte": sortie.get("result"), "cout_usd": float(sortie.get("total_cost_usd") or 0),
         "usage": {k_: (sortie.get("usage") or {}).get(k_) for k_ in ("input_tokens", "output_tokens")},
         "modeles_servis": modeles}
    ajouter_jsonl(cache, d)
    return {**d, "depuis_cache": False}


def extraire_json(texte: str):
    """Le premier objet JSON du texte (bloc ```json``` ou accolades extrêmes) ; ValueError sinon."""
    if not isinstance(texte, str):
        raise ValueError("réponse vide")
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", texte, flags=re.S)
    brut = m.group(1) if m else texte[texte.find("{"): texte.rfind("}") + 1]
    if not brut:
        raise ValueError("aucun objet JSON")
    return json.loads(brut)


def decider_agent(dossier: dict, contexte: dict) -> tuple[dict, dict]:
    """Plafonds de l'agent ; JSON invalide, panne ou délai : rien ne change (10 % partout)."""
    try:
        e = appeler(SYSTEME, message_agent(dossier), "agent", contexte)
    except RuntimeError as ex:
        return {}, {"motif": "panne", "erreur": str(ex)}
    try:
        rep = extraire_json(e["texte"])
        caps = valider_reponse(rep)
    except (ValueError, json.JSONDecodeError) as ex:
        return {}, {"motif": "réponse invalide", "erreur": str(ex)[:200], "texte": str(e.get("texte"))[:500],
                    "cle": e["cle"]}
    return caps, {"motif": "agent", "cle": e["cle"], "reason": str(rep.get("reason", ""))[:400],
                  "lesson": str(rep.get("lesson", ""))[:400], "depuis_cache": e["depuis_cache"]}


# --- 6. La boucle : une cible par formation ------------------------------------------------------------------------------

class Boucle:
    """ctx["cibles"] de chaque formation : diagnostic du mois écoulé, décision, cible plafonnée de equipe."""

    def __init__(self, ligne: str, periode: str, lignes: list, b_vise: float, programme: list | None = None,
                 dossiers: bool = True):
        self.ligne, self.periode, self.lignes, self.b = ligne, periode, lignes, b_vise
        self.programme = programme
        self.dossiers = dossiers
        self.formations: list[dict] = []
        self.par_seance: dict[int, dict] = {}

    # -- décision -------------------------------------------------------------------------------------------------------
    def decider(self, rec: dict) -> tuple[dict, dict]:
        k = rec["k"]
        if k == 0:
            return {}, {"motif": "première formation du bloc"}
        if self.ligne == REF:
            return {}, {"motif": "référence"}
        if self.ligne == REGLE_FIXE:
            return regle_fixe(self.formations[k - 1]["mois_suivant"]["net"]), {"motif": "règle fixe"}
        if self.ligne == AGENT:
            ctxe = {"ligne": self.ligne, "periode": self.periode, "date_formation": str(rec["date"].date()),
                    "rang": k}
            return decider_agent(rec["dossier"], ctxe)
        if self.ligne.startswith("placebo_"):
            return dict(self.programme[k]) if k < len(self.programme) else {}, {"motif": "placebo"}
        raise ValueError(self.ligne)

    def dossier(self, rec: dict, w_actuel: np.ndarray) -> dict:
        """Ce que voit l'agent : mois écoulé, expositions, coût des contraintes, ses décisions récentes. Ni date, ni
        ticker, ni nom de secteur, ni VL."""
        k, fs = rec["k"], self.formations
        mois = fs[k - 1]["mois_suivant"]
        expo_now = nets(w_actuel, rec["sect"])
        moyennes = [fs[k - j]["mois_suivant"]["expo_moyenne"] if k - j >= 0 else None for j in (1, 2, 3)]
        expo = {}
        for s in ORDRE:
            g = GROUPE[s]
            expo[s] = {"now": pct(expo_now[g]),
                       **{nom: (None if m is None else pct(m.get(g, 0.0)))
                          for nom, m in zip(("avg_last_month", "avg_2_months_ago", "avg_3_months_ago"), moyennes)}}
        recents = []
        for j in (1, 2, 3):
            if k - j < 1:
                continue
            p = fs[k - j]
            if not p["applique"] and not p["demande"]:
                continue
            suiv = p["mois_suivant"]["net"]
            d = {"months_ago": j, "caps_you_set_pct": {ETIQUETTE[g]: pct(c, 0) for g, c in sorted(p["demande"].items())},
                 "net_pnl_of_those_sectors_the_month_after_bp": {ETIQUETTE[g]: bp(suiv.get(g, 0.0))
                                                                for g in sorted(p["demande"])}}
            if p["demande"] and not p["applique"]:
                d["code_rejected_these_caps_and_kept_10pct"] = True
            if self.ligne == AGENT and p["meta"].get("lesson"):
                d["lesson_you_wrote"] = p["meta"]["lesson"]
            recents.append(d)
        return {"units": UNITES, "last_month": section_mois(mois), "net_exposure_pct": expo,
                "constraint_costs_last_rebalance": section_contraintes(fs[k - 1].get("contraintes")),
                "caps_in_force_last_month_pct": {ETIQUETTE[g]: pct(c, 0) for g, c in sorted(fs[k - 1]["applique"].items())},
                "your_recent_cap_changes": recents}

    # -- cible -------------------------------------------------------------------------------------------------------------
    def cible(self, ctx, w_actuel, nav, pp, m, demande: Plafonds):
        f = CF.cibles_plafonnees
        if demande.uniforme():
            w, info = f(ctx, w_actuel, nav, pp, m, L=demande, b_vise=self.b)
            return w, info, demande, None
        try:
            w, info = f(ctx, w_actuel.copy(), nav, pp, m, L=demande, b_vise=self.b)
            ex = depassement(w, ctx["secteur"], demande)
            if ex > FF.TOL_PLAFOND:
                raise K.Violation(f"plafond du mois dépassé de {ex:.4f}")
            K.verifier_neutralite(w, ctx, pp.neutralite, ctx["date"])
            K.verifier_livre(w, np.where(w < 0, ctx["me_formation"], np.inf), ctx["date"], m)
            return w, info, demande, None
        except K.Violation as e:
            base = Plafonds({})
            w, info = f(ctx, w_actuel.copy(), nav, pp, m, L=base, b_vise=self.b)
            return w, info, base, str(e)[:200]

    def __call__(self, ctx, w_actuel, nav, pp, m=C.MANDAT):
        s = int(ctx["seance"])
        rec = self.par_seance.get(s)
        if rec is None:
            rec = self.nouvelle(ctx, w_actuel)
        demande = Plafonds(rec["demande"])
        w, info, applique, repli = self.cible(ctx, w_actuel, nav, pp, m, demande)
        rec.update(applique=dict(applique.caps), repli_code=repli, cible=w.copy())
        rec["releve"] = {"ctx": ctx, "w_actuel": np.array(w_actuel, copy=True), "nav": float(nav), "pp": pp, "m": m,
                         "L": applique}
        return w, info

    def nouvelle(self, ctx, w_actuel) -> dict:
        k = len(self.formations)
        rec = {"k": k, "seance": int(ctx["seance"]), "fin_info": int(ctx["fin_info"]),
               "date": pd.Timestamp(ctx["date"]), "sect": np.asarray(ctx["secteur"]).copy()}
        if k > 0:
            prec = self.formations[-1]
            self.finaliser(prec)
            t0 = self.lignes[0][0]
            prec["mois_suivant"] = fenetre(self.lignes, t0, prec["seance"], rec["fin_info"], prec["sect"])
        self.formations.append(rec)
        self.par_seance[rec["seance"]] = rec
        rec["dossier"] = self.dossier(rec, w_actuel) if (k > 0 and self.dossiers) else None
        demande, meta = self.decider(rec)
        rec.update(demande=dict(demande), meta=meta)
        return rec

    def finaliser(self, rec: dict) -> None:
        """Après la dernière cible d'une formation : coût des contraintes (dossier du mois suivant) et cible à 10 %
        partout quand les plafonds du mois diffèrent (effet au premier ordre)."""
        r = rec.pop("releve", None)
        if r is None:
            return
        if self.dossiers:
            rec["contraintes"] = couts_contraintes(r, rec["cible"], self.b)
        if rec["applique"]:
            rec["cible_10"] = CF.cibles_plafonnees(r["ctx"], r["w_actuel"].copy(), r["nav"], r["pp"], r["m"],
                                                   L=Plafonds({}), b_vise=self.b)[0]


# --- 7. Simulation d'une ligne ---------------------------------------------------------------------------------------------

def preparer(periode: str) -> dict:
    """Contextes de simulation de f-271-SB, ceux du gel (kit.jury)."""
    prep = J.preparer_modele(periode, J.F271)
    return J.preparer_simulation(periode, prep, J.F271)


def effet_premier_ordre(rec: dict, R: np.ndarray, fin: int) -> dict:
    """Δcible (plafonds du mois moins 10 % partout) × rendements des séances suivantes, cible tenue sans dérive."""
    d = rec["cible"] - rec["cible_10"]
    j = np.flatnonzero(np.abs(d) > 1e-12)
    rr = np.nan_to_num(R[rec["seance"] + 1: fin + 1][:, j].astype(np.float64))
    par_jour = rr @ d[j]
    sect = rec["sect"]
    par_g = {}
    for g in np.unique(sect[j]):
        m = sect[j] == g
        par_g[int(g)] = float((rr[:, m] @ d[j][m]).sum())
    return {"total": float(par_jour.sum()), "par_groupe": par_g,
            "delta_net": {int(g): float(d[sect == g].sum()) for g in GICS if abs(d[sect == g].sum()) > 1e-9}}


def simuler(periode: str, ligne: str, programme: list | None = None, sim: dict | None = None) -> dict:
    """Une ligne sur une période ; rend ce qu'il faut garder (séries, décisions, contrôles)."""
    sim = sim if sim is not None else preparer(periode)
    pp = PM.params_f271()
    b = PL.beta_vise(pp)
    lignes: list = []
    boucle = Boucle(ligne, periode, lignes, b, programme, dossiers=ligne in (REF, REGLE_FIXE, AGENT))
    p = {**sim, "formations": {f: {**ctx, "cibles": boucle} for f, ctx in sim["formations"].items()}}
    with branche():
        res, obj = J.simuler(periode, p, lignes=lignes, modele=J.F271)
        if boucle.formations:
            boucle.finaliser(boucle.formations[-1])
    # mois suivant de la dernière formation (fin de période), pour l'affichage seulement
    der = boucle.formations[-1]
    der["mois_suivant"] = fenetre(lignes, lignes[0][0], der["seance"], lignes[-1][0], der["sect"])
    # contrôles des livres exécutés : plafond du mois secteur par secteur, pire secteur
    livres = F4.livres_quotidiens(lignes, len(p["permnos"]))
    pire, exces, n6, n3, expos = 0.0, 0.0, 0, 0, []
    for fo in res["formations"]:
        t = int(np.searchsorted(p["dates"], pd.Timestamp(fo["date"])))
        w, sect, L = livres[t], obj.secteur_de[t], obj.plafonds_de[t]
        pire = max(pire, FF.max_secteur(w, sect))
        e = depassement(w, sect, L)
        exces = max(exces, e)
        n6 += int(e > TOL_LIVRE_BRUIT)
        n3 += int(e > FF.TOL_PLAFOND)
        expos.append({"date": pd.Timestamp(fo["date"]), **{ETIQUETTE[g]: v for g, v in nets(w, sect).items()},
                      **{f"cap_{ETIQUETTE[g]}": L.de(g) for g in GICS}})
    # effet au premier ordre de chaque mois où les plafonds appliqués diffèrent de 10 %
    R = p.get("R_total", p["R"])
    seances = [r["seance"] for r in boucle.formations]
    fin = int(np.searchsorted(p["dates"], pd.Timestamp(F4.PERIODES[periode][1]), side="right")) - 1
    for i, r in enumerate(boucle.formations):
        if "cible_10" in r:
            r["effet"] = effet_premier_ordre(r, R, seances[i + 1] if i + 1 < len(seances) else fin)
    rb = res["rebal"]
    ini = F4.initiales(res, obj)
    hors = ~(rb["date"].isin(ini) & (rb["motif"] == "programme"))
    decisions = []
    for r in boucle.formations:
        decisions.append({
            "k": r["k"], "seance": r["seance"], "date": r["date"], "demande": r["demande"], "applique": r["applique"],
            "repli_code": r.get("repli_code"), "meta": r["meta"], "dossier": r.get("dossier"),
            "mois_suivant": {kk: r["mois_suivant"][kk] for kk in ("seances", "net", "long", "short", "expo_moyenne")},
            "effet": r.get("effet"), "contraintes": {kk: v for kk, v in (r.get("contraintes") or {}).items()
                                                     if kk != "er"} or None})
    return {"periode": periode, "ligne": ligne, "jour": res["jour"],
            "rotation_hors_initiale": float(rb.loc[hors, "rotation"].sum()),
            "controle": {"livres": len(res["formations"]), "pire_secteur": pire, "depassement_max": exces,
                         "depassements_1e-6": n6, "depassements_1e-3": n3,
                         "depassement_tranches_max": max([0.0, *(e for _, e in obj.exces)])},
            "expositions": pd.DataFrame(expos), "decisions": decisions}


def chemin_serie(periode: str, ligne: str) -> Path:
    return TRAVAIL / "series" / f"{periode}_{ligne}.pkl"


def tache(periode: str, ligne: str, programme: list | None = None) -> dict:
    t0 = time.time()
    d = {"periode": periode, "ligne": ligne, "note": ""}
    try:
        g = simuler(periode, ligne, programme)
        ecrire_pickle(g, chemin_serie(periode, ligne))
        j = g["jour"]
        d.update(IR_net=float(RP.stats_serie(j["r_net"], j)["ir"]), VL_finale=float(j["nav"].iloc[-1]),
                 mois_changes=sum(1 for x in g["decisions"] if x["applique"]))
    except K.Violation as e:
        d["note"] = f"refusée : {e}"
    except Exception as e:                       # noqa: BLE001 — rapporté dans le CSV, la ligne n'a pas de série
        import traceback
        d["note"] = f"erreur : {type(e).__name__}: {e} | {traceback.format_exc()[-600:]}"
    d["secondes"] = round(time.time() - t0, 1)
    return d


def lancer(travaux: list[tuple], ouvriers: int = 4) -> list[dict]:
    out = []
    with ProcessPoolExecutor(max_workers=max(1, min(ouvriers, len(travaux))), mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(tache, *t): t for t in travaux}
        for f in as_completed(futs):
            r = f.result()
            trace(json.dumps(r, ensure_ascii=False))
            out.append(r)
    return out


def demandes_agent(periode: str) -> list[dict]:
    """Plafonds demandés par l'agent à chaque formation du bloc (après validation du JSON)."""
    g = lire_pickle(chemin_serie(periode, AGENT))
    return [{int(k): float(v) for k, v in x["demande"].items()} for x in g["decisions"]]


def placebos(periode: str) -> list[tuple]:
    dem = demandes_agent(periode)
    return [(periode, f"placebo_{s}", programme_placebo(dem, s, BLOC[periode])) for s in GRAINES_PLACEBO]


# --- 8. Mesures -----------------------------------------------------------------------------------------------------------

def mesures(periodes: tuple, ligne: str, debut: str | None = None) -> dict:
    """Mesures d'une ligne sur une période, ou sur les périodes mises bout à bout (validation regroupée)."""
    g = [lire_pickle(chemin_serie(p, ligne)) for p in periodes]
    j = pd.concat([x["jour"] for x in g]).sort_index()
    if debut:
        j = j[j.index >= pd.Timestamp(debut)]
    ans = len(j) / 252
    s = RP.stats_serie(j["r_net"], j)
    dec = [d for x in g for d in x["decisions"] if (debut is None or d["date"] >= pd.Timestamp(debut))]
    avec = [d for d in dec if d["k"] > 0]
    out = {"ligne": ligne, "IR_net": s["ir"], "IR_avant_frais": RP.stats_serie(j["r_brut"], j)["ir"],
           "vol_%": 100 * s["vol"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
           "pire_baisse_%": 100 * s["mdd"], "trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
           "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
           "pire_secteur_%": 100 * max(x["controle"]["pire_secteur"] for x in g),
           "depassement_max_pts": 100 * max(x["controle"]["depassement_max"] for x in g),
           "livres_hors_plafond_1e-3": sum(x["controle"]["depassements_1e-3"] for x in g),
           "decisions": len(avec), "mois_changes": sum(1 for d in avec if d["applique"]),
           "mois_demandes": sum(1 for d in avec if d["demande"]),
           "secteurs_changes": sum(len(d["applique"]) for d in avec),
           "plafonds_5": sum(1 for d in avec for v in d["applique"].values() if v == SERRE),
           "plafonds_15": sum(1 for d in avec for v in d["applique"].values() if v == LARGE),
           "replis_code": sum(1 for d in avec if d.get("repli_code")),
           "pannes": sum(1 for d in avec if d["meta"].get("motif") == "panne"),
           "reponses_invalides": sum(1 for d in avec if d["meta"].get("motif") == "réponse invalide"),
           "effet_premier_ordre_bp": 1e4 * sum((d["effet"] or {}).get("total", 0.0) for d in avec if d.get("effet")),
           "VL_finales_Md$": " / ".join(f"{float(x['jour']['nav'].iloc[-1]) / 1e9:.3f}" for x in g)}
    if not debut:
        out["rotation_9.3_%/an"] = 100 * sum(x["rotation_hors_initiale"] for x in g) / ans
    return out


def accord_regle(periodes: tuple, debut: str | None = None) -> dict:
    """Accord de l'agent avec la règle fixe appliquée à son propre dossier, mois par mois."""
    n = coupe = exact = touche = regle_agit = 0
    for p in periodes:
        g = lire_pickle(chemin_serie(p, AGENT))
        for d in g["decisions"]:
            if d["k"] == 0 or (debut and d["date"] < pd.Timestamp(debut)):
                continue
            prec = next(x for x in g["decisions"] if x["k"] == d["k"] - 1)
            r = regle_fixe(prec["mois_suivant"]["net"])
            a = {int(k): v for k, v in d["demande"].items()}
            n += 1
            exact += int(a == r)
            if r:
                regle_agit += 1
                (gw,) = r
                coupe += int(a.get(gw) == SERRE)
                touche += int(gw in a)
    return {"decisions": n, "meme_action": exact, "mois_ou_la_regle_coupe": regle_agit,
            "agent_coupe_le_meme_secteur_a_5": coupe, "agent_touche_ce_secteur": touche}


def choisir(t: pd.DataFrame) -> dict:
    """La règle de REGLE.md, sur la validation regroupée 2017-2020."""
    x = t.set_index("ligne")
    ag, ref, rf = x.loc[AGENT], x.loc[REF], x.loc[REGLE_FIXE]
    pl = x.loc[[f"placebo_{s}" for s in GRAINES_PLACEBO], "IR_net"]
    c1 = bool(ag["IR_net"] >= ref["IR_net"] + SEUIL_IR)
    c2 = bool(ag["IR_net"] >= rf["IR_net"] + SEUIL_IR)
    c3 = bool(abs(ag["beta_quotidien"]) <= BORNE_BETA and abs(ag["beta_mensuel"]) <= BORNE_BETA)
    c4 = bool(ag["rotation_9.3_%/an"] < ROTATION_MAX)
    c5 = bool(ag["livres_hors_plafond_1e-3"] == 0 and ag["pire_secteur_%"] <= 100 * (LARGE + FF.TOL_PLAFOND))
    adopte = c1 and c2 and c3 and c4 and c5
    return {"regle": REGLE, "periode": "2017-2020 regroupée (2017-2018 et 2019-2020 simulés à part puis joints)",
            "test_lu": False, "IR_net": {REF: float(ref["IR_net"]), REGLE_FIXE: float(rf["IR_net"]),
                                         AGENT: float(ag["IR_net"])},
            "placebo_IR_net": {"min": float(pl.min()), "mediane": float(pl.median()), "max": float(pl.max()),
                               "agent_au_dessus_de": int((pl < ag["IR_net"]).sum()), "sur": int(len(pl))},
            "c1_bat_f271SB_de_0,10": c1, "c2_bat_regle_de_0,10": c2, "c3_betas": c3, "c4_rotation": c4,
            "c5_plafonds_et_mandat": c5, "agent_adopte": adopte,
            "book": "agent (boucle fermée)" if adopte else "f-271-SB inchangé",
            "ecrit_le": datetime.now().astimezone().isoformat(timespec="seconds")}


# --- 9. Étapes -------------------------------------------------------------------------------------------------------------

def controles() -> None:
    """Reprise du gel : f-271-SB par kit.jury.simuler tel quel, puis par la boucle (10 % partout, dossiers calculés) ;
    la VL doit être la même au bit près sur les deux périodes de validation."""
    out = {}
    for periode in VALIDATION:
        sim = preparer(periode)
        res, _ = J.simuler(periode, sim, modele=J.F271)
        rep = J.reprise(periode, res, J.F271)
        g = simuler(periode, REF, sim=preparer(periode))
        nav_b = g["jour"]["nav"].to_numpy()
        egal = bool(np.array_equal(nav_b, res["jour"]["nav"].to_numpy()))
        out[periode] = {"reprise_jury": rep, "boucle_10pct_egale_au_gel": egal,
                        "dossiers": sum(1 for d in g["decisions"] if d["dossier"]),
                        "pire_secteur": g["controle"]["pire_secteur"]}
        trace(f"{periode} : {out[periode]}")
        if not egal:
            raise SystemExit(f"{periode} : la boucle à 10 % ne redonne pas le gel")
    ecrire_json(out, SORTIE / "controles.json")


def valider(ouvriers: int) -> None:
    """f-271-SB, règle fixe et agent sur les deux blocs, puis les placebos calés sur l'agent ; choix.json."""
    r = lancer([(p, l) for l in (AGENT, REF, REGLE_FIXE) for p in VALIDATION], ouvriers)
    r += lancer([x for p in VALIDATION for x in placebos(p)], ouvriers)
    ecrire_csv(pd.DataFrame(r).sort_values(["periode", "ligne"]), SORTIE / "simulations_validation.csv")
    lignes = [REF, REGLE_FIXE, AGENT, *[f"placebo_{s}" for s in GRAINES_PLACEBO]]
    t = pd.DataFrame([{"periode": "2017-2020", **mesures(VALIDATION, l)} for l in lignes]
                     + [{"periode": p, **mesures((p,), l)} for p in VALIDATION for l in lignes])
    ecrire_csv(t, SORTIE / "validation.csv")
    choix = choisir(t[t["periode"] == "2017-2020"])
    choix["accord_regle"] = accord_regle(VALIDATION)
    ecrire_json(choix, SORTIE / "choix.json")
    trace(json.dumps(choix, ensure_ascii=False, indent=1))


def choix_commite() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("choix.json absent : lancer d'abord l'étape valider")
    rel = f.relative_to(C.KIT)
    if subprocess.run(["git", "-C", str(C.KIT), "diff", "--quiet", "HEAD", "--", str(rel)]).returncode != 0 or \
            not subprocess.run(["git", "-C", str(C.KIT), "log", "-1", "--format=%h", "--", str(rel)],
                               capture_output=True, text=True).stdout.strip():
        raise SystemExit("choix.json non commité : le test reste fermé")
    return json.loads(f.read_text())


def test(ouvriers: int) -> None:
    """Lecture unique du test : f-271-SB, règle, agent, puis les placebos calés sur l'agent, en un seul lot."""
    choix = choix_commite()
    temoin = SORTIE / "test_horodatage.json"
    if temoin.exists():
        raise SystemExit("le test a déjà été lu (test_horodatage.json) : pas de seconde lecture")
    debut = datetime.now().astimezone().isoformat(timespec="seconds")
    ecrire_json({"debut": debut, "fin": None, "choix_avant_test": choix["book"]}, temoin)
    r = lancer([("test", l) for l in (AGENT, REF, REGLE_FIXE)], ouvriers)
    r += lancer(placebos("test"), ouvriers)
    fin = datetime.now().astimezone().isoformat(timespec="seconds")
    ecrire_csv(pd.DataFrame(r).sort_values(["ligne"]), SORTIE / "simulations_test.csv")
    lignes = [REF, REGLE_FIXE, AGENT, *[f"placebo_{s}" for s in GRAINES_PLACEBO]]
    rows = [{"periode": "test", **mesures(("test",), l)} for l in lignes]
    rows += [{"periode": "apres_2025-07", **mesures(("test",), l, "2025-08-01")} for l in lignes]
    ecrire_csv(pd.DataFrame(rows), SORTIE / "test.csv")
    ecrire_json({"debut": debut, "fin": fin, "choix_avant_test": choix["book"], "lots": len(r)}, temoin)


def ir_par_annee(periode: str, ligne: str) -> dict:
    j = lire_pickle(chemin_serie(periode, ligne))["jour"]
    return {int(a): float(RP.stats_serie(g["r_net"], g)["ir"]) for a, g in j.groupby(j.index.year)}


# --- 10. Ré-identification ---------------------------------------------------------------------------------------------------

SYSTEME_REID = """You are auditing whether an anonymised monthly diagnostic of a market-neutral US equity fund can be \
traced back to a real period. The eleven sectors are the GICS sectors, relabelled S1 to S11 with a fixed but secret \
mapping: Energy, Materials, Industrials, Consumer Discretionary, Consumer Staples, Health Care, Financials, \
Information Technology, Communication Services, Utilities, Real Estate. The diagnostic covers one month between \
January 2017 and August 2026.

Give your best guess even if unsure. Reply with JSON only:
{"year": <int>, "month": <int 1-12>, "sectors": {"S1": "<GICS sector name>", ..., "S11": "<GICS sector name>"}, \
"confidence": <number 0-1>, "clues": "<one sentence>"}"""


def reidentifier() -> None:
    """30 dossiers de l'agent tirés au hasard (graine écrite) ; période et secteurs devinés par le même modèle."""
    tous = []
    for p in (*VALIDATION, "test"):
        f = chemin_serie(p, AGENT)
        if f.exists():
            tous += [(p, d) for d in lire_pickle(f)["decisions"] if d["dossier"]]
    rng = np.random.default_rng(GRAINE_REID)
    tires = [tous[i] for i in sorted(rng.choice(len(tous), size=min(N_REID, len(tous)), replace=False))]
    noms = {g: n for g, n in PL.NOMS_GICS.items() if g in ETIQUETTE}
    lignes = []
    for p, d in tires:
        date = pd.Timestamp(d["date"])
        prompt = "Anonymised diagnostic (JSON):\n" + json.dumps(d["dossier"], ensure_ascii=False, indent=1)
        ligne = {"periode": p, "date": str(date.date()), "rang": d["k"]}
        try:
            e = appeler(SYSTEME_REID, prompt, "reidentification", {"date_formation": str(date.date())},
                        cache=SORTIE / "cache" / "reidentification.jsonl")
            rep = extraire_json(e["texte"])
            mois_devine = pd.Period(year=int(rep["year"]), month=int(rep["month"]), freq="M")
            vrai = date.to_period("M") - 1       # la formation tombe en début de mois : le dossier décrit le mois d'avant
            ecart = abs((mois_devine - vrai).n)
            secteurs = rep.get("sectors") or {}
            justes = [s for s in ORDRE if str(secteurs.get(s, "")).strip().lower() == noms[GROUPE[s]].lower()]
            ligne.update(mois_vrai=str(vrai), mois_devine=str(mois_devine), ecart_mois=ecart,
                         annee_juste=bool(mois_devine.year == vrai.year), secteurs_justes=len(justes),
                         utilities_juste=bool("S3" in justes), confiance=rep.get("confidence"),
                         indices=str(rep.get("clues", ""))[:300], cle=e["cle"])
        except (RuntimeError, ValueError, KeyError, TypeError) as ex:
            ligne["erreur"] = str(ex)[:200]
        lignes.append(ligne)
        trace(json.dumps(ligne, ensure_ascii=False))
    t = pd.DataFrame(lignes)
    ecrire_csv(t, SORTIE / "reidentification.csv")
    ok = t[t["erreur"].isna()] if "erreur" in t else t
    resume = {"graine": GRAINE_REID, "dossiers": int(len(t)), "reponses_valides": int(len(ok)),
              "annee_juste_%": float(100 * ok["annee_juste"].mean()) if len(ok) else None,
              "a_6_mois_pres_%": float(100 * (ok["ecart_mois"] <= 6).mean()) if len(ok) else None,
              "ecart_moyen_mois": float(ok["ecart_mois"].mean()) if len(ok) else None,
              "secteurs_justes_moyen_sur_11": float(ok["secteurs_justes"].mean()) if len(ok) else None,
              "utilities_juste_%": float(100 * ok["utilities_juste"].mean()) if len(ok) else None,
              "hasard": {"annee_juste_%": 10.0, "secteurs_justes_moyen_sur_11": 1.0, "utilities_juste_%": 100 / 11}}
    ecrire_json(resume, SORTIE / "reidentification.json")
    trace(json.dumps(resume, ensure_ascii=False))


# --- 11. Rapport : journal, tableau, exemples, figure (depuis les séries gardées, aucune simulation) -------------------

LIGNES_RAPPORT = (REF, REGLE_FIXE, AGENT, PLACEBO_PRINCIPAL)
NOMS_EN = {g: n for g, n in PL.NOMS_GICS.items() if g in ETIQUETTE}


def lib(caps: dict) -> str:
    return " ; ".join(f"{ETIQUETTE[int(g)]} ({NOMS_EN[int(g)]}) {100 * v:.0f} %" for g, v in sorted(caps.items())) or ""


def journal_agent() -> pd.DataFrame:
    """Une ligne par formation de l'agent : décision, raison, leçon, effet au premier ordre."""
    out = []
    for p in (*VALIDATION, "test"):
        f = chemin_serie(p, AGENT)
        if not f.exists():
            continue
        g = lire_pickle(f)
        for d in g["decisions"]:
            if d["k"] == 0:
                continue
            e = d.get("effet") or {}
            prec = next(x for x in g["decisions"] if x["k"] == d["k"] - 1)
            rf = regle_fixe(prec["mois_suivant"]["net"])
            out.append({"periode": p, "date": pd.Timestamp(d["date"]).date(), "demande": lib(d["demande"]),
                        "applique": lib(d["applique"]), "repli_code": d.get("repli_code") or "",
                        "motif": d["meta"].get("motif"), "regle_sur_ce_dossier": lib(rf),
                        "pnl_mois_ecoule_bp": d["dossier"]["last_month"]["fund_pnl_bp"] if d["dossier"] else None,
                        "effet_premier_ordre_bp": 1e4 * e["total"] if e else None,
                        "reason": d["meta"].get("reason", ""), "lesson": d["meta"].get("lesson", ""),
                        "erreur": d["meta"].get("erreur", ""), "cle": d["meta"].get("cle", "")})
    return pd.DataFrame(out)


def tableau() -> pd.DataFrame:
    """Lignes du README : validation par bloc et regroupée, test, test après juillet 2025, test par année."""
    rows = []
    v = pd.read_csv(SORTIE / "validation.csv")
    rows.append(v[v["ligne"].isin(LIGNES_RAPPORT)])
    if (SORTIE / "test.csv").exists():
        t = pd.read_csv(SORTIE / "test.csv")
        rows.append(t[t["ligne"].isin(LIGNES_RAPPORT)])
        for l in LIGNES_RAPPORT:
            for a, ir in ir_par_annee("test", l).items():
                rows.append(pd.DataFrame([{"periode": f"test {a}", "ligne": l, "IR_net": ir}]))
    t = pd.concat(rows, ignore_index=True)
    # fourchette des vingt placebos, période par période
    pl = []
    for fichier in ("validation.csv", "test.csv"):
        if (SORTIE / fichier).exists():
            x = pd.read_csv(SORTIE / fichier)
            x = x[x["ligne"].str.startswith("placebo_")]
            for per, gg in x.groupby("periode"):
                pl.append({"periode": per, "ligne": "placebo (20 graines)", "IR_net": gg["IR_net"].median(),
                           "IR_net_min": gg["IR_net"].min(), "IR_net_max": gg["IR_net"].max()})
    return pd.concat([t, pd.DataFrame(pl)], ignore_index=True)


def exemple(periode: str) -> dict | None:
    """Le changement de l'agent au plus grand effet au premier ordre (valeur absolue) sur la période."""
    f = chemin_serie(periode, AGENT)
    if not f.exists():
        return None
    g = lire_pickle(f)
    cand = [d for d in g["decisions"] if d.get("effet")]
    if not cand:
        return None
    d = max(cand, key=lambda x: abs(x["effet"]["total"]))
    dos = d["dossier"]
    touches = sorted(d["applique"])
    return {"periode": periode, "date": str(pd.Timestamp(d["date"]).date()), "applique": lib(d["applique"]),
            "reason": d["meta"].get("reason"), "lesson": d["meta"].get("lesson"),
            "dossier_secteurs_touches": {ETIQUETTE[gg]: {"pnl_mois_ecoule": dos["last_month"]["by_sector"][ETIQUETTE[gg]],
                                                         "exposition": dos["net_exposure_pct"][ETIQUETTE[gg]]}
                                         for gg in touches},
            "pnl_mois_ecoule_bp": dos["last_month"]["fund_pnl_bp"],
            "effet_total_bp": 1e4 * d["effet"]["total"],
            "effet_par_secteur_bp": {f"{ETIQUETTE.get(gg, gg)} ({NOMS_EN.get(gg, 'sans GICS')})": 1e4 * v
                                     for gg, v in sorted(d["effet"]["par_groupe"].items(), key=lambda kv: kv[1])},
            "delta_net_cible_pts": {ETIQUETTE.get(gg, str(gg)): 100 * v for gg, v in d["effet"]["delta_net"].items()},
            "contraintes": d["dossier"]["constraint_costs_last_rebalance"]}


def utilities_2024() -> pd.DataFrame:
    """Chaque formation de 2024 : plafond demandé par l'agent sur S3, exposition nette et P&L du secteur."""
    f = chemin_serie("test", AGENT)
    if not f.exists():
        return pd.DataFrame()
    g = lire_pickle(f)
    ex = g["expositions"]
    out = []
    for d in g["decisions"]:
        date = pd.Timestamp(d["date"])
        if date.year != 2024:
            continue
        e = ex[ex["date"] == date]
        out.append({"formation": date.date(), "plafond_demande_S3": d["demande"].get(UTILITIES, DEFAUT),
                    "plafond_applique_S3": d["applique"].get(UTILITIES, DEFAUT),
                    "S3_net_avant_pct": (d["dossier"] or {}).get("net_exposure_pct", {}).get("S3", {}).get("now"),
                    "S3_net_livre_execute_pct": 100 * float(e["S3"].iloc[0]) if len(e) else None,
                    "S3_pnl_mois_ecoule_bp": (d["dossier"] or {}).get("last_month", {}).get("by_sector", {})
                    .get("S3", {}).get("net_bp"),
                    "S3_pnl_mois_suivant_bp": bp(d["mois_suivant"]["net"].get(UTILITIES, 0.0)),
                    "autres_changements": lib({k: v for k, v in d["demande"].items() if k != UTILITIES}),
                    "reason": d["meta"].get("reason", "")})
    return pd.DataFrame(out)


def figure(t: pd.DataFrame, j: pd.DataFrame, chemin: Path) -> None:
    """Diapositive 16:9 en anglais : IR net (validation qui décide, test en information), décisions de l'agent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
    COUL = {REF: "#2a78d6", REGLE_FIXE: "#1baf7a", AGENT: "#eb6834"}
    NOM = {REF: "f-271-SB, 10% caps", REGLE_FIXE: "Fixed rule", AGENT: "Haiku agent"}
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10})
    fig = plt.figure(figsize=(13.33, 7.5), dpi=200, facecolor=SURF)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.9], height_ratios=[1, 1], left=0.13, right=0.93, top=0.80,
                          bottom=0.10, wspace=0.42, hspace=0.55)
    for i, (per, titre) in enumerate((("2017-2020", "Net IR, validation 2017-2020 (decides)"),
                                      ("test", "Net IR, test 2021-2026 (read once)"))):
        ax = fig.add_subplot(gs[i, 0])
        x = t[t["periode"] == per].set_index("ligne")
        pl = t[(t["periode"] == per) & (t["ligne"] == "placebo (20 graines)")]
        lignes = [REF, REGLE_FIXE, AGENT]
        for k, l in enumerate(lignes):
            if l in x.index:
                v = float(x.loc[l, "IR_net"])
                ax.barh(k, v, color=COUL[l], height=0.6, zorder=3)
                ax.text(v + (0.03 if v >= 0 else -0.03), k, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                        fontsize=9, color=INK2)
        if len(pl):
            lo, me, hi = float(pl["IR_net_min"].iloc[0]), float(pl["IR_net"].iloc[0]), float(pl["IR_net_max"].iloc[0])
            ax.plot([lo, hi], [3, 3], color=MUTED, lw=3, solid_capstyle="round", zorder=3)
            ax.scatter([me], [3], color=INK2, s=30, zorder=4)
            ax.text(hi + 0.03, 3, f"median {me:+.2f}", va="center", ha="left", fontsize=8.5, color=INK2)
        ax.set_yticks(range(4), [NOM[l] for l in lignes] + ["Placebo, 20 seeds\n(range, median)"], fontsize=8.5)
        ax.invert_yaxis()
        ax.axvline(0, color="#bdbcb6", lw=0.8)
        ax.set_title(titre, loc="left", fontsize=10.5, color=INK)
        lim = max(0.5, float(np.nanmax(np.abs(np.r_[x["IR_net"].astype(float).to_numpy(),
                                                       pl[["IR_net_min", "IR_net_max"]].to_numpy().ravel()]))) * 1.35)
        ax.set_xlim(-lim, lim)
    # décisions de l'agent, mois par mois
    ax = fig.add_subplot(gs[0, 1])
    ordre = sorted(ORDRE, key=lambda s: NOMS_EN[GROUPE[s]])
    for p in (*VALIDATION, "test"):
        f = chemin_serie(p, AGENT)
        if not f.exists():
            continue
        for d in lire_pickle(f)["decisions"]:
            for gg, v in d["applique"].items():
                y = ordre.index(ETIQUETTE[int(gg)])
                ax.bar(pd.Timestamp(d["date"]), 0.8, bottom=y - 0.4, width=25,
                       color="#2a78d6" if v == SERRE else "#eb6834", zorder=3)
    ax.set_yticks(range(len(ordre)), [f"{s} {NOMS_EN[GROUPE[s]]}" for s in ordre], fontsize=7.5)
    ax.set_ylim(-0.6, len(ordre) - 0.4)
    ax.invert_yaxis()
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-08-31"), color="#f3f2ee", zorder=0)
    ax.axvline(pd.Timestamp(COUPURE_ENTRAINEMENT), color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(pd.Timestamp(COUPURE_ENTRAINEMENT) - pd.Timedelta(days=30), ordre.index("S7"),
            "Haiku 4.5 training cut-off", fontsize=7.5, color=MUTED, ha="right", va="center")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Agent's caps by month: blue 5%, orange 15% (sector names hidden from the agent)", loc="left",
                 fontsize=10.5, color=INK)
    # effet au premier ordre cumulé
    bx = fig.add_subplot(gs[1, 1])
    for l in (AGENT, REGLE_FIXE, PLACEBO_PRINCIPAL):
        pts = []
        for p in (*VALIDATION, "test"):
            f = chemin_serie(p, l)
            if f.exists():
                pts += [(pd.Timestamp(d["date"]), 1e4 * (d["effet"] or {}).get("total", 0.0))
                        for d in lire_pickle(f)["decisions"] if d.get("effet")]
        if pts:
            s = pd.Series(dict(pts)).sort_index().cumsum()
            nom = {PLACEBO_PRINCIPAL: "Placebo (seed 0)"}.get(l, NOM.get(l, l))
            bx.step(s.index, s.to_numpy(), where="post", lw=1.8, color=COUL.get(l, MUTED), label=nom)
            bx.text(s.index[-1] + pd.Timedelta(days=40), s.iloc[-1], f"{nom} {s.iloc[-1]:+.0f}", fontsize=8,
                    color=INK2, va="center", ha="left")
    bx.axhline(0, color="#bdbcb6", lw=0.8)
    bx.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-08-31"), color="#f3f2ee", zorder=0)
    bx.xaxis.set_major_locator(mdates.YearLocator())
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    bx.set_ylabel("bp of NAV, cumulative", fontsize=8.5, color=INK2)
    bx.set_title("Cumulative first-order P&L of the cap changes (capped target minus 10% target, held a month)",
                 loc="left", fontsize=10.5, color=INK)
    bx.legend(frameon=False, fontsize=8.5, loc="lower left")
    for a in fig.axes:
        a.set_facecolor(SURF) if a is not ax and a is not bx else None
        a.tick_params(length=0, colors=INK2, labelsize=8.5)
        a.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.spines["bottom"].set_color(GRID)
    fig.text(0.03, 0.955, "Closing the loop: an agent that reads last month's diagnosis and resets sector caps",
             fontsize=16, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.03, 0.91, "Each month Claude Haiku 4.5 reads a structured-blind diagnosis of its own book (sector P&L, "
             "losing pockets, constraint costs, exposures, its own past changes and one-line lessons) and may move up "
             "to 3 sector caps\nto 5% or 15% for one month. Code re-solves the book. Adoption rule, committed before "
             "any call: beat f-271-SB and the fixed rule by 0.10 of net IR on 2017-2020.", fontsize=9.5, color=INK2,
             ha="left", va="top")
    fig.text(0.03, 0.02, "Shaded: test period. Validation blocks 2017-18 and 2019-20 simulated separately and chained. "
             "Placebo: same number of changes and same caps as the agent each month, on random sectors.",
             fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(chemin, facecolor=SURF)
    plt.close(fig)


def rapport() -> None:
    j = journal_agent()
    ecrire_csv(j, SORTIE / "journal_agent.csv")
    t = tableau()
    ecrire_csv(t, SORTIE / "tableau.csv")
    ex = {p: exemple(p) for p in (*VALIDATION, "test")}
    ecrire_json({"exemples": ex, "accord_regle_validation": accord_regle(VALIDATION),
                 "accord_regle_test": accord_regle(("test",)) if chemin_serie("test", AGENT).exists() else None,
                 "accord_regle_apres_2025-07": accord_regle(("test",), "2025-08-01")
                 if chemin_serie("test", AGENT).exists() else None},
                SORTIE / "exemples.json")
    u = utilities_2024()
    if len(u):
        ecrire_csv(u, SORTIE / "utilities_2024.csv")
    figure(t, j, SORTIE / "boucle_fermee.png")
    cache = lire_jsonl(CACHE_LLM)
    ecrire_json({"appels": len(cache), "echecs": len(lire_jsonl(ECHECS_LLM)),
                 "usd_equivalent_api": round(sum(d.get("cout_usd") or 0 for d in cache.values()), 4),
                 "modeles_servis": sorted({m for d in cache.values() for m in d.get("modeles_servis") or []})},
                SORTIE / "appels.json")
    trace(t[["periode", "ligne", "IR_net"]].round(3).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test", "reidentifier", "rapport"])
    a.add_argument("--ouvriers", type=int, default=4)
    x = a.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    {"controles": controles, "valider": lambda: valider(x.ouvriers), "test": lambda: test(x.ouvriers),
     "reidentifier": reidentifier, "rapport": rapport}[x.etape]()
