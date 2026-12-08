"""Socle commun du desk agentique (Constraint Reviewer, Explainer) : rejeu du gel, appel au modèle, cache, contrôles.

Rien dans la chaîne du book n'appelle ce module ; il ne sert qu'à kit.agent_contraintes et kit.agent_explainer.

- `rejouer_gel` rejoue f-271-SB tel que gelé sur main et relève, à chaque formation, ce que la cible a reçu (contexte,
  livre courant, VL) et ce qu'elle a rendu. La fonction de equipe (contraintes_finale.cibles_plafonnees) est
  enveloppée en mémoire le temps du rejeu, puis remise : la VL rejouée doit être celle de sorties/rendu_f271, au bit
  près, sinon arrêt.
- `appeler` envoie une requête au modèle et garde la réponse dans un cache JSONL indexé par l'empreinte SHA-256 de la
  requête (modèle, effort, consignes, message, schéma) : un second passage relit le cache et ne paie rien (section
  5.3, point 6). Route par défaut : la CLI `claude -p` sur l'abonnement, en mode sans personnalisation, sans outil,
  depuis un dossier vide hors de tout dépôt (le crédit de la clé API est épuisé depuis le 28/10 au matin). La route
  « api » (clé ~/.config/brain/anthropic.key, jamais écrite nulle part) reste disponible. Pas de température :
  Claude Sonnet 5.5 refuse toute valeur autre que celle par défaut ; c'est le cache qui rend le rejeu identique.
- `chiffres_non_verifies` relève les nombres d'un texte du modèle qu'on ne retrouve pas dans son dossier.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

MODELE = "claude-sonnet-5-5"
EFFORT = "medium"
# Section 8.2.3. Sortie : champ created_at de l'API des modèles (GET /v1/models/claude-sonnet-5-5, lu le 28/10/2026).
# Coupures : page « Models overview » de la doc Anthropic (platform.claude.com/docs/en/about-claude/models/overview,
# lue le 28/10/2026) : « Reliable knowledge cutoff : Jun 2026 », « Training data cutoff : Jun 2026 ». Le modèle a donc
# pu lire le test jusqu'en juin 2026 ; seules les formations de juillet et août 2026 sont après sa coupure.
SORTIE_MODELE = "2026-09-28"
COUPURE_ENTRAINEMENT = "2026-06"
COUPURE_CONNAISSANCE = "2026-06"
_API_EPUISEE = {"oui": False}      # crédit API constaté épuisé pendant ce processus : on ne la redemande plus
# La CLI tourne depuis un dossier vide hors de tout dépôt (ni le dépôt mcgill, ni ~/Nextcloud/brain) : aucun CLAUDE.md,
# aucun hook de projet. Surcharge par AGENT_DESK_NEUTRE.
NEUTRE = Path(os.environ.get("AGENT_DESK_NEUTRE", Path(tempfile.gettempdir()) / "agent_desk_neutre"))
PARALLELES = 4                     # appels simultanés au plus : la limite de l'abonnement est partagée
_VERROU = threading.Lock()
CLE_API = Path(os.path.expanduser(os.environ.get("AGENT_DESK_CLE", "~/.config/brain/anthropic.key")))
API = "https://api.anthropic.com/v1/messages"
# Dollars par million de jetons (entrée, sortie, écriture en cache, lecture du cache), tarifs publiés en octobre 2026.
PRIX = {"claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.20), "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}


class CreditEpuise(Exception):
    """L'API refuse faute de crédit, ou la clé manque : on passe par la CLI."""


class BudgetDepasse(Exception):
    """Le prochain appel dépasserait le budget en dollars fixé pour cet agent."""


# --- 1. Rejeu du gel avec relevé des formations ----------------------------------------------------------------------

def rejouer_gel(periode: str, lignes: list | None = None) -> tuple[dict, dict, list[dict]]:
    """Rejoue f-271-SB sur la période et relève chaque appel de la cible plafonnée ; contrôle la VL du gel."""
    from . import contraintes_finale as CF
    from . import pipeline_modeles as PM

    origine = CF.cibles_plafonnees
    releves: list[dict] = []

    def releveur(ctx, w_actuel, nav, pp, m=C.MANDAT, L=np.inf, b_vise=0.0, **autres):
        avant = np.array(w_actuel, dtype=np.float64, copy=True)
        w, info = origine(ctx, w_actuel, nav, pp, m, L=L, b_vise=b_vise, **autres)
        if any(v is not None for v in autres.values()):
            raise AssertionError(f"cible appelée avec {sorted(autres)} : ce n'est plus le gel f-271-SB")
        releves.append({"ctx": ctx, "w_actuel": avant, "nav": float(nav), "pp": pp, "m": m, "L": float(L),
                        "b_vise": float(b_vise), "cible": np.array(w, copy=True), "info": dict(info)})
        return w, info

    CF.cibles_plafonnees = releveur
    try:
        res, obj, livre = PM.simuler("f-271", periode, lignes=lignes)
    finally:
        CF.cibles_plafonnees = origine
    verifier_vl(res, periode)
    return res, livre, releves


def verifier_vl(res: dict, periode: str) -> None:
    """La VL rejouée doit être celle du gel publié (sorties/rendu_f271/serie_<période>.csv), au bit près."""
    ref = pd.read_csv(C.SORTIES / "rendu_f271" / f"serie_{periode}.csv", index_col=0, parse_dates=True)
    nav = res["jour"]["nav"]
    if len(nav) != len(ref) or not np.array_equal(nav.to_numpy(), ref["nav"].to_numpy()):
        raise AssertionError(f"{periode} : la VL rejouée diffère du gel (sorties/rendu_f271) ; le book a changé")


def cibles_origine():
    """La fonction de cible de equipe, telle que la chaîne l'appelle."""
    from . import contraintes_finale as CF
    return CF.cibles_plafonnees


# --- 2. Appel au modèle, cache et budget ----------------------------------------------------------------------------

def empreinte(requete: dict) -> str:
    """SHA-256 de la requête canonique (clés triées) : la clé du cache."""
    return hashlib.sha256(json.dumps(requete, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def lire_cache(chemin: Path) -> dict[str, dict]:
    """Réponses gardées, par empreinte ; une ligne illisible est ignorée."""
    out = {}
    if Path(chemin).exists():
        for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(ligne)
            except ValueError:
                continue
            out[d["cle"]] = d
    return out


def depense(chemin: Path) -> float:
    """Dollars déjà dépensés par les réponses du cache (équivalent API pour la CLI)."""
    return float(sum(d.get("cout_usd") or 0.0 for d in lire_cache(chemin).values()))


def cout_usage(modele: str, usage: dict) -> float:
    p_in, p_out, p_ecr, p_lu = PRIX.get(modele, PRIX[MODELE])
    u = usage or {}
    return round(((u.get("input_tokens") or 0) * p_in + (u.get("output_tokens") or 0) * p_out
                  + (u.get("cache_creation_input_tokens") or 0) * p_ecr
                  + (u.get("cache_read_input_tokens") or 0) * p_lu) / 1e6, 6)


def appel_api(requete: dict, delai: float = 180.0) -> tuple[dict, dict]:
    """POST /v1/messages, sortie structurée par le schéma ; rend (réponse JSON du modèle, méta). Lève CreditEpuise."""
    try:
        cle = CLE_API.read_text(encoding="utf-8").strip()
    except OSError:
        raise CreditEpuise("clé absente") from None
    corps = {"model": requete["modele"], "max_tokens": 16000, "system": requete["consignes"],
             "messages": [{"role": "user", "content": requete["message"]}],
             "output_config": {"effort": requete["effort"],
                               "format": {"type": "json_schema", "schema": requete["schema"]}}}
    req = urllib.request.Request(API, data=json.dumps(corps).encode("utf-8"), method="POST",
                                 headers={"x-api-key": cle, "anthropic-version": "2023-06-01",
                                          "content-type": "application/json"})
    del cle
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=delai) as r:
            rep = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        texte = e.read().decode("utf-8", "replace")[:400]
        if e.code == 402 or "credit balance" in texte.lower() or "billing" in texte.lower():
            raise CreditEpuise(f"HTTP {e.code}") from None
        raise RuntimeError(f"API HTTP {e.code} : {texte}") from None
    if rep.get("stop_reason") not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"API : arrêt {rep.get('stop_reason')}")
    texte = "".join(b.get("text", "") for b in rep.get("content") or [] if b.get("type") == "text")
    usage = rep.get("usage") or {}
    meta = {"route": "api", "id_requete": rep.get("id"), "modele_servi": rep.get("model"), "usage": usage,
            "cout_usd": cout_usage(requete["modele"], usage), "duree_s": round(time.time() - t0, 2)}
    return json.loads(texte), meta


def environnement_neutre() -> dict:
    """Variables minimales : aucun identifiant de session Claude ; NILA_SANS_VEILLE=1 (aucun bail de veille pris)."""
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "PATH", "TMPDIR", "SHELL") if k in os.environ}
    env["LANG"] = "en_US.UTF-8"           # la CLI répond dans la langue du système : les comptes rendus sont en anglais
    env["NILA_SANS_VEILLE"] = "1"
    env["MAX_THINKING_TOKENS"] = "0"
    return env


def appel_cli(requete: dict, dossier_neutre: Path, delai: float = 300.0) -> tuple[dict, dict]:
    """Même requête par `claude -p` sans personnalisation ni outil ; rend (réponse JSON, méta)."""
    Path(dossier_neutre).mkdir(parents=True, exist_ok=True)
    binaire = os.environ.get("AGENT_DESK_CLAUDE") or "claude"
    cmd = [binaire, "-p", "--safe-mode", "--model", requete["modele"], "--system-prompt", requete["consignes"],
           "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
           "--effort", requete["effort"], "--json-schema", json.dumps(requete["schema"]), "--max-budget-usd", "0.25"]
    t0 = time.time()
    p = subprocess.run(cmd, input=requete["message"], capture_output=True, text=True, cwd=str(dossier_neutre),
                       env=environnement_neutre(), timeout=delai)
    if p.returncode != 0:
        raise RuntimeError(f"CLI code {p.returncode} : {(p.stderr or p.stdout)[-300:]}")
    sortie = json.loads(p.stdout)
    if sortie.get("is_error") or not isinstance(sortie.get("structured_output"), dict):
        raise RuntimeError(f"CLI sans sortie structurée : {str(sortie.get('result'))[:300]}")
    usage = sortie.get("usage") or {}
    meta = {"route": "cli", "id_requete": sortie.get("session_id"),
            "modele_servi": ",".join(sorted((sortie.get("modelUsage") or {}).keys())), "usage": usage,
            "cout_usd": float(sortie.get("total_cost_usd") or cout_usage(requete["modele"], usage)),
            "duree_s": round(time.time() - t0, 2)}
    return sortie["structured_output"], meta


def appeler(consignes: str, message: str, schema: dict, cache: Path, budget_usd: float, meta: dict | None = None,
            modele: str = MODELE, effort: str = EFFORT, route: str = "cli") -> dict:
    """Réponse du modèle à la requête, lue dans le cache si elle y est ; sinon appel (API, puis CLI) et ajout au cache.

    Rend l'entrée du cache : {"cle", "reponse", "route", "cout_usd", "date_appel", ..., "depuis_cache"}.
    """
    requete = {"modele": modele, "effort": effort, "consignes": consignes, "message": message, "schema": schema}
    cle = empreinte(requete)
    cache = Path(cache)
    gardees = lire_cache(cache)
    if cle in gardees:
        return {**gardees[cle], "depuis_cache": True}
    if depense(cache) + 0.25 > budget_usd:
        raise BudgetDepasse(f"{depense(cache):.2f} $ déjà dépensés sur {budget_usd:.2f} $")
    essais = ["api", "cli"] if route == "auto" else [route]
    derniere = "api : crédit épuisé (constaté plus tôt dans ce processus)" if _API_EPUISEE["oui"] else None
    if route == "auto" and _API_EPUISEE["oui"]:
        essais = ["cli"]
    for r in essais:
        try:
            if r == "api":
                reponse, m = appel_api(requete)
            else:
                reponse, m = appel_cli(requete, NEUTRE)
            break
        except CreditEpuise as e:
            derniere = f"api : {e}"
            _API_EPUISEE["oui"] = True
            continue
    else:
        raise RuntimeError(f"aucune route n'a répondu ({derniere})")
    entree = {"cle": cle, "date_appel": datetime.now().astimezone().isoformat(timespec="seconds"),
              "modele": modele, "effort": effort, **(meta or {}), **m, "api_refusee": derniere,
              "requete": requete, "reponse": reponse}
    with _VERROU:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("a", encoding="utf-8") as h:
            h.write(json.dumps(entree, ensure_ascii=False) + "\n")
    return {**entree, "depuis_cache": False}


def appeler_lot(taches: list[dict], paralleles: int = PARALLELES) -> list[dict]:
    """appeler() sur chaque tâche {consignes, message, schema, cache, budget_usd, meta}, PARALLELES à la fois.

    Un appel qui échoue rend {"erreur": ...} à sa place : pas de réponse, rien ne change, on continue.
    """
    def une(t):
        try:
            return appeler(t["consignes"], t["message"], t["schema"], t["cache"], t["budget_usd"], t.get("meta"))
        except Exception as e:                       # noqa: BLE001 — journalisé, jamais bloquant
            return {"erreur": f"{type(e).__name__}: {str(e)[:300]}", **(t.get("meta") or {})}
    with ThreadPoolExecutor(max_workers=max(1, min(paralleles, PARALLELES))) as ex:
        return list(ex.map(une, taches))


# --- 3. Contrôles du texte rendu ------------------------------------------------------------------------------------

NOMBRE = re.compile(r"(?<![A-Za-z0-9])[-+−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)")


def lire_nombre(brut: str) -> tuple[float, int]:
    """(valeur, décimales affichées) ; « 1,084 » est un séparateur de milliers (textes en anglais), « 0,04 » une virgule."""
    s = brut.replace("−", "-")
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    s = s.replace(",", ".")
    return float(s), (len(s.split(".")[1]) if "." in s else 0)


def valeurs(objet) -> list[float]:
    """Tous les nombres d'un dossier (récursif), y compris ceux écrits dans des chaînes."""
    out: list[float] = []
    if isinstance(objet, dict):
        for k, v in objet.items():
            out += valeurs(k) + valeurs(v)          # un nombre écrit dans un nom de champ compte aussi
    elif isinstance(objet, (list, tuple)):
        for v in objet:
            out += valeurs(v)
    elif isinstance(objet, bool) or objet is None:
        pass
    elif isinstance(objet, (int, float, np.floating, np.integer)):
        if np.isfinite(objet):
            out.append(float(objet))
    elif isinstance(objet, str):
        out += [lire_nombre(x)[0] for x in NOMBRE.findall(objet)]
    return out


def chiffres_non_verifies(texte: str, dossier, petits: int = 12) -> list[str]:
    """Nombres du texte absents du dossier, à l'arrondi affiché près (et ×12 pour un coût annualisé).

    Les petits entiers (≤ `petits`, des comptes ou des rangs) et les années passent.
    """
    connus = np.abs(np.array(valeurs(dossier) or [np.nan]))
    connus = np.concatenate([connus, 12 * connus, connus / 12])
    rates = []
    for brut in NOMBRE.findall(texte):
        x, dec = lire_nombre(brut)
        x = abs(x)
        if dec == 0 and (x <= petits or 1990 <= x <= 2030):
            continue
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if not np.any(np.abs(connus - x) <= tol):
            rates.append(brut)
    return rates


def phrases(texte: str) -> int:
    """Nombre de phrases (fin par . ! ou ? suivie d'un blanc ou de la fin)."""
    return len([p for p in re.split(r"(?<=[.!?])\s+", texte.strip()) if p])
