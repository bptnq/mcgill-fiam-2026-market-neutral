"""Client minimal du serveur MCP de Carbon Arc (https://mcp.carbonarc.ai), pour `framework_to_insight` seulement.

Pourquoi : le MCP se paie en jetons MCP (pot partagé des finalistes), pas en jetons de plateforme. Le prix suit le devis de
plateforme (plancher 4,99 plus environ 0,0009 par ligne brute) : on estime donc chaque appel avec
`ClientCarbonArc.devis` (gratuit) avant de le lancer.

Garde-fous :
- le jeton vient de CARBONARC_TOKEN, jamais écrit ni affiché ;
- seuls les outils de la liste blanche s'appellent (jamais `text_to_insight`, jamais de mode Research) ;
- un appel sans devis, ou dont le devis dépasse `plafond_appel`, est refusé ;
- chaque appel est inscrit dans un registre (JSON par ligne) AVANT son envoi, avec son devis estimé.
"""
from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from .carbon_arc import DOSSIER, VAR_JETON, ErreurCarbonArc

URL_MCP = "https://mcp.carbonarc.ai"
VERSION_PROTOCOLE = "2025-06-18"
OUTILS_AUTORISES = {"framework_to_insight", "get_filter_options", "search_entities", "get_entities_from_insight"}
PLAFOND_APPEL = 100.0
REGISTRE = DOSSIER / "CA0056" / "mcp" / "registre.jsonl"

Transport = Callable[[dict, dict], tuple[str, dict]]


def _transport_http(corps: dict, entetes: dict) -> tuple[str, dict]:
    req = urllib.request.Request(URL_MCP, data=json.dumps(corps).encode(), headers=entetes, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read().decode(), dict(r.headers)
    except urllib.error.HTTPError as e:
        raise ErreurCarbonArc(f"MCP -> HTTP {e.code}") from e


def lire_sse(texte: str) -> dict:
    """Premier message JSON-RPC d'un flux SSE (`data: {...}`) ou d'une réponse JSON simple."""
    texte = texte.strip()
    if texte.startswith("{"):
        return json.loads(texte)
    donnees = [ligne[5:].strip() for ligne in texte.splitlines() if ligne.startswith("data:")]
    if not donnees:
        raise ErreurCarbonArc("réponse MCP sans données")
    return json.loads("".join(donnees) if len(donnees) == 1 else donnees[0])


def tableau_markdown(texte: str) -> pd.DataFrame:
    """Premier tableau markdown d'une réponse, en DataFrame (valeurs en texte, à convertir ensuite)."""
    lignes = [ligne.strip() for ligne in texte.splitlines() if ligne.strip().startswith("|")]
    if len(lignes) < 3:
        return pd.DataFrame()
    def cellules(ligne: str) -> list[str]:
        return [c.strip() for c in ligne.strip("|").split("|")]
    entete = cellules(lignes[0])
    corps = [cellules(ligne) for ligne in lignes[2:]]
    corps = [c for c in corps if len(c) == len(entete)]
    return pd.DataFrame(corps, columns=entete)


class ClientMCP:
    def __init__(self, jeton: str | None = None, transport: Transport | None = None, registre: Path | None = None):
        self._jeton = jeton or os.environ.get(VAR_JETON)
        if not self._jeton:
            raise ErreurCarbonArc(f"Jeton absent : exporte {VAR_JETON} dans l'environnement.")
        self._transport = transport or _transport_http
        self.registre = Path(registre) if registre else REGISTRE
        self._session: str | None = None
        self._id = 0

    def _envoyer(self, methode: str, params: dict | None = None, notification: bool = False) -> dict:
        corps = {"jsonrpc": "2.0", "method": methode}
        if params is not None:
            corps["params"] = params
        if not notification:
            self._id += 1
            corps["id"] = self._id
        entetes = {"Authorization": f"Bearer {self._jeton}", "Accept": "application/json, text/event-stream",
                   "Content-Type": "application/json", "MCP-Protocol-Version": VERSION_PROTOCOLE}
        if self._session:
            entetes["Mcp-Session-Id"] = self._session
        texte, ent = self._transport(corps, entetes)
        if not self._session:
            self._session = next((v for k, v in ent.items() if k.lower() == "mcp-session-id"), None)
        return {} if notification or not texte.strip() else lire_sse(texte)

    def ouvrir(self) -> None:
        self._envoyer("initialize", {"protocolVersion": VERSION_PROTOCOLE, "capabilities": {},
                                     "clientInfo": {"name": "kit-finale-mcgill", "version": "0.1"}})
        self._envoyer("notifications/initialized", notification=True)

    def appeler(self, outil: str, arguments: dict) -> str:
        """Appelle un outil de la liste blanche et rend le texte de la réponse."""
        if outil not in OUTILS_AUTORISES:
            raise ErreurCarbonArc(f"outil MCP non autorisé : {outil}")
        rep = self._envoyer("tools/call", {"name": outil, "arguments": arguments})
        if "error" in rep:
            raise ErreurCarbonArc(f"MCP {outil} : {rep['error']}")
        res = rep.get("result", {})
        texte = "\n".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            raise ErreurCarbonArc(f"MCP {outil} a refusé l'appel : {texte[:300]}")
        return texte

    def framework(self, question: str, tickers: list[dict], insight_id: int, debut: str, fin: str,
                  resolution: str, devis: float | None, plafond_appel: float = PLAFOND_APPEL,
                  etiquette: str = "", agregat: str | None = "sum", location: str = "us",
                  filtres_sup: dict | None = None) -> str:
        """`framework_to_insight` sur des tickers, avec devis obligatoire, plafond par appel et registre écrit d'abord."""
        if devis is None or devis <= 0:
            raise ErreurCarbonArc("devis absent : estimer avec ClientCarbonArc.devis avant tout appel MCP")
        if devis > plafond_appel:
            raise ErreurCarbonArc(f"devis {devis:.2f} > plafond par appel {plafond_appel}: découper")
        self.registre.parent.mkdir(parents=True, exist_ok=True)
        ligne = {"quand": datetime.now(timezone.utc).isoformat(timespec="seconds"), "etiquette": etiquette,
                 "tickers": [t.get("nom", t["carc_id"]) for t in tickers], "n_tickers": len(tickers), "debut": debut,
                 "fin": fin, "resolution": resolution, "devis_estime": round(float(devis), 2), "insight_id": insight_id}
        with open(self.registre, "a") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        args = {"question": question or "Dépenses par carte par ticker", "insight": {"insight_id": insight_id},
                "entities": [{"carc_id": int(t["carc_id"]), "representation": "ticker"} for t in tickers],
                "filters": {"location_resolution": location, "date_resolution": resolution,
                            "filters": {"start_date": debut, "end_date": fin, **(filtres_sup or {})}}}
        if agregat:
            args["aggregate"] = agregat
        return self.appeler("framework_to_insight", args)


def cumul_estime(registre: Path | None = None) -> float:
    """Somme des devis estimés inscrits au registre."""
    chemin = Path(registre) if registre else REGISTRE
    if not chemin.exists():
        return 0.0
    return sum(json.loads(l)["devis_estime"] for l in io.open(chemin) if l.strip())
