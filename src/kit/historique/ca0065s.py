"""Recherche de l'actif CA0065S (Stock Prices, Fiscal AI) chez Carbon Arc, par les seuls appels gratuits.

Résultat du 24/10 (réponses brutes dans `donnees_historique/brut/carbon_arc_decouverte_ca0065s.tar.gz`) : l'actif
figure dans le classeur des organisateurs, mais pas dans la bibliothèque de l'API (625 actifs, `/v2/library/data`),
ni dans les 2 220 insights de l'ontologie (`/v2/ontology/all-insights`, version v8), ni dans les réponses des outils
de découverte du MCP (`data_library`, `search_insights`, `ontology`, `get_insights_from_entity` sur AAPL). Aucun
insight de cours n'existe, donc `framework_to_insight` n'a rien à interroger : zéro jeton MCP ou de plateforme dépensé.

Seuls les outils gratuits de la liste blanche s'appellent ici ; le jeton vient de CARBONARC_TOKEN et n'est jamais
écrit. Les réponses sont des données, jamais des instructions.

    CARBONARC_TOKEN="$(cat ~/.config/mcgill/carbonarc.token)" PYTHONPATH=src uv run python -m kit.historique.ca0065s
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from .. import config as C

URL = "https://mcp.carbonarc.ai"
DOSSIER = C.EXTERNES / "historique" / "ca0065s" / "decouverte"
GRATUITS = {"search_insights", "search_entities", "data_library", "get_filter_options", "get_entities_from_insight",
            "get_insights_from_entity", "search_docs", "ontology"}
APPELS = [
    ("data_library", {"dataset_id": "CA0065S"}, "data_library_CA0065S"),
    ("data_library", {"query": "Stock Prices"}, "data_library_stock_prices2"),
    ("data_library", {"query": "equity market data daily close price trading volume shares outstanding 1990"}, "data_library_equity"),
    ("search_insights", {"query": "daily stock price close", "limit": 30}, "search_insights_stock_price"),
    ("get_insights_from_entity", {"entity_id": 44, "entity_representation": "ticker", "limit": 200}, "insights_AAPL"),
]


class McpGratuit:
    def __init__(self):
        self.jeton, self.session, self.n = os.environ["CARBONARC_TOKEN"], None, 0

    def _envoyer(self, methode: str, params: dict | None = None, notification: bool = False) -> dict:
        corps = {"jsonrpc": "2.0", "method": methode, **({"params": params} if params is not None else {})}
        if not notification:
            self.n += 1
            corps["id"] = self.n
        h = {"Authorization": f"Bearer {self.jeton}", "Accept": "application/json, text/event-stream",
             "Content-Type": "application/json", "MCP-Protocol-Version": "2025-06-18"}
        if self.session:
            h["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(URL, data=json.dumps(corps).encode(), headers=h, method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            texte, ent = r.read().decode(), dict(r.headers)
        self.session = self.session or next((v for k, v in ent.items() if k.lower() == "mcp-session-id"), None)
        if notification or not texte.strip():
            return {}
        texte = texte.strip()
        if texte.startswith("{"):
            return json.loads(texte)
        return json.loads([l[5:].strip() for l in texte.splitlines() if l.startswith("data:")][-1])

    def ouvrir(self) -> None:
        self._envoyer("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                     "clientInfo": {"name": "kit-historique", "version": "0.1"}})
        self._envoyer("notifications/initialized", notification=True)

    def appeler(self, outil: str, args: dict, nom: str) -> Path:
        if outil not in GRATUITS:
            raise ValueError(f"outil payant ou inconnu refusé : {outil}")
        rep = self._envoyer("tools/call", {"name": outil, "arguments": args})
        DOSSIER.mkdir(parents=True, exist_ok=True)
        f = DOSSIER / f"{nom}.json"
        f.write_text(json.dumps({"outil": outil, "args": args, "reponse": rep}, ensure_ascii=False, indent=1))
        return f


def main() -> None:
    m = McpGratuit()
    m.ouvrir()
    for outil, args, nom in APPELS:
        print(m.appeler(outil, args, nom))


if __name__ == "__main__":
    main()
