"""Tri systématique du catalogue Carbon Arc (625 jeux), par appels gratuits seulement.

Étapes, dans l'ordre :
1. historique : début lu dans `library_documentation.json`, gardé si 2020 ou avant ;
2. fiche du jeu (`/v2/library/data/{id}`, gratuite) : délai documenté (`Lag`) et accès (`blocked`) ;
3. insights du jeu (`/v2/ontology/all-insights`, gratuit) : un insight par sujet (topic), non bloqué ;
4. carte des entités de cet insight en représentation `ticker` (`/v2/ontology/entities`, gratuite), rapprochée du
   panel officiel par le ticker : nombre de PERMNO couverts, dont ceux qui ont valu plus de 2 Md$.

Chaque réponse brute est gardée sous `donnees_carbon_arc/tri/` (versionné, dépôt privé) et n'est jamais redemandée.
Aucun jeton MCP ni de plateforme n'est dépensé ici.

    CARBONARC_TOKEN=... PYTHONPATH=src uv run python -m kit.carbon_arc_tri
"""
from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path

import pandas as pd

from . import config as C

DOSSIER = C.KIT / "donnees_carbon_arc" / "tri"
CATALOGUE = C.EXTERNES / "carbon_arc" / "catalogue" / "library_documentation.json"
ANNEE_MAX = 2020
SEUIL_TITRES = 200
ME_GRANDE = 2000.0          # millions de dollars


def debut_historique(texte: str) -> int | None:
    """Plus petite année citée dans le champ d'historique du catalogue (None si aucune)."""
    annees = [int(a + b) for a, b in re.findall(r"\b(19|20)(\d\d)\b", texte or "")]
    if not annees:
        annees = [int(a + b) for a, b in re.findall(r"(19|20)(\d\d)", texte or "")]
    return min(annees) if annees else None


def catalogue() -> pd.DataFrame:
    """Les 625 entrées du catalogue, avec l'année de début d'historique."""
    d = pd.DataFrame(json.load(open(CATALOGUE)))
    d["debut"] = d["history"].map(debut_historique)
    d["id_principal"] = d["dataset_id"].str.split(",").str[0].str.strip()
    return d


def _lire_ou_appeler(chemin: Path, appel) -> object:
    """Réponse gardée sur disque, ou appel gratuit puis écriture (gzip) avant toute lecture."""
    if chemin.exists():
        with gzip.open(chemin, "rt", encoding="utf-8") as f:
            return json.load(f)
    rep = appel()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False)
    tmp.replace(chemin)
    time.sleep(1.0)
    return rep


def fiche(client, actif: str) -> dict:
    return _lire_ou_appeler(DOSSIER / "fiches" / f"{actif}.json.gz", lambda: client.fiche(actif))


def tous_insights(client) -> list[dict]:
    rep = _lire_ou_appeler(DOSSIER / "all_insights.json.gz", lambda: client.lire("/v2/ontology/all-insights"))
    return rep["items"]


def carte(client, insight_id: int) -> list[dict]:
    """Carte des entités `ticker` d'un insight (toutes les pages)."""
    def appel():
        try:
            return client.entites(int(insight_id), "ticker", taille=500)
        except Exception as e:       # un insight sans entité ticker répond par une erreur : on la garde comme réponse
            if "429" in str(e):      # sauf la limite de débit, qui ne dit rien de la carte
                raise
            return {"erreur": str(e)}
    rep = _lire_ou_appeler(DOSSIER / "cartes" / f"{int(insight_id)}_ticker.json.gz", appel)
    return rep if isinstance(rep, list) else []


def tickers_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Tickers du panel depuis 2015 : (ticker, permno, me_max sous ce ticker, gics)."""
    p = panel[panel["eom"] >= "2015-01-01"].dropna(subset=["ticker"])
    g = p.groupby(["ticker", "permno"]).agg(me_max=("me", "max"), debut=("eom", "min"), fin=("eom", "max"),
                                            gics=("gics", "last")).reset_index()
    return g


def couverture(labels: list[str], tp: pd.DataFrame) -> dict:
    """PERMNO du panel dont un ticker figure dans la carte ; ceux de plus de 2 Md$ ; radiées avant 2021."""
    lab = {str(x).strip().upper() for x in labels if x and " " not in str(x) and "/" not in str(x)}
    m = tp[tp["ticker"].str.upper().isin(lab)]
    tous = set(m["permno"])
    grands = set(m.loc[m["me_max"] >= ME_GRANDE, "permno"])
    return {"tickers_carte": len(labels), "tickers_us": len(lab), "permno": len(tous), "permno_2md": len(grands)}


def premier_insight_par_topic(insights: list[dict], ids: set[str]) -> pd.DataFrame:
    """Un insight non bloqué par (jeu, sujet) : le premier « Core Panel » s'il existe, sinon le premier."""
    d = pd.DataFrame(insights)
    d["id_principal"] = d["dataset_id"].str.split(",").str[0].str.strip()
    d = d[d["id_principal"].isin(ids)].copy()
    d["core"] = d["topic_label"].str.contains("Core", case=False).astype(int)
    d = d.sort_values(["id_principal", "topic_id", "blocked", "core", "insight_id"], ascending=[True, True, True, False, True])
    return d


def trier(client, panel: pd.DataFrame) -> pd.DataFrame:
    """Le tableau du tri, une ligne par jeu du catalogue."""
    cat = catalogue()
    tp = tickers_panel(panel)
    insights = tous_insights(client)
    anciens = cat[cat["debut"].fillna(9999) <= ANNEE_MAX]
    inconnus = cat[cat["debut"].isna()]
    a_voir = pd.concat([anciens, inconnus])
    ins = premier_insight_par_topic(insights, set(a_voir["id_principal"]))
    lignes = []
    for _, j in cat.iterrows():
        l = {"jeu": j["dataset_id"], "titre": j["title"], "categorie": j["category"], "historique": j["history"],
             "debut": j["debut"], "frequence": j["frequency"]}
        if j["id_principal"] not in set(a_voir["id_principal"]):
            l["etape"] = "1 historique"
            lignes.append(l)
            continue
        f = fiche(client, j["id_principal"])
        data = f.get("data", {}) if isinstance(f, dict) else {}
        l["delai"] = data.get("Lag")
        l["bloque_fiche"] = f.get("blocked") if isinstance(f, dict) else None
        sous = ins[ins["id_principal"] == j["id_principal"]]
        l["insights"] = len(sous)
        l["insights_bloques"] = int(sous["blocked"].sum()) if len(sous) else 0
        meilleur = {"permno": 0, "permno_2md": 0, "tickers_carte": 0, "tickers_us": 0}
        detail = []
        for topic, g in sous.groupby("topic_id"):
            libres = g[~g["blocked"]]
            if libres.empty:
                continue
            i0 = libres.iloc[0]
            cv = couverture([e.get("label") for e in carte(client, i0["insight_id"])], tp)
            detail.append({"topic": i0["topic_label"], "insight_id": int(i0["insight_id"]), **cv})
            if cv["permno_2md"] > meilleur["permno_2md"]:
                meilleur = {**cv, "insight_id": int(i0["insight_id"]), "topic": i0["topic_label"]}
        l.update({f"max_{k}": v for k, v in meilleur.items()})
        l["sujets"] = json.dumps(detail, ensure_ascii=False)
        lignes.append(l)
    t = pd.DataFrame(lignes)
    t["etape"] = t.apply(_verdict, axis=1)
    return t


def _verdict(l: pd.Series) -> str:
    if isinstance(l.get("etape"), str):
        return l["etape"]
    if l.get("insights", 0) == 0:
        return "3 aucun insight dans l'ontologie"
    if l.get("insights_bloques", 0) == l.get("insights", 0):
        return "3 tous les insights bloqués"
    if not l.get("delai"):
        return "2 délai non documenté"
    if (l.get("max_permno_2md") or 0) < SEUIL_TITRES:
        return f"4 moins de {SEUIL_TITRES} titres de plus de 2 Md$"
    return "retenu"


def main() -> None:
    from .carbon_arc import ClientCarbonArc
    from .donnees import panel
    t = trier(ClientCarbonArc(), panel())
    DOSSIER.mkdir(parents=True, exist_ok=True)
    t.to_csv(DOSSIER / "tri.csv", index=False)
    print(t["etape"].value_counts().to_string())
    cols = ["jeu", "titre", "historique", "delai", "insights", "insights_bloques", "max_topic", "max_permno", "max_permno_2md", "etape"]
    print(t[t["etape"] != "1 historique"][cols].to_string())


if __name__ == "__main__":
    main()
