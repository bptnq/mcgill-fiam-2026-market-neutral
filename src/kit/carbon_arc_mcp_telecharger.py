"""Téléchargement hebdomadaire des dépenses CA0056 (insight 626) par le MCP, avec sauvegardes.

Pour chaque lot de tickers : devis estimé (le prix MCP réel est lu dans la réponse et inscrit au registre), réponse brute
écrite sur disque AVANT lecture (un fichier par appel, avec la requête et l'heure), copiée dans les dossiers de secours,
puis convertie en Parquet. Un lot déjà sur disque n'est jamais relancé.

    CARBONARC_TOKEN=... PYTHONPATH=src uv run python -m kit.carbon_arc_mcp_telecharger --copies A B C --taille 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import carbon_arc as ca
from .carbon_arc_mcp import ClientMCP, tableau_markdown

INSIGHT = 626
DEBUT, FIN = "2019-01-01", "2026-10-20"
PRIX_PLANCHER, PRIX_PAR_TICKER = 4.99, 0.85   # observé le 24/10 : 12 tickers 6,99 ; 60 tickers 43,95 (le devis de plateforme surestime 4 à 9 fois)
PLAFOND = 100.0


def estimation(n_tickers: int) -> float:
    """Prix MCP attendu d'un lot hebdomadaire, avec marge (le prix réel est relu dans la réponse)."""
    return PRIX_PLANCHER + PRIX_PAR_TICKER * n_tickers


def cle_lot(tickers: list[str]) -> str:
    return hashlib.sha1(("|".join(sorted(tickers)) + f"{INSIGHT}{DEBUT}{FIN}week").encode()).hexdigest()[:10]


def convertir(texte_json: str) -> pd.DataFrame:
    """Réponse brute -> table (date, carc_id, ticker, mode, depense)."""
    d = json.loads(texte_json)
    t = tableau_markdown(d["data"])
    t.columns = ["date", "rep", "carc_id", "ticker", "mode", "depense"]
    return pd.DataFrame({"date": pd.to_datetime(t["date"]), "carc_id": t["carc_id"].astype(int), "ticker": t["ticker"],
                         "mode": t["mode"], "depense": t["depense"].astype(float)})


def lots(correspondance: pd.DataFrame, taille: int) -> list[list[tuple[str, int]]]:
    """Plus de 2 Md$ d'abord (par capitalisation décroissante), puis le reste."""
    c = correspondance.drop_duplicates("T").sort_values("me_max", ascending=False)
    grands, petits = c[c.me_max >= 2000], c[c.me_max < 2000]
    sortie = []
    for groupe in (grands, petits):
        paires = list(zip(groupe["T"], groupe["carc_id"].astype(int)))
        sortie += [paires[i:i + taille] for i in range(0, len(paires), taille)]
    return sortie


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", nargs="*", default=[], help="dossiers de secours (copie de chaque fichier)")
    ap.add_argument("--taille", type=int, default=60)
    ap.add_argument("--max-lots", type=int, default=999)
    ap.add_argument("--inverse", action="store_true", help="parcourt les lots à l'envers (deuxième processus en parallèle)")
    ap.add_argument("--git", default=None, help="dossier versionné où ranger la réponse brute compressée")
    a = ap.parse_args()
    import gzip
    base = ca.DOSSIER / "CA0056" / "mcp"
    brut = base / "brut"
    brut.mkdir(parents=True, exist_ok=True)
    corr = pd.read_parquet(ca.DOSSIER / "correspondance_ticker_permno.parquet")
    client = None
    fait = 0
    tous = list(enumerate(lots(corr, a.taille), 1))
    for i, lot in (reversed(tous) if a.inverse else tous):
        noms = [t for t, _ in lot]
        cle = cle_lot(noms)
        fichier = brut / f"lot_{i:03d}_{cle}.json"
        if fichier.exists() or list(brut.glob(f"lot_*_{cle}.json")):
            continue
        verrou = brut / f"lot_{i:03d}_{cle}.encours"
        try:
            os.close(os.open(verrou, os.O_CREAT | os.O_EXCL))     # un seul processus par lot
        except FileExistsError:
            continue
        est = estimation(len(lot))
        if est > PLAFOND:
            print("lot trop gros", i, est); return 2
        if fait >= a.max_lots:
            break
        client = client or ClientMCP()
        if client._session is None:
            client.ouvrir()
        print(f"lot {i}: {len(lot)} tickers, estimation {est:.1f}", flush=True)
        tickers = [{"carc_id": c, "nom": t} for t, c in lot]
        quand = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for essai in range(8):
            texte = client.framework("Dépenses par carte par ticker, hebdomadaires", tickers, INSIGHT, DEBUT, FIN, "week",
                                     est, PLAFOND, etiquette=f"lot {i} {cle}" + (f" (reprise {essai})" if essai else ""))
            try:
                meta_essai = json.loads(texte).get("metadata", {})
            except ValueError:
                meta_essai = {}
            if not meta_essai.get("rate_limited"):
                break
            attente = int(meta_essai.get("retry_after", 30)) + 5   # limite de débit : rien n'est servi, on patiente
            print(f"  limite de débit, nouvel essai dans {attente}s", flush=True)
            time.sleep(attente)
        else:
            print("  limite de débit persistante, arrêt"); verrou.unlink(missing_ok=True); return 4
        enveloppe = {"quand": quand, "outil": "framework_to_insight", "insight_id": INSIGHT, "debut": DEBUT, "fin": FIN,
                     "resolution": "week", "entities": tickers, "reponse_brute": texte}
        tmp = fichier.with_suffix(".tmp")
        tmp.write_text(json.dumps(enveloppe, ensure_ascii=False))
        tmp.replace(fichier)                                  # écrit avant toute lecture
        verrou.unlink(missing_ok=True)
        for dossier in a.copies:
            d = Path(dossier) / "brut"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fichier, d / fichier.name)
        if a.git:
            g = Path(a.git) / "brut"
            g.mkdir(parents=True, exist_ok=True)
            with gzip.open(g / (fichier.name + ".gz"), "wt", encoding="utf-8") as f:
                f.write(fichier.read_text())
        meta = json.loads(texte)["metadata"]
        if (meta.get("price") or 0) > PLAFOND:
            print("prix réel au-dessus du plafond, arrêt", meta.get("price")); return 3
        reel = {"lot": i, "cle": cle, "n_tickers": len(lot), "prix_reel": meta.get("price"), "estime": round(est, 2),
                "usage_jour": meta.get("Daily Usage / Daily Token Limit"), "solde_pot": meta.get("balance")}
        with open(base / "consommation.jsonl", "a") as f:
            f.write(json.dumps(reel) + "\n")
        df = convertir(texte)
        (base / "parquet").mkdir(exist_ok=True)
        df.to_parquet(base / "parquet" / f"lot_{i:03d}_{cle}.parquet", index=False)
        for dossier in a.copies:
            d = Path(dossier) / "parquet"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / "parquet" / f"lot_{i:03d}_{cle}.parquet", d / f"lot_{i:03d}_{cle}.parquet")
        print(f"  ok {len(df)} lignes, prix réel {reel['prix_reel']}, usage {reel['usage_jour']}, solde {reel['solde_pot']}", flush=True)
        fait += 1
        time.sleep(2)
    return 0


if __name__ == "__main__":
    sys.exit(main())


def assembler(dossier_git: str = "donnees_carbon_arc/CA0056") -> None:
    """Rassemble les Parquet de lots en un fichier par année (< 50 Mo) sous le dossier versionné, avec la table de rapprochement."""
    base = ca.DOSSIER / "CA0056" / "mcp"
    d = pd.concat([pd.read_parquet(f) for f in sorted((base / "parquet").glob("lot_*.parquet"))], ignore_index=True)
    d = d.drop_duplicates(["date", "carc_id", "mode"]).sort_values(["ticker", "date", "mode"])
    sortie = Path(dossier_git)
    sortie.mkdir(parents=True, exist_ok=True)
    for annee, g in d.groupby(d["date"].dt.year):
        g.to_parquet(sortie / f"hebdomadaire_{annee}.parquet", index=False)
    shutil.copy2(ca.DOSSIER / "correspondance_ticker_permno.parquet", sortie / "correspondance_ticker_permno.parquet")
    shutil.copy2(base / "consommation.jsonl", sortie / "consommation.jsonl")
    shutil.copy2(base / "registre.jsonl", sortie / "registre.jsonl")
    print(f"{d['ticker'].nunique()} tickers, {len(d)} lignes, {d['date'].min().date()} à {d['date'].max().date()}")
