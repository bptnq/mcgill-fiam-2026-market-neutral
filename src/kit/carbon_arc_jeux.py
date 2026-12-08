"""Téléchargement par le MCP des jeux Carbon Arc retenus au tri (`carbon_arc_tri`), par ticker, de l'origine à aujourd'hui.

Pour chaque tâche (jeu, insight, résolution, agrégat) :
- les tickers sont ceux de la carte des entités de l'insight (gardée par le tri) qui renvoient à un seul PERMNO du
  panel officiel, toutes tailles ;
- les lots sont découpés tant que le devis gratuit de la plateforme (`/v2/framework/order`) dépasse 100 jetons ;
  ce devis a toujours été au-dessus du prix MCP réel (docs/carbon-arc.md, 9.5), le prix réel est relu dans la réponse ;
- chaque appel est inscrit au registre avant son envoi, la réponse brute est écrite (gzip, versionnée) avant toute
  lecture, et un lot déjà sur disque n'est jamais relancé ;
- aucun jeton de plateforme : seule la route `framework_to_insight` du MCP sert à télécharger.

    CARBONARC_TOKEN=... PYTHONPATH=src uv run python -m kit.carbon_arc_jeux <nom de tâche> [...]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .carbon_arc import ClientCarbonArc, ErreurCarbonArc
from .carbon_arc_mcp import ClientMCP, tableau_markdown

DEPOT = C.KIT / "donnees_carbon_arc"
PLAFOND = 100.0
PLAFOND_JEU = 300.0
FIN = "2026-10-20"
ESSAIS_LIMITE = 240          # « Service capacity limit exceeded » : limite commune à tous les utilisateurs, rien n'est facturé


@dataclass(frozen=True)
class Tache:
    """Un insight à télécharger par ticker."""

    nom: str
    jeu: str
    insight_id: int
    debut: str
    resolution: str = "week"
    agregat: str | None = "sum"
    location: str = "us"
    filtres: dict = field(default_factory=dict)
    question: str = ""
    lot_initial: int = 400       # lots de 400 tickers au plus, coupés en deux tant que le devis dépasse le plafond


def dossier(t: Tache) -> Path:
    return DEPOT / t.jeu / t.nom


def carte_insight(insight_id: int) -> list[dict]:
    """Carte des entités `ticker` de l'insight, gardée par le tri ; demandée (gratuit) si le tri ne l'a pas lue."""
    from . import carbon_arc_tri as TRI
    f = DEPOT / "tri" / "cartes" / f"{int(insight_id)}_ticker.json.gz"
    if not f.exists():
        return TRI.carte(ClientCarbonArc(), int(insight_id))
    rep = json.load(gzip.open(f, "rt", encoding="utf-8"))
    return rep if isinstance(rep, list) else []


def correspondance(carte: list[dict], panel: pd.DataFrame) -> pd.DataFrame:
    """Tickers de la carte rattachés à un seul PERMNO du panel depuis 2015 (ticker du panel), toutes tailles."""
    p = panel[panel["eom"] >= "2015-01-01"].dropna(subset=["ticker"])
    g = p.groupby(["ticker", "permno"]).agg(debut=("eom", "min"), fin=("eom", "max"), me_max=("me", "max"),
                                            gics=("gics", "last")).reset_index()
    n_perm = g.groupby("ticker")["permno"].nunique()
    n_tick = g.groupby("permno")["ticker"].nunique()
    c = pd.DataFrame([{"T": str(e["label"]).strip().upper(), "carc_id": int(e["carc_id"])} for e in carte
                      if e.get("label") and " " not in str(e["label"]) and "/" not in str(e["label"])])
    if c.empty:
        return c
    c = c.drop_duplicates("T").merge(g.rename(columns={"ticker": "T"}), on="T", how="inner")
    c["ticker_multi_permno"] = c["T"].map(n_perm).fillna(0) > 1
    c["permno_multi_ticker"] = c["permno"].map(n_tick).fillna(0) > 1
    return c


def filtres_api(t: Tache) -> dict:
    return {k: v for k, v in t.filtres.items() if not k.startswith("_")}


def cle(t: Tache, tickers: list[str]) -> str:
    texte = "|".join(sorted(tickers)) + f"{t.insight_id}{t.debut}{FIN}{t.resolution}{t.agregat}{t.location}"
    texte += json.dumps(t.filtres, sort_keys=True)
    return hashlib.sha1(texte.encode()).hexdigest()[:10]


def devis_plateforme(client: ClientCarbonArc, t: Tache, lot: list[tuple[str, int]], complet: bool = False):
    """Devis gratuit de la plateforme pour le lot (attend et réessaie sur 429) ; refusé si le cadre n'est pas valide."""
    fw = client.construire_framework([{"carc_id": c, "representation": "ticker"} for _, c in lot], t.insight_id,
                                     {"location_resolution": t.location, "date_resolution": t.resolution,
                                      "filters": {"start_date": t.debut, "end_date": fin_de(t), **filtres_api(t)}},
                                     t.agregat)
    for essai in range(6):
        try:
            d = client.devis(fw)
            time.sleep(6)
            if complet:
                return d
            if d.get("valid") is False:
                raise ErreurCarbonArc(f"{t.nom} : cadre refusé par le devis ({str(d)[:200]})")
            return float(d.get("price") or 0.0)
        except ErreurCarbonArc as e:
            if "429" not in str(e) and " : failed" not in str(e):
                raise
            time.sleep(15 * (essai + 1))
    raise ErreurCarbonArc("devis : limite de débit persistante")


def periode(t: Tache, debut: str, fin: str) -> Tache:
    """La même tâche sur une sous-période (pour un ticker seul dont l'historique dépasse le plafond)."""
    from dataclasses import replace
    return replace(t, debut=debut, filtres={**t.filtres, "_fin": fin})


def fin_de(t: Tache) -> str:
    return t.filtres.get("_fin", FIN)


def decouper(client, t: Tache, paires: list[tuple[str, int]], journal: list) -> list[tuple[Tache, list, float]]:
    """Lots dont le devis de plateforme est sous le plafond : on coupe les tickers en deux, puis, pour un ticker
    seul, la période en deux."""
    sortie = []
    f_devis = dossier(t) / "devis.jsonl"
    connus = {}
    if f_devis.exists():                     # un devis déjà demandé pour le même lot n'est pas redemandé
        for l in open(f_devis):
            j = json.loads(l)
            connus[j["cle"]] = j["devis"]
    pile = [(t, paires[i:i + t.lot_initial]) for i in range(0, len(paires), t.lot_initial)]
    while pile:
        tt, lot = pile.pop(0)
        k = cle(tt, [x for x, _ in lot])
        if list((dossier(t) / "brut").glob(f"lot_*_{k}.json.gz")):
            sortie.append((tt, lot, np.nan))
            continue
        if k in connus:
            d = connus[k]
        else:
            d = devis_plateforme(client, tt, lot)
            ligne = {"tickers": len(lot), "debut": tt.debut, "fin": fin_de(tt), "devis": d, "cle": k,
                     "quand": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            f_devis.parent.mkdir(parents=True, exist_ok=True)
            with open(f_devis, "a") as g:
                g.write(json.dumps(ligne) + "\n")
        journal.append({"tickers": len(lot), "devis": d, "cle": k})
        if d > PLAFOND and len(lot) > 1:
            m = len(lot) // 2
            pile[:0] = [(tt, lot[:m]), (tt, lot[m:])]
            continue
        if d > PLAFOND:
            a, b = pd.Timestamp(tt.debut), pd.Timestamp(fin_de(tt))
            if (b - a).days < 60:
                raise ErreurCarbonArc(f"{t.nom} : {lot[0][0]} dépasse le plafond sur deux mois ({d})")
            mil = a + (b - a) / 2
            mil = mil - pd.Timedelta(days=(mil.weekday() - 4) % 7)          # coupe un vendredi
            pile[:0] = [(periode(tt, str(a.date()), str(mil.date())), lot),
                        (periode(tt, str((mil + pd.Timedelta(days=1)).date()), str(b.date())), lot)]
            continue
        sortie.append((tt, lot, d))
    return sortie


def convertir(texte_json: str) -> pd.DataFrame:
    """Réponse brute -> table (colonnes de la réponse, nombres convertis quand ils le sont tous)."""
    d = json.loads(texte_json)
    t = tableau_markdown(d.get("data", ""))
    for c in t.columns:
        x = pd.to_numeric(t[c].str.replace(",", "", regex=False), errors="coerce")
        if x.notna().mean() > 0.99:
            t[c] = x
    return t


def telecharger(t: Tache, panel: pd.DataFrame, max_lots: int = 999, devis_seulement: bool = False) -> dict:
    """Tous les lots d'une tâche ; rend le bilan (lots, lignes, prix réels)."""
    base = dossier(t)
    (base / "brut").mkdir(parents=True, exist_ok=True)
    corr = correspondance(carte_insight(t.insight_id), panel)
    corr = corr[~corr["ticker_multi_permno"]].sort_values("me_max", ascending=False)
    corr.to_parquet(base / "correspondance.parquet", index=False)
    paires = list(zip(corr["T"], corr["carc_id"].astype(int)))
    deja = tickers_deja_telecharges(t)
    paires = [p for p in paires if p[0] not in deja]
    client = ClientCarbonArc()
    journal = []
    lots = decouper(client, t, paires, journal)
    if devis_seulement:
        return {"tache": t.nom, "lots": len(lots), "devis": round(float(np.nansum([d for _, _, d in lots])), 2)}
    mcp, faits = None, 0
    for i, (tt, lot, devis) in enumerate(lots, 1):
        noms = [x for x, _ in lot]
        k = cle(tt, noms)
        if list((base / "brut").glob(f"lot_*_{k}.json.gz")):
            continue
        if faits >= max_lots or (DEPOT / "ARRET_TELECHARGEMENT").exists():     # arrêt propre entre deux lots
            break
        devis = devis_plateforme(client, tt, lot)
        if devis > PLAFOND:
            raise ErreurCarbonArc(f"{t.jeu} : nouveau devis {devis:.2f} au-dessus de 100 jetons")
        from . import carbon_arc_variables as CV
        depense_jeu = sum(bilan(autre)["prix_reel"] for autre in CV.TACHES.values() if autre.jeu == t.jeu)
        if depense_jeu + devis > PLAFOND_JEU:
            raise ErreurCarbonArc(f"{t.jeu} : devis du prochain lot porterait le total au-delà de 300 jetons ({depense_jeu:.2f} + {devis:.2f})")
        mcp = mcp or ClientMCP(registre=base / "registre.jsonl")
        if mcp._session is None:
            mcp.ouvrir()
        tick = [{"carc_id": c, "nom": x} for x, c in lot]
        quand = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for essai in range(ESSAIS_LIMITE):
            texte = mcp.framework(t.question or f"{t.nom} par ticker", tick, t.insight_id, tt.debut, fin_de(tt),
                                  t.resolution, devis, PLAFOND,
                                  etiquette=f"{t.nom} lot {i} {k}" + (f" (reprise {essai})" if essai else ""),
                                  agregat=t.agregat, location=t.location, filtres_sup=filtres_api(t))
            try:
                meta = json.loads(texte).get("metadata", {})
            except ValueError:
                meta = {}
            if not meta.get("rate_limited"):
                break
            time.sleep(int(meta.get("retry_after", 30)) + random.uniform(2, 12))   # capacité du service : on patiente
        else:
            raise ErreurCarbonArc("limite de débit persistante")
        env = {"quand": quand, "outil": "framework_to_insight", "tache": t.nom, "jeu": t.jeu,
               "insight_id": t.insight_id, "debut": tt.debut, "fin": fin_de(tt), "resolution": t.resolution,
               "agregat": t.agregat, "location": t.location, "filtres": t.filtres, "entities": tick,
               "devis_plateforme": devis, "reponse_brute": texte}
        f = base / "brut" / f"lot_{i:03d}_{k}.json.gz"
        tmp = f.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as g:
            json.dump(env, g, ensure_ascii=False)
        tmp.replace(f)                                     # écrit avant toute lecture
        try:
            meta = json.loads(texte).get("metadata", {})
        except ValueError:
            meta = {}
        prix = meta.get("price")
        with open(base / "consommation.jsonl", "a") as g:
            g.write(json.dumps({"lot": i, "cle": k, "n_tickers": len(lot), "devis_plateforme": devis, "prix_reel": prix,
                                "usage_jour": meta.get("Daily Usage / Daily Token Limit"),
                                "solde_pot": meta.get("balance"), "quand": quand}) + "\n")
        print(f"{t.nom} lot {i}: {len(lot)} tickers, devis {devis:.2f}, prix réel {prix}", flush=True)
        if prix is None or prix > devis + 1e-6:
            raise ErreurCarbonArc(f"{t.jeu} : prix réel {prix} supérieur au devis {devis} : arrêt du jeu")
        if (prix or 0) > PLAFOND:
            raise ErreurCarbonArc(f"prix réel {prix} au-dessus du plafond : arrêt")
        if depense_jeu + prix > PLAFOND_JEU:
            raise ErreurCarbonArc(f"{t.jeu} : total réel {depense_jeu + prix:.2f} au-dessus de 300 jetons : arrêt du jeu")
        faits += 1
        time.sleep(2)
    return bilan(t)


def tickers_deja_telecharges(t: Tache) -> set[str]:
    """Tickers d'un lot déjà sur disque qui couvre toute la période : ils ne sont pas redemandés."""
    deja = set()
    for f in (dossier(t) / "brut").glob("lot_*.json.gz"):
        env = json.load(gzip.open(f, "rt", encoding="utf-8"))
        if env.get("debut") == t.debut and env.get("fin") == FIN:
            deja |= {e["nom"] for e in env["entities"]}
    return deja


def lire_lots(t: Tache) -> pd.DataFrame:
    """Toutes les réponses d'une tâche en une table (date, carc_id, ticker, colonnes de la réponse)."""
    morceaux = []
    for f in sorted((dossier(t) / "brut").glob("lot_*.json.gz")):
        env = json.load(gzip.open(f, "rt", encoding="utf-8"))
        try:
            d = convertir(env["reponse_brute"])
        except (ValueError, KeyError):
            continue
        if len(d):
            morceaux.append(d.assign(_lot=f.name))
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()


def bilan(t: Tache) -> dict:
    base = dossier(t)
    conso = [json.loads(l) for l in open(base / "consommation.jsonl")] if (base / "consommation.jsonl").exists() else []
    return {"tache": t.nom, "lots": len(conso), "prix_reel": round(sum((c.get("prix_reel") or 0) for c in conso), 2),
            "devis": round(sum((c.get("devis_plateforme") or 0) for c in conso if c.get("devis_plateforme") == c.get("devis_plateforme")), 2)}


def assembler(t: Tache) -> Path:
    """Table de la tâche en Parquet versionné (< 50 Mo), dans le dossier de la tâche."""
    d = lire_lots(t)
    f = dossier(t) / "donnees.parquet"
    d.to_parquet(f, index=False)
    return f


TACHES: dict[str, Tache] = {}


def enregistrer_taches(liste: list[Tache]) -> None:
    for t in liste:
        TACHES[t.nom] = t


def main() -> int:
    from .donnees import panel
    from . import carbon_arc_variables as CV        # les tâches retenues sont déclarées là
    ap = argparse.ArgumentParser()
    ap.add_argument("taches", nargs="*")
    ap.add_argument("--max-lots", type=int, default=999)
    ap.add_argument("--devis-seulement", action="store_true", help="découpe et devis gratuits, aucun appel MCP")
    a = ap.parse_args()
    p = panel()[["permno", "eom", "ticker", "me", "gics"]]
    noms = a.taches or list(CV.TACHES)
    for n in noms:
        if (DEPOT / "ARRET_TELECHARGEMENT").exists():
            break
        print(json.dumps(telecharger(CV.TACHES[n], p, a.max_lots, a.devis_seulement)), flush=True)
        if not a.devis_seulement:
            assembler(CV.TACHES[n])
    return 0


if __name__ == "__main__":
    sys.exit(main())


def resume_telechargements(taches: dict) -> pd.DataFrame:
    """Une ligne par tâche : lots, tickers demandés, lignes reçues, prix MCP réels, devis de plateforme, tentatives."""
    out = []
    for nom, t in taches.items():
        base = dossier(t)
        conso = [json.loads(l) for l in open(base / "consommation.jsonl")] if (base / "consommation.jsonl").exists() else []
        reg = [json.loads(l) for l in open(base / "registre.jsonl")] if (base / "registre.jsonl").exists() else []
        corr = pd.read_parquet(base / "correspondance.parquet") if (base / "correspondance.parquet").exists() else None
        d = lire_lots(t) if conso else pd.DataFrame()
        out.append({"tache": nom, "jeu": t.jeu, "insight": t.insight_id, "resolution": t.resolution,
                    "tickers_rattaches": 0 if corr is None else int((~corr["ticker_multi_permno"]).sum()),
                    "lots": len(conso), "tickers_telecharges": int(sum(c["n_tickers"] for c in conso)),
                    "lignes": int(len(d)), "debut": str(d.iloc[:, 0].min()) if len(d) else "",
                    "fin": str(d.iloc[:, 0].max()) if len(d) else "",
                    "prix_mcp": round(sum((c.get("prix_reel") or 0) for c in conso), 2),
                    "devis_plateforme": round(sum((c.get("devis_plateforme") or 0) for c in conso), 2),
                    "appels_refuses_capacite": max(len(reg) - len(conso), 0)})
    return pd.DataFrame(out)
