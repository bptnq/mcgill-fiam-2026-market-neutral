"""Moniteur quotidien Carbon Arc du book f-271-SB : une alerte pour le gérant et une archive point dans le temps.

Ce module ne fait aucun backtest et ne touche ni au book ni au gel. Il répond à une seule question, chaque jour :
parmi les lignes du dernier book f-271-SB (positions du 5 août 2026), lesquelles voient leur dépense carte (CA0056) ou
POS des supérettes (CA0029) aller fortement contre notre position, et lesquelles publient leurs résultats bientôt ?

Pourquoi pas de backtest : CA0056 a été réémis par le fournisseur le 13/10/2026 et son panel est repondéré chaque mois,
CA0029 a été réémis le 27/10/2026 ; aucune réponse n'a de colonne de version. Un rendement calculé sur ces séries
mélange l'information du jour et celle d'aujourd'hui (sorties/demand_surprise/README.md). L'archive tenue ici, une
réponse brute par jour avec son heure de téléchargement et son empreinte SHA-256, est ce qui rendra un vrai test
possible plus tard : on ne lira alors que des données téléchargées avant chaque décision.

Mesure (méthode de sorties/demand_surprise) : pour chaque titre couvert, dépense des 7 et des 28 derniers jours, en
croissance sur 364 jours de sa part dans le total apparié du panier (les titres couverts du book présents aux deux
dates), ce qui retire la croissance du panel lui-même et la saisonnalité. Le z-score compare cette croissance à
l'histoire propre du titre : mêmes croissances sur des semaines (samedi-vendredi) de l'archive versionnée
donnees_carbon_arc/, sur les trois ans qui précèdent la fenêtre de 28 jours.

Alerte (seuils fixés dans ce fichier avant le premier téléchargement du 28/10/2026, jamais réglés sur un rendement) :
- « contre » : long avec z28 <= -2, ou short avec z28 >= +2 ; « contre (7 j) » : même chose sur z7 avec |z7| >= 2,5 ;
- « publication » : date prévue de résultats (8-K 2.02 d'il y a un an + 364 jours, kit.calendrier_publications)
  dans les 14 jours ;
- « chasse » : contre et publication, la liste de chasse du mentor.

Garde-fous de dépense (jetons MCP du compte d'équipe) : devis gratuit de la plateforme avant chaque appel, marge de
1,5 (CA0029 a déjà coûté 1,26 fois son devis), plafond de 100 jetons par appel, budget dur de 800 jetons par jour,
rien n'est acheté si le solde connu, moins le devis majoré, passe sous 3 000. Le solde connu est le plus bas des
soldes lus dans les journaux de consommation du dépôt, puis celui que renvoie chaque réponse.

    CARBONARC_TOKEN=... PYTHONPATH=src python -m kit.carbon_arc_quotidien              # télécharge, archive, calcule
    PYTHONPATH=src python -m kit.carbon_arc_quotidien --cache                            # dernière archive, sans réseau
    CARBONARC_TOKEN=... PYTHONPATH=src python -m kit.carbon_arc_quotidien --devis-seulement
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config as C

SORTIE = C.SORTIES / "carbon_arc_quotidien"
ARCHIVE = C.CACHE / "carbon_arc_quotidien"                 # réponses brutes gzip, hors git
MANIFESTE = SORTIE / "manifeste.jsonl"                    # versionné : une ligne par réponse archivée
CONSOMMATION = SORTIE / "consommation.jsonl"              # versionné : prix réel et solde lus dans chaque réponse
REGISTRE = SORTIE / "registre.jsonl"                      # versionné : chaque appel, écrit avant son envoi
DEPOT_CA = C.KIT / "donnees_carbon_arc"
BOOK = C.SORTIES / "rendu_f271" / "positions_arcana_derniere.csv"
MONTREAL = ZoneInfo("America/Montreal")

# Seuils de l'alerte : fixés avant tout téléchargement, aucun n'a été choisi en regardant un rendement.
SEUIL_Z28 = 2.0
SEUIL_Z7 = 2.5
JOURS_PUBLICATION = 14
ANS_HISTOIRE = 3
OBS_MIN = 52
PART_MIN = 0.8
DECALAGE_JOURS = 364

# Garde-fous de dépense.
BUDGET_JOUR = 800.0
SOLDE_PLANCHER = 3000.0
MARGE_DEVIS = 1.5
PRIX_PLANCHER = 4.99
PLAFOND_APPEL = 100.0
JOURS_TELECHARGES = 420          # 28 jours récents + leur base d'il y a 364 jours, avec marge
MARGE_FENETRE = 40               # découpe en deux fenêtres : 40 jours récents et les mêmes 364 jours plus tôt


@dataclass(frozen=True)
class Source:
    nom: str
    actif: str
    insight_id: int
    correspondance: Path
    question: str
    deux_fenetres: bool = False    # CA0029 en quotidien sur 421 jours : le MCP rend un résumé sans tableau (28/10)


SOURCES = {
    "carte": Source("carte", "CA0056", 626, DEPOT_CA / "CA0056" / "correspondance_ticker_permno.parquet",
                    "Daily credit card spend by ticker"),
    "pos": Source("pos", "CA0029", 385, DEPOT_CA / "CA0029" / "ca0029_pos_depense" / "correspondance.parquet",
                  "Daily convenience store POS spend by ticker", deux_fenetres=True),
}


class BudgetDepasse(RuntimeError):
    pass


def maintenant() -> datetime:
    return datetime.now(timezone.utc)


def jour_montreal(t: datetime | None = None) -> str:
    return (t or maintenant()).astimezone(MONTREAL).date().isoformat()


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def ajouter_ligne(chemin: Path, ligne: dict) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


def lire_jsonl(chemin: Path) -> list[dict]:
    if not chemin.exists():
        return []
    return [json.loads(l) for l in open(chemin, encoding="utf-8") if l.strip()]


# --------------------------------------------------------------------------- book et couverture

def book(chemin: Path = BOOK) -> pd.DataFrame:
    """Lignes du dernier book f-271-SB : ticker, nom, poids (fraction de la VL), valeur en dollars, permno."""
    b = pd.read_csv(chemin).rename(columns={"Date": "date", "Ticker": "ticker", "Name": "nom", "Weight": "poids",
                                            "Market Value (USD)": "valeur"})
    b["ticker"] = b["ticker"].astype(str).str.strip().str.upper()
    b["permno"] = b["ticker"].map(permno_des_tickers(b["date"].iloc[0]))
    return b


def permno_des_tickers(date_book: str) -> dict[str, int]:
    """Ticker du panel officiel au dernier mois connu à la date du book (le ticker le plus récent l'emporte)."""
    f = C.CACHE / "panel.parquet"
    if not f.exists():
        return {}
    p = pd.read_parquet(f, columns=["permno", "eom", "ticker"]).dropna(subset=["ticker"])
    p = p[p["eom"] <= pd.Timestamp(date_book)].sort_values("eom")
    p["ticker"] = p["ticker"].astype(str).str.upper()
    return p.drop_duplicates("ticker", keep="last").set_index("ticker")["permno"].astype(np.int64).to_dict()


def couverture(b: pd.DataFrame, source: Source) -> pd.DataFrame:
    """Lignes du book rattachées à la source : un ticker de la carte qui renvoie à un seul PERMNO et inversement."""
    c = pd.read_parquet(source.correspondance)
    c = c[~c["ticker_multi_permno"] & ~c["permno_multi_ticker"]].drop_duplicates("T")
    m = b.merge(c[["T", "carc_id", "permno"]].rename(columns={"T": "ticker", "permno": "permno_ca"}), on="ticker")
    # Si le panel donne un PERMNO, il doit être celui de la carte : sinon le ticker a changé de main.
    ok = m["permno"].isna() | (m["permno"] == m["permno_ca"])
    return m[ok].reset_index(drop=True)


# --------------------------------------------------------------------------- solde et budget

def journaux_consommation() -> list[Path]:
    """Journaux de consommation MCP connus : ce dépôt, la copie principale et les copies de secours hors git."""
    racines = {C.KIT, Path.home() / "Documents" / "mcgill-finale-2026"}
    vus = []
    for r in racines:
        for motif in ("donnees_carbon_arc/**/consommation.jsonl", "donnees_externes/carbon_arc/**/consommation.jsonl",
                      "sorties/carbon_arc_quotidien/consommation.jsonl"):
            vus += [p for p in r.glob(motif) if p.is_file()]
    return sorted(set(vus))


def solde_connu(journaux: list[Path] | None = None) -> tuple[float | None, str]:
    """Le plus bas des soldes de pot lus dans les journaux (un solde ne remonte pas sans recharge) : prudent."""
    bas, ou = None, ""
    for f in (journaux if journaux is not None else journaux_consommation()):
        for l in lire_jsonl(f):
            s = l.get("solde_pot")
            if isinstance(s, (int, float)) and (bas is None or s < bas):
                bas, ou = float(s), str(f)
    return bas, ou


def depense_du_jour(jour: str | None = None) -> float:
    jour = jour or jour_montreal()
    return round(sum((l.get("prix_reel") or 0.0) for l in lire_jsonl(CONSOMMATION) if l.get("jour") == jour), 4)


def verifier_budget(devis: float, solde: float | None, deja: float) -> float:
    """Rend le coût majoré si l'appel est permis ; lève BudgetDepasse sinon (rien n'est acheté)."""
    if devis is None or not math.isfinite(devis) or devis <= 0:
        raise BudgetDepasse("devis absent : aucun achat")
    majore = max(PRIX_PLANCHER, MARGE_DEVIS * devis)
    if majore > PLAFOND_APPEL:
        raise BudgetDepasse(f"devis majoré {majore:.2f} > plafond par appel {PLAFOND_APPEL}")
    if deja + majore > BUDGET_JOUR:
        raise BudgetDepasse(f"budget du jour : {deja:.2f} déjà dépensés + {majore:.2f} > {BUDGET_JOUR}")
    if solde is None:
        raise BudgetDepasse("solde du pot inconnu : aucun achat")
    if solde - majore < SOLDE_PLANCHER:
        raise BudgetDepasse(f"solde {solde:.2f} - {majore:.2f} passerait sous {SOLDE_PLANCHER}")
    return majore


# --------------------------------------------------------------------------- téléchargement et archive

def fenetres(source: Source, fin: str) -> list[tuple[str, str]]:
    """Périodes demandées : une seule de 420 jours, ou les 40 derniers jours et les mêmes 364 jours plus tôt."""
    f = pd.Timestamp(fin)
    jour = lambda t: t.date().isoformat()
    if not source.deux_fenetres:
        return [(jour(f - pd.Timedelta(days=JOURS_TELECHARGES)), fin)]
    a = f - pd.Timedelta(days=DECALAGE_JOURS)
    return [(jour(a - pd.Timedelta(days=MARGE_FENETRE)), jour(a + pd.Timedelta(days=3))),
            (jour(f - pd.Timedelta(days=MARGE_FENETRE)), fin)]


def filtres(debut: str, fin: str) -> dict:
    return {"location_resolution": "us", "date_resolution": "day", "filters": {"start_date": debut, "end_date": fin}}


def devis_source(client, entites: list[dict], source: Source, debut: str, fin: str) -> dict:
    """Devis gratuit de la plateforme, avec les métadonnées de version (réémission, dernière date, mise à jour)."""
    fw = client.construire_framework([{"carc_id": int(e["carc_id"]), "representation": "ticker"} for e in entites],
                                     source.insight_id, filtres(debut, fin), "sum")
    for essai in range(5):
        try:
            d = client.devis(fw)
            break
        except Exception as e:                           # 429 de la plateforme : on patiente
            if "429" not in str(e) or essai == 4:
                raise
            time.sleep(15 * (essai + 1))
    return {k: d.get(k) for k in ("price", "used_rows_count", "valid", "last_updated_timestamp",
                                  "last_reinstated_timestamp", "reinstatement_reason", "table_max_date",
                                  "ontology_version")}


def archiver(execution: str, source: Source, enveloppe: dict, racine: Path | None = None,
             manifeste: Path | None = None) -> dict:
    """Écrit la réponse brute (gzip) avant toute lecture, puis une ligne de manifeste avec ses empreintes."""
    racine, manifeste = racine or ARCHIVE, manifeste or MANIFESTE
    quand = enveloppe["quand"]
    jour = quand[:10]
    texte = enveloppe["reponse_brute"]
    cle = hashlib.sha1(texte.encode("utf-8")).hexdigest()[:10]
    rel = Path(jour) / f"{quand[11:19].replace(':', '')}Z_{source.nom}_{source.actif}_{cle}.json.gz"
    f = racine / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as g:
        json.dump(enveloppe, g, ensure_ascii=False)
    os.replace(tmp, f)
    ligne = {"execution": execution, "quand_telechargement": quand, "source": source.nom, "actif": source.actif,
             "insight_id": source.insight_id, "fichier": str(rel), "octets": f.stat().st_size,
             "sha256_fichier": sha256_fichier(f), "sha256_reponse": hashlib.sha256(texte.encode("utf-8")).hexdigest(),
             "debut": enveloppe["debut"], "fin": enveloppe["fin"], "n_tickers": len(enveloppe["entities"]),
             "version": enveloppe.get("version", {})}
    ajouter_ligne(manifeste, ligne)
    return ligne


def telecharger(sources: list[str], execution: str, devis_seulement: bool = False, client=None, mcp=None) -> dict:
    """Une réponse par source, pour les seuls titres couverts du book, sous les garde-fous de dépense."""
    from .carbon_arc import ClientCarbonArc
    from .carbon_arc_mcp import ClientMCP
    b = book()
    fin_jour = jour_montreal()
    client = client or ClientCarbonArc()
    solde, ou = solde_connu()
    deja = depense_du_jour()
    bilan = {"execution": execution, "solde_avant": solde, "solde_lu_dans": ou, "depense_jour_avant": deja,
             "appels": [], "refus": []}
    print(f"solde connu {solde} ({ou}), déjà dépensé aujourd'hui {deja}", flush=True)
    travaux = [(nom, debut, fin) for nom in sources for debut, fin in fenetres(SOURCES[nom], fin_jour)]
    arret = False
    for nom, debut, fin in travaux:
        if arret:
            break
        s = SOURCES[nom]
        cov = couverture(b, s)
        entites = [{"carc_id": int(c), "nom": t} for t, c in zip(cov["ticker"], cov["carc_id"])]
        if not entites:
            continue
        version = devis_source(client, entites, s, debut, fin)
        print(f"{nom} {debut} au {fin} : {len(entites)} tickers, devis {version['price']}, lignes {version['used_rows_count']}, "
              f"réémis {version['last_reinstated_timestamp']} ({version['reinstatement_reason']}), "
              f"dernière date {version['table_max_date']}", flush=True)
        try:
            majore = verifier_budget(version["price"], solde, deja)
        except BudgetDepasse as e:
            bilan["refus"].append({"source": nom, "raison": str(e), "version": version})
            print(f"  refusé : {e}", flush=True)
            continue
        if devis_seulement:
            bilan["appels"].append({"source": nom, "devis": version["price"], "majore": majore, "version": version})
            continue
        mcp = mcp or ClientMCP(registre=REGISTRE)
        if getattr(mcp, "_session", None) is None:
            mcp.ouvrir()
        quand = maintenant().isoformat(timespec="seconds")
        for essai in range(6):
            texte = mcp.framework(s.question, entites, s.insight_id, debut, fin, "day", majore, PLAFOND_APPEL,
                                  etiquette=f"quotidien {execution} {nom}" + (f" (reprise {essai})" if essai else ""),
                                  agregat="sum", location="us")
            try:
                meta = json.loads(texte).get("metadata", {})
            except ValueError:
                meta = {}
            if not meta.get("rate_limited"):
                break
            time.sleep(int(meta.get("retry_after", 30)) + 5)
        else:
            bilan["refus"].append({"source": nom, "raison": "limite de débit persistante"})
            continue
        env = {"quand": quand, "outil": "framework_to_insight", "source": nom, "actif": s.actif,
               "insight_id": s.insight_id, "debut": debut, "fin": fin, "resolution": "day", "agregat": "sum",
               "location": "us", "entities": entites, "devis_plateforme": version["price"], "version": version,
               "reponse_brute": texte}
        ligne = archiver(execution, s, env)                   # écrit avant toute lecture
        prix, solde_pot = meta.get("price"), meta.get("balance")
        try:
            n_lignes = int(len(lire_reponse(ARCHIVE / ligne["fichier"])[1]))
        except Exception:
            n_lignes = 0
        conso = {"execution": execution, "jour": fin_jour, "quand": quand, "source": nom, "debut": debut, "fin": fin,
                 "n_tickers": len(entites), "devis_plateforme": version["price"], "prix_reel": prix,
                 "solde_pot": solde_pot, "usage_jour": meta.get("Daily Usage / Daily Token Limit"),
                 "fichier": ligne["fichier"], "lignes_tableau": n_lignes}
        ajouter_ligne(CONSOMMATION, conso)
        bilan["appels"].append(conso)
        print(f"  archivé {ligne['fichier']} ({ligne['octets']} octets, {n_lignes} lignes), prix réel {prix}, "
              f"solde {solde_pot}", flush=True)
        if n_lignes == 0:
            bilan["refus"].append({"source": nom, "raison": "réponse payée sans tableau (archivée)", "fichier": ligne["fichier"]})
        deja += prix or majore
        if isinstance(solde_pot, (int, float)):
            solde = float(solde_pot)
        elif solde is not None:
            solde -= prix or majore
        if prix is None or prix > majore + 1e-6:
            bilan["refus"].append({"source": "suite", "raison": f"prix réel {prix} au-dessus du devis majoré {majore}"})
            arret = True
    bilan["solde_apres"], bilan["depense_jour_apres"] = solde, deja
    return bilan


def derniere_archive(manifeste: Path | None = None, racine: Path | None = None) -> dict[str, list[dict]]:
    """Réponses de la dernière exécution de chaque source, empreintes vérifiées contre le manifeste."""
    manifeste, racine = manifeste or MANIFESTE, racine or ARCHIVE
    lignes = lire_jsonl(manifeste)
    der_exec = {}
    for l in lignes:
        der_exec[l["source"]] = l["execution"]
    der = {s: [l for l in lignes if l["source"] == s and l["execution"] == e] for s, e in der_exec.items()}
    for nom, ls in der.items():
        for l in ls:
            f = racine / l["fichier"]
            if not f.exists():
                raise FileNotFoundError(f"archive absente : {f}")
            if sha256_fichier(f) != l["sha256_fichier"]:
                raise ValueError(f"empreinte différente du manifeste : {f}")
    return der


def lire_reponse(chemin: Path) -> tuple[dict, pd.DataFrame]:
    """Enveloppe archivée -> (enveloppe, table date, ticker, depense) ; la carte additionne ses modes de paiement."""
    from .carbon_arc_mcp import tableau_markdown
    env = json.load(gzip.open(chemin, "rt", encoding="utf-8"))
    t = tableau_markdown(json.loads(env["reponse_brute"]).get("data", ""))
    return env, normaliser(t)


def normaliser(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return pd.DataFrame(columns=["date", "ticker", "depense"])
    cols = list(t.columns)
    nom = next((c for c in cols if "NAME" in c.upper() or c.lower() == "ticker"), None)
    nombre = lambda x: pd.to_numeric(x.astype(str).str.replace(",", "", regex=False), errors="coerce")
    if nom is not None:                      # format long : date, représentation, id, ticker, [mode], dépense
        d = pd.DataFrame({"date": pd.to_datetime(t[cols[0]]), "ticker": t[nom].astype(str).str.upper(),
                          "depense": nombre(t[cols[-1]])})
    else:                                    # format large (vu le 28/10 sur CA0029) : date puis une colonne par ticker
        w = t.rename(columns={cols[0]: "date"}).melt(id_vars="date", var_name="ticker", value_name="depense")
        d = pd.DataFrame({"date": pd.to_datetime(w["date"]), "ticker": w["ticker"].astype(str).str.strip().str.upper(),
                          "depense": nombre(w["depense"])})
    return d.groupby(["date", "ticker"], as_index=False)["depense"].sum(min_count=1)


# --------------------------------------------------------------------------- mesure

def dernier_jour_complet(quot: pd.DataFrame) -> pd.Timestamp:
    """Dernier jour où au moins 80 % des tickers habituels déclarent une dépense (un jour partiel est écarté)."""
    n = quot.dropna(subset=["depense"]).groupby("date")["ticker"].nunique().sort_index()
    ref = n.iloc[-35:-7].median() if len(n) > 35 else n.median()
    ok = n[n >= PART_MIN * ref]
    return ok.index.max()


def somme_fenetre(piv: pd.DataFrame, fin: pd.Timestamp, k: int) -> pd.Series:
    """Somme sur les k jours finissant en `fin`, NaN si moins de 80 % des jours ou somme non positive."""
    w = piv.loc[fin - pd.Timedelta(days=k - 1): fin]
    s = w.sum(min_count=1)
    n = w.notna().sum()
    s[(n < math.ceil(PART_MIN * k)) | ~(s > 0)] = np.nan
    return s


def croissance_apparie(a: pd.Series, b: pd.Series) -> pd.Series:
    """ln(a_i / b_i) - ln(somme a / somme b), sommes sur les tickers valides aux deux dates."""
    ok = a.notna() & b.notna()
    if ok.sum() < 2:
        return pd.Series(np.nan, index=a.index)
    g = np.log(a / b) - math.log(a[ok].sum() / b[ok].sum())
    return g.where(ok)


def croissances_recentes(quot: pd.DataFrame, fin: pd.Timestamp) -> pd.DataFrame:
    """g7 et g28 de chaque ticker au jour `fin`, contre la même fenêtre 364 jours plus tôt."""
    piv = quot.pivot_table(index="date", columns="ticker", values="depense", aggfunc="sum")
    piv = piv.reindex(pd.date_range(piv.index.min(), max(piv.index.max(), fin), freq="D"))
    avant = fin - pd.Timedelta(days=DECALAGE_JOURS)
    out = {}
    for k in (7, 28):
        out[f"g{k}"] = croissance_apparie(somme_fenetre(piv, fin, k), somme_fenetre(piv, avant, k))
    return pd.DataFrame(out)


def histoire_hebdomadaire(source: str, tickers: list[str]) -> pd.DataFrame:
    """Dépense hebdomadaire archivée (vendredis) des tickers du panier, millésime versionné de donnees_carbon_arc."""
    from .demand_surprise import series_longues
    long = series_longues()[source]
    long = long[long["ticker"].isin(tickers)]
    semaines = pd.date_range(long["date"].min(), long["date"].max(), freq="W-FRI")
    return long.pivot_table(index="date", columns="ticker", values="depense", aggfunc="sum").reindex(semaines)


def croissances_hebdo(X: pd.DataFrame, k: int) -> pd.DataFrame:
    """Croissance sur 52 semaines de la part dans le total apparié, fenêtres de k semaines (demand_surprise)."""
    from .demand_surprise import croissance
    return pd.DataFrame(croissance(X.to_numpy(dtype=float), k), index=X.index, columns=X.columns)


def zscores(g: pd.DataFrame, hist: dict[int, pd.DataFrame], fin: pd.Timestamp) -> pd.DataFrame:
    """z = (g récent - moyenne de l'histoire du titre) / écart type, histoire de 3 ans finie avant la fenêtre."""
    lim_haut = fin - pd.Timedelta(days=28)
    lim_bas = fin - pd.Timedelta(days=365 * ANS_HISTOIRE)
    out = g.copy()
    for k_jours, k_sem in ((7, 1), (28, 4)):
        h = hist[k_sem]
        h = h[(h.index > lim_bas) & (h.index <= lim_haut)]
        moy, ect, n = h.mean(), h.std(ddof=1), h.notna().sum()
        z = (g[f"g{k_jours}"] - moy.reindex(g.index)) / ect.reindex(g.index)
        out[f"z{k_jours}"] = z.where(n.reindex(g.index).fillna(0) >= OBS_MIN)
        out[f"n_hist{k_jours}"] = n.reindex(g.index).fillna(0).astype(int)
    return out


def revision(quot: pd.DataFrame, X: pd.DataFrame) -> dict:
    """Réponse du jour regroupée en semaines samedi-vendredi, contre la même semaine de l'archive versionnée."""
    q = quot.copy()
    q["semaine"] = q["date"] + pd.to_timedelta((4 - q["date"].dt.day_of_week) % 7, unit="D")
    n_jours = q.groupby("semaine")["date"].nunique()
    completes = n_jours[n_jours == 7].index
    hebdo = q[q["semaine"].isin(completes)].groupby(["semaine", "ticker"])["depense"].sum(min_count=1)
    arch = X.iloc[:-1].stack().rename("archive")          # dernière semaine archivée exclue : souvent partielle
    arch.index.names = ["semaine", "ticker"]
    m = pd.concat([hebdo.rename("jour"), arch], axis=1, join="inner").dropna()
    if m.empty:
        return {"cellules": 0}
    rel = (m["jour"] / m["archive"] - 1).abs()
    tot = m.groupby(level=0).sum()
    return {"cellules": int(len(m)), "semaines": int(m.index.get_level_values(0).nunique()),
            "premiere": str(m.index.get_level_values(0).min().date()),
            "derniere": str(m.index.get_level_values(0).max().date()),
            "ecart_relatif_median": float(rel.median()), "part_ecart_sup_1pc": float((rel > 0.01).mean()),
            "ecart_total_max": float((tot["jour"] / tot["archive"] - 1).abs().max())}


def publications_prevues(permnos: list[int], jour: pd.Timestamp) -> pd.DataFrame:
    """Prochaine date prévue de résultats par PERMNO : 8-K 2.02 d'il y a un an + 364 jours, encore à venir."""
    from .calendrier_publications import DECALAGE_JOURS as DJ, ECART_JOURS, publications_cache
    try:
        pub = publications_cache()
    except Exception:
        return pd.DataFrame(columns=["permno", "publication_prevue", "derniere_connue"])
    pub = pub[pub["permno"].isin(permnos)].copy()
    pub["prevue"] = pub["filing_date"] + pd.Timedelta(days=DJ)
    der = pub.groupby("permno")["filing_date"].max()
    pub = pub.merge(der.rename("derniere_connue"), left_on="permno", right_index=True)
    vit = (pub["prevue"] >= jour) & (pub["derniere_connue"] < pub["prevue"] - pd.Timedelta(days=ECART_JOURS))
    p = pub[vit].sort_values("prevue").drop_duplicates("permno")
    return p[["permno", "prevue", "derniere_connue"]].rename(columns={"prevue": "publication_prevue"})


def sens_alerte(poids: pd.Series, z28: pd.Series, z7: pd.Series) -> pd.DataFrame:
    """Score contre (positif = la dépense va contre la position) et drapeaux de l'alerte."""
    s = np.sign(poids)
    contre28 = -s * z28
    contre7 = -s * z7
    out = pd.DataFrame({"score_contre": contre28, "score_contre_7j": contre7})
    out["contre"] = contre28 >= SEUIL_Z28
    out["contre_7j"] = contre7 >= SEUIL_Z7
    return out


def mesurer(reponses: dict[str, tuple[dict, pd.DataFrame]], b: pd.DataFrame | None = None) -> dict:
    """Toutes les sources : table des lignes couvertes, révisions, dates des données."""
    b = book() if b is None else b
    lignes, infos = [], {}
    for nom, (env, quot) in reponses.items():
        s = SOURCES[nom]
        cov = couverture(b, s)
        quot = quot[quot["ticker"].isin(cov["ticker"])]
        if quot.empty:
            continue
        fin = dernier_jour_complet(quot)
        g = croissances_recentes(quot, fin)
        X = histoire_hebdomadaire(nom, list(cov["ticker"]))
        hist = {k: croissances_hebdo(X, k) for k in (1, 4)}
        z = zscores(g, hist, fin)
        t = cov.merge(z, left_on="ticker", right_index=True, how="left")
        t["source"] = nom
        t["jour_donnee"] = fin.date().isoformat()
        lignes.append(t)
        infos[nom] = {"jour_donnee": fin.date().isoformat(), "telecharge": env["quand"], "n_couverts": int(len(cov)),
                      "execution": env.get("execution"),
                      "n_mesures": int(t["z28"].notna().sum()), "version": env.get("version", {}),
                      "revision_contre_archive": revision(quot, X), "debut": env["debut"], "fin": env["fin"]}
    if not lignes:
        return {"table": pd.DataFrame(), "infos": infos, "n_book": int(len(b))}
    t = pd.concat(lignes, ignore_index=True)
    t = pd.concat([t, sens_alerte(t["poids"], t["z28"], t["z7"])], axis=1)
    jour = pd.Timestamp(jour_montreal())
    pub = publications_prevues([int(x) for x in b["permno"].dropna()], jour)
    t = t.merge(pub, on="permno", how="left")
    t["jours_avant_publication"] = (t["publication_prevue"] - jour).dt.days
    t["publication_14j"] = t["jours_avant_publication"].between(0, JOURS_PUBLICATION)
    t["chasse"] = (t["contre"] | t["contre_7j"]) & t["publication_14j"]
    return {"table": t, "infos": infos, "n_book": int(len(b))}


# --------------------------------------------------------------------------- sorties

COLONNES = ["ticker", "nom", "cote", "poids_pc_vl", "source", "jour_donnee", "z7", "z28", "croissance_7j_pc",
            "croissance_28j_pc", "score_contre", "contre", "contre_7j", "publication_prevue",
            "jours_avant_publication", "publication_14j", "chasse"]


def table_alertes(t: pd.DataFrame) -> pd.DataFrame:
    a = t[t["contre"] | t["contre_7j"] | t["publication_14j"]].copy()
    a["cote"] = np.where(a["poids"] > 0, "long", "short")
    a["poids_pc_vl"] = (100 * a["poids"]).round(3)
    a["croissance_7j_pc"] = (100 * (np.exp(a["g7"]) - 1)).round(1)
    a["croissance_28j_pc"] = (100 * (np.exp(a["g28"]) - 1)).round(1)
    for c in ("z7", "z28", "score_contre"):
        a[c] = a[c].round(2)
    a["publication_prevue"] = a["publication_prevue"].dt.date
    a = a.sort_values(["chasse", "contre", "score_contre"], ascending=[False, False, False])
    return a[COLONNES].reset_index(drop=True)


def _fmt(x, chiffres=2, signe=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)) or pd.isna(x):
        return "–"
    return f"{x:+.{chiffres}f}" if signe else f"{x:.{chiffres}f}"


def _cellule_z(z) -> str:
    if pd.isna(z):
        return '<td class="num">–</td>'
    niveau = min(abs(z) / 3.0, 1.0)
    teinte = "var(--neg)" if z < 0 else "var(--pos)"
    return (f'<td class="num"><span class="z" style="--a:{0.12 + 0.55 * niveau:.2f};--c:{teinte}">'
            f'{z:+.2f}</span></td>')


def page_html(alertes: pd.DataFrame, t: pd.DataFrame, infos: dict, bilan: dict | None, genere: str,
              n_book: int = 270) -> str:
    def lignes(df: pd.DataFrame) -> str:
        out = []
        for _, r in df.iterrows():
            j = r["jours_avant_publication"]
            pub = "" if pd.isna(j) else f"{r['publication_prevue']} ({'today' if j == 0 else f'in {int(j)} d'})"
            out.append(
                f"<tr><td class='tk'>{html.escape(r['ticker'])}</td><td>{html.escape(str(r['nom'])[:28])}</td>"
                f"<td class='{r['cote']}'>{r['cote']}</td><td class='num'>{r['poids_pc_vl']:+.2f}%</td>"
                f"<td>{'card' if r['source'] == 'carte' else 'POS'}</td>{_cellule_z(r['z7'])}{_cellule_z(r['z28'])}"
                f"<td class='num'>{_fmt(r['croissance_28j_pc'], 1)}%</td><td>{html.escape(pub)}</td></tr>")
        return "\n".join(out) or "<tr><td colspan='9' class='vide'>None today.</td></tr>"

    entete = ("<tr><th>Ticker</th><th>Name</th><th>Side</th><th>Weight</th><th>Data</th><th>z 7d</th>"
              "<th>z 28d</th><th>28d vs basket, YoY</th><th>Expected earnings</th></tr>")
    chasse = alertes[alertes["chasse"]]
    contre = alertes[(alertes["contre"] | alertes["contre_7j"]) & ~alertes["chasse"]]
    pubs = alertes[alertes["publication_14j"] & ~alertes["contre"] & ~alertes["contre_7j"]]
    pubs = pubs.assign(_a=pubs["z28"].abs()).sort_values("_a", ascending=False, na_position="last")
    reste = max(len(pubs) - 12, 0)
    pubs = pubs.head(12)
    sources = []
    for nom, i in infos.items():
        v = i.get("version") or {}
        r = i.get("revision_contre_archive") or {}
        rev = (f"{100 * r['part_ecart_sup_1pc']:.1f}% of {r['cellules']} ticker-weeks differ by more than 1% from the "
               f"archived copy" if r.get("cellules") else "no overlap with the archive")
        sources.append(
            f"<li><b>{'Card spend, CA0056' if nom == 'carte' else 'Convenience-store POS, CA0029'}:</b> data through "
            f"{i['jour_donnee']}, downloaded {i['telecharge'][:16].replace('T', ' ')} UTC, {i['n_mesures']} of "
            f"{i['n_couverts']} covered lines scored. Vendor last rewrote this series on "
            f"{str(v.get('last_reinstated_timestamp') or '?')[:10]} ({html.escape(str(v.get('reinstatement_reason') or '?'))}); "
            f"{rev}.</li>")
    cout = ""
    if bilan and bilan.get("prix"):
        cout = (f" The downloads behind this page cost {bilan['prix']:.2f} MCP tokens of the team pot "
                f"(balance after: {bilan['solde_apres']:,.0f}).")
    n_lignes = int(t[["ticker"]].drop_duplicates().shape[0]) if len(t) else 0
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Card Data Monitor</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1c1d21;--mut:#62656e;--line:#e4e1da;--card:#fff;--pos:#1f6f50;--neg:#b23a2b;--acc:#24477a}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#16171a;--fg:#ecebe7;--mut:#a3a5ad;--line:#2d2f35;--card:#1d1f23;--pos:#5fc39a;--neg:#ff8a7a;--acc:#8fb3ec}}}}
:root[data-theme="dark"]{{--bg:#16171a;--fg:#ecebe7;--mut:#a3a5ad;--line:#2d2f35;--card:#1d1f23;--pos:#5fc39a;--neg:#ff8a7a;--acc:#8fb3ec}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:28px 16px 48px}}h1{{font-size:30px;margin:0 0 4px;letter-spacing:-.01em}}
.sub{{color:var(--mut);margin:0 0 22px}}h2{{font-size:19px;margin:28px 0 8px}}h2 small{{color:var(--mut);font-weight:400;font-size:15px}}
.cartes{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:8px 0 6px}}
.carte{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}}.carte b{{font-size:28px;display:block}}
.carte span{{color:var(--mut);font-size:14px}}.wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{color:var(--mut);font-weight:600;font-size:13px;text-transform:uppercase;letter-spacing:.03em}}td.num{{text-align:right;font-variant-numeric:tabular-nums}}
td.tk{{font-weight:700}}td.long{{color:var(--pos)}}td.short{{color:var(--neg)}}.vide{{color:var(--mut);text-align:center}}
.z{{display:inline-block;min-width:58px;padding:1px 6px;border-radius:5px;background:color-mix(in srgb,var(--c) calc(var(--a)*100%),transparent)}}
.note{{background:var(--card);border-left:4px solid var(--acc);padding:12px 16px;border-radius:6px;margin:18px 0}}
ul{{padding-left:20px;color:var(--mut)}}footer{{color:var(--mut);font-size:13px;margin-top:26px}}
</style></head><body><main>
<h1>Card data on our book this week</h1>
<p class="sub">f-271-SB book of 5 Aug 2026, {n_lignes} lines covered by Carbon Arc out of {n_book}. Generated {html.escape(genere)} (Montreal).</p>
<div class="note"><b>An alert, not a signal.</b> We use daily alternative data to flag positions where spending moves
strongly against us and an earnings date is close. It is not backtested: the vendor rewrote the card history on
13 Oct 2026 and reweights its panel every month, so any past return would mix today's knowledge into the past.
From tonight we archive each raw daily response with its download time and SHA-256, which is what a point-in-time test will need.</div>
<div class="cartes">
<div class="carte"><b>{len(chasse)}</b><span>hunt list: against us and earnings within {JOURS_PUBLICATION} days</span></div>
<div class="carte"><b>{len(chasse) + len(contre)}</b><span>lines where spending runs against the position</span></div>
<div class="carte"><b>{int(alertes['publication_14j'].sum())}</b><span>covered lines reporting within {JOURS_PUBLICATION} days</span></div>
</div>
<h2>Hunt list <small>against our position and earnings within {JOURS_PUBLICATION} days</small></h2>
<div class="wrap"><table>{entete}{lignes(chasse)}</table></div>
<h2>Spending against our position <small>long with z 28d ≤ −{SEUIL_Z28:g}, short with z 28d ≥ +{SEUIL_Z28:g}, or the same on 7 days at {SEUIL_Z7:g}</small></h2>
<div class="wrap"><table>{entete}{lignes(contre)}</table></div>
<h2>Earnings within {JOURS_PUBLICATION} days <small>covered lines, data not against us, largest |z 28d| first</small></h2>
<div class="wrap"><table>{entete}{lignes(pubs)}</table></div>
{f'<p class="sub">{reste} more lines report within {JOURS_PUBLICATION} days with quieter data: see alertes.csv.</p>' if reste else ''}
<h2>How to read it</h2>
<ul><li>z compares the ticker's last 7 or 28 days of spend, as year-over-year growth of its share of the covered basket, with its own last three years of weekly history. Negative means spending is falling relative to the basket.</li>
<li>Expected earnings: last year's 8-K item 2.02 date plus 364 days. A forecast, not a confirmed date.</li>
{''.join(sources)}
<li>Thresholds were fixed before the first download and never tuned on returns.{html.escape(cout)}</li></ul>
<footer>Source: Carbon Arc MCP (framework_to_insight), daily resolution. Code: src/kit/carbon_arc_quotidien.py. Raw responses: cache/carbon_arc_quotidien/, manifest with SHA-256: sorties/carbon_arc_quotidien/manifeste.jsonl.</footer>
</main></body></html>
"""


def ecrire_sorties(res: dict, bilan: dict | None, sortie: Path = SORTIE) -> dict:
    sortie.mkdir(parents=True, exist_ok=True)
    t = res["table"]
    alertes = table_alertes(t)
    alertes.to_csv(sortie / "alertes.csv", index=False)
    genere = maintenant().astimezone(MONTREAL).strftime("%Y-%m-%d %H:%M")
    executions = {i.get("execution") for i in res["infos"].values()}
    conso = [l for l in lire_jsonl(CONSOMMATION) if l.get("execution") in executions]
    cout = {"prix": round(sum((l.get("prix_reel") or 0) for l in conso), 2),
            "solde_apres": min((l["solde_pot"] for l in conso if isinstance(l.get("solde_pot"), (int, float))),
                               default=float("nan"))}
    (sortie / "moniteur.html").write_text(page_html(alertes, t, res["infos"], cout, genere, res.get("n_book", 270)),
                                          encoding="utf-8")
    resume = {"genere": genere, "infos": res["infos"], "n_alertes": int(len(alertes)),
              "chasse": alertes.loc[alertes["chasse"], "ticker"].tolist(),
              "contre": alertes.loc[alertes["contre"] | alertes["contre_7j"], "ticker"].tolist(),
              "publication_14j": int(alertes["publication_14j"].sum()),
              "seuils": {"z28": SEUIL_Z28, "z7": SEUIL_Z7, "jours_publication": JOURS_PUBLICATION},
              "cout_des_reponses_lues": cout, "bilan_telechargement": bilan}
    (sortie / "resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return resume


def reponses_archivees(manifeste: Path | None = None, racine: Path | None = None) -> dict[str, tuple[dict, pd.DataFrame]]:
    """Par source, l'enveloppe de la dernière réponse et la table de toutes les réponses de la même exécution."""
    manifeste, racine = manifeste or MANIFESTE, racine or ARCHIVE
    out = {}
    for nom, ls in derniere_archive(manifeste, racine).items():
        lus = [lire_reponse(racine / l["fichier"]) for l in ls]
        quot = pd.concat([q for _, q in lus], ignore_index=True)
        quot = quot.groupby(["date", "ticker"], as_index=False)["depense"].sum(min_count=1)
        env = dict(lus[-1][0])
        env["debut"] = min(e["debut"] for e, _ in lus)
        env["quand"] = min(e["quand"] for e, _ in lus)
        env["execution"] = ls[-1]["execution"]
        out[nom] = (env, quot)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", action="store_true", help="aucun réseau : dernière réponse archivée de chaque source")
    ap.add_argument("--devis-seulement", action="store_true", help="devis gratuits et garde-fous, aucun achat")
    ap.add_argument("--sources", nargs="*", default=list(SOURCES))
    a = ap.parse_args(argv)
    bilan = None
    if not a.cache:
        execution = maintenant().isoformat(timespec="seconds")
        bilan = telecharger(a.sources, execution, devis_seulement=a.devis_seulement)
        print(json.dumps({k: v for k, v in bilan.items() if k != "appels"}, ensure_ascii=False, default=str))
        if a.devis_seulement:
            return 0
    res = mesurer(reponses_archivees())
    resume = ecrire_sorties(res, bilan)
    print(f"moniteur : {SORTIE / 'moniteur.html'}")
    print(f"chasse : {', '.join(resume['chasse']) or 'aucune'} ; contre : {', '.join(resume['contre']) or 'aucune'} ; "
          f"publications sous {JOURS_PUBLICATION} j : {resume['publication_14j']}")
    for nom, i in res["infos"].items():
        print(f"{nom} : données au {i['jour_donnee']}, {i['n_mesures']}/{i['n_couverts']} lignes mesurées, "
              f"révision contre l'archive {json.dumps(i['revision_contre_archive'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
