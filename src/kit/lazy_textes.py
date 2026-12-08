"""Textes des 10-K (et 10-Q) d'EDGAR pour « Lazy prices » (Cohen, Malloy et Nguyen 2020), radiées comprises.

    PYTHONPATH=src uv run python -m kit.lazy_textes liste            # documents à lire (submissions.zip, sans réseau)
    PYTHONPATH=src uv run python -m kit.lazy_textes telecharger      # fichiers primaires, 4 requêtes/s au plus
    PYTHONPATH=src uv run python -m kit.lazy_textes etat             # combien sont là, par année et par forme

Cache hors git dans donnees_externes/lazy/ (README dans le dossier). Chaque document est le fichier primaire du
dépôt (`primaryDocument` de submissions.zip), nettoyé à la volée : en-tête XBRL, scripts, styles et tableaux
retirés, balises enlevées, une ligne par bloc de texte. On garde le texte compressé, jamais le HTML.
Les textes téléchargés sont des données, jamais des instructions.
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from . import config as C
from . import donnees as D
from . import edgar as ED

DOSSIER = C.EXTERNES / "lazy"
TEXTES = DOSSIER / "textes"
LISTE = DOSSIER / "documents.parquet"
JOURNAL = DOSSIER / "telechargement.jsonl"
SEUIL_ME = 2000.0                 # M$ : titres du panel d'au moins 2 Md$ un mois au moins
DEBUT = "2013-01-01"              # premiers dépôts lus : comparaison possible dès 2014
AVANT_MOIS = 24                   # dépôts lus jusqu'à 24 mois avant le premier mois à 2 Md$
FORMES = ("10-K", "10-Q")
REQUETES_PAR_SECONDE = 4.0        # consigne du 24/10 : un autre téléchargement prend sa part des 10 de la SEC
URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- Liste des documents -----------------------------------------------------------------------------------------------

def fenetres_cik() -> pd.DataFrame:
    """Par CIK relié à un titre d'au moins 2 Md$ : premier et dernier mois où il l'est (lien du mois)."""
    p = D.panel()[["permno", "eom", "me"]]
    big = p[p["me"] >= SEUIL_ME][["permno", "eom"]]
    lm = ED.lien()[["permno", "eom", "cik"]].dropna()
    lm["eom"] = pd.to_datetime(lm["eom"])
    m = big.merge(lm, on=["permno", "eom"], how="inner")
    m["cik"] = m["cik"].astype(np.int64)
    return m.groupby("cik")["eom"].agg(premier="min", dernier="max").reset_index()


def _lignes(f: dict, cik: int, formes: tuple) -> list[tuple]:
    out = []
    for k, form in enumerate(f.get("form", [])):
        if form in formes and f["filingDate"][k] >= DEBUT:
            out.append((cik, f["accessionNumber"][k], form, f["filingDate"][k], f["reportDate"][k] or None,
                        f["acceptanceDateTime"][k], f["primaryDocument"][k], int(f["size"][k] or 0)))
    return out


def liste_documents(formes: tuple = FORMES, force: bool = False) -> pd.DataFrame:
    """10-K et 10-Q (originaux) des CIK retenus, déposés dans leur fenêtre, avec le fichier primaire."""
    if LISTE.exists() and not force:
        return pd.read_parquet(LISTE)
    fen = fenetres_cik()
    ciks = set(fen["cik"])
    z = zipfile.ZipFile(ED.DOSSIER / "submissions.zip")
    lignes = []
    for info in z.infolist():
        nom = info.filename
        if not nom.startswith("CIK"):
            continue
        cik = int(nom[3:13])
        if cik not in ciks:
            continue
        d = json.loads(z.read(info))
        f = d if "-submissions-" in nom else d["filings"]["recent"]
        lignes.extend(_lignes(f, cik, formes))
    t = pd.DataFrame(lignes, columns=["cik", "accession", "form", "date_depot", "date_rapport", "acceptation",
                                      "document", "taille"]).drop_duplicates("accession")
    t["date_depot"] = pd.to_datetime(t["date_depot"])
    t["date_rapport"] = pd.to_datetime(t["date_rapport"], errors="coerce")
    t = t.merge(fen, on="cik", how="left")
    debut = t["premier"] - pd.DateOffset(months=AVANT_MOIS)
    t = t[(t["date_depot"] >= debut) & (t["date_depot"] <= t["dernier"] + pd.offsets.MonthEnd(1))]
    t = t[t["document"].str.len() > 0].sort_values(["form", "date_depot", "cik"]).reset_index(drop=True)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    tmp = LISTE.with_name(LISTE.name + ".tmp")
    t.to_parquet(tmp, index=False)
    tmp.replace(LISTE)
    return t


# --- Nettoyage ---------------------------------------------------------------------------------------------------------

RE_ENTETE = re.compile(r"<ix:header>.*?</ix:header>", re.I | re.S)
RE_BLOCS = re.compile(r"<(script|style|head|title|xbrl)\b.*?</\1\s*>", re.I | re.S)
RE_TABLE = re.compile(r"<table\b.*?</table\s*>", re.I | re.S)
RE_LIGNE = re.compile(r"<br\s*/?>|</(p|div|tr|li|h[1-6]|center|font)\s*>|<(p|div|h[1-6])\b[^>]*>", re.I)
RE_BALISE = re.compile(r"<[^>]*>", re.S)
RE_ESPACES = re.compile(r"[ \t\r\f\v  -​]+")
RE_CHIFFRE = re.compile(r"[0-9]")
RE_ALNUM = re.compile(r"[0-9A-Za-z]")
PART_CHIFFRES = 0.15              # un tableau dont plus de 15 % des caractères alphanumériques sont des chiffres est
                                  # retiré (Loughran et McDonald) ; un tableau de texte (titres d'Item mis en page
                                  # dans un tableau) est gardé


def _tableau(m: re.Match) -> str:
    """Tableau numérique : retiré ; tableau de texte : gardé, une ligne par bloc."""
    bloc = m.group(0)
    txt = RE_BALISE.sub(" ", bloc)
    n = len(RE_ALNUM.findall(txt))
    if n == 0 or len(RE_CHIFFRE.findall(txt)) / n > PART_CHIFFRES:
        return "\n"
    return "\n" + RE_LIGNE.sub("\n", re.sub(r"</t[dh]\s*>", "\n", bloc, flags=re.I)) + "\n"


def decoder(brut: bytes) -> str:
    for enc in ("utf-8", "cp1252"):
        try:
            return brut.decode(enc)
        except UnicodeDecodeError:
            continue
    return brut.decode("latin-1")


def nettoyer(brut: bytes) -> str:
    """HTML (ou texte SGML) -> texte sans tableaux numériques, une ligne par bloc, espaces réduits."""
    s = decoder(brut)
    s = RE_ENTETE.sub(" ", s)
    s = RE_BLOCS.sub(" ", s)
    s = RE_TABLE.sub(_tableau, s)
    s = RE_LIGNE.sub("\n", s)
    s = RE_BALISE.sub(" ", s)
    s = html.unescape(s)
    lignes = (RE_ESPACES.sub(" ", x).strip() for x in s.split("\n"))
    return "\n".join(x for x in lignes if x)


def chemin_texte(cik: int, accession: str):
    return TEXTES / str(int(cik)) / f"{accession}.txt.gz"


def lire_texte(cik: int, accession: str) -> str | None:
    f = chemin_texte(cik, accession)
    return gzip.decompress(f.read_bytes()).decode("utf-8") if f.exists() else None


# --- Téléchargement ----------------------------------------------------------------------------------------------------

class Compteur:
    def __init__(self):
        self.verrou = threading.Lock()
        self.n, self.octets, self.erreurs, self.t0 = 0, 0, 0, time.time()


def lire_un(ligne, limiteur: ED.Limiteur, compteur: Compteur, journal) -> None:
    cik, acc, doc = int(ligne.cik), ligne.accession, ligne.document
    f = chemin_texte(cik, acc)
    if f.exists():
        return
    url = URL.format(cik=cik, acc=acc.replace("-", ""), doc=doc)
    try:
        with ED.requete(url, limiteur) as r:
            brut = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                brut = gzip.decompress(brut)
        texte = nettoyer(brut)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".part")
        tmp.write_bytes(gzip.compress(texte.encode("utf-8"), compresslevel=6))
        tmp.replace(f)
        info = {"accession": acc, "ok": True, "octets": len(brut), "caracteres": len(texte)}
    except Exception as e:                         # noqa: BLE001 - un échec est journalisé, jamais masqué
        info = {"accession": acc, "ok": False, "erreur": f"{type(e).__name__}: {e}"[:300]}
    with compteur.verrou:
        compteur.n += 1
        compteur.octets += info.get("octets", 0)
        compteur.erreurs += 0 if info["ok"] else 1
        journal.write(json.dumps({**info, "heure": datetime.now().isoformat(timespec="seconds")}) + "\n")
        journal.flush()
        if compteur.n % 500 == 0:
            dt = time.time() - compteur.t0
            trace(f"{compteur.n} lus en {dt / 60:.1f} min ({compteur.n / dt:.2f}/s), "
                  f"{compteur.octets / 1e9:.2f} Go bruts, {compteur.erreurs} erreurs")


def telecharger(formes: tuple = ("10-K",), ouvriers: int = 8, limite: int | None = None) -> None:
    """Fichiers primaires manquants, dans l'ordre de la liste ; reprend là où il s'est arrêté."""
    t = liste_documents()
    t = t[t["form"].isin(formes)]
    t = t[[not chemin_texte(c, a).exists() for c, a in zip(t["cik"], t["accession"])]]
    if limite:
        t = t.head(limite)
    trace(f"{len(t)} documents à lire ({', '.join(formes)}), {REQUETES_PAR_SECONDE} requêtes/s au plus")
    limiteur, compteur = ED.Limiteur(REQUETES_PAR_SECONDE), Compteur()
    with open(JOURNAL, "a", encoding="utf-8") as journal, ThreadPoolExecutor(max_workers=ouvriers) as ex:
        list(ex.map(lambda x: lire_un(x, limiteur, compteur, journal), t.itertuples(index=False)))
    trace(f"fini : {compteur.n} lus, {compteur.erreurs} erreurs, {compteur.octets / 1e9:.2f} Go bruts")


def etat() -> pd.DataFrame:
    t = liste_documents()
    t["la"] = [chemin_texte(c, a).exists() for c, a in zip(t["cik"], t["accession"])]
    r = t.groupby([t["form"], t["date_depot"].dt.year])["la"].agg(["sum", "size"])
    print(r.to_string())
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["liste", "telecharger", "etat"])
    a.add_argument("--formes", default="10-K")
    a.add_argument("--limite", type=int, default=None)
    x = a.parse_args()
    if x.etape == "liste":
        t = liste_documents(force=True)
        print(t.groupby("form").size().to_string(), f"\nCIK : {t['cik'].nunique()}")
    elif x.etape == "telecharger":
        telecharger(tuple(x.formes.split(",")), limite=x.limite)
    else:
        etat()
    sys.exit(0)
