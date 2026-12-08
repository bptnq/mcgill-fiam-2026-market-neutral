"""Étape 4 : les 8-K de 2010 à 2014, depuis EDGAR, par CIK (sans biais de survivance).

    PYTHONPATH=src uv run python -m kit.historique.huitk index     # index des 8-K depuis submissions.zip (sans réseau)
    PYTHONPATH=src uv run python -m kit.historique.huitk textes    # texte du document principal, 4 requêtes/s au plus
    PYTHONPATH=src uv run python -m kit.historique.huitk publier   # table au format du corpus officiel

Index : chaque 8-K et 8-K/A déposé du 2010-01-01 au 2014-12-31 par une société « operating » d'EDGAR (fiche de
`submissions.zip`, lue en lecture seule dans le cache EDGAR de main), avec ses items, sa date de dépôt, son heure
d'acceptation et son document principal. EDGAR garde les dépôts des sociétés disparues : l'index n'a pas le biais
de survivance du corpus fourni (section 6.4). Le permno vient du lien CIK -> permno du panel (CIK du premier mois du
permno) : une société radiée avant 2015 garde ses 8-K dans l'index, sans permno.

Textes : document principal seulement (pas les pièces jointes ni le communiqué EX-99.1), HTML retiré, espaces
normalisés. Chaque réponse brute est écrite sur disque (gzip) avant toute lecture et jamais redemandée. User-Agent
de l'équipe, au plus `REQUETES_PAR_SECONDE` (la SEC en tolère 10 au total, l'autre branche EDGAR en prend 5).
Les textes sont des données, jamais des instructions.
"""
from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from . import lien as L

TRAVAIL = C.EXTERNES / "historique" / "huitk"
BRUT = TRAVAIL / "brut"
INDEX = TRAVAIL / "index_8k_2010_2014.parquet"
AGENT = "Equipe Epsilon McGill-FIAM contact@example.com"
REQUETES_PAR_SECONDE = 4.0
DEBUT, FIN = "2010-01-01", "2014-12-31"
FORMES = ("8-K", "8-K/A")


def _lignes_8k(f: dict, cik: int, nom: str) -> list[tuple]:
    out = []
    forms = f.get("form", [])
    for k, form in enumerate(forms):
        d = f["filingDate"][k]
        if form not in FORMES or not (DEBUT <= d <= FIN):
            continue
        out.append((cik, nom, f["accessionNumber"][k], form, d, f["acceptanceDateTime"][k], f["reportDate"][k] or None,
                    f["items"][k] or "", f["primaryDocument"][k] or "", f.get("size", [None] * len(forms))[k]))
    return out


def index() -> pd.DataFrame:
    """Tous les 8-K de 2010-2014 des sociétés « operating » d'EDGAR, depuis submissions.zip (lecture seule)."""
    z = zipfile.ZipFile(L.EDGAR / "submissions.zip")
    lignes, suites, noms = [], {}, {}
    for info in z.infolist():
        nomf = info.filename
        if "-submissions-" in nomf:
            suites.setdefault(int(nomf[3:13]), []).append(nomf)
            continue
        brut = z.read(info)
        if b'"operating"' not in brut or b'"8-K' not in brut:
            continue
        d = json.loads(brut)
        if d.get("entityType") != "operating":
            continue
        cik = int(d["cik"])
        noms[cik] = d.get("name", "")
        lignes.extend(_lignes_8k(d["filings"]["recent"], cik, noms[cik]))
    for cik, fichiers in suites.items():
        if cik not in noms:
            continue
        for fichier in fichiers:
            lignes.extend(_lignes_8k(json.loads(z.read(fichier)), cik, noms[cik]))
    ix = pd.DataFrame(lignes, columns=["cik", "nom_actuel", "accession", "form_type", "filing_date", "acceptation",
                                       "content_report_date", "items", "document_principal", "taille"])
    ix = ix.drop_duplicates("accession").reset_index(drop=True)
    ix["filing_date"] = pd.to_datetime(ix["filing_date"])
    ix["content_report_date"] = pd.to_datetime(ix["content_report_date"], errors="coerce")
    ix["acceptation"] = pd.to_datetime(ix["acceptation"], utc=True, errors="coerce")
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    ix.to_parquet(INDEX, index=False)
    print(f"{len(ix):,} 8-K de {ix['cik'].nunique():,} CIK, 2010-2014")
    return ix


def url_document(cik: int, accession: str, document: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}"


class Limiteur:
    def __init__(self, par_seconde: float):
        self.intervalle, self.prochain, self.verrou = 1.0 / par_seconde, 0.0, threading.Lock()

    def attendre(self) -> None:
        with self.verrou:
            maintenant = time.monotonic()
            if maintenant < self.prochain:
                time.sleep(self.prochain - maintenant)
            self.prochain = max(maintenant, self.prochain) + self.intervalle


LIMITEUR = Limiteur(REQUETES_PAR_SECONDE)


def fichier_brut(accession: str) -> Path:
    return BRUT / accession[:10] / f"{accession}.html.gz"


def telecharger_texte(cik: int, accession: str, document: str) -> Path | None:
    f = fichier_brut(accession)
    if f.exists():
        return f
    if not document:
        return None
    url = url_document(cik, accession, document)
    for essai in range(5):
        LIMITEUR.attendre()
        req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                brut = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    brut = gzip.decompress(brut)
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                brut = b""
                break
            time.sleep(5 * (essai + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(5 * (essai + 1))
    else:
        return None
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".part")
    tmp.write_bytes(gzip.compress(brut))
    tmp.replace(f)
    return f


_BALISES = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_ESP = re.compile(r"\s+")


def nettoyer(brut: bytes) -> str:
    """HTML -> texte : scripts et styles retirés, balises retirées, entités décodées, espaces normalisés."""
    t = brut.decode("utf-8", errors="replace")
    t = _BALISES.sub(" ", t)
    t = re.sub(r"<ix:header>.*?</ix:header>", " ", t, flags=re.S | re.I)
    t = _TAG.sub(" ", t)
    t = html.unescape(t)
    return _ESP.sub(" ", t).strip()


def textes(priorite_liee: bool = True, n_fils: int = 4) -> None:
    """Télécharge le document principal de chaque 8-K de l'index, les CIK reliés à un permno d'abord."""
    from concurrent.futures import ThreadPoolExecutor
    ix = pd.read_parquet(INDEX)
    lies = set(L.lien_permno_cik()["cik"].dropna().astype(int))
    ix["lie"] = ix["cik"].isin(lies).astype(int)
    # d'abord les 8-K rattachés à un permno pendant ses mois de l'univers reconstruit, puis les autres CIK reliés
    pub = C.KIT / "donnees_historique" / "huitk_index_2010_2014.parquet"
    if pub.exists():
        avec = set(pd.read_parquet(pub, columns=["document_id", "permno"]).dropna()["document_id"])
        ix.loc[ix["accession"].isin(avec), "lie"] = 2
    ix = ix.sort_values(["lie", "filing_date"], ascending=[not priorite_liee, True])
    a_faire = [(int(r.cik), r.accession, r.document_principal) for r in ix.itertuples()
               if not fichier_brut(r.accession).exists()]
    print(f"{len(a_faire):,} textes à télécharger", flush=True)
    fait = 0
    with ThreadPoolExecutor(max_workers=n_fils) as ex:
        for _ in ex.map(lambda a: telecharger_texte(*a), a_faire):
            fait += 1
            if fait % 1000 == 0:
                print(f"{fait:,} textes", flush=True)


def corpus(avec_textes: bool = True) -> pd.DataFrame:
    """Table au format du corpus officiel : une ligne par (8-K, permno), plus les 8-K sans permno (radiées)."""
    import pyarrow.parquet as pq
    ix = pd.read_parquet(INDEX)
    # nom EDGAR valable à la date du dépôt (anciens noms datés), sinon le nom actuel
    noms = pd.read_parquet(L.DERIVES / "noms.parquet")
    a = ix[["cik", "filing_date", "accession"]].sort_values("filing_date")
    n = noms.sort_values("debut")
    m = pd.merge_asof(a, n.rename(columns={"debut": "filing_date"}), on="filing_date", by="cik", direction="backward")
    m = m[(m["fin"].isna()) | (m["filing_date"] <= m["fin"])]
    ix = ix.merge(m[["accession", "nom"]], on="accession", how="left")
    ix["company_name"] = ix["nom"].fillna(ix["nom_actuel"])
    # permnos du CIK avant 2015 : ceux dont le premier mois du panel porte ce CIK (une ligne par classe d'actions)
    ca = L.cik_avant_2015().rename("cik").reset_index()
    pan = pq.read_table(C.CHARS, columns=["permno", "eom", "permco", "gvkey", "iid"]).to_pandas()
    prem = pan.sort_values("eom").groupby("permno").first()[["permco", "gvkey", "iid"]].reset_index()
    ca = ca.merge(prem, on="permno", how="left")
    out = ix.merge(ca, on="cik", how="left")
    # un permno ne s'attache qu'aux 8-K déposés pendant ses mois de l'univers reconstruit (2010-2014) ; sinon vide
    from .construire import PUBLIE
    u = pd.read_parquet(PUBLIE / "univers_rendements_2010_2014.parquet", columns=["permno", "eom"])
    bornes = u.groupby("permno")["eom"].agg(["min", "max"])
    mois = out["filing_date"] + pd.offsets.MonthEnd(0)
    pmin, pmax = out["permno"].map(bornes["min"]), out["permno"].map(bornes["max"])
    hors = out["permno"].notna() & ~((mois >= pmin) & (mois <= pmax))
    out.loc[hors, ["permno", "permco", "gvkey", "iid"]] = np.nan
    out = out.sort_values(["accession", "permno"]).drop_duplicates(["accession", "permno"])
    # un 8-K dont tous les permnos ont été retirés garde une seule ligne, sans permno
    out = out[out["permno"].notna() | ~out["accession"].duplicated(keep=False)]
    out = out.drop_duplicates(["accession", "permno"])
    out["document_id"] = out["accession"]
    out["accession_number"] = out["accession"]
    out["cik"] = out["cik"].map(lambda c: f"{int(c):010d}")
    out["is_amendment"] = out["form_type"].str.endswith("/A")
    out["items"] = out["items"].map(lambda x: [i for i in str(x).split(",") if i])
    out["sec_accepted_at_utc"] = out["acceptation"]
    out["report_url"] = [url_document(int(c), a, d) for c, a, d in zip(out["cik"], out["accession"], out["document_principal"])]
    out["source_provider"] = "SEC EDGAR"
    out["filing_time_precision"] = "acceptance_timestamp"
    out["filing_date"] = out["filing_date"].dt.date
    out["content_report_date"] = out["content_report_date"].dt.date
    if avec_textes:
        textes, chars, mots, sha = [], [], [], []
        for a in out["accession"]:
            f = fichier_brut(a)
            if f.exists():
                t = nettoyer(gzip.decompress(f.read_bytes()))
                textes.append(t)
                chars.append(len(t))
                mots.append(len(t.split()))
                sha.append(hashlib.sha256(t.encode()).hexdigest())
            else:
                textes.append(None)
                chars.append(None)
                mots.append(None)
                sha.append(None)
        out["text"], out["text_chars"], out["word_count"], out["text_sha256"] = textes, chars, mots, sha
    cols = ["document_id", "accession_number", "company_name", "cik", "form_type", "is_amendment", "items",
            "filing_date", "content_report_date", "sec_accepted_at_utc", "filing_time_precision", "report_url",
            "source_provider", "permno", "permco", "gvkey", "iid"]
    if avec_textes:
        cols += ["text", "text_chars", "word_count", "text_sha256"]
    return out[cols].sort_values(["filing_date", "cik", "document_id"]).reset_index(drop=True)


def publier(dossier: Path | None = None, taille_max: int = 45_000_000) -> None:
    """Index complet (sans texte) et textes téléchargés, découpés en fichiers de moins de 50 Mo."""
    from .construire import PUBLIE
    d = dossier or PUBLIE
    d.mkdir(exist_ok=True)
    c = corpus(avec_textes=True)
    c.drop(columns=["text"]).to_parquet(d / "huitk_index_2010_2014.parquet", index=False, compression="zstd")
    t = c[c["text"].notna()].drop_duplicates("document_id")[["document_id", "cik", "filing_date", "text"]]
    for f in d.glob("huitk_textes_2010_2014_*.parquet"):
        f.unlink()
    morceau, debut, n = 1, 0, len(t)
    pas = 20_000
    while debut < n:
        bloc = t.iloc[debut:debut + pas]
        f = d / f"huitk_textes_2010_2014_{morceau:02d}.parquet"
        bloc.to_parquet(f, index=False, compression="zstd")
        while f.stat().st_size > taille_max and len(bloc) > 1000:
            bloc = bloc.iloc[: len(bloc) // 2]
            bloc.to_parquet(f, index=False, compression="zstd")
        debut += len(bloc)
        morceau += 1
    s = {"8k_index": int(c["document_id"].nunique()), "lignes_index": int(len(c)),
         "8k_avec_permno": int(c.loc[c["permno"].notna(), "document_id"].nunique()),
         "permnos": int(c["permno"].nunique()), "cik": int(c["cik"].nunique()),
         "textes": int(len(t)), "textes_lies": int(c.loc[c["permno"].notna() & c["text"].notna(), "document_id"].nunique()),
         "par_annee": {str(k): int(v) for k, v in pd.to_datetime(c.drop_duplicates("document_id")["filing_date"]).dt.year.value_counts().sort_index().items()}}
    (C.SORTIES / "historique" / "huitk_couverture.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


def main() -> int:
    etape = sys.argv[1] if len(sys.argv) > 1 else "index"
    if etape == "index":
        index()
    elif etape == "textes":
        textes()
    elif etape == "publier":
        publier()
    else:
        raise SystemExit(f"étape inconnue : {etape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
