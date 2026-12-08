"""Carbon Arc : catalogue des actifs retenus, client REST, stockage local, lecture point-in-time.

Rien ici n'a tourné contre la vraie plateforme (le compte n'est pas activé le 24/10/2026).
Les routes viennent de la spécification OpenAPI publique (https://api.carbonarc.co/openapi.json)
et du SDK `carbonarc` 1.1.20. Ce qu'il faudra confirmer le premier jour est listé dans
`A_CONFIRMER`, et rappelé dans docs/carbon-arc.md.

Règles tenues par ce module :
- le jeton se lit dans la variable d'environnement CARBONARC_TOKEN, jamais dans le code ;
- un achat (`acheter`) est refusé si le devis dépasse `prix_max` (0 par défaut) ;
- une valeur n'est rendue à la date t que si sa date de disponibilité est <= t,
  et une valeur révisée après t n'est pas rendue (voir `connu_a`).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config as C

VAR_JETON = "CARBONARC_TOKEN"
VAR_HOTE = "CARBONARC_HOST"
HOTE_DEFAUT = "https://api.carbonarc.co"
DOSSIER = C.EXTERNES / "carbon_arc"      # gitignoré

# Classes de survivance de la section 6.3 des instructions.
IMMUNE = "immune"
CROSSWALK = "crosswalk-only"
UNIVERS = "universe-level"

A_CONFIRMER = [
    # Levés le 24/10/2026 (voir docs/carbon-arc.md, section 9) : jeton Bearer, route de devis /v2/framework/order,
    # identifiants d'insight et d'entité, colonnes des tables, absence de colonne de version dans un framework.
    "CA0031 est bloqué pour ce compte (Enterprise seulement) : demander l'accès ou s'en passer.",
    "Extraction en masse (Block) : 403 sur app.carbonarc.co avec ce jeton ; 400 000 $ par an au catalogue pour CA0056.",
    "Prix : plancher 4,99 jetons par commande plus environ 0,0009 jeton par ligne brute (ticker, jour, mode de paiement).",
    "Révisions : panel repondéré chaque mois par le fournisseur, série réémise le 2026-10-13 ; aucun millésime livré.",
    "Unité du délai (jours calendaires ou ouvrés) et délai par métrique : toujours non précisés pour CA0056.",
    "Carte des entités : ticker et FIGI seulement, ni nom de société, ni CIK, ni PERMNO.",
]


@dataclass(frozen=True)
class Actif:
    """Fiche d'un actif Carbon Arc, recopiée du classeur de tri (sauf `survie` et `versionne`)."""

    id: str
    nom: str
    fournisseur: str
    cle_entite: str
    debut: str                      # début d'historique, 'AAAA-MM' ou 'AAAA'
    frequence: str
    delai_jours: int | None         # None : à lire dans la fiche avant tout usage
    verdict: str                    # verdict du classeur (CORE, USABLE, QUERY, ...)
    survie: str                     # NOTRE jugement : le classeur ne donne pas de colonne de survivance
    fin: str | None = None
    delais_par_metrique: dict[str, int] = field(default_factory=dict)
    versionne: bool | None = None   # None : inconnu, à lire dans le dictionnaire de données
    note: str = ""


ACTIFS: dict[str, Actif] = {a.id: a for a in [
    Actif("CA0056", "Credit Card - US Complete Panel", "Facteus", "ticker + commerçant", "2019", "quotidienne", 3,
          "CORE", CROSSWALK, note="Les cartes de commerçants disparus restent enregistrées ; c'est la carte des entités qui est actuelle."),
    Actif("CA0031", "Credit Card - US and CAN General Panel", "Drop Technologies", "ticker + commerçant", "2015", "hebdomadaire (historique)", 7,
          "CORE", CROSSWALK, fin="2025", note="Seul panel carte de 2015. S'arrête en 2025 : ne couvre pas la fin de la fenêtre de test."),
    Actif("CA0028", "Credit Card - US Detailed Panel", "(non précisé)", "ticker + commerçant", "2019-01", "hebdomadaire (historique)", 7,
          "CORE", CROSSWALK, fin="2025-08", note="Sert à recouper CA0056 et CA0031, pas de signal seul."),
    Actif("CA0058", "Credit Card - Health Spend", "(non précisé)", "ticker + commerçant", "2017", "quotidienne", 5,
          "CORE", CROSSWALK, note="Santé et bien-être seulement : un sleeve, pas un signal d'ensemble."),
    Actif("CA0058G", "Credit Card - US Private Label", "(non précisé)", "commerçant (ticker non précisé)", "2015-04", "quotidienne", 1,
          "QUERY", CROSSWALK, note="Sur le papier le meilleur : 2015, T+1. Clé d'entité à faire confirmer avant tout."),
    Actif("CA006", "Receipt", "(non précisé)", "ticker + commerçant", "2018", "hebdomadaire (historique)", None,
          "USABLE", CROSSWALK, fin="2024", note="Se termine en 2024 ; délai 'None (historic)'. Entraînement seulement."),
    Actif("CA0029", "POS - Convenience Stores", "PDI Technologies", "ticker + commerçant", "2019", "quotidienne (agrégée hebdo)", 1,
          "CORE", CROSSWALK, note="Tabac, boissons, boissons énergisantes."),
    Actif("CA0047", "POS - Supermarket", "(non précisé)", "marque / société / catégorie", "2007", "quotidienne", 7,
          "USABLE", CROSSWALK, note="1,2 k magasins d'un détaillant : très étroit, crosswalk à construire."),
    Actif("CA0060", "Foot Traffic", "PassBy", "magasin -> POI -> société", "2019", "quotidienne", 5,
          "USABLE", CROSSWALK, note="La jointure POI -> ticker est le travail difficile (CA001 sert de table de passage)."),
    Actif("CA0030", "Clickstream", "(non précisé)", "URL/domaine -> société", "2020", "quotidienne", 1,
          "USABLE", CROSSWALK, note="Un an d'historique avant 2021 : confirmation seulement."),
    Actif("CA0035", "Financial News & Data (Benzinga)", "Benzinga", "ticker (Wilshire 5000 + 1 000)", "2011", "hebdomadaire", 1,
          "CORE", CROSSWALK, note="Calendriers de résultats, consensus d'analystes, notations. Date au jour, pas d'heure : exploitable à t+1 ouverture."),
    Actif("CA0032", "Financial Filing Forms (SEC EDGAR)", "SEC EDGAR", "CIK", "2012", "flux", 1,
          "CORE", IMMUNE, note="EDGAR ne retire rien quand une société disparaît. Passer par le CIK, jamais par le ticker."),
    Actif("CA0065C", "Company Reported Actuals", "Fiscal AI", "société / ticker / marque", "2015", "trimestrielle", 1,
          "CORE", CROSSWALK, note="Disponible le lendemain de la publication de la société : donne le réalisé (ventes, KPI de segment)."),
    Actif("CA0038", "Financial Reporting", "(non précisé)", "société / ticker", "2008", "trimestrielle", 90,
          "USABLE", UNIVERS, note="850 sociétés cotées seulement : univers de départ = sociétés présentes aujourd'hui, probablement."),
    Actif("CA0065S", "Stock Prices", "Fiscal AI", "société / ticker", "1990", "quotidienne", 1,
          "USABLE", CROSSWALK, note="Recoupement des rendements, pas un signal."),
    Actif("CA0043A", "Job Openings", "PredictLeads", "société + marque", "2017", "hebdomadaire", None,
          "USABLE", CROSSWALK, note="Mise à jour 'bimensuelle' : délai à lire dans la fiche."),
]}


# ---------------------------------------------------------------------------
# Client REST
# ---------------------------------------------------------------------------
class ErreurCarbonArc(RuntimeError):
    """Erreur de communication ou refus de sécurité du client."""


Transport = Callable[[str, str, dict | None, dict | None, dict], object]


def _transport_http(methode: str, url: str, params: dict | None, corps: dict | None, entetes: dict):
    """Transport réel (urllib, sans dépendance). Remplaçable en test."""
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    donnees = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(url, data=donnees, method=methode, headers=entetes)
    try:
        with urllib.request.urlopen(req, timeout=120) as rep:
            texte = rep.read().decode()
    except urllib.error.HTTPError as e:
        raise ErreurCarbonArc(f"{methode} {url} -> HTTP {e.code}") from e
    return json.loads(texte) if texte else {}


class ClientCarbonArc:
    """Client minimal de l'API v2. Le jeton vient de l'environnement ou de l'appelant, jamais du code."""

    def __init__(self, jeton: str | None = None, hote: str | None = None, transport: Transport | None = None,
                 pause: Callable[[float], None] = time.sleep):
        self._jeton = jeton or os.environ.get(VAR_JETON)
        if not self._jeton:
            raise ErreurCarbonArc(f"Jeton absent : exporte {VAR_JETON} dans l'environnement (voir docs/carbon-arc.md).")
        self.hote = (hote or os.environ.get(VAR_HOTE) or HOTE_DEFAUT).rstrip("/")
        self._transport = transport or _transport_http
        self._pause = pause

    def _appel(self, methode: str, chemin: str, params: dict | None = None, corps: dict | None = None):
        entetes = {"Authorization": f"Bearer {self._jeton}", "Accept": "application/json",
                   "Content-Type": "application/json", "User-Agent": "kit-finale-mcgill/0.1"}
        return self._transport(methode, f"{self.hote}{chemin}", params, corps, entetes)

    # --- tâches asynchrones : enveloppe {job_id, state} suivie sur /v2/query-jobs/{id}
    def _attendre(self, rep, rappeler: Callable[[str], object], delai_max: float = 600.0):
        debut = time.monotonic()
        while isinstance(rep, dict) and "job_id" in rep and "state" in rep:
            etat = rep["state"]
            if etat in ("failed", "cancelled"):
                raise ErreurCarbonArc(f"tâche {rep['job_id']} : {etat}")
            if etat == "done":
                return rappeler(rep["job_id"])
            if time.monotonic() - debut > delai_max:
                raise ErreurCarbonArc(f"tâche {rep['job_id']} : délai dépassé")
            self._pause(max(rep.get("poll_after_ms", 1000), 200) / 1000)
            rep = self._appel("GET", f"/v2/query-jobs/{rep['job_id']}")
        return rep

    # --- découverte (lecture seule, sans coût)
    def lire(self, chemin: str, params: dict | None = None):
        """GET brut sur une route de l'API (découverte, ontologie)."""
        return self._appel("GET", chemin, params)

    def entites(self, insight_id: int, representation: str = "ticker", taille: int = 100) -> list[dict]:
        """Carte des entités d'un insight : toutes les pages de /v2/ontology/entities (lecture seule, gratuit)."""
        sortie, page = [], 1
        while True:
            r = self._appel("GET", "/v2/ontology/entities", {"insight_id": insight_id, "entity_representation": representation,
                                                            "size": taille, "page": page, "version": "latest"})
            sortie += r["entities"]
            if page >= r["pages"]:
                return sortie
            page += 1
            self._pause(1.0)

    def catalogue(self):
        return self._appel("GET", "/v2/library/data")

    def fiche(self, actif: str):
        return self._appel("GET", f"/v2/library/data/{actif}")

    def dictionnaire(self, actif: str, entity_topic_id: int | None = None):
        return self._appel("GET", f"/v2/library/data/{actif}/data-dictionary", {"entity_topic_id": entity_topic_id})

    def calendrier_mises_a_jour(self, actif: str):
        return self._appel("GET", f"/v2/library/schedule/{actif}")

    def coupes_bulk(self, actif: str):
        """Coupes et délais livrés en extraction en masse (Block)."""
        return self._appel("GET", f"/v2/block/datasets/{actif}/cuts")

    def carte_des_entites(self):
        return self._appel("GET", "/v2/ontology/entity-map")

    def solde(self):
        return self._appel("GET", "/v2/clients/payments/balance-summary")

    # --- frameworks : (entités, insight, filtres, agrégat)
    @staticmethod
    def construire_framework(entites, insight_id: int, filtres: dict, agregat: str | None = None) -> dict:
        """Charge utile d'un framework (même forme que `build_framework` du SDK)."""
        if agregat not in (None, "sum", "mean", "count_distinct", "max", "latest"):
            raise ValueError(f"agrégat inconnu : {agregat!r}")
        if isinstance(entites, str):                 # joker sur une représentation, ex. "ticker" (coûteux)
            entites = {"carc_name": "*", "representation": entites}
        return {"entities": entites, "insight": {"insight_id": insight_id}, "filters": filtres, "aggregate": agregat}

    def devis(self, framework: dict) -> dict:
        """Prix et nombre de lignes estimé, sans rien acheter (route du SDK, à confirmer)."""
        corps = {"framework": framework}
        rep = self._appel("POST", "/v2/framework/order", {"poll": "true"}, corps)
        return self._attendre(rep, lambda j: self._appel("POST", "/v2/framework/order", {"poll": "true", "job_id": j}, corps))


    def acheter(self, framework: dict, prix_max: float = 0.0) -> dict:
        """Passe la commande, seulement si le devis est connu et <= prix_max."""
        d = self.devis(framework)
        prix = d.get("price")
        if prix is None or not d.get("valid", True):
            raise ErreurCarbonArc(f"devis inutilisable, aucun achat : {d}")
        if prix > prix_max:
            raise ErreurCarbonArc(f"devis {prix} > prix_max {prix_max}, aucun achat")
        corps = {"order": {"frameworks": [framework]}}
        rep = self._appel("POST", "/v2/framework/buy", {"poll": "true"}, corps)
        return self._attendre(rep, lambda j: self._appel("POST", "/v2/framework/buy", {"poll": "true", "job_id": j}, corps))

    def statut(self, framework_id: str):
        return self._appel("GET", "/v2/framework/framework-status", {"framework_id": framework_id})

    def donnees(self, framework_id: str) -> pd.DataFrame:
        """Table complète d'un framework acheté (colonnes réelles à confirmer)."""
        chemin = f"/v2/framework/{framework_id}/data"
        params = {"data_type": "dataframe", "fetch_all": "true", "poll": "true"}
        rep = self._appel("GET", chemin, params)
        rep = self._attendre(rep, lambda j: self._appel("GET", chemin, {**params, "job_id": j}))
        df = pd.DataFrame(rep.get("data", {}))
        return df


# ---------------------------------------------------------------------------
# Stockage local (gitignoré) : un dossier par actif, des Parquet et un fichier de provenance
# ---------------------------------------------------------------------------
def dossier_actif(actif: str, racine: Path | None = None) -> Path:
    return (racine or DOSSIER) / actif


def enregistrer(df: pd.DataFrame, actif: str, source: str, nom: str = "donnees", racine: Path | None = None) -> Path:
    """Écrit `df` en Parquet et note d'où il vient et quand il a été téléchargé.

    La date de téléchargement n'est PAS une date de publication : elle ne sert qu'à rappeler que
    la table est un millésime courant (instructions 7, cas 3).
    """
    d = dossier_actif(actif, racine)
    d.mkdir(parents=True, exist_ok=True)
    chemin = d / f"{nom}.parquet"
    tmp = chemin.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, chemin)
    prov = {"actif": actif, "source": source, "telecharge_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "lignes": int(len(df)), "colonnes": list(map(str, df.columns))}
    (d / f"{nom}.provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1))
    return chemin


def charger(actif: str, nom: str = "donnees", racine: Path | None = None) -> pd.DataFrame:
    chemin = dossier_actif(actif, racine) / f"{nom}.parquet"
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} absent : télécharger ou importer d'abord (docs/carbon-arc.md)")
    return pd.read_parquet(chemin)


def importer_fichier(fichier: Path, actif: str, nom: str = "donnees", racine: Path | None = None) -> Path:
    """Range un export fait à la main (CSV ou Parquet) dans le stockage local."""
    fichier = Path(fichier)
    if fichier.suffix == ".parquet":
        df = pd.read_parquet(fichier)
    elif fichier.suffix in (".csv", ".gz"):
        df = pd.read_csv(fichier)
    else:
        raise ValueError(f"format non géré : {fichier.suffix}")
    return enregistrer(df, actif, source=f"export manuel {fichier.name}", nom=nom, racine=racine)


# ---------------------------------------------------------------------------
# Lecture point-in-time
# ---------------------------------------------------------------------------
def ajouter_disponibilite(df: pd.DataFrame, actif: str | Actif, col_date: str = "date",
                          col_publication: str | None = None, col_metrique: str | None = None,
                          delai_jours: int | None = None) -> pd.DataFrame:
    """Ajoute `date_dispo` : le premier jour où la valeur est connue (fin de journée).

    Le délai vient, par ordre de priorité, de `delai_jours`, de `Actif.delais_par_metrique`
    (clé = valeur de `col_metrique`), puis de `Actif.delai_jours`. Si l'actif a une date de
    publication réelle (`col_publication`), la disponibilité est la plus tardive des deux :
    on ne se fie jamais à une publication plus précoce que le délai documenté.
    Un délai inconnu lève une erreur : on ne devine pas.
    """
    fiche = ACTIFS[actif] if isinstance(actif, str) else actif
    obs = pd.to_datetime(df[col_date]).dt.normalize()
    if delai_jours is not None:
        delai = pd.Series(delai_jours, index=df.index)
    elif col_metrique and fiche.delais_par_metrique:
        delai = df[col_metrique].map(fiche.delais_par_metrique)
        if delai.isna().any():
            manquantes = sorted(map(str, df.loc[delai.isna(), col_metrique].unique()))
            raise ValueError(f"{fiche.id} : délai inconnu pour les métriques {manquantes}")
    elif fiche.delai_jours is not None:
        delai = pd.Series(fiche.delai_jours, index=df.index)
    else:
        raise ValueError(f"{fiche.id} : délai de publication inconnu, à lire dans la fiche avant usage")
    dispo = obs + pd.to_timedelta(delai.astype(int), unit="D")
    if col_publication is not None:
        dispo = pd.concat([dispo, pd.to_datetime(df[col_publication]).dt.normalize()], axis=1).max(axis=1)
    return df.assign(date_dispo=dispo)


def connu_a(df: pd.DataFrame, date, col_dispo: str = "date_dispo", col_cle: str | list[str] | None = None,
            col_version: str | None = None, col_maj: str | None = None, revisions: str = "exclure") -> pd.DataFrame:
    """Ce qui était connu à la fin du jour `date`.

    - `date_dispo <= date` toujours.
    - Si la table garde plusieurs versions d'une même clé (`col_version` = horodatage de version),
      on rend la dernière version <= date pour chaque `col_cle`. C'est la seule reconstruction exacte.
    - Si on n'a que la dernière version avec sa date de mise à jour (`col_maj`), une ligne mise à
      jour après `date` a changé de valeur depuis : `revisions="exclure"` la retire,
      `"ignorer"` la garde (fuite possible, à déclarer), `"refuser"` lève une erreur.
    """
    t = pd.Timestamp(date).normalize()
    sous = df[pd.to_datetime(df[col_dispo]) <= t]
    if col_version is not None:
        if col_cle is None:
            raise ValueError("col_cle est obligatoire avec col_version")
        sous = sous[pd.to_datetime(sous[col_version]) <= t]
        sous = sous.sort_values(col_version).groupby(col_cle, sort=False).tail(1)
    elif col_maj is not None:
        revisee = pd.to_datetime(sous[col_maj]) > t
        if revisions == "refuser" and revisee.any():
            raise ValueError(f"{int(revisee.sum())} lignes révisées après {t.date()}")
        if revisions == "exclure":
            sous = sous[~revisee]
        elif revisions != "ignorer":
            raise ValueError(f"revisions inconnu : {revisions!r}")
    return sous.copy()
