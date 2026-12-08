"""Publications de résultats : calendrier point-in-time des 8-K item 2.02, et ce qu'elles pèsent.

    PYTHONPATH=src uv run python -m kit.evenements           # calendrier, couverture, fenêtres, décroissance, validation
    PYTHONPATH=src uv run python -m kit.evenements --test    # en plus, l'étude d'événement sur 2021-2026

Trois mesures, sorties dans sorties/evenements/ :

1. Calendrier. Les 8-K dont la liste `items` contient 2.02 (Results of Operations and Financial Condition),
   par permno, avec leur date de dépôt. Un 2.02 déposé moins de 30 jours après le précédent du même titre est un
   complément et sort. Couverture par trimestre et par année, dans l'univers du panel et dans l'univers vendable
   (capitalisation ≥ 500 M$), et biais de survivance du corpus (section 6.4) : couverture des titres qui
   quitteront le panel contre ceux qui y restent, et rendement des titres couverts contre les autres (6.3).
2. Fenêtres de résultats (point 6 de la revue du jury). Le rendement que le moteur a réellement compté, ligne par
   ligne et séance par séance (`res["lignes"]`), est classé selon que la séance tombe à 5 séances ou moins d'un
   jour 0 du titre. Coûts de transaction et d'emprunt relevés ligne par ligne pendant la simulation.
   Décroissance de l'alpha (point 5) : livre de chaque formation tenu sans retouche 1 à 63 séances.
3. Étude d'événement sur l'univers vendable. La règle de lecture est dans JOURNAL.md (2026-10-24), écrite avant
   le calcul ; la validation 2019-2020 se calcule seule, le test 2021-2026 seulement avec --test.

Convention de temps (sections 6.5 et 7). `filing_date` n'a pas d'heure. Un dépôt daté t n'est exploitable qu'à
l'ouverture de la première séance qui suit t ; les rendements étant de clôture à clôture, le livre qui s'en sert
se forme à la clôture de cette séance et gagne d'abord la séance d'après. Le « jour 0 » de l'étude
d'événement est la première séance à la date de dépôt ou après : c'est là que le prix réagit quand le
communiqué précède l'ouverture, le lendemain quand il suit la clôture. Le jour 0 sert à décrire et à
mesurer, jamais à trader : une position conditionnée par la réaction de +1 se forme à la clôture de +2.

Le jour 0 réalisé n'est pas connu avant le dépôt. Une stratégie qui se place avant la publication a besoin d'une
date prévue : `prevoir_dates` donne celle qu'on pouvait écrire un an plus tôt (dépôt du même trimestre l'année
précédente, plus 364 jours) et mesure son erreur.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from contextlib import contextmanager
from dataclasses import replace
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import backtest as B
from . import config as C
from . import couts as CO
from . import donnees as D
from .rapport import BLEU, GRIS, ORANGE

SORTIE = C.SORTIES / "evenements"
ITEM = "2.02"
ECART_MIN_JOURS = 30            # un 2.02 à moins de 30 jours du précédent est un complément
LARGEUR_FENETRE = 5             # fenêtre de résultats : du jour 0 - 5 au jour 0 + 5 séances
HORIZON_CONNU = 63              # au-delà de 63 séances de tout 2.02 du titre, sa date de résultats est inconnue
HORIZONS_DECROISSANCE = (1, 3, 5, 10, 21, 42, 63)
HORIZONS_DERIVE = (5, 10, 21, 42, 63)
RETARDS_FREQUENCE = {"quotidienne": 0, "hebdomadaire": 2, "mensuelle": 10}
ECRETAGE = 0.50                 # rendements quotidiens écrêtés à ±50 % (erreurs de données au-delà de 1 000 %)
ECRETAGE_MENSUEL = 1.00         # rendements mensuels du panel, pour le test de rendement de la section 6.3
RETARD_BETA = 30                # le bêta d'un événement finit 30 séances avant son jour 0
K_AVANT, K_APRES = 21, 63       # trajectoires de -21 à +63 séances
MIN_PAR_COTE = 5                # un mois n'entre dans la dérive qu'avec 5 réactions de chaque signe au moins
VALIDATION = ("2019-01-01", "2020-12-31")
TEST = (C.DEBUT_OOS, C.FIN_OOS)


# --- 1. Calendrier ------------------------------------------------------------------------------------------
#
# Interface de source. Le calendrier ne dépend que d'une table de publications brutes :
#     permno (int), filing_date (date de mise à disposition publique, sans heure), permco (int, facultatif),
#     form_type (texte, facultatif).
# Une source est une fonction sans argument qui renvoie cette table. Trois sont prévues :
# - `source_8k_fourni` : le corpus 8-K des organisateurs (biaisé vers les survivants, voir `survivance`) ;
# - `source_par_cle_datee` appliquée à EDGAR (CA0032, clé CIK) : sans biais de survivance côté texte ;
# - `source_par_cle_datee` appliquée à Benzinga (CA0035, clé ticker, étiquette de résultats).
# Pour reconstruire le calendrier : calendrier(source=..., nom="edgar"). Le reste du module (couverture,
# fenêtres, étude d'événement) lit le calendrier et ne change pas.
COLONNES_SOURCE = ("permno", "filing_date")


def lire_depots(force: bool = False) -> pd.DataFrame:
    """Dépôts 8-K portant l'item 2.02 : permno, permco, date de dépôt, formulaire (sans le texte)."""
    cache = C.CACHE / "depots_202.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    t = pq.read_table(C.HUITK, columns=["permno", "permco", "filing_date", "form_type", "items"]).to_pandas()
    a_202 = t["items"].map(lambda x: x is not None and ITEM in list(x))
    d = t.loc[a_202, ["permno", "permco", "filing_date", "form_type"]].copy()
    d["permno"] = d["permno"].astype(np.int64)
    d["permco"] = d["permco"].astype(np.int64)
    d["filing_date"] = pd.to_datetime(d["filing_date"])
    d = d.sort_values(["permno", "filing_date"]).reset_index(drop=True)
    C.CACHE.mkdir(exist_ok=True)
    d.to_parquet(cache, index=False)
    return d


def source_8k_fourni() -> pd.DataFrame:
    """Source par défaut : les 8-K item 2.02 du corpus fourni."""
    return lire_depots()


def source_par_cle_datee(publications: pd.DataFrame, lien: pd.DataFrame, cle: str) -> pd.DataFrame:
    """Rattache des publications identifiées par une clé externe (CIK, ticker) aux permnos, à la date de chacune.

    `publications` : colonnes [cle, filing_date] (et ce qu'on veut garder). Pour EDGAR (CA0032) : les 8-K dont
    les items contiennent 2.02, clé CIK, date d'acceptation par la SEC. Pour Benzinga (CA0035) : les lignes
    d'étiquette de résultats, clé ticker, date de l'événement.
    `lien` : table datée [cle, permno, debut, fin] (+ permco facultatif) ; une publication prend le permno dont
    l'intervalle contient sa date. Un ticker est réattribué après une radiation : sans dates, une jointure
    sur le ticker colle les publications d'une société sur les rendements d'une autre (section 6.4).
    Une publication sans lien valide à sa date sort, et le nombre de sorties est à publier.
    """
    p = publications.reset_index(drop=True).copy()
    p["filing_date"] = pd.to_datetime(p["filing_date"])
    p["_n"] = np.arange(len(p))
    lien = lien.copy()
    lien["debut"], lien["fin"] = pd.to_datetime(lien["debut"]), pd.to_datetime(lien["fin"])
    m = p.merge(lien, on=cle, how="inner")
    m = m[(m["filing_date"] >= m["debut"]) & (m["filing_date"] <= m["fin"])]
    if m["_n"].duplicated().any():
        raise ValueError(f"lien ambigu : une publication tombe dans deux intervalles de la même clé {cle}")
    garde = [c for c in m.columns if c not in ("debut", "fin", "_n")]
    return m[garde].sort_values(["permno", "filing_date"]).reset_index(drop=True)


def lien_cik_du_corpus() -> pd.DataFrame:
    """Lien CIK -> permno daté par le premier et le dernier dépôt du corpus fourni.

    Point de départ pour brancher EDGAR, pas une solution : il ne contient que les sociétés du corpus, donc les
    sorties manquantes resteront sans lien. Un lien complet doit venir d'une table qui couvre les radiées.
    """
    t = pq.read_table(C.HUITK, columns=["cik", "permno", "permco", "filing_date"]).to_pandas()
    t["filing_date"] = pd.to_datetime(t["filing_date"])
    g = t.groupby(["cik", "permno", "permco"])["filing_date"].agg(["min", "max"]).reset_index()
    return g.rename(columns={"min": "debut", "max": "fin"})


def verifier_source(dep: pd.DataFrame) -> pd.DataFrame:
    """Contrôle et normalise une table de publications brutes (voir l'interface en tête de section)."""
    manque = [c for c in COLONNES_SOURCE if c not in dep]
    if manque:
        raise ValueError(f"source de calendrier sans les colonnes {manque}")
    d = dep.copy()
    d["permno"] = d["permno"].astype(np.int64)
    d["filing_date"] = pd.to_datetime(d["filing_date"], format="mixed").dt.normalize()
    if d["filing_date"].isna().any():
        raise ValueError("source de calendrier : date de publication manquante")
    d["permco"] = d["permco"].astype(np.int64) if "permco" in d else d["permno"]
    if "form_type" not in d:
        d["form_type"] = ""
    return d[["permno", "permco", "filing_date", "form_type"]].sort_values(["permno", "filing_date"]).reset_index(drop=True)


def dedoublonner(dep: pd.DataFrame, ecart_jours: int = ECART_MIN_JOURS) -> pd.DataFrame:
    """Un dépôt par publication : on retire un 2.02 déposé moins de `ecart_jours` après le précédent du titre."""
    d = dep.sort_values(["permno", "filing_date"]).drop_duplicates(["permno", "filing_date"])
    ecart = d.groupby("permno")["filing_date"].diff().dt.days
    return d[ecart.isna() | (ecart >= ecart_jours)].reset_index(drop=True)


def jours_evenement(dates_depot, seances: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Indices du jour 0 (première séance ≥ dépôt) et de la séance où le dépôt devient exploitable (> dépôt).

    Le second est la règle de la section 6.5 : un événement daté t ne sert qu'à partir de l'ouverture de la
    séance qui suit t, et le livre qui s'en sert se forme à sa clôture. Indice = len(seances) : hors fichier.
    """
    d = pd.DatetimeIndex(dates_depot).values
    return np.searchsorted(seances.values, d, side="left"), np.searchsorted(seances.values, d, side="right")


def caracteristiques_precedentes(cal: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Capitalisation et groupe de taille de la fin du mois qui précède le jour 0 (connus avant l'événement)."""
    eom = (cal["jour0"] - pd.offsets.MonthEnd(1)).dt.normalize()
    p = panel[["permno", "eom", "me", "size_grp"]].rename(columns={"eom": "eom_prec", "me": "me_prec",
                                                                    "size_grp": "size_grp_prec"})
    out = cal.assign(eom_prec=eom).merge(p, on=["permno", "eom_prec"], how="left", validate="many_to_one")
    out["vendable"] = out["me_prec"] >= C.MANDAT.plancher_short_me
    return out


def prevoir_dates(cal: pd.DataFrame, min_jours: int = 350, max_jours: int = 380) -> pd.DataFrame:
    """Date prévue d'une publication, écrite un an avant : dépôt du titre 350 à 380 jours plus tôt, + 364 jours.

    364 jours gardent le jour de la semaine. Sans dépôt dans la fenêtre, pas de prévision.
    """
    out = cal.copy()
    out["date_prevue"] = pd.NaT
    for _, g in out.groupby("permno", sort=False):
        d = g["date_depot"].values
        i = np.searchsorted(d, d - np.timedelta64(max_jours, "D"), side="left")
        j = np.searchsorted(d, d - np.timedelta64(min_jours, "D"), side="right") - 1
        ok = j >= i
        prev = np.full(len(d), np.datetime64("NaT", "ns"))
        prev[ok] = d[j[ok]] + np.timedelta64(364, "D")
        out.loc[g.index, "date_prevue"] = prev
    out["date_prevue"] = pd.to_datetime(out["date_prevue"])
    out["erreur_prevision_jours"] = (out["date_depot"] - out["date_prevue"]).dt.days
    return out


def calendrier(force: bool = False, source=None, nom: str = "8k_fourni") -> pd.DataFrame:
    """Calendrier point-in-time des publications de résultats, une ligne par (permno, publication).

    `source` : fonction qui renvoie la table de publications brutes (par défaut le corpus 8-K fourni) ; `nom`
    distingue le cache de chaque source.
    """
    cache = SORTIE / f"calendrier_202_{nom}.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    seances = D.matrice_quotidienne()[0]
    dep = dedoublonner(verifier_source((source or source_8k_fourni)()))
    i0, ie = jours_evenement(dep["filing_date"], seances)
    garde = ie < len(seances) - 1                 # il faut une séance exploitable et une séance de rendement après
    dep, i0, ie = dep[garde].reset_index(drop=True), i0[garde], ie[garde]
    cal = pd.DataFrame({
        "permno": dep["permno"].values, "permco": dep["permco"].values, "date_depot": dep["filing_date"].values,
        "jour0": seances[i0], "i0": i0,
        "date_exploitable": seances[ie],          # première ouverture où l'on peut se servir du dépôt
        "date_formation": seances[ie],            # clôture de cette même séance (convention de la section 7)
        "premier_rendement": seances[ie + 1],     # première séance gagnée par un livre formé sur le dépôt
        "formulaire": dep["form_type"].values,
    })
    cal["annee"] = cal["jour0"].dt.year
    cal["trimestre"] = cal["jour0"].dt.quarter
    cal = caracteristiques_precedentes(cal, D.panel())
    cal = prevoir_dates(cal)
    SORTIE.mkdir(parents=True, exist_ok=True)
    cal.to_parquet(cache, index=False)
    return cal


def couverture(cal: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Part des titres de l'univers qui ont au moins une publication datée dans le trimestre civil.

    Univers d'un trimestre : les permnos présents dans le panel l'un de ses mois. Vendable : capitalisation
    ≥ 500 M$ dans la première ligne du trimestre. La part en capitalisation pèse chaque titre par cette `me`.
    """
    p = panel[["permno", "eom", "me"]].copy()
    p["periode"] = p["eom"].dt.to_period("Q")
    u = p.sort_values("eom").groupby(["periode", "permno"], as_index=False).first()
    c = cal.assign(periode=cal["jour0"].dt.to_period("Q"))[["periode", "permno"]].drop_duplicates()
    c["couvert"] = True
    u = u.merge(c, on=["periode", "permno"], how="left")
    u["couvert"] = u["couvert"].astype("boolean").fillna(False).astype(bool)
    u["vendable"] = u["me"] >= C.MANDAT.plancher_short_me
    me = u["me"].fillna(0).clip(lower=0)
    u["me_couverte"] = np.where(u["couvert"], me, 0.0)
    u["me_tot"] = me
    g = u.groupby("periode")
    v = u[u["vendable"]].groupby("periode")
    tri = pd.DataFrame({
        "n_univers": g.size(), "n_couverts": g["couvert"].sum(),
        "n_vendable": v.size(), "n_vendable_couverts": v["couvert"].sum(),
        "part_capi_couverte": g["me_couverte"].sum() / g["me_tot"].sum(),
    })
    tri["part_univers"] = tri["n_couverts"] / tri["n_univers"]
    tri["part_vendable"] = tri["n_vendable_couverts"] / tri["n_vendable"]
    tri.index = tri.index.astype(str)
    tri.index.name = "trimestre"
    tri["annee"] = [int(x[:4]) for x in tri.index]
    an = tri.groupby("annee")[["part_univers", "part_vendable", "part_capi_couverte", "n_univers", "n_vendable"]].mean()
    an["trimestres"] = tri.groupby("annee").size()
    return tri, an


def survivance(cal: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Biais de survivance du corpus (sections 6.3 et 6.4), année par année.

    Couverture : part des titres présents dans le panel l'année Y qui ont un 2.02 daté dans Y, selon leur sort :
    encore dans le panel à sa dernière date, sortis dans l'année qui suit Y, sortis plus tard. Test de rendement :
    rendement excédentaire mensuel moyen (écrêté à ±100 %), à poids égaux, des titres couverts dans Y contre
    les autres, dans l'univers vendable (capitalisation du mois précédent ≥ 500 M$). Statistique descriptive :
    la couverture de l'année Y n'est connue qu'à sa fin, ce n'est pas un signal.
    """
    fin_panel = panel["eom"].max()
    p = panel[["permno", "eom", "me", "ret_exc"]].sort_values(["permno", "eom"]).copy()
    derniere = p.groupby("permno")["eom"].max()
    p["annee"] = p["eom"].dt.year
    cov = cal[["permno", "annee"]].drop_duplicates().assign(couvert=True)
    lignes = []
    for y, g in p.groupby("annee"):
        if y >= fin_panel.year:
            continue
        t = g.sort_values("eom").groupby("permno").first()[["me"]]
        t["derniere"] = derniere.reindex(t.index)
        t["sort"] = np.where(t["derniere"] >= fin_panel, "survit",
                             np.where(t["derniere"] <= pd.Timestamp(f"{y + 1}-12-31"), "sort_dans_l_annee_qui_suit",
                                      "sort_plus_tard"))
        c = cov[cov["annee"] == y].set_index("permno")["couvert"]
        t["couvert"] = c.reindex(t.index).astype("boolean").fillna(False).astype(bool)
        for univ, m in [("panel", np.ones(len(t), bool)), ("vendable", (t["me"] >= C.MANDAT.plancher_short_me).values)]:
            for s, h in t[m].groupby("sort"):
                lignes.append({"annee": y, "univers": univ, "sort": s, "n": len(h), "part_couverte": h["couvert"].mean()})
    cou = pd.DataFrame(lignes).pivot_table(index=["annee", "univers"], columns="sort", values="part_couverte")
    n = pd.DataFrame(lignes).pivot_table(index=["annee", "univers"], columns="sort", values="n").add_prefix("n_")
    cou = cou.join(n).reset_index()

    # Rendement des couverts contre les autres, dans l'univers vendable du mois précédent
    p["me_prec"] = p.groupby("permno")["me"].shift(1)
    suivi = p.groupby("permno")["eom"].shift(1) == (p["eom"] - pd.offsets.MonthEnd(1)).dt.normalize()
    p = p[suivi & (p["me_prec"] >= C.MANDAT.plancher_short_me)]
    p = p.merge(cov, on=["permno", "annee"], how="left")
    p["couvert"] = p["couvert"].astype("boolean").fillna(False).astype(bool)
    p["r"] = p["ret_exc"].astype(np.float64).clip(-ECRETAGE_MENSUEL, ECRETAGE_MENSUEL)
    m = p.groupby(["eom", "couvert"])["r"].mean().unstack()
    m = m.dropna()
    m["ecart"] = m[True] - m[False]
    m["annee"] = m.index.year
    rend = m.groupby("annee").agg(couverts_pct_an=(True, lambda x: 1200 * x.mean()),
                                  non_couverts_pct_an=(False, lambda x: 1200 * x.mean()),
                                  ecart_pct_an=("ecart", lambda x: 1200 * x.mean()),
                                  ecart_t=("ecart", lambda x: x.mean() / x.std() * np.sqrt(len(x))))
    tot = m["ecart"]
    rend.loc["toutes"] = [1200 * m[True].mean(), 1200 * m[False].mean(), 1200 * tot.mean(),
                          tot.mean() / tot.std() * np.sqrt(len(tot))]
    return cou, rend


def sorties_sans_depot(panel: pd.DataFrame, depots_202: pd.DataFrame, seuil_me: float = 1000.0,
                       avant: str = "2024-01-01") -> pd.DataFrame:
    """Titres d'au moins `seuil_me` M$ (maximum de leur historique) sortis du panel avant `avant`, contre ceux
    encore présents à sa dernière date : part sans aucun 8-K, part sans aucun 2.02 dans le corpus fourni."""
    tous = set(pq.read_table(C.HUITK, columns=["permno"]).to_pandas()["permno"].astype(np.int64))
    a_202 = set(depots_202["permno"])
    g = panel.groupby("permno").agg(derniere=("eom", "max"), me_max=("me", "max"))
    g = g[g["me_max"] >= seuil_me]
    fin = panel["eom"].max()
    lignes = []
    for nom, m in (("sortis_avant_" + avant[:4], g["derniere"] < pd.Timestamp(avant)), ("presents_a_la_fin", g["derniere"] >= fin)):
        x = g[m].index
        lignes.append({"groupe": nom, "titres": len(x), "sans_aucun_8k": int(sum(p not in tous for p in x)),
                       "sans_aucun_202": int(sum(p not in a_202 for p in x))})
    out = pd.DataFrame(lignes)
    out["part_sans_8k"] = out["sans_aucun_8k"] / out["titres"]
    out["part_sans_202"] = out["sans_aucun_202"] / out["titres"]
    return out


def precision_prevision(cal: pd.DataFrame) -> pd.DataFrame:
    """Date de publication dans l'univers vendable, par année du jour 0.

    Délai depuis la fin du trimestre civil précédent, et erreur de la date prévue un an avant (`prevoir_dates`).
    """
    v = cal[cal["vendable"]].copy()
    fin_trim = (v["date_depot"].dt.to_period("Q") - 1).dt.to_timestamp(how="end").dt.normalize()
    v["delai"] = (v["date_depot"] - fin_trim).dt.days
    lignes = []
    for y, g in list(v.groupby("annee")) + [("toutes", v[v["annee"] >= 2016])]:
        e = g["erreur_prevision_jours"].dropna().abs()
        lignes.append({"annee": y, "publications": len(g),
                       "delai_median_jours": g["delai"].median(), "delai_q1": g["delai"].quantile(0.25),
                       "delai_q3": g["delai"].quantile(0.75),
                       "part_avec_prevision": len(e) / max(len(g), 1),
                       "erreur_mediane_jours": e.median(), "part_a_3_jours": (e <= 3).mean(),
                       "part_a_7_jours": (e <= 7).mean(), "part_a_14_jours": (e <= 14).mean()})
    return pd.DataFrame(lignes)


# --- 2. Fenêtres de résultats et décroissance -----------------------------------------------------------------

def matrices_fenetres(i0: np.ndarray, j: np.ndarray, nT: int, nJ: int, largeur: int = LARGEUR_FENETRE,
                      horizon: int = HORIZON_CONNU) -> tuple[np.ndarray, np.ndarray]:
    """Deux matrices séances x titres : dans une fenêtre de résultats ; à moins de `horizon` séances d'un 2.02."""
    fen = np.zeros((nT, nJ), dtype=bool)
    connu = np.zeros((nT, nJ), dtype=bool)
    for mat, h in ((fen, largeur), (connu, horizon)):
        lignes = i0[:, None] + np.arange(-h, h + 1)[None, :]
        cols = np.repeat(j[:, None], 2 * h + 1, axis=1)
        ok = (lignes >= 0) & (lignes < nT)
        mat[lignes[ok], cols[ok]] = True
    return fen, connu


@contextmanager
def couts_par_ligne():
    """Relève, pendant une simulation, le coût de chaque ordre et l'emprunt de chaque short, ligne par ligne.

    Les deux fonctions du modèle de coûts sont enveloppées sans changer ce qu'elles renvoient : le moteur
    tourne exactement comme d'habitude. `ordres` : un élément par appel à cout_ordres (un par ligne de
    res["rebal"], dans l'ordre) ; `emprunts` : un élément par séance simulée.
    """
    ordres, emprunts = [], []
    f_ordres, f_emprunt = CO.cout_ordres, CO.emprunt_quotidien

    def cout_ordres(montant, adv, vol, groupe, pc):
        c = f_ordres(montant, adv, vol, groupe, pc)
        nz = np.flatnonzero(c)
        ordres.append((nz, np.asarray(c)[nz].astype(np.float64)))
        return c

    def emprunt_quotidien(w, groupe, bareme, actif=True):
        e = f_emprunt(w, groupe, bareme, actif)
        v = np.where(w < 0, -w * CO.taux_par_groupe(bareme)[groupe], 0.0) / 252.0 if actif else np.zeros_like(w)
        nz = np.flatnonzero(v)
        emprunts.append((nz, v[nz]))
        return e

    with mock.patch.object(CO, "cout_ordres", cout_ordres), mock.patch.object(CO, "emprunt_quotidien", emprunt_quotidien):
        yield ordres, emprunts


def part_fenetres(res: dict, prep: dict, fen: np.ndarray, connu: np.ndarray, ordres: list,
                  emprunts: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rendement des lignes classé par jambe et par position dans le calendrier des résultats.

    Classes d'une ligne-séance : « fenetre » (à 5 séances ou moins d'un jour 0 du titre), « hors_fenetre »
    (un 2.02 du titre à moins de 63 séances, mais pas à 5), « sans_calendrier » (aucun 2.02 du titre à moins
    de 63 séances : on ne sait pas où tombent ses résultats). Avant coûts : w (r - rf), avec les rendements
    que le moteur a comptés, de sorte que la somme retombe sur r_brut - rf. Emprunt : couru la séance même.
    Coût de transaction : à la séance de l'ordre, selon la classe du titre ce jour-là. Anormal : w (r - rf -
    bêta x (marché - rf)), bêta ex ante de la formation qui précède strictement la séance (comme dans
    attribution.py) ; il retire le marché de chaque jambe, ce que le brut d'une jambe seule ne fait pas.
    """
    dates, rf = prep["dates"], prep["bm"]["rf"].to_numpy()
    spx = np.nan_to_num(prep["bm"]["spx"].to_numpy())
    jours_f = sorted(prep["formations"])
    classes = ("fenetre", "hors_fenetre", "sans_calendrier")
    cles = [(jambe, cl) for jambe in ("long", "short") for cl in classes]
    zero = {"brut": 0.0, "anormal": 0.0, "emprunt": 0.0, "cout": 0.0, "expo": 0.0}
    acc = {k: dict(zero) for k in cles}
    par_an = {}
    if len(emprunts) != len(res["lignes"]):
        raise ValueError("relevé d'emprunt et séances simulées ne s'alignent pas")
    rebal = res["rebal"]
    if len(ordres) != len(rebal):
        raise ValueError("relevé des ordres et rééquilibrages ne s'alignent pas")
    t_de_date = {d: i for i, d in enumerate(dates)}

    def classe(t, idx):
        return np.where(fen[t, idx], 0, np.where(connu[t, idx], 1, 2))

    def ajouter(t, idx, valeurs, quoi, signe_w):
        an = dates[t].year
        cl = classe(t, idx)
        for s_nom, s_mask in (("long", signe_w > 0), ("short", signe_w < 0)):
            for c_i, c_nom in enumerate(classes):
                m = s_mask & (cl == c_i)
                if m.any():
                    v = float(valeurs[m].sum())
                    acc[(s_nom, c_nom)][quoi] += v
                    par_an.setdefault((an, s_nom, c_nom), dict(zero))
                    par_an[(an, s_nom, c_nom)][quoi] += v

    k = -1
    for (t, idx, w, r), (iz, ev) in zip(res["lignes"], emprunts):
        while k + 1 < len(jours_f) and jours_f[k + 1] < t:
            k += 1
        if len(idx):
            ajouter(t, idx, w * (r - rf[t]), "brut", w)
            if k >= 0:
                beta = np.nan_to_num(prep["formations"][jours_f[k]]["beta_ex_ante"][idx], nan=1.0)
                ajouter(t, idx, w * (r - rf[t] - beta * (spx[t] - rf[t])), "anormal", w)
            ajouter(t, idx, np.abs(w), "expo", w)
        if len(iz):
            ajouter(t, iz, ev, "emprunt", -np.ones(len(iz)))       # l'emprunt ne court que sur des shorts
    # coût de chaque ordre en fraction de la VL d'avant l'ordre : c_i / somme(c) x cout_frac de la ligne de rebal
    w_courant = {}
    for (iz, c), (_, rb) in zip(ordres, rebal.iterrows()):
        if not len(iz) or c.sum() <= 0:
            continue
        t = t_de_date[pd.Timestamp(rb["date"])]
        frac = c / c.sum() * rb["cout_frac"]
        # jambe de l'ordre : côté de la ligne après l'ordre, ou avant si elle est soldée
        cote = sens_ordres(res, prep, t, iz, w_courant)
        ajouter(t, iz, frac, "cout", cote)

    ans = len(res["jour"]) / 252
    lignes = []
    for (jambe, cl), v in acc.items():
        lignes.append({"jambe": jambe, "classe": cl, "brut_pct_an": 100 * v["brut"] / ans,
                       "anormal_pct_an": 100 * v["anormal"] / ans,
                       "emprunt_pct_an": 100 * v["emprunt"] / ans, "cout_transaction_pct_an": 100 * v["cout"] / ans,
                       "net_pct_an": 100 * (v["brut"] - v["emprunt"] - v["cout"]) / ans,
                       "exposition_moyenne_pct_vl": 100 * v["expo"] / len(res["jour"])})
    tab = pd.DataFrame(lignes)
    for jambe in ("long", "short"):
        m = tab["jambe"] == jambe
        for col, part in (("brut_pct_an", "part_du_brut"), ("anormal_pct_an", "part_de_l_anormal"),
                          ("net_pct_an", "part_du_net"),
                          ("exposition_moyenne_pct_vl", "part_de_l_exposition")):
            tab.loc[m, part] = tab.loc[m, col] / tab.loc[m, col].sum()
    tab["brut_par_unite_expo_pct_an"] = 100 * tab["brut_pct_an"] / tab["exposition_moyenne_pct_vl"]
    tab["anormal_par_unite_expo_pct_an"] = 100 * tab["anormal_pct_an"] / tab["exposition_moyenne_pct_vl"]
    pa = pd.DataFrame([{"annee": a, "jambe": s, "classe": c, **{f"{k}_pct": 100 * x for k, x in v.items() if k != "expo"}}
                       for (a, s, c), v in sorted(par_an.items())])
    return tab, pa


def ajouter_livre(tab: pd.DataFrame) -> pd.DataFrame:
    """Ajoute au tableau de `part_fenetres` les lignes « livre » (long + short) de chaque classe, avec leurs parts."""
    cols = ["brut_pct_an", "anormal_pct_an", "emprunt_pct_an", "cout_transaction_pct_an", "net_pct_an",
            "exposition_moyenne_pct_vl"]
    jambes = tab[tab["jambe"].isin(["long", "short"])]
    livre = jambes.groupby("classe", sort=False)[cols].sum().reset_index().assign(jambe="livre")
    for col, part in (("brut_pct_an", "part_du_brut"), ("anormal_pct_an", "part_de_l_anormal"),
                      ("net_pct_an", "part_du_net"), ("exposition_moyenne_pct_vl", "part_de_l_exposition")):
        livre[part] = livre[col] / livre[col].sum()
    livre["brut_par_unite_expo_pct_an"] = 100 * livre["brut_pct_an"] / livre["exposition_moyenne_pct_vl"]
    livre["anormal_par_unite_expo_pct_an"] = 100 * livre["anormal_pct_an"] / livre["exposition_moyenne_pct_vl"]
    return pd.concat([jambes, livre[tab.columns]], ignore_index=True)


def sens_ordres(res: dict, prep: dict, t: int, iz: np.ndarray, cache: dict) -> np.ndarray:
    """Côté (+1 long, -1 short) de chaque titre au moment d'un ordre de la séance t.

    Lu dans les positions de la formation de la séance t si elle existe (le côté visé), sinon dans les
    poids portés à l'ouverture de la séance (ajustement du garde-fou ou sortie).
    """
    if "par_date" not in cache:
        cache["par_date"] = {pd.Timestamp(d): g for d, g in res["positions"].groupby("date")}
        cache["lignes"] = {t_: (idx, w) for t_, idx, w, _ in res["lignes"]}
        cache["j_de"] = {int(p): i for i, p in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    cote = np.zeros(nJ)
    if t in cache["lignes"]:
        idx, w = cache["lignes"][t]
        cote[idx] = np.sign(w)
    g = cache["par_date"].get(pd.Timestamp(prep["dates"][t]))
    if g is not None:
        cible = np.zeros(nJ)
        cible[g["permno"].map(cache["j_de"]).to_numpy()] = np.sign(g["poids"].to_numpy())
        cote = np.where(cible != 0, cible, cote)
    return np.where(cote[iz] == 0, 1.0, cote[iz])


def t_newey_west(x: np.ndarray, retards: int) -> float:
    """t de la moyenne d'une série, erreur type de Newey-West (noyau de Bartlett)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, retards + 1):
        s += 2 * (1 - k / (retards + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def decroissance(res: dict, prep: dict, horizons=HORIZONS_DECROISSANCE) -> pd.DataFrame:
    """Rendement du livre de chaque formation, tenu sans retouche de 1 à max(horizons) séances.

    Poids de la formation (res["positions"]), rendements quotidiens écrêtés à ±50 %, séance manquante à 0, cash
    au taux sans risque. Pour h séances : rendement excédentaire cumulé de chaque jambe, du livre, et du livre
    moins bêta ex ante x marché (alpha). La colonne « marginal » donne le gain des séances entre l'horizon
    précédent et celui-ci : c'est elle qui dit où l'avantage s'épuise. t de Newey-West sur les formations,
    avec ceil(h / 21) - 1 retards, parce que les fenêtres de plus d'un mois se chevauchent.
    """
    R, dates = prep["R"], prep["dates"]
    rf, spx = prep["bm"]["rf"].to_numpy(), np.nan_to_num(prep["bm"]["spx"].to_numpy())
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    H = max(horizons)
    nT = R.shape[0]
    series = {k: [] for k in ("long", "short", "livre", "alpha")}
    for d, g in res["positions"].groupby("date"):
        f = int(np.searchsorted(dates, pd.Timestamp(d)))
        if f + H >= nT:
            continue
        idx = g["permno"].map(j_de).to_numpy()
        w = g["poids"].to_numpy()
        r = np.nan_to_num(np.clip(R[f + 1:f + H + 1][:, idx].astype(np.float64), -ECRETAGE, ECRETAGE))
        cum = np.cumprod(1 + r, axis=0) - 1                       # (H, lignes)
        crf = np.cumprod(1 + rf[f + 1:f + H + 1]) - 1
        cm = np.cumprod(1 + spx[f + 1:f + H + 1]) - 1
        ex = cum - crf[:, None]
        lo, sh = w > 0, w < 0
        beta = np.nan_to_num(prep["formations"][f]["beta_ex_ante"][idx], nan=1.0)
        series["long"].append(ex[:, lo] @ w[lo])
        series["short"].append(ex[:, sh] @ w[sh])
        livre = ex @ w
        series["livre"].append(livre)
        series["alpha"].append(livre - (w @ beta) * (cm - crf))
    out = []
    prec = 0
    for h in horizons:
        ligne = {"seances": h, "formations": len(series["livre"])}
        lag = int(np.ceil(h / 21)) - 1
        for k, v in series.items():
            a = np.array(v)
            x = a[:, h - 1]
            m = x - (a[:, prec - 1] if prec else 0.0)
            ligne[f"{k}_cumule_pct"] = 100 * x.mean()
            ligne[f"{k}_cumule_t"] = t_newey_west(x, lag)
            ligne[f"{k}_marginal_pct"] = 100 * m.mean()
            ligne[f"{k}_marginal_t"] = t_newey_west(m, lag)
        ligne["alpha_marginal_pb_par_seance"] = 1e4 * ligne["alpha_marginal_pct"] / 100 / (h - prec)
        out.append(ligne)
        prec = h
    return pd.DataFrame(out)


# --- Les deux variantes ---------------------------------------------------------------------------------------

def simuler_retenue() -> tuple[dict, dict, list, list]:
    """Variante `retenue` du kit (sorties/retenue.json), avec le relevé ligne par ligne des coûts.

    Les réglages viennent de secteur_risque.params_retenue, qui lit n_long, n_short et la taille au risque :
    les chiffres de fenêtres et de décroissance du 24/10 avaient été calculés sur la retenue d'avant
    (150 par jambe, poids égaux, tampon 2,5), et la lecture de n_par_jambe échouait depuis.
    """
    from . import modele as M
    from .secteur_risque import params_retenue
    pp = params_retenue()
    prep = B.preparer(M.walk_forward(), pp.signal)
    with couts_par_ligne() as (ordres, emprunts):
        res = B.simuler(prep, pp, C.ParamsCouts(), nom="retenue")
    return res, prep, ordres, emprunts


def simuler_etape1() -> tuple[dict, dict, list, list]:
    """Variante « étape 1, plancher et capacité » d'etape1/sur_la_finale.py, mêmes réglages que ce script."""
    spec = importlib.util.spec_from_file_location("sur_la_finale", C.KIT / "etape1" / "sur_la_finale.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    M1 = S.charger_main()
    table, preds = S.previsions(M1)
    if "dolvol_126d" not in table:
        adv = pd.read_parquet(C.CHARS, columns=["permno", "eom", "dolvol_126d"])
        adv["eom"] = pd.to_datetime(adv["eom"])
        table = table.merge(adv, on=["permno", "eom"], how="left", validate="one_to_one")
    market = M1.load_market(S.EXTERNES)
    pp = replace(C.ParamsPortefeuille(), neutralite="dollar", tampon=1.0, brut_cible=1.90, brut_garde=1.99,
                 n_long=150, n_short=150, max_jours_adv=0.25)
    w = S.livre(M1, table, preds, market, plancher=True, adv_min=S.volume_minimal(pp))["weights"]
    pred_kit = preds.rename(columns={"pred": "etape1"})[["permno", "eom", "etape1"]]
    pred_kit["eom"] = pd.to_datetime(pred_kit["eom"])
    prep = B.preparer(pred_kit, "etape1")
    with couts_par_ligne() as (ordres, emprunts):
        res, _, _ = S.simuler("etape1_plancher_500_capacite", w, prep, pp, C.ParamsCouts())
    return res, prep, ordres, emprunts


# --- 3. Étude d'événement -------------------------------------------------------------------------------------

def moyenne_univers_vendable(R: np.ndarray, dates: pd.DatetimeIndex, permnos: np.ndarray,
                             panel: pd.DataFrame) -> np.ndarray:
    """Rendement moyen à poids égaux (écrêté) de l'univers vendable, séance par séance.

    Univers d'une séance du mois m : capitalisation ≥ 500 M$ à la fin du mois m - 1.
    """
    j_de = pd.Series(np.arange(len(permnos)), index=permnos)
    v = panel.loc[panel["me"] >= C.MANDAT.plancher_short_me, ["permno", "eom"]]
    v = v[v["permno"].isin(j_de.index)]
    par_mois = {eom: j_de[g["permno"].values].to_numpy() for eom, g in v.groupby("eom")}
    u = np.full(len(dates), np.nan)
    mois = dates.to_period("M")
    for m in np.unique(mois):
        t = np.flatnonzero(mois == m)
        eom = (m - 1).to_timestamp(how="end").normalize()
        js = par_mois.get(eom)
        if js is None or not len(js):
            continue
        u[t] = np.nanmean(np.clip(R[t][:, js].astype(np.float64), -ECRETAGE, ECRETAGE), axis=1)
    return u


def betas_evenements(R: np.ndarray, spx: np.ndarray, i0: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Bêta ex ante de chaque événement : fonction du moteur, sur les 252 séances finissant à i0 - 30."""
    beta = np.full(len(i0), np.nan)
    fin = i0 - RETARD_BETA
    for f in np.unique(fin):
        if f < 0:
            continue
        k = np.flatnonzero(fin == f)
        a = max(0, f - 251)
        beta[k] = B.betas_ex_ante(R[a:f + 1][:, j[k]], spx[a:f + 1], f - a)
    return np.where(np.isnan(beta), 1.0, beta)      # moins de 120 séances (nouvelle cotation) : bêta de 1


def rendements_anormaux(i0: np.ndarray, j: np.ndarray, beta: np.ndarray, R: np.ndarray, spx: np.ndarray,
                        rf: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rendements anormaux de -21 à +63 séances autour du jour 0 : contre le marché (bêta), contre l'univers.

    Rendement manquant : anormal 0. Hors du fichier (avant la première ou après la dernière séance) : NaN.
    """
    k = np.arange(-K_AVANT, K_APRES + 1)
    lig = i0[:, None] + k[None, :]
    dedans = (lig >= 0) & (lig < R.shape[0])
    lc = np.clip(lig, 0, R.shape[0] - 1)
    r = np.clip(R[lc, j[:, None]].astype(np.float64), -ECRETAGE, ECRETAGE)
    manque = np.isnan(r)
    m = np.nan_to_num(spx[lc]) - rf[lc]
    ar = np.where(manque, 0.0, r - rf[lc] - beta[:, None] * m)
    ar_u = np.where(manque | np.isnan(u[lc]), 0.0, r - u[lc])
    ar[~dedans] = np.nan
    ar_u[~dedans] = np.nan
    return k, ar, ar_u


def car(ar: np.ndarray, k: np.ndarray, a: int, b: int) -> np.ndarray:
    """Rendement anormal cumulé (somme) des séances a à b incluses."""
    return ar[:, (k >= a) & (k <= b)].sum(axis=1)


def ecart_mensuel(valeur: np.ndarray, signe: np.ndarray, mois: np.ndarray,
                  min_par_cote: int = MIN_PAR_COTE) -> dict:
    """Moyenne des positifs moins moyenne des négatifs, une valeur par mois civil, puis moyenne et t de la série."""
    df = pd.DataFrame({"v": valeur, "s": signe, "m": mois}).dropna()
    df = df[df["s"] != 0]
    g = df.groupby(["m", "s"])["v"].agg(["mean", "size"]).unstack("s")
    if g.empty or 1 not in g["mean"] or -1 not in g["mean"]:
        return {"ecart": np.nan, "t": np.nan, "mois": 0, "ecart_evenements": np.nan, "n_pos": 0, "n_neg": 0}
    ok = (g["size"][1] >= min_par_cote) & (g["size"][-1] >= min_par_cote)
    s = (g["mean"][1] - g["mean"][-1])[ok]
    pos, neg = df[df["s"] > 0]["v"], df[df["s"] < 0]["v"]
    return {"ecart": float(s.mean()), "t": float(s.mean() / s.std() * np.sqrt(len(s))) if len(s) > 2 else np.nan,
            "mois": int(len(s)), "ecart_evenements": float(pos.mean() - neg.mean()),
            "car_pos": float(pos.mean()), "car_neg": float(neg.mean()), "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def moyenne_mensuelle(valeur: np.ndarray, mois: np.ndarray) -> dict:
    """Moyenne d'une mesure par mois civil, puis moyenne et t de la série mensuelle."""
    s = pd.Series(valeur).groupby(mois).mean().dropna()
    return {"moyenne": float(s.mean()), "t": float(s.mean() / s.std() * np.sqrt(len(s))), "mois": int(len(s)),
            "evenements": int(np.isfinite(valeur).sum())}


def evenements_vendables(cal: pd.DataFrame, permnos: np.ndarray) -> pd.DataFrame:
    """Échantillon de l'étude : univers vendable, une publication par société (permco) et par jour 0."""
    j_de = {int(p): i for i, p in enumerate(permnos)}
    ev = cal[cal["vendable"] & cal["permno"].isin(j_de)].copy()
    ev = ev.sort_values(["permco", "jour0", "me_prec"], ascending=[True, True, False])
    ev = ev.drop_duplicates(["permco", "jour0"]).reset_index(drop=True)
    ev["j"] = ev["permno"].map(j_de).astype(np.int64)
    return ev


def seuil_cout(groupes: pd.Series, h: int, pc: C.ParamsCouts, jambes: int = 2) -> float:
    """Coût moyen d'un aller-retour : 2 x jambes x (demi-spread + commission), plus l'emprunt sur h séances."""
    g = CO.code_groupe(groupes.fillna("nano").values)
    demi = CO.taux_par_groupe(pc.demi_spread)[g]
    emprunt = CO.taux_par_groupe(pc.emprunt)[g] * h / 252 if jambes == 2 else 0.0
    return float(np.mean(2 * jambes * (demi + pc.commission) + emprunt))


def etudier(ev: pd.DataFrame, k: np.ndarray, ar: np.ndarray, ar_u: np.ndarray, dates: pd.DatetimeIndex,
            periode: tuple[str, str], pc: C.ParamsCouts) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Statistiques de la règle du 24/10 sur une période ; aucune fenêtre ne dépasse la fin de la période."""
    d0, d1 = pd.Timestamp(periode[0]), pd.Timestamp(periode[1])
    i_fin = int(np.searchsorted(dates, d1, side="right")) - 1
    dans = ((ev["jour0"] >= d0) & (ev["jour0"] <= d1)).to_numpy()
    i0 = ev["i0"].to_numpy()
    mois = ev["jour0"].dt.to_period("M").astype(str).to_numpy()
    reaction = car(ar, k, 0, 1)
    signe = np.sign(reaction)
    signe_j1 = np.sign(car(ar, k, 1, 1))
    signe_u = np.sign(car(ar_u, k, 0, 1))
    lignes = []
    for h in HORIZONS_DERIVE:
        m = dans & (i0 + h <= i_fin)
        e = ecart_mensuel(car(ar, k, 3, h)[m], signe[m], mois[m])
        c = seuil_cout(ev.loc[m, "size_grp_prec"], h, pc)
        lignes.append({"mesure": "derive", "horizon": h, "variante": "reaction_j0_j1_beta", **e, "seuil_cout": c,
                       "depasse_le_cout": e["ecart"] > c, "t_au_moins_2": e["t"] >= 2})
    m = dans & (i0 + 21 <= i_fin)
    c21 = seuil_cout(ev.loc[m, "size_grp_prec"], 21, pc)
    for nom, s, a in (("reaction_j1_seul_beta", signe_j1, ar), ("reaction_j0_j1_univers", signe_u, ar_u)):
        e = ecart_mensuel(car(a, k, 3, 21)[m], s[m], mois[m])
        lignes.append({"mesure": "derive_sensibilite", "horizon": 21, "variante": nom, **e, "seuil_cout": c21,
                       "depasse_le_cout": e["ecart"] > c21, "t_au_moins_2": e["t"] >= 2})
    # Fréquence : même échantillon pour les trois retards (fenêtre complète jusqu'à +21 + 10)
    m = dans & (i0 + 21 + max(RETARDS_FREQUENCE.values()) <= i_fin)
    ref = None
    for nom, dl in RETARDS_FREQUENCE.items():
        e = ecart_mensuel(car(ar, k, 3 + dl, 21 + dl)[m], signe[m], mois[m])
        ref = e["ecart"] if dl == 0 else ref
        lignes.append({"mesure": "frequence", "horizon": 21, "variante": f"{nom}_retard_{dl}", **e,
                       "seuil_cout": seuil_cout(ev.loc[m, "size_grp_prec"], 19, pc),
                       "part_de_la_quotidienne": e["ecart"] / ref if ref else np.nan})
    tab = pd.DataFrame(lignes)

    # Descriptif : prime autour de la publication et amplitude de la réaction
    m = dans & (i0 + 1 <= i_fin)
    un_cote = seuil_cout(ev.loc[m, "size_grp_prec"], 0, pc, jambes=1)
    desc = {"periode": f"{periode[0]} / {periode[1]}", "evenements": int(m.sum()),
            "societes": int(ev.loc[m, "permco"].nunique())}
    for nom, (a, b) in {"car_m5_m1": (-5, -1), "car_0_1": (0, 1), "car_m5_p1": (-5, 1), "car_m21_m1": (-21, -1)}.items():
        desc[nom] = moyenne_mensuelle(car(ar, k, a, b)[m], mois[m])
    amplitude = float(np.mean(np.abs(reaction[m])))
    demi_plus_comm = un_cote / 2                    # un_cote = 2 x (demi-spread + commission)
    desc["amplitude_moyenne_car_0_1"] = amplitude
    desc["amplitude_mediane_car_0_1"] = float(np.median(np.abs(reaction[m])))
    desc["aller_retour_une_jambe"] = un_cote
    desc["taux_de_bon_sens_minimal"] = 0.5 + demi_plus_comm / amplitude
    desc["part_reactions_positives"] = float((reaction[m] > 0).mean())
    desc["prime_depasse_le_cout_avec_t_2"] = bool(desc["car_m5_p1"]["moyenne"] > un_cote and desc["car_m5_p1"]["t"] >= 2)

    # Trajectoires moyennes : rendement anormal cumulé depuis -21, par signe de la réaction
    m = dans & (i0 + K_APRES <= i_fin)
    cum = np.cumsum(ar[m], axis=1)
    traj = pd.DataFrame({"seance": k, "reaction_positive": cum[signe[m] > 0].mean(0),
                         "reaction_negative": cum[signe[m] < 0].mean(0), "toutes": cum.mean(0)})
    traj["evenements_pos"] = int((signe[m] > 0).sum())
    traj["evenements_neg"] = int((signe[m] < 0).sum())
    return tab, desc, traj


def verdict(tab: pd.DataFrame) -> dict:
    """Lecture de la règle : D(21) > C et t ≥ 2 ; fréquence la plus lente qui garde 2/3 et reste au-dessus de C."""
    d21 = tab[(tab["mesure"] == "derive") & (tab["horizon"] == 21)].iloc[0]
    passe = bool(d21["ecart"] > d21["seuil_cout"] and d21["t"] >= 2)
    out = {"D21": d21["ecart"], "t": d21["t"], "C21": d21["seuil_cout"], "jambe_de_derive": passe}
    if passe:
        f = tab[tab["mesure"] == "frequence"].set_index("variante")
        choix = "quotidienne"
        for nom, dl in sorted(RETARDS_FREQUENCE.items(), key=lambda x: -x[1]):
            x = f.loc[f"{nom}_retard_{dl}"]
            if x["part_de_la_quotidienne"] >= 2 / 3 and x["ecart"] > x["seuil_cout"]:
                choix = nom
                break
        out["frequence"] = choix
    return out


def figure_trajectoires(trajs: dict, chemin) -> None:
    fig, axes = plt.subplots(1, len(trajs), figsize=(4.6 * len(trajs), 3.4), squeeze=False)
    for ax, (titre, tr) in zip(axes[0], trajs.items()):
        ax.plot(tr["seance"], 100 * tr["reaction_positive"], color=BLEU, label=f"positive day 0-1 reaction (n={tr['evenements_pos'].iloc[0]})")
        ax.plot(tr["seance"], 100 * tr["reaction_negative"], color=ORANGE, label=f"negative (n={tr['evenements_neg'].iloc[0]})")
        ax.plot(tr["seance"], 100 * tr["toutes"], color=GRIS, lw=1, label="all")
        for x in (0, 3):
            ax.axvline(x, color=GRIS, lw=0.7, ls="--")
        ax.axhline(0, color=GRIS, lw=0.7)
        ax.set_title(f"CAR around 8-K item 2.02, {titre}", fontsize=10)
        ax.set_xlabel("Trading days from day 0 (dashed: day 0, first tradable day +3)")
        ax.set_ylabel("%")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_decroissance(decs: dict, chemin) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for (nom, d), coul in zip(decs.items(), [BLEU, ORANGE]):
        ax.plot(d["seances"], d["alpha_cumule_pct"], marker="o", color=coul, label=nom)
    ax.axhline(0, color=GRIS, lw=0.7)
    ax.axvline(21, color=GRIS, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xticks(list(HORIZONS_DECROISSANCE))
    ax.set_xticklabels([str(h) for h in HORIZONS_DECROISSANCE])
    ax.set_title("Formation book held unchanged: cumulative alpha", fontsize=10)
    ax.set_xlabel("Trading days after formation (dashed: next monthly rebalance)")
    ax.set_ylabel("% of NAV (book minus beta x market)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def _json(x):
    return json.dumps(x, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))


def main(test: bool = False) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    dates, permnos, R, _ = D.matrice_quotidienne()
    bm = D.benchmark(dates)
    spx, rf = bm["spx"].to_numpy(), bm["rf"].to_numpy()
    panel = D.panel()[["permno", "eom", "me", "ret_exc", "size_grp"]]
    pc = C.ParamsCouts()

    print("1. calendrier des 2.02", flush=True)
    dep = lire_depots()
    cal = calendrier()
    tri, an = couverture(cal, panel)
    tri.to_csv(SORTIE / "couverture_trimestres.csv", float_format="%.4f")
    an.to_csv(SORTIE / "couverture_annees.csv", float_format="%.4f")
    cou, rend = survivance(cal, panel)
    cou.to_csv(SORTIE / "survivance_couverture.csv", index=False, float_format="%.4f")
    rend.to_csv(SORTIE / "survivance_rendements.csv", float_format="%.4f")
    prev = precision_prevision(cal)
    prev.to_csv(SORTIE / "prevision_des_dates.csv", index=False, float_format="%.4f")
    sorties = sorties_sans_depot(panel, dep)
    sorties.to_csv(SORTIE / "survivance_grandes_sorties.csv", index=False, float_format="%.4f")
    print(sorties.to_string(index=False))
    notes = {
        "depots_202": int(len(dep)), "titres_avec_un_202": int(dep["permno"].nunique()),
        "publications_apres_dedoublonnage": int(len(cal)),
        "retires_moins_de_30_jours": int(len(dep.drop_duplicates(["permno", "filing_date"])) - len(dedoublonner(dep))),
        "depots_hors_seance": float((cal["jour0"] != cal["date_depot"]).mean()),
        "publications_vendables": int(cal["vendable"].sum()),
        "regle_de_temps": "jour0 = première séance >= dépôt ; exploitable à l'ouverture de la séance qui suit le dépôt ; "
                          "livre formé à sa clôture ; premier rendement gagné la séance d'après",
    }
    print(an.round(3).to_string())
    print(cou.round(3).to_string(index=False))
    print(rend.round(2).to_string())
    print(prev.round(3).to_string(index=False))

    print("2. fenêtres de résultats et décroissance de l'alpha", flush=True)
    j_de = {int(p): i for i, p in enumerate(permnos)}
    c_ok = cal[cal["permno"].isin(j_de)]
    fen, connu = matrices_fenetres(c_ok["i0"].to_numpy(), c_ok["permno"].map(j_de).to_numpy(), len(dates), len(permnos))
    decs, synth = {}, []
    from .pipeline import synthese
    for nom, simu in (("retenue", simuler_retenue), ("etape1_plancher_500_capacite", simuler_etape1)):
        res, prep, ordres, emprunts = simu()
        s = synthese(res)
        synth.append(s)
        tab, pa = part_fenetres(res, prep, fen, connu, ordres, emprunts)
        j = res["jour"]
        ans = len(j) / 252
        controle = {"brut_moteur_pct_an": 100 * (j["r_brut"] - j["rf"]).sum() / ans,
                    "brut_lignes_pct_an": tab["brut_pct_an"].sum(),
                    "emprunt_moteur_pct_an": 100 * j["emprunt"].sum() / ans, "emprunt_lignes_pct_an": tab["emprunt_pct_an"].sum(),
                    "cout_moteur_pct_an": 100 * j["cout_trading"].sum() / ans,
                    "cout_lignes_pct_an": tab["cout_transaction_pct_an"].sum()}
        ajouter_livre(tab).to_csv(SORTIE / f"fenetres_{nom}.csv", index=False, float_format="%.4f")
        pa.to_csv(SORTIE / f"fenetres_par_annee_{nom}.csv", index=False, float_format="%.5f")
        d = decroissance(res, prep)
        d.to_csv(SORTIE / f"decroissance_{nom}.csv", index=False, float_format="%.4f")
        decs[nom] = d
        notes[nom] = {"synthese": s, "controle_des_sommes": controle}
        print(nom, s)
        print(tab.round(3).to_string(index=False))
        print(_json(controle))
        print(d[["seances", "long_cumule_pct", "short_cumule_pct", "livre_cumule_pct", "alpha_cumule_pct",
                 "alpha_cumule_t", "alpha_marginal_pct", "alpha_marginal_t"]].round(3).to_string(index=False))
        del res, prep, ordres, emprunts
    figure_decroissance(decs, SORTIE / "decroissance_alpha.png")
    del fen, connu

    print("3. étude d'événement, validation 2019-2020", flush=True)
    ev = evenements_vendables(cal, permnos)
    beta = betas_evenements(R, spx, ev["i0"].to_numpy(), ev["j"].to_numpy())
    u = moyenne_univers_vendable(R, dates, permnos, panel)
    k, ar, ar_u = rendements_anormaux(ev["i0"].to_numpy(), ev["j"].to_numpy(), beta, R, spx, rf, u)
    tab_v, desc_v, traj_v = etudier(ev, k, ar, ar_u, dates, VALIDATION, pc)
    v_v = verdict(tab_v)
    tab_v.to_csv(SORTIE / "etude_validation_2019_2020.csv", index=False, float_format="%.5f")
    traj_v.to_csv(SORTIE / "trajectoires_validation_2019_2020.csv", index=False, float_format="%.5f")
    (SORTIE / "etude_validation_2019_2020.json").write_text(_json({"descriptif": desc_v, "verdict": v_v}), encoding="utf-8")
    print(tab_v.round(4).to_string(index=False))
    print(_json({"descriptif": desc_v, "verdict": v_v}))
    trajs = {"validation 2019-2020": traj_v}
    if test:
        print("4. étude d'événement, test 2021-2026 (lu une fois)", flush=True)
        tab_t, desc_t, traj_t = etudier(ev, k, ar, ar_u, dates, TEST, pc)
        v_t = verdict(tab_t)
        tab_t.to_csv(SORTIE / "etude_test_2021_2026.csv", index=False, float_format="%.5f")
        traj_t.to_csv(SORTIE / "trajectoires_test_2021_2026.csv", index=False, float_format="%.5f")
        (SORTIE / "etude_test_2021_2026.json").write_text(_json({"descriptif": desc_t, "verdict": v_t}), encoding="utf-8")
        print(tab_t.round(4).to_string(index=False))
        print(_json({"descriptif": desc_t, "verdict": v_t}))
        trajs["test 2021-2026"] = traj_t
    figure_trajectoires(trajs, SORTIE / "trajectoires.png")
    notes["etude"] = {"evenements_vendables": int(len(ev)), "beta_par_defaut_1": int((beta == 1.0).sum())}
    (SORTIE / "notes.json").write_text(_json(notes), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="lire aussi le test 2021-2026 (après la validation)")
    main(test=ap.parse_args().test)
