"""Signal « dépenses par carte -> résultats », calendrier de décision et test de survivance.

Tout ce module travaille sur des tables déjà passées par `carbon_arc.ajouter_disponibilite`
(colonne `date_dispo`) et lues avec `carbon_arc.connu_a`. Les tables attendues :

- dépenses : `entite`, `date`, `montant`, `date_dispo` (une ligne par entité et par jour) ;
- total du panel : `date`, `montant`, `date_dispo` (toutes les entités du panel, pas seulement les cotées).

Convention de la section 7 : une information dont la date de disponibilité est t forme le livre
à la clôture de t+1 ; le premier rendement gagné va de la clôture t+1 à la clôture t+2.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .carbon_arc import connu_a


# ---------------------------------------------------------------------------
# Calendrier de décision
# ---------------------------------------------------------------------------
def seance_suivante(date, seances: pd.DatetimeIndex) -> pd.Timestamp:
    """Première séance strictement postérieure à `date`."""
    s = pd.DatetimeIndex(seances).sort_values()
    i = s.searchsorted(pd.Timestamp(date).normalize(), side="right")
    if i >= len(s):
        raise ValueError(f"aucune séance après {pd.Timestamp(date).date()}")
    return s[i]


def date_formation(date_info, seances: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """(formation, début du premier rendement, fin du premier rendement) pour une information connue le jour `date_info`.

    Formation = clôture de la séance qui suit `date_info` (t+1) ; le rendement gagné va de cette
    clôture à celle de la séance d'après (t+2).
    """
    f = seance_suivante(date_info, seances)
    return f, f, seance_suivante(f, seances)


def prochaine_annonce_attendue(historique, date_decision) -> pd.Timestamp | None:
    """Prochaine date de résultats attendue, avec le seul historique connu à `date_decision`.

    `historique` : dates passées des 8-K point 2.02 (ou équivalent) d'une société. La date attendue est
    la plus proche date d'un an plus tôt + 364 jours (même jour de semaine) qui reste postérieure à la
    décision. Un calendrier confirmé (Benzinga) la remplace dès qu'il est publié, mais jamais avant sa
    date de publication.
    """
    t = pd.Timestamp(date_decision).normalize()
    h = pd.to_datetime(pd.Series(list(historique))).dt.normalize()
    h = h[h <= t]
    candidates = [x + pd.Timedelta(days=364 * k) for x in h for k in (1, 2) if x + pd.Timedelta(days=364 * k) > t]
    return min(candidates) if candidates else None


def calendrier_decision(fin_trimestre, delai_jours: int, annonce_attendue, seances: pd.DatetimeIndex) -> dict:
    """Dates d'un trimestre pour un signal calculé sur le trimestre complet.

    - `date_info` : dernier jour d'observation + délai (le trimestre entier est alors publié) ;
    - formation à la clôture de la séance suivante ;
    - fenêtre de détention : de la formation à la séance qui suit l'annonce attendue (le 2.02 est daté
      au jour, sans heure : on garde donc deux séances après la date).
    """
    date_info = pd.Timestamp(fin_trimestre).normalize() + pd.Timedelta(days=delai_jours)
    formation, _, _ = date_formation(date_info, seances)
    s = pd.DatetimeIndex(seances).sort_values()
    sortie = seance_suivante(seance_suivante(annonce_attendue, s), s) if annonce_attendue is not None else None
    jours = int(((s > formation) & (s <= sortie)).sum()) if sortie is not None else None
    return {"date_info": date_info, "formation": formation, "sortie": sortie, "jours_de_detention": jours,
            "fenetre_vide": jours is not None and jours <= 0}


# ---------------------------------------------------------------------------
# Le signal
# ---------------------------------------------------------------------------
def _par_entite(df: pd.DataFrame, debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    sous = df[(df["date"] >= debut) & (df["date"] <= fin)]
    return sous.groupby("entite").agg(montant=("montant", "sum"), jours=("date", "nunique"))


def croissance_normalisee(depenses: pd.DataFrame, total: pd.DataFrame, debut, fin, decalage_jours: int = 364,
                          couverture_min: float = 0.8, pas_jours: int = 1) -> pd.Series:
    """log(part de l'entité dans le panel sur [debut, fin] / même part un an plus tôt), par entité.

    La part (dépenses de l'entité / total du panel sur la même fenêtre) neutralise la dérive de composition
    du panel (6.2 point 5). `decalage_jours = 364` aligne les jours de semaine. Une entité qui n'a pas au
    moins `couverture_min` des observations attendues de la fenêtre, cette année ou l'an dernier, reçoit NaN.
    `pas_jours` = 1 pour des données quotidiennes, 7 pour des données hebdomadaires (une date par semaine).
    """
    debut, fin = pd.Timestamp(debut).normalize(), pd.Timestamp(fin).normalize()
    dec = pd.Timedelta(days=decalage_jours)
    dep = depenses.assign(date=pd.to_datetime(depenses["date"]).dt.normalize())
    tot = total.assign(date=pd.to_datetime(total["date"]).dt.normalize(), entite="_panel")
    n_jours = ((fin - debut).days + 1) / pas_jours
    res = {}
    for nom, (a, b) in {"n": (debut, fin), "p": (debut - dec, fin - dec)}.items():
        e = _par_entite(dep, a, b)
        t = _par_entite(tot, a, b)
        if t.empty or t.loc["_panel", "jours"] < couverture_min * n_jours or t.loc["_panel", "montant"] <= 0:
            return pd.Series(dtype=float)
        part = e["montant"] / t.loc["_panel", "montant"]
        part[e["jours"] < couverture_min * n_jours] = np.nan
        res[nom] = part
    d = pd.DataFrame(res).dropna()
    d = d[(d["n"] > 0) & (d["p"] > 0)]
    return np.log(d["n"] / d["p"]).rename("croissance_part")


def rang_coupe(s: pd.Series, min_n: int = 20, groupes: pd.Series | None = None) -> pd.Series:
    """Rang centré dans la coupe, de -0,5 à +0,5 ; NaN si la coupe a moins de `min_n` valeurs.

    Avec `groupes` (secteur), le rang se calcule dans chaque groupe (neutralité sectorielle du signal).
    """
    def un(x: pd.Series) -> pd.Series:
        n = int(x.notna().sum())
        if n < min_n:
            return x * np.nan
        return (x.rank(method="average") - 0.5) / n - 0.5
    if groupes is None:
        return un(s)
    return s.groupby(groupes.reindex(s.index)).transform(un)


def signal_carte(depenses: pd.DataFrame, total: pd.DataFrame, date_decision, fenetres, min_n: int = 20,
                 groupes: pd.Series | None = None, decalage_jours: int = 364, pas_jours: int = 1) -> pd.DataFrame:
    """Signal d'une date de décision : croissance normalisée du trimestre en cours, en rang dans la coupe.

    `fenetres` : (debut, fin) du trimestre, identique pour toutes les entités, ou DataFrame
    (`entite`, `debut`, `fin`) pour des trimestres fiscaux différents. La fin est ramenée à la dernière
    date d'observation du panel connue à `date_decision` (trimestre en cours : valeur partielle).
    Rend `entite`, `croissance_part`, `signal`, `fin_effective`.
    """
    t = pd.Timestamp(date_decision).normalize()
    dep = connu_a(depenses, t)
    tot = connu_a(total, t)
    if tot.empty:
        return pd.DataFrame(columns=["entite", "croissance_part", "signal", "fin_effective"])
    derniere = pd.to_datetime(tot["date"]).max().normalize()
    if isinstance(fenetres, tuple):
        entites = dep["entite"].unique()
        fen = pd.DataFrame({"entite": entites, "debut": pd.Timestamp(fenetres[0]), "fin": pd.Timestamp(fenetres[1])})
    else:
        fen = fenetres.copy()
    fen["fin_effective"] = fen["fin"].clip(upper=derniere)
    morceaux = []
    for (d, f), grp in fen.groupby(["debut", "fin_effective"]):
        if f < d:
            continue
        g = croissance_normalisee(dep[dep["entite"].isin(grp["entite"])], tot, d, f, decalage_jours, pas_jours=pas_jours)
        morceaux.append(g.to_frame().assign(fin_effective=f))
    if not morceaux:
        return pd.DataFrame(columns=["entite", "croissance_part", "signal", "fin_effective"])
    out = pd.concat(morceaux)
    out.index.name = "entite"
    out["signal"] = rang_coupe(out["croissance_part"], min_n, groupes)
    return out.reset_index()


# ---------------------------------------------------------------------------
# La surprise
# ---------------------------------------------------------------------------
def rendement_annonce(rendements: pd.DataFrame, annonces: pd.DataFrame, n_seances: int = 2) -> pd.DataFrame:
    """Rendement en excès de la médiane de la coupe, cumulé sur les `n_seances` séances de l'annonce.

    `rendements` : `entite`, `date`, `ret` (quotidien, séances seulement) ; `annonces` : `entite`, `date_annonce`.
    La date de l'annonce est au jour, sans heure : on prend la séance de cette date et la suivante, ce qui
    couvre la publication avant l'ouverture comme après la clôture. NaN si une séance manque (radiation,
    suspension) : la société n'est alors pas notée plutôt que complétée en silence.
    """
    r = rendements.assign(date=pd.to_datetime(rendements["date"]).dt.normalize())
    large = r.pivot_table(index="date", columns="entite", values="ret", aggfunc="last").sort_index()
    exces = large.sub(large.median(axis=1), axis=0)
    seances = exces.index
    sorties = []
    for entite, d in zip(annonces["entite"], pd.to_datetime(annonces["date_annonce"]).dt.normalize()):
        i = seances.searchsorted(d, side="left")
        val = np.nan
        if entite in exces.columns and i + n_seances <= len(seances):
            morceau = exces[entite].iloc[i:i + n_seances]
            if morceau.notna().all():
                val = float(morceau.sum())
        sorties.append(val)
    return annonces[["entite", "date_annonce"]].assign(surprise=sorties).reset_index(drop=True)


def ic_par_date(signaux: pd.DataFrame, surprises: pd.DataFrame) -> float:
    """Corrélation de rang moyenne entre signal et surprise (les deux tables portent `entite` et une date commune `date_annonce`).

    `signaux` : `entite`, `date_annonce`, `signal` (signal figé avant l'annonce). Rend la moyenne des
    corrélations de Spearman par mois d'annonce ; NaN s'il y a moins de 10 titres dans un mois.
    """
    m = signaux.merge(surprises, on=["entite", "date_annonce"]).dropna(subset=["signal", "surprise"])
    m["mois"] = pd.to_datetime(m["date_annonce"]).dt.to_period("M")
    ics = [g["signal"].corr(g["surprise"], method="spearman") for _, g in m.groupby("mois") if len(g) >= 10]
    return float(np.mean(ics)) if ics else float("nan")


# ---------------------------------------------------------------------------
# Test de survivance (section 6.3)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Radiee:
    """Société radiée entre 2017 et 2020. Le PERMNO est celui du panel officiel (vérifié le 24/10/2026)."""
    nom: str
    ticker: str
    permno: int
    sortie: str                 # dernier mois du panel, 'AAAA-MM'
    alias: tuple[str, ...] = ()


LISTE_RADIEES: list[Radiee] = [
    Radiee("Sears Holdings", "SHLD", 89757, "2018-09"),
    Radiee("Bon-Ton Stores", "BONT", 76847, "2017-10"),
    Radiee("Pier 1 Imports", "PIR", 51692, "2020-01"),
    Radiee("GNC Holdings", "GNC", 12660, "2020-05", ("General Nutrition Centers",)),
    Radiee("Ascena Retail Group", "ASNA", 30737, "2020-07", ("Ann Taylor", "Lane Bryant", "Justice")),
    Radiee("J.C. Penney", "JCP", 18403, "2020-04", ("JC Penney", "Penney J C Co")),
    Radiee("Stein Mart", "SMRT", 77530, "2020-07"),
    Radiee("Stage Stores", "SSI", 89289, "2020-04", ("Gordmans", "Palais Royal")),
    Radiee("Tailored Brands", "TLRD", 77516, "2020-07", ("Men's Wearhouse", "Jos. A. Bank")),
    Radiee("Francesca's Holdings", "FRAN", 12915, "2020-11"),
    Radiee("Destination Maternity", "DEST", 78990, "2019-09"),
    Radiee("Fred's Inc", "FRED", 77420, "2019-08"),
    Radiee("Sears Hometown & Outlet Stores", "SHOS", 13656, "2019-09"),
    Radiee("Ruby Tuesday", "RT", 55213, "2017-11"),
    Radiee("Buffalo Wild Wings", "BWLD", 89904, "2018-01"),
    Radiee("Sonic Corp", "SONC", 76568, "2018-11"),
    Radiee("Papa Murphy's Holdings", "FRSH", 14654, "2019-04"),
    Radiee("Whole Foods Market", "WFM", 77281, "2017-07"),
    Radiee("Kate Spade & Co", "KATE", 49905, "2017-06"),
    Radiee("Bravo Brio Restaurant Group", "BBRG", 12348, "2018-04"),
    Radiee("Fogo de Chao", "FOGO", 15426, "2018-03"),
]

_MOTS_VIDES = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "HOLDINGS", "HOLDING", "GROUP", "LTD", "THE", "NEW",
               "DE", "STORES", "STRS", "AND", "OF", "LLC", "PLC", "CL", "A"}


def normaliser_nom(nom: str) -> str:
    """Nom comparable : majuscules, sans ponctuation ni mots de forme juridique."""
    s = re.sub(r"[^A-Z0-9 ]", " ", str(nom).upper().replace("&", " AND "))
    return " ".join(t for t in s.split() if t not in _MOTS_VIDES)


def resolution_radiees(carte: pd.DataFrame, liste: list[Radiee] | None = None) -> pd.DataFrame:
    """Combien de sociétés radiées la carte des entités d'un actif retrouve-t-elle ?

    `carte` : colonnes facultatives `nom`, `ticker`, `permno`. Priorité : PERMNO (le plus fiable), puis nom
    normalisé identique ou alias, puis ticker. Un ticker seul est noté `ticker (faible)` : il peut avoir été
    réattribué à une autre société après la radiation (6.4, « map through CIK, not ticker »).
    """
    liste = liste or LISTE_RADIEES
    noms = {normaliser_nom(n) for n in carte["nom"].dropna()} if "nom" in carte else set()
    tickers = {str(t).upper() for t in carte["ticker"].dropna()} if "ticker" in carte else set()
    permnos = {int(p) for p in carte["permno"].dropna()} if "permno" in carte else set()
    lignes = []
    for r in liste:
        via = None
        if r.permno in permnos:
            via = "permno"
        elif normaliser_nom(r.nom) in noms or any(normaliser_nom(a) in noms for a in r.alias):
            via = "nom"
        elif r.ticker.upper() in tickers:
            via = "ticker (faible)"
        lignes.append({"nom": r.nom, "ticker": r.ticker, "permno": r.permno, "sortie": r.sortie,
                       "resolu": via is not None, "via": via})
    return pd.DataFrame(lignes)


def ecart_rendement_couverts(rendements: pd.DataFrame, couverts: set[int], debut: str, fin: str) -> dict:
    """Test de rendement complémentaire de 6.3 : couverts contre non couverts, mois par mois.

    `rendements` : `permno`, `eom`, `ret_exc`. `couverts` : PERMNO que l'actif sait résoudre (carte actuelle).
    Rend l'écart mensuel moyen, sa statistique t simple (sans correction d'autocorrélation : à lire comme
    un ordre de grandeur) et le nombre de mois. Un écart positif et significatif veut dire que la couverture
    n'est pas aléatoire : tout signal bâti dessus en hérite (règles de jonction 3 et 4 du classeur).
    """
    r = rendements.assign(eom=pd.to_datetime(rendements["eom"]))
    r = r[(r["eom"] >= pd.Timestamp(debut)) & (r["eom"] <= pd.Timestamp(fin))].dropna(subset=["ret_exc"])
    r = r.assign(couvert=r["permno"].isin(couverts))
    m = r.groupby(["eom", "couvert"])["ret_exc"].mean().unstack("couvert")
    if True not in m.columns or False not in m.columns:
        return {"ecart_moyen": float("nan"), "t": float("nan"), "mois": 0, "part_couverts": float(r["couvert"].mean())}
    ecart = (m[True] - m[False]).dropna()
    t = float(ecart.mean() / (ecart.std(ddof=1) / np.sqrt(len(ecart)))) if len(ecart) > 2 and ecart.std(ddof=1) > 0 else float("nan")
    return {"ecart_moyen": float(ecart.mean()), "couverts_moyen": float(m[True].mean()), "non_couverts_moyen": float(m[False].mean()),
            "t": t, "mois": int(len(ecart)), "part_couverts": float(r["couvert"].mean())}


def couverture_par_secteur(panel: pd.DataFrame, couverts: set[int], mois, me_min: float = 500.0) -> pd.DataFrame:
    """Tableau de couverture (règle de jonction 5) : par secteur GICS, titres de l'univers, couverts, part.

    `panel` : `permno`, `eom`, `gics`, `me` (millions). Univers = titres de capitalisation >= `me_min` ce mois-là.
    """
    p = panel[(pd.to_datetime(panel["eom"]) == pd.Timestamp(mois)) & (panel["me"] >= me_min)].copy()
    p["secteur"] = p["gics"].astype(str).str[:2]
    p["couvert"] = p["permno"].isin(couverts)
    t = p.groupby("secteur").agg(univers=("permno", "size"), couverts=("couvert", "sum"))
    t["part"] = t["couverts"] / t["univers"]
    t.loc["total"] = [t["univers"].sum(), t["couverts"].sum(), t["couverts"].sum() / max(t["univers"].sum(), 1)]
    return t
