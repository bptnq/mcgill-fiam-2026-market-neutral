"""Variables Carbon Arc point dans le temps, à partir des jeux téléchargés par le MCP (`carbon_arc_jeux`).

Pour chaque jeu, une série par ticker (semaine du samedi au vendredi datée du vendredi, ou mois civil daté de son
dernier jour) est rattachée à un PERMNO par la correspondance du téléchargement. Une période est connue le jour
`fin de période + délai documenté` (fin de journée). À la formation f qui suit le mois t, on ne lit que les périodes
connues au plus tard à la séance f - 1 ; on prend la fenêtre des dernières périodes connues (13 semaines ou 3 mois)
et la même fenêtre un an plus tôt (52 semaines ou 12 mois).

Variables par jeu (jamais de niveau brut, le panel grossit) :
- `croissance` : log(somme de la fenêtre / somme de la même fenêtre un an plus tôt) ; pour une note moyenne
  (type « niveau »), la différence des moyennes ;
- `accel` : croissance de la fenêtre moins croissance de la fenêtre précédente (13 semaines ou 3 mois plus tôt) ;
  pour une série déjà exprimée en croissance sur un an (type « taux »), `croissance` est sa moyenne sur la fenêtre ;
- `part` : part du titre dans le total de tous les titres téléchargés du jeu sur la fenêtre (types « flux ») ;
- `secteur` : rang centré dans [-1, 1] de `croissance` dans le secteur GICS à deux chiffres du mois t.
Une fenêtre n'est valable que si au moins 75 % de ses périodes ont une valeur, dans les deux fenêtres comparées.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .carbon_arc_jeux import Tache, dossier

DEPOT = C.KIT / "donnees_carbon_arc"
PART_MIN = 0.75


@dataclass(frozen=True)
class Jeu:
    """Un jeu retenu : la tâche de téléchargement, son délai documenté et le sens de sa colonne de valeur."""

    code: str                 # préfixe des variables, ex. "ca0052_avis"
    tache: Tache
    delai_jours: int          # délai documenté (fiche du jeu), en jours civils
    colonne: str              # colonne de valeur dans la réponse
    type: str = "flux"        # "flux" (somme, croissance en log), "niveau" (moyenne, différence) ou "taux"
    zeros: bool = False       # événements : une période sans ligne vaut 0 (depuis la première ligne du titre)
    part_min: float = PART_MIN
    note: str = ""


def fenetres(resolution: str) -> tuple[int, int]:
    """(longueur de la fenêtre, décalage d'un an) en périodes."""
    return (13, 52) if resolution == "week" else (3, 12)


def matrice(long: pd.DataFrame, resolution: str, fin_calendrier=None) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Table longue (permno, fin, valeur) -> périodes régulières x PERMNO (NaN si absent)."""
    pas = "7D" if resolution == "week" else "ME"
    debut, fin = long["fin"].min(), long["fin"].max()
    if fin_calendrier is not None:
        fin = max(fin, pd.Timestamp(fin_calendrier))
    periodes = pd.date_range(debut, fin, freq=pas)
    if resolution == "week" and not set(long["fin"].unique()) <= set(periodes):
        raise ValueError("semaines irrégulières : une date ne tombe pas sur le pas de sept jours")
    permnos = np.sort(long["permno"].unique())
    V = np.full((len(periodes), len(permnos)), np.nan)
    i = periodes.get_indexer(long["fin"])
    if (i < 0).any():
        raise ValueError("une période hors du calendrier régulier")
    j = np.searchsorted(permnos, long["permno"].to_numpy())
    V[i, j] = long["valeur"].to_numpy(np.float64)
    return periodes, permnos, V


def _cumul(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    S = np.vstack([np.zeros((1, V.shape[1])), np.nancumsum(V, axis=0)])
    N = np.vstack([np.zeros((1, V.shape[1])), np.cumsum(~np.isnan(V), axis=0)])
    return S, N


def fenetre(S: np.ndarray, N: np.ndarray, k: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Somme et nombre de valeurs des périodes k-w+1..k (indices de période) ; NaN si la fenêtre sort de l'historique."""
    if k - w + 1 < 0:
        nan = np.full(S.shape[1], np.nan)
        return nan, nan
    return S[k + 1] - S[k - w + 1], N[k + 1] - N[k - w + 1]


def croissance_en(S, N, k: int, w: int, an: int, type_: str, part_min: float = PART_MIN) -> np.ndarray:
    s1, n1 = fenetre(S, N, k, w)
    if type_ == "taux":                 # la série est déjà une croissance sur un an : moyenne de la fenêtre
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(n1 >= part_min * w, s1 / n1, np.nan)
    s0, n0 = fenetre(S, N, k - an, w)
    ok = (n1 >= part_min * w) & (n0 >= part_min * w)
    with np.errstate(divide="ignore", invalid="ignore"):
        if type_ == "niveau":
            g = s1 / n1 - s0 / n0
        else:
            ok &= (s1 > 0) & (s0 > 0)
            g = np.log(s1 / s0)
    return np.where(ok, g, np.nan)


def secteur(gics: pd.Series) -> np.ndarray:
    """Secteur GICS à deux chiffres (0 si inconnu), que le code soit un texte ou un nombre."""
    return (pd.to_numeric(gics, errors="coerce").fillna(0) // 1_000_000).astype(int).to_numpy()


def rang_centre_groupes(x: np.ndarray, groupes: np.ndarray, n_min: int = 5) -> np.ndarray:
    """Rang moyen centré dans [-1, 1] à l'intérieur de chaque groupe (au moins n_min valeurs, sinon NaN)."""
    out = np.full(len(x), np.nan)
    s = pd.Series(x)
    for g in np.unique(groupes):
        m = (groupes == g) & ~np.isnan(x)
        n = int(m.sum())
        if n >= n_min:
            r = s[m].rank().to_numpy()
            out[m] = (r - (n + 1) / 2) / ((n - 1) / 2)
    return out


def variables_jeu(long: pd.DataFrame, jeu: Jeu, formations: pd.DataFrame) -> pd.DataFrame:
    """Variables de `jeu` pour chaque (permno, eom) de `formations` (colonnes eom, limite = date de la séance f - 1, gics).

    `formations` porte une ligne par (permno, eom) du panel ; `limite` est commune au mois.
    """
    w, an = fenetres(jeu.tache.resolution)
    periodes, permnos, V = matrice(long, jeu.tache.resolution, formations["limite"].max())
    if jeu.zeros:                       # après la première ligne du titre, une période sans événement compte 0
        vu = np.cumsum(~np.isnan(V), axis=0) > 0
        V = np.where(vu & np.isnan(V), 0.0, V)
    dispo = periodes + pd.Timedelta(days=jeu.delai_jours)
    S, N = _cumul(V)
    j_de = pd.Series(np.arange(len(permnos)), index=permnos)
    morceaux = []
    for eom, g in formations.groupby("eom", sort=True):
        lim = g["limite"].iloc[0]
        k = int(np.searchsorted(dispo.values, np.datetime64(lim, "ns"), side="right")) - 1
        sous = g[g["permno"].isin(j_de.index)]
        if k < 0 or sous.empty:
            continue
        js = j_de[sous["permno"].to_numpy()].to_numpy()
        cr = croissance_en(S, N, k, w, an, jeu.type, jeu.part_min)
        cr_avant = croissance_en(S, N, k - w, w, an, jeu.type, jeu.part_min)
        d = pd.DataFrame({"permno": sous["permno"].to_numpy(), "eom": eom,
                          "croissance": cr[js], "accel": (cr - cr_avant)[js],
                          "periode_lue": periodes[k], "dispo_lue": dispo[k]})
        if jeu.type == "flux":
            s1, n1 = fenetre(S, N, k, w)
            valable = n1 >= jeu.part_min * w
            tot = np.nansum(np.where(valable & (s1 > 0), s1, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                part = np.where(valable & (s1 > 0) & (tot > 0), s1 / tot, np.nan)
            d["part"] = part[js]
        else:
            d["part"] = np.nan
        d["secteur"] = rang_centre_groupes(d["croissance"].to_numpy(), secteur(sous["gics"]))
        morceaux.append(d)
    t = pd.concat(morceaux, ignore_index=True)
    t = t.rename(columns={c: f"{jeu.code}_{c}" for c in ("croissance", "accel", "part", "secteur")})
    return t


def formations_panel() -> pd.DataFrame:
    """(permno, eom, limite, gics) : limite = dernière séance <= eom, c'est-à-dire la séance f - 1."""
    from . import donnees as D
    dates, _, _, _ = D.matrice_quotidienne()
    p = D.panel()[["permno", "eom", "gics"]].copy()
    e = np.sort(p["eom"].unique())
    k = np.searchsorted(dates.values, e.astype("datetime64[ns]"), side="right") - 1
    lim = pd.Series(dates.values[np.maximum(k, 0)], index=e)
    lim[k < 0] = pd.NaT
    p["limite"] = p["eom"].map(lim)
    return p.dropna(subset=["limite"])


# --- Séries longues par jeu ------------------------------------------------------------------------------------------

MOIS_APRES_SORTIE = 6       # données qui continuent plus de 6 mois après la sortie du titre : le ticker sert à un autre


def colonnes_reponse(d: pd.DataFrame, jeu: Jeu) -> tuple[str, str, str]:
    """(colonne de date, colonne d'identifiant d'entité, colonne de valeur) d'une réponse du MCP."""
    cols = [c for c in d.columns if c != "_lot"]
    date = next(c for c in cols if c.lower() in ("date", "date_week", "week", "month", "period"))
    ident = next(c for c in cols if c.lower().replace(" ", "_") in ("entity_id", "carc_id", "id"))
    valeur = jeu.colonne if jeu.colonne != "?" else cols[-1]     # la réponse finit par la colonne de l'insight
    if valeur not in cols or valeur in (date, ident):
        raise KeyError(f"{jeu.code} : colonne de valeur {valeur!r} introuvable dans {cols}")
    return date, ident, valeur


def fin_de_periode(dates: pd.Series, resolution: str) -> pd.Series:
    """Date de fin de la période : pour une semaine, la date de la ligne, qui doit tomber toujours le même jour (le
    vendredi pour la plupart des jeux, le dimanche pour CA0013 ; la dernière semaine servie, partielle, porte une date
    postérieure ou égale au téléchargement, donc la date est bien la fin de la semaine) ; pour un mois, son dernier jour."""
    d = pd.to_datetime(dates)
    if resolution == "week":
        if d.dt.day_of_week.nunique() != 1:
            raise ValueError("semaines datées de jours différents : convention à vérifier avant usage")
        return d
    return d + pd.offsets.MonthEnd(0)


def rattacher(brut: pd.DataFrame, corr: pd.DataFrame, panel_fin: pd.Series) -> pd.DataFrame:
    """carc_id -> PERMNO par la correspondance (un seul PERMNO par ticker) ; un PERMNO à plusieurs tickers garde le
    plus fourni ; un ticker dont les données continuent plus de six mois après la sortie du titre est retiré."""
    c = corr[~corr["ticker_multi_permno"]][["carc_id", "permno"]].drop_duplicates("carc_id")
    t = brut.merge(c, on="carc_id", how="inner")
    n = t.groupby(["permno", "carc_id"]).size().reset_index(name="n").sort_values("n", ascending=False)
    garde = n.drop_duplicates("permno")[["permno", "carc_id"]]
    t = t.merge(garde, on=["permno", "carc_id"], how="inner")
    derniere = t.groupby("permno")["fin"].max()
    sortie = panel_fin.reindex(derniere.index)
    mauvais = derniere.index[(sortie < pd.Timestamp("2026-06-30"))
                             & (derniere > sortie + pd.DateOffset(months=MOIS_APRES_SORTIE))]
    return t[~t["permno"].isin(mauvais)].copy()


def serie_longue(jeu: Jeu) -> pd.DataFrame:
    """Table (permno, fin, valeur) d'un jeu : réponses brutes du MCP, sommées sur les autres dimensions."""
    from . import donnees as D
    from .carbon_arc_jeux import lire_lots
    base = dossier(jeu.tache)
    n_lots = len(list((base / "brut").glob("lot_*.json.gz"))) if jeu.tache.nom != "ca0056_hebdo" else 14
    if n_lots == 0:
        raise FileNotFoundError(f"{jeu.code} : aucun lot téléchargé")
    f_cache = C.CACHE / "carbon_arc_variables" / "series" / f"{jeu.code}_{n_lots}_v2.parquet"
    if f_cache.exists():
        return pd.read_parquet(f_cache)
    if jeu.tache.nom == "ca0056_hebdo":            # téléchargement du 24/10 (docs/carbon-arc.md, 9.5)
        d = pd.concat([pd.read_parquet(f) for f in sorted((DEPOT / "CA0056").glob("hebdomadaire_*.parquet"))])
        brut = d.groupby(["date", "carc_id"], as_index=False)["depense"].sum().rename(
            columns={"date": "fin", "depense": "valeur"})
        corr = pd.read_parquet(DEPOT / "CA0056" / "correspondance_ticker_permno.parquet")
    else:
        d = pd.read_parquet(base / "donnees.parquet") if (base / "donnees.parquet").exists() else lire_lots(jeu.tache)
        if "_lot" not in d.columns or d["_lot"].nunique() != n_lots:
            d = lire_lots(jeu.tache)                       # téléchargement repris depuis l'assemblage
        cd, ci, cv = colonnes_reponse(d, jeu)
        d = d.dropna(subset=[cd, ci])                    # le MCP joint parfois un tableau récapitulatif sans date
        d = d.assign(fin=fin_de_periode(d[cd], jeu.tache.resolution), carc_id=d[ci].astype(int),
                     valeur=(1.0 if jeu.tache.jeu == "CA0035" else pd.to_numeric(d[cv], errors="coerce")))
        agr = "mean" if jeu.type == "niveau" else "sum"
        brut = d.dropna(subset=["valeur"]).groupby(["fin", "carc_id"], as_index=False)["valeur"].agg(agr)
        corr = pd.read_parquet(base / "correspondance.parquet")
    p = D.panel()[["permno", "eom"]]
    t = rattacher(brut, corr, p.groupby("permno")["eom"].max())
    out = t[["permno", "fin", "valeur"]].sort_values(["permno", "fin"]).reset_index(drop=True)
    f_cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f_cache, index=False)
    return out


# Jeux retenus au tri (docs/carbon-arc.md, section 10). Délai : celui de la fiche ; « Bi-Monthly Updates » (une mise à
# jour tous les deux mois au pire) est pris à 62 jours. Le panel carte du 24/10 (CA0056) ne coûte rien de plus.
_T = Tache
TACHES: dict[str, Tache] = {t.nom: t for t in [
    _T("ca0052_notes", "CA0052", 634, "2013-01-01", agregat="mean", location="ww", question="Star rating by ticker"),
    _T("ca0052_avis", "CA0052", 635, "2013-01-01", agregat="sum", location="ww", question="Review count by ticker"),
    _T("ca0043a_offres", "CA0043A", 252, "2017-01-01", agregat="sum", location="ww", question="Job openings by ticker"),
    _T("ca0043c_clients", "CA0043C", 17610, "2016-01-01", resolution="month", agregat="sum", location="ww",
       question="Software customer count by ticker"),
    _T("ca0013_applis", "CA0013", 522, "2014-01-01", agregat="mean", location="us", question="App users growth YoY by ticker"),
    _T("ca009_pub", "CA009", 518, "2018-01-01", agregat="mean", location="us",
       question="Advertising spend growth YoY by ticker", lot_initial=60),
    _T("ca0060_visites", "CA0060", 45862, "2019-01-01", agregat="sum", location="us", question="Foot traffic by ticker"),
    _T("ca0028_carte", "CA0028", 347, "2019-01-01", agregat="sum", location="us", question="Card spend by ticker"),
    _T("ca0030_visites", "CA0030", 379, "2020-01-01", agregat="sum", location="us", question="Website visits by ticker"),
    _T("ca0042_carte_ue", "CA0042", 371, "2019-01-01", agregat="sum", location="ww", question="EU card spend by ticker"),
    _T("ca0034_pos_ligne", "CA0034", 402, "2019-01-01", agregat="sum", location="us", question="Online POS spend by ticker"),
    _T("ca0035_resultats", "CA0035", 459, "2011-01-01", agregat="sum", location="ww", question="Earnings news events by ticker"),
    _T("ca0035_analystes", "CA0035", 491, "2011-01-01", agregat="sum", location="ww", question="Analyst ratings news by ticker"),
    _T("ca0035_communiques", "CA0035", 457, "2011-01-01", agregat="sum", location="ww", question="Press release events by ticker"),
    _T("ca0035_inities", "CA0035", 461, "2011-01-01", agregat="sum", location="ww", question="Insider trade news by ticker"),
    _T("ca0035_juridique", "CA0035", 465, "2011-01-01", agregat="sum", location="ww", question="Legal news events by ticker"),
    _T("ca0035_actions", "CA0035", 493, "2011-01-01", agregat="sum", location="ww", question="Equities news events by ticker"),
]}
TACHE_CA0056 = _T("ca0056_hebdo", "CA0056", 626, "2019-01-01", location="us")

def _jeu(code, tache, delai, colonne, **k) -> Jeu:
    return Jeu(code, tache, delai, colonne, **k)


_D = TACHES
JEUX: dict[str, Jeu] = {j.code: j for j in [
    _jeu("ca0056", TACHE_CA0056, 3, "depense"),
    _jeu("ca0052n", _D["ca0052_notes"], 1, "?", type="niveau", part_min=0.25),
    _jeu("ca0052a", _D["ca0052_avis"], 1, "?", zeros=True),
    _jeu("ca0043a", _D["ca0043a_offres"], 62, "?"),
    _jeu("ca0043c", _D["ca0043c_clients"], 30, "?"),
    _jeu("ca0013", _D["ca0013_applis"], 2, "?", type="taux"),
    _jeu("ca009", _D["ca009_pub"], 2, "?", type="taux"),
    _jeu("ca0060", _D["ca0060_visites"], 5, "?"),
    _jeu("ca0042", _D["ca0042_carte_ue"], 7, "?"),
    _jeu("ca0034", _D["ca0034_pos_ligne"], 7, "?"),
    _jeu("ca0035r", _D["ca0035_resultats"], 1, "?", zeros=True),
    _jeu("ca0035c", _D["ca0035_communiques"], 1, "?", zeros=True),
    _jeu("ca0035i", _D["ca0035_inities"], 1, "?", zeros=True),
    _jeu("ca0035j", _D["ca0035_juridique"], 1, "?", zeros=True),
    _jeu("ca0035e", _D["ca0035_actions"], 1, "?", zeros=True),
    _jeu("ca0035a", _D["ca0035_analystes"], 1, "?", zeros=True),
    _jeu("ca0028", _D["ca0028_carte"], 7, "?"),
    _jeu("ca0030", _D["ca0030_visites"], 1, "?"),
]}
