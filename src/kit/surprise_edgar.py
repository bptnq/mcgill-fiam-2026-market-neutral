"""Jambe « surprise de résultats » tirée des comptes déposés à la SEC (règle dans JOURNAL.md, 24/10, écrite avant
tout calcul de rendement).

    PYTHONPATH=src uv run python -m kit.surprise_edgar variables    # trimestres, variables mensuelles, couverture
    PYTHONPATH=src uv run python -m kit.surprise_edgar ic           # IC d'entraînement 2015-2018 et de validation
    PYTHONPATH=src uv run python -m kit.surprise_edgar validation   # six jambes, tampons, choix -> choix.json
    PYTHONPATH=src uv run python -m kit.surprise_edgar test         # refuse sans choix.json ; IC et jambes, une fois

Chaîne : faits XBRL tels que déposés (edgar.lire_faits) -> première valeur de chaque période -> trimestres (le
quatrième déduit de l'exercice moins neuf mois quand il manque) -> variations d'un an sur le même concept ->
SUE du BPA, SUE du chiffre d'affaires, croissance du chiffre d'affaires, chacune datée du plus tardif des dépôts
qu'elle lit -> panel mensuel par le lien CIK -> permno du mois, valeur connue au plus tard à la dernière séance
du mois. Le moteur forme le livre à la clôture de la séance suivante (section 7).
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import edgar as ED
from . import evenements as E
from . import rapport as RP
from .secteur_risque import params_retenue

SORTIE = ED.SORTIE
VARIABLES = ("sue_bpa", "sue_ca", "croissance_ca")
HORIZONS = (21, 63)
SEUIL_ME = 2000.0                 # univers des grandes capitalisations, en M$
FRAICHEUR_JOURS = 123             # une valeur déposée plus de 123 jours avant la fin du mois ne sert plus
ECRETAGE = 0.50
PERIODES = {"verification_2014": ("2014-01-01", "2014-12-31"), "entrainement": ("2015-01-01", "2018-12-31"), "validation": ("2019-01-01", "2020-12-31"),
            "test": (C.DEBUT_OOS, C.FIN_OOS)}
POIDS_COMBINAISON = 0.5
TAMPONS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
BORNE_BETA = 0.10
MARGE_IR = 0.10
DUREE_TRIMESTRE = (75, 105)
DUREE_EXERCICE = (350, 380)
DUREE_NEUF_MOIS = (255, 285)
ECART_UN_AN = (350, 380)


# --- 1. Trimestres, première valeur déposée ---------------------------------------------------------------------

def premieres_valeurs(faits: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par (CIK, concept, début, fin) : la valeur du premier dépôt ; une valeur restatée plus tard ne
    la remplace jamais. Une période qui finit après la date de son dépôt (102 faits sur 2,6 millions) sort."""
    f = faits[faits["famille"].isin(["bpa", "ca"]) & faits["debut"].notna()].copy()
    f = f[f["fin"] <= f["depose"]]          # une période close après son propre dépôt est une erreur de saisie
    f["famille"] = f["famille"].astype(str)
    f["concept"] = f["concept"].astype(str)
    f = f.sort_values(["cik", "concept", "debut", "fin", "depose", "accn"])
    pv = f.drop_duplicates(["cik", "concept", "debut", "fin"], keep="first").copy()
    pv["duree"] = (pv["fin"] - pv["debut"]).dt.days
    return pv.reset_index(drop=True)


def trimestres(pv: pd.DataFrame) -> pd.DataFrame:
    """Valeurs trimestrielles par (CIK, concept) : trimestres déposés, et quatrièmes trimestres déduits
    (exercice - neuf mois de même début) quand aucun trimestre déposé ne finit à 7 jours de la clôture."""
    cle = ["cik", "famille", "concept"]
    q = pv[pv["duree"].between(*DUREE_TRIMESTRE)][cle + ["debut", "fin", "valeur", "depose"]].assign(deduit=False)
    fy = pv[pv["duree"].between(*DUREE_EXERCICE)][cle + ["debut", "fin", "valeur", "depose"]]
    m9 = pv[pv["duree"].between(*DUREE_NEUF_MOIS)][cle + ["debut", "fin", "valeur", "depose"]]
    x = fy.merge(m9, on=cle, suffixes=("", "_9m"))
    ecart_fin = (x["fin"] - x["fin_9m"]).dt.days
    x = x[((x["debut"] - x["debut_9m"]).dt.days.abs() <= 7) & ecart_fin.between(*DUREE_TRIMESTRE)]
    x = x.sort_values(cle + ["fin", "depose_9m"]).drop_duplicates(cle + ["fin"], keep="first")
    q4 = pd.DataFrame({"cik": x["cik"], "famille": x["famille"], "concept": x["concept"],
                       "debut": x["fin_9m"] + pd.Timedelta(days=1), "fin": x["fin"],
                       "valeur": x["valeur"] - x["valeur_9m"],
                       "depose": np.maximum(x["depose"].values, x["depose_9m"].values), "deduit": True})
    tout = pd.concat([q, q4], ignore_index=True).sort_values(cle + ["fin", "deduit", "depose"])
    # un trimestre par (CIK, concept) et par clôture, à 7 jours près : le déposé avant le déduit, puis le plus ancien
    tout["groupe_fin"] = tout.groupby(cle)["fin"].transform(lambda s: (s.diff().dt.days.fillna(999) > 7).cumsum())
    tout = tout.drop_duplicates(cle + ["groupe_fin"], keep="first").drop(columns="groupe_fin")
    return tout.reset_index(drop=True)


def variations(tr: pd.DataFrame) -> pd.DataFrame:
    """Variation d'un an de chaque trimestre, même concept des deux côtés ; le premier concept de la liste présent
    pour les deux l'emporte. Datée du plus tardif des deux dépôts."""
    cle = ["cik", "famille", "concept"]
    a = tr.sort_values("fin").copy()
    a["cible"] = a["fin"] - pd.Timedelta(days=365)
    b = tr.sort_values("fin")[cle + ["fin", "valeur", "depose"]].rename(
        columns={"fin": "fin_prec", "valeur": "valeur_prec", "depose": "depose_prec"})
    m = pd.merge_asof(a.sort_values("cible"), b.sort_values("fin_prec"), left_on="cible", right_on="fin_prec",
                      by=cle, direction="nearest", tolerance=pd.Timedelta(days=16))
    m = m.dropna(subset=["fin_prec"])
    m = m[(m["fin"] - m["fin_prec"]).dt.days.between(*ECART_UN_AN)].copy()
    m["variation"] = m["valeur"] - m["valeur_prec"]
    m["connue"] = np.maximum(m["depose"].values, m["depose_prec"].values)
    rang = {c: i for fam in ("bpa", "ca") for i, c in enumerate(ED.CONCEPTS[fam])}
    m["priorite"] = m["concept"].map(rang)
    m = m.sort_values(["cik", "famille", "fin", "priorite"]).drop_duplicates(["cik", "famille", "fin"], keep="first")
    return m[["cik", "famille", "concept", "fin", "valeur", "valeur_prec", "variation", "connue"]].reset_index(drop=True)


def sue(v: pd.DataFrame, n: int = 8, minimum: int = 6, portee_jours: int = 8 * 92 + 30) -> pd.DataFrame:
    """SUE du trimestre q : variation de q / écart type des `n` variations précédentes (au moins `minimum`, sur
    au plus `portee_jours` avant q). Datée du plus tardif des dépôts lus."""
    out = []
    for (cik, fam), g in v.sort_values("fin").groupby(["cik", "famille"], sort=False):
        d = g["variation"].to_numpy(np.float64)
        fin = g["fin"].values.astype("datetime64[D]").astype(np.int64)
        conn = g["connue"].values.astype("datetime64[D]").astype(np.int64)
        prec = pd.Series(d).shift(1)
        et = prec.rolling(n, min_periods=minimum).std().to_numpy()
        nb = prec.rolling(n, min_periods=1).count().to_numpy()
        plus_ancienne = pd.Series(fin).shift(1).rolling(n, min_periods=1).min().to_numpy()
        conn_max = np.maximum(conn, pd.Series(conn).shift(1).rolling(n, min_periods=1).max().fillna(0).to_numpy())
        # « non nul » au sens numérique : un écart type sous 1e-6 fois le niveau est du bruit d'arrondi
        plancher = 1e-6 * max(float(np.nanmedian(np.abs(g["valeur_prec"].to_numpy(np.float64)))), 1e-12)
        ok = (nb >= minimum) & (et > plancher) & (fin - plus_ancienne <= portee_jours)
        out.append(pd.DataFrame({"cik": cik, "famille": fam, "fin": g["fin"].values[ok],
                                 "sue": d[ok] / et[ok], "connue": conn_max[ok].astype("datetime64[D]")}))
    s = pd.concat(out, ignore_index=True)
    s["connue"] = pd.to_datetime(s["connue"])
    return s


def variables_trimestrielles(faits: pd.DataFrame) -> pd.DataFrame:
    """Table longue (CIK, variable, fin du trimestre, valeur, date connue) des trois variables."""
    tr = trimestres(premieres_valeurs(faits))
    v = variations(tr)
    s = sue(v)
    parts = [s[s["famille"] == "bpa"].assign(variable="sue_bpa").rename(columns={"sue": "valeur"}),
             s[s["famille"] == "ca"].assign(variable="sue_ca").rename(columns={"sue": "valeur"})]
    ca = v[(v["famille"] == "ca") & (v["valeur"] > 0) & (v["valeur_prec"] > 0)]
    parts.append(pd.DataFrame({"cik": ca["cik"], "fin": ca["fin"], "valeur": np.log(ca["valeur"] / ca["valeur_prec"]),
                               "connue": ca["connue"], "variable": "croissance_ca"}))
    out = pd.concat([p[["cik", "variable", "fin", "valeur", "connue"]] for p in parts], ignore_index=True)
    return out[np.isfinite(out["valeur"])].reset_index(drop=True)


# --- 2. Panel mensuel -----------------------------------------------------------------------------------------

def panel_mensuel(vq: pd.DataFrame, lien: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Au mois t, pour chaque titre relié : la dernière valeur connue au plus tard à la dernière séance du mois
    (colonne `date` du panel), si elle a moins de FRAICHEUR_JOURS jours."""
    base = panel[["permno", "eom", "date", "me", "gics"]].merge(lien[["permno", "eom", "cik"]], on=["permno", "eom"],
                                                                how="left")
    out = base.copy()
    reliee = base.dropna(subset=["cik"]).copy()
    reliee["cik"] = reliee["cik"].astype(np.int64)
    reliee["date"] = reliee["date"].astype("datetime64[ns]")
    reliee = reliee.sort_values("date")
    for var in VARIABLES:
        x = vq[vq["variable"] == var][["cik", "connue", "valeur", "fin"]].sort_values("connue")
        x["cik"] = x["cik"].astype(np.int64)
        x["connue"] = x["connue"].astype("datetime64[ns]")
        m = pd.merge_asof(reliee[["permno", "eom", "date", "cik"]], x, left_on="date", right_on="connue", by="cik",
                          direction="backward")
        frais = (m["date"] - m["connue"]).dt.days <= FRAICHEUR_JOURS
        m.loc[~frais, ["valeur", "connue", "fin"]] = np.nan
        m = m.rename(columns={"valeur": var, "connue": f"connue_{var}", "fin": f"trimestre_{var}"})
        out = out.merge(m[["permno", "eom", var, f"connue_{var}", f"trimestre_{var}"]], on=["permno", "eom"], how="left")
    for var in VARIABLES:
        if (out[f"connue_{var}"] > out["date"]).any():
            raise K.Violation(f"{var} : une valeur déposée après la dernière séance du mois")
    return out


def lire_panel() -> pd.DataFrame:
    """Colonnes du panel utiles ici (cache du kit)."""
    return D.panel()[["permno", "eom", "date", "me", "gics"]]


def construire(force: bool = False) -> pd.DataFrame:
    """Variables trimestrielles puis panel mensuel, en cache dans donnees_externes/edgar/derives/."""
    chemin = ED.DERIVES / "surprise_mensuelle.parquet"
    if chemin.exists() and not force:
        return pd.read_parquet(chemin)
    lm = ED.lien()
    vq = variables_trimestrielles(ED.lire_faits(lm["cik"].unique()))
    vq.to_parquet(ED.DERIVES / "variables_trimestrielles.parquet", index=False)
    m = panel_mensuel(vq, lm, lire_panel())
    m.to_parquet(chemin, index=False)
    return m


# --- 3. Couverture ----------------------------------------------------------------------------------------------

def couverture(m: pd.DataFrame, lm: pd.DataFrame, cal: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Couverture des plus de 2 Md$ par année, et des titres sortis du panel avant 2024 (comparée au corpus)."""
    g = m[m["me"] >= SEUIL_ME].copy()
    g["annee"] = g["eom"].dt.year
    g["relie"] = g["cik"].notna()
    for v in VARIABLES:
        g[f"a_{v}"] = g[v].notna()
    me = g["me"].clip(lower=0)
    lignes = []
    for y, h in g.groupby("annee"):
        w = me.loc[h.index]
        d = {"annee": y, "titres_mois": len(h), "titres_par_mois": len(h) / h["eom"].nunique(),
             "part_reliee": h["relie"].mean()}
        for v in VARIABLES:
            d[f"part_{v}"] = h[f"a_{v}"].mean()
            d[f"part_capi_{v}"] = (w * h[f"a_{v}"]).sum() / w.sum()
        lignes.append(d)
    annees = pd.DataFrame(lignes)

    # sortis du panel avant 2024, au moins 1 Md$ à un moment : la mesure du 24/10 (1,4 % couverts par le corpus)
    p = m.groupby("permno").agg(derniere=("eom", "max"), me_max=("me", "max"))
    fin = m["eom"].max()
    relies = set(lm["permno"])
    a_var = set(m.loc[m["sue_bpa"].notna(), "permno"])
    a_ca = set(m.loc[m["croissance_ca"].notna(), "permno"])
    a_202 = set(cal["permno"])
    lignes = []
    for seuil in (1000.0, SEUIL_ME):
        q = p[p["me_max"] >= seuil]
        for nom, x in (("sortis_avant_2024", q[q["derniere"] < pd.Timestamp("2024-01-01")].index),
                       ("presents_a_la_fin", q[q["derniere"] >= fin].index)):
            lignes.append({"seuil_me_max": seuil, "groupe": nom, "titres": len(x),
                           "part_reliee": np.mean([j in relies for j in x]),
                           "part_avec_202_edgar": np.mean([j in a_202 for j in x]),
                           "part_avec_sue_bpa": np.mean([j in a_var for j in x]),
                           "part_avec_croissance_ca": np.mean([j in a_ca for j in x])})
    sorties = pd.DataFrame(lignes)

    # année par année, comme survivance_couverture.csv : titres de plus de 2 Md$ qui sortent dans l'année qui suit
    der = p["derniere"]
    g["sort"] = np.where(der.reindex(g["permno"]).values >= fin, "survit",
                         np.where(der.reindex(g["permno"]).values <= (g["eom"] + pd.DateOffset(months=12)).values,
                                  "sort_dans_les_12_mois", "sort_plus_tard"))
    surv = g.groupby(["annee", "sort"]).agg(titres_mois=("permno", "size"), part_sue_bpa=("a_sue_bpa", "mean"),
                                           part_reliee=("relie", "mean")).reset_index()
    return {"couverture_annees": annees, "couverture_sorties": sorties, "couverture_survivance": surv}


def calendrier_edgar(lm: pd.DataFrame) -> pd.DataFrame:
    """Publications 2.02 d'EDGAR par permno, compléments à moins de 30 jours retirés, avec le jour 0 (séance)."""
    sub = ED.lire_submissions()
    dep = E.dedoublonner(E.verifier_source(ED.publications_202(sub["depots"], lm)))
    seances = D.matrice_quotidienne()[0]
    i0, ie = E.jours_evenement(dep["filing_date"], seances)
    garde = ie < len(seances) - 1
    return dep[garde].assign(i0=i0[garde]).reset_index(drop=True)


# --- 4. IC ------------------------------------------------------------------------------------------------------

def rendements_futurs(R: np.ndarray, h: int) -> np.ndarray:
    """F[f, j] = rendement composé des séances f+1 à f+h, écrêté à ±ECRETAGE par séance, séance manquante à 0."""
    L = np.vstack([np.zeros((1, R.shape[1])), np.cumsum(np.log1p(np.nan_to_num(np.clip(R, -ECRETAGE, ECRETAGE))),
                                                        axis=0, dtype=np.float64)])
    nT = R.shape[0]
    F = np.full(R.shape, np.nan)
    F[:nT - h] = np.expm1(L[h + 1:nT + 1] - L[1:nT - h + 1])
    return F


def table_ic(m: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Une ligne par (mois, titre de l'univers) : variables, et rendements futurs de la séance de formation."""
    dates, permnos, R, _ = D.matrice_quotidienne()
    j_de = {int(p): i for i, p in enumerate(permnos)}
    x = m[(m["me"] >= SEUIL_ME) & m["permno"].isin(j_de)].copy()
    x["f"] = np.searchsorted(dates.values, x["eom"].values, side="right")
    x = x[x["f"] < len(dates) - 1]
    x["j"] = x["permno"].map(j_de)
    x = x[~np.isnan(R[x["f"].values, x["j"].values])]          # cote à la séance de formation
    x["date_formation"] = dates[x["f"].values]
    for h in horizons:
        F = rendements_futurs(R, h)
        x[f"r{h}"] = F[x["f"].values, x["j"].values]
        fin_fenetre = np.minimum(x["f"].values + h, len(dates) - 1)
        x[f"fin{h}"] = dates[fin_fenetre]
        x.loc[x["f"].values + h >= len(dates), f"r{h}"] = np.nan
    return x


def mois_2014(vq: pd.DataFrame, lien: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Vérification hors règle (JOURNAL.md, 24/10) : les fins de mois de 2014, univers et CIK de la ligne 2015-01.

    Univers choisi en janvier 2015 : survivants de 2014, triés sur une capitalisation postérieure. Descriptif.
    """
    dates = D.matrice_quotidienne()[0]
    premier = panel["eom"].min()
    p0 = panel[(panel["eom"] == premier) & (panel["me"] >= SEUIL_ME)][["permno", "me", "gics"]]
    l0 = lien[lien["eom"] == premier][["permno", "cik"]]
    fins = pd.date_range("2014-01-31", "2014-12-31", freq="ME")
    lignes = []
    for eom in fins:
        derniere = dates[dates <= eom].max()
        lignes.append(p0.assign(eom=eom, date=derniere))
    p14 = pd.concat(lignes, ignore_index=True)
    l14 = p14[["permno", "eom"]].merge(l0, on="permno", how="inner")
    return panel_mensuel(vq, l14, p14)


def ic_periode(x: pd.DataFrame, periode: str, variables=VARIABLES, horizons=HORIZONS) -> pd.DataFrame:
    """IC de rang mensuel moyen de chaque variable et de chaque horizon sur une période (règle du journal)."""
    debut, fin = map(pd.Timestamp, PERIODES[periode])
    lignes = []
    for h in horizons:
        y = x[(x["date_formation"] >= debut) & (x["date_formation"] <= fin) & (x[f"fin{h}"] <= fin)]
        for v in variables:
            z = y.dropna(subset=[v, f"r{h}"])
            ic = z.groupby("eom").apply(lambda g: g[v].rank().corr(g[f"r{h}"].rank()) if len(g) >= 30 else np.nan,
                                        include_groups=False).dropna()
            t = (ic.mean() / ic.std() * np.sqrt(len(ic))) if h <= 21 else E.t_newey_west(ic.values, int(np.ceil(h / 21)) - 1)
            lignes.append({"periode": periode, "variable": v, "horizon": h, "ic_moyen": ic.mean(), "t": t,
                           "mois": len(ic), "titres_par_mois": z.groupby("eom").size().mean(),
                           "part_ic_positifs": (ic > 0).mean()})
    return pd.DataFrame(lignes)


# --- 5. Signaux des jambes ----------------------------------------------------------------------------------------

def secteur2(gics: pd.Series) -> pd.Series:
    """Secteur GICS à deux chiffres ; 0 quand il manque."""
    s = gics.astype(str).str[:2]
    return pd.to_numeric(s.where(s.str.isdigit()), errors="coerce").fillna(0).astype(int)


def signal_seul(m: pd.DataFrame, var: str, sens: float) -> pd.DataFrame:
    """Rang de la variable signée dans son secteur, centré dans [-0,5 ; 0,5], parmi les plus de 2 Md$ qui l'ont."""
    x = m[(m["me"] >= SEUIL_ME) & m[var].notna()][["permno", "eom", "gics", var]].copy()
    x["secteur"] = secteur2(x["gics"])
    x["signe"] = sens * x[var].astype(np.float64)
    x["signal"] = x.groupby(["eom", "secteur"])["signe"].rank(pct=True) - 0.5
    return x[["permno", "eom", "signal"]]


def reordonner(actuel: np.ndarray, variable: np.ndarray, poids: float) -> np.ndarray:
    """Les titres d'un secteur reçoivent, dans l'ordre de (1 - poids) x rang actuel + poids x rang de la variable,
    les valeurs du signal actuel qu'ils portaient ensemble. À poids nul, rien ne bouge."""
    n = len(actuel)
    ra = pd.Series(actuel).rank().to_numpy() / n
    rv = pd.Series(variable).rank().to_numpy() / n
    z = (1 - poids) * ra + poids * rv
    ordre = np.lexsort((ra, z))                       # ex aequo départagés par le rang actuel
    out = np.empty(n)
    out[ordre] = np.sort(actuel)
    return out


def signal_combine(pred: pd.DataFrame, m: pd.DataFrame, var: str, sens: float, poids: float = POIDS_COMBINAISON,
                   col: str = "ridge") -> pd.DataFrame:
    """Signal actuel, les grandes capitalisations couvertes reclassées dans leur secteur avec la variable."""
    x = pred[["permno", "eom", col]].merge(m[["permno", "eom", "me", "gics", var]], on=["permno", "eom"], how="left")
    x["signal"] = x[col].astype(np.float64)
    x["secteur"] = secteur2(x["gics"])
    couv = (x["me"] >= SEUIL_ME) & x[var].notna() & x[col].notna()
    for _, idx in x[couv].groupby(["eom", "secteur"]).groups.items():
        if len(idx) < 2:
            continue
        x.loc[idx, "signal"] = reordonner(x.loc[idx, col].to_numpy(np.float64), sens * x.loc[idx, var].to_numpy(np.float64),
                                          poids)
    return x[["permno", "eom", "signal"]]


def candidats(pred: pd.DataFrame, m: pd.DataFrame, sens: dict) -> dict[str, pd.DataFrame]:
    """Les six signaux de la règle, plus la retenue (signal actuel tel quel)."""
    out = {"retenue": pred[["permno", "eom", "ridge"]].rename(columns={"ridge": "signal"})}
    for v in VARIABLES:
        out[f"{v}_seule"] = signal_seul(m, v, sens[v])
        out[f"{v}_combinee"] = signal_combine(pred, m, v, sens[v])
    return out


# --- 6. Simulations -------------------------------------------------------------------------------------------

def fenetres(prep: dict, cal: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Matrices séances x titres : à 5 séances d'un jour 0 d'EDGAR ; à moins de 63 séances d'un jour 0."""
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    c = cal[cal["permno"].isin(j_de)]
    nT, nJ = prep["R"].shape
    return E.matrices_fenetres(c["i0"].to_numpy(), c["permno"].map(j_de).to_numpy(), nT, nJ)


def mesurer(prep: dict, pp: C.ParamsPortefeuille, fin: str, nom: str, fen=None, connu=None) -> dict:
    """IR, bêtas, rotation 9.3, coûts, et part de l'exposition et du rendement avant coûts en fenêtre de résultats."""
    with E.couts_par_ligne() as (ordres, emprunts):
        r = B.simuler(prep, pp, C.ParamsCouts(), nom=nom, fin=fin)
    j, rb = r["jour"], r["rebal"].iloc[1:]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    ligne = {"variante": nom, "tampon": pp.tampon, "IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
             "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
             "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
             "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
             "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
             "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
             "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans, "lignes_min": int(j["n"].min())}
    if fen is not None:
        tab, _ = E.part_fenetres(r, prep, fen, connu, ordres, emprunts)
        livre = E.ajouter_livre(tab)
        lv = livre[(livre["jambe"] == "livre") & (livre["classe"] == "fenetre")].iloc[0]
        ligne.update({"fenetre_part_exposition": lv["part_de_l_exposition"],
                      "fenetre_avant_couts_pct_an": lv["brut_pct_an"], "fenetre_part_du_brut": lv["part_du_brut"],
                      "fenetre_net_pct_an": lv["net_pct_an"]})
        sans = livre[(livre["jambe"] == "livre") & (livre["classe"] == "sans_calendrier")].iloc[0]
        ligne["sans_calendrier_part_exposition"] = sans["part_de_l_exposition"]
    return ligne


def preparer(signal: pd.DataFrame, periode: str) -> tuple[dict, str]:
    """Préparation du moteur pour un signal : 'validation' (2019-2020) ou 'test' (01/2021-08/2026)."""
    debut, fin = PERIODES[periode]
    return B.preparer(signal, "signal", debut=debut), fin


def predictions(periode: str) -> pd.DataFrame:
    """Signal actuel (Ridge du kit) de la période, comme dans les tâches précédentes."""
    nom = "predictions_validation.parquet" if periode == "validation" else "predictions.parquet"
    return pd.read_parquet(C.SORTIES / nom)


def ecrire_csv(t: pd.DataFrame, chemin) -> None:
    """Écriture atomique."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.4f")
    tmp.replace(chemin)


def ajouter(chemin, ligne: dict) -> None:
    """Ajoute une simulation au CSV dès qu'elle finit (reprise possible)."""
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame()
    ecrire_csv(pd.concat([t, pd.DataFrame([ligne])], ignore_index=True), chemin)


def deja(chemin, nom: str, tampon: float):
    """Ligne déjà calculée, ou None."""
    if not chemin.exists():
        return None
    t = pd.read_csv(chemin)
    t = t[(t["variante"] == nom) & (t["tampon"] == tampon)]
    return t.iloc[0].to_dict() if len(t) else None


def sens_entrainement() -> dict:
    """Signe de l'IC moyen à 21 séances sur l'entraînement, lu dans ic_entrainement_validation.csv."""
    t = pd.read_csv(SORTIE / "ic_entrainement_validation.csv")
    t = t[(t["periode"] == "entrainement") & (t["horizon"] == 21)].set_index("variable")["ic_moyen"]
    return {v: float(np.sign(t[v]) or 1.0) for v in VARIABLES}


def choisir(v: pd.DataFrame, ret: dict) -> dict:
    """Règle du journal : bêtas dans ±0,10, meilleur IR net, remplace la retenue s'il la bat de 0,10."""
    choix = {"variante": "retenue", "tampon": ret["tampon"], "IR_net_retenue": ret["IR_net"], "candidats": {}}
    meilleur = None
    for nom, d in v.items():
        passe = d is not None and abs(d["beta_quotidien"]) <= BORNE_BETA and abs(d["beta_mensuel"]) <= BORNE_BETA
        choix["candidats"][nom] = {"tampon": None if d is None else d["tampon"], "passe": bool(passe),
                                   **({} if d is None else {k: d[k] for k in ("IR_net", "beta_quotidien", "beta_mensuel",
                                                                              "rotation_9.3_%/an")})}
        if passe and (meilleur is None or d["IR_net"] > v[meilleur]["IR_net"]):
            meilleur = nom
    if meilleur is not None and v[meilleur]["IR_net"] >= ret["IR_net"] + MARGE_IR:
        choix.update(variante=meilleur, tampon=v[meilleur]["tampon"])
    choix["meilleur_qui_passe"] = meilleur
    return choix


def verifier_choix() -> dict:
    """Recalcule la règle depuis validation.csv et la compare à choix.json ; le choix doit précéder le test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    v = pd.read_csv(SORTIE / "validation.csv")
    ret = v[v["variante"] == "retenue"].iloc[0].to_dict()
    res = {}
    for nom in choix["candidats"]:
        g = v[(v["variante"] == nom) & v["IR_net"].notna()].sort_values("tampon")
        g = g[g["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE]
        res[nom] = g.iloc[0].to_dict() if len(g) else None
    recalc = choisir(res, ret)
    assert (recalc["variante"], recalc["tampon"]) == (choix["variante"], choix["tampon"]), (recalc, choix)
    if (SORTIE / "test_horodatage.json").exists():
        t = json.loads((SORTIE / "test_horodatage.json").read_text(encoding="utf-8"))
        assert t["debut_test"] > choix["ecrit_le"], "le test a été lu avant le choix"
    return recalc


# --- Étapes -------------------------------------------------------------------------------------------------------

def etape_variables() -> None:
    m = construire(force=True)
    lm = ED.lien()
    cal = calendrier_edgar(lm)
    cal.to_parquet(ED.DERIVES / "calendrier_202_edgar.parquet", index=False)
    for nom, t in couverture(m, lm, cal).items():
        ecrire_csv(t, SORTIE / f"{nom}.csv")
        print(nom, "\n", t.round(3).to_string(index=False), flush=True)


def etape_ic() -> None:
    m = construire()
    x = table_ic(m)
    vq = pd.read_parquet(ED.DERIVES / "variables_trimestrielles.parquet")
    x14 = table_ic(mois_2014(vq, ED.lien(), lire_panel()))
    t = pd.concat([ic_periode(x14, "verification_2014"), ic_periode(x, "entrainement"), ic_periode(x, "validation")],
                  ignore_index=True)
    ecrire_csv(t, SORTIE / "ic_entrainement_validation.csv")
    print(t.round(4).to_string(index=False))


def lire_calendrier() -> pd.DataFrame:
    return pd.read_parquet(ED.DERIVES / "calendrier_202_edgar.parquet")


def etape_validation() -> dict:
    m = construire()
    sens = sens_entrainement()
    pp0 = params_retenue()
    sig = candidats(predictions("validation"), m, sens)
    chemin = SORTIE / "validation.csv"
    cal = lire_calendrier()
    resultats = {}
    for nom, s in sig.items():
        prep, fin = preparer(s, "validation")
        fen, connu = fenetres(prep, cal)
        grille = (pp0.tampon,) if nom == "retenue" else TAMPONS
        resultats[nom] = None
        for x in grille:
            d = deja(chemin, nom, x)
            if d is None:
                t0 = time.time()
                try:
                    d = mesurer(prep, replace(pp0, tampon=x), fin, nom, fen, connu)
                    d["note"] = ""
                except K.Violation as e:
                    d = {"variante": nom, "tampon": x, "note": f"refusé par les contrôles : {e}"}
                ajouter(chemin, d)
                print(f"{nom} tampon {x} : IR net {d.get('IR_net', np.nan):.3f}, rotation "
                      f"{d.get('rotation_9.3_%/an', np.nan):.0f} %, {time.time() - t0:.0f} s", flush=True)
            if d.get("note") or pd.isna(d.get("IR_net")):
                continue
            if nom == "retenue" or d["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE:
                resultats[nom] = d
                break
    ret = resultats.pop("retenue")
    choix = choisir(resultats, ret)
    choix["sens"] = sens
    choix["ecrit_le"] = pd.Timestamp.now().isoformat(timespec="seconds")
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(choix, ensure_ascii=False, indent=1, default=float))
    return choix


def etape_test() -> None:
    chemin_choix = SORTIE / "choix.json"
    if not chemin_choix.exists():
        raise SystemExit("pas de choix.json : la validation d'abord")
    choix = json.loads(chemin_choix.read_text(encoding="utf-8"))
    if not (SORTIE / "test_horodatage.json").exists():
        (SORTIE / "test_horodatage.json").write_text(json.dumps(
            {"debut_test": pd.Timestamp.now().isoformat(timespec="seconds")}), encoding="utf-8")
    m = construire()
    x = table_ic(m)
    ecrire_csv(ic_periode(x, "test"), SORTIE / "ic_test.csv")
    sig = candidats(predictions("test"), m, choix["sens"])
    pp0 = params_retenue()
    chemin = SORTIE / "test.csv"
    cal = lire_calendrier()
    taches = [(nom, s, pp0.tampon if nom == "retenue" else choix["candidats"][nom]["tampon"]) for nom, s in sig.items()]
    taches.append(("retenue_tampon_6_information", sig["retenue"], 6.0))     # hors règle, voir JOURNAL.md
    for nom, s, tampon in taches:
        if tampon is None or deja(chemin, nom, tampon) is not None:
            continue
        prep, fin = preparer(s, "test")
        fen, connu = fenetres(prep, cal)
        try:
            d = mesurer(prep, replace(pp0, tampon=tampon), fin, nom, fen, connu)
            d["note"] = ""
        except K.Violation as e:
            d = {"variante": nom, "tampon": tampon, "note": f"refusé par les contrôles : {e}"}
        ajouter(chemin, d)
        print(pd.DataFrame([d]).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    {"variables": etape_variables, "ic": etape_ic, "validation": etape_validation,
     "test": etape_test}[sys.argv[1] if len(sys.argv) > 1 else "variables"]()
