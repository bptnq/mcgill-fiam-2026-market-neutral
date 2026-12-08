"""Événements 8-K reconstruits depuis EDGAR dans la construction F03 (piste 8 de docs/pistes.md ; règle dans
JOURNAL.md, 24/10, écrite et committée avant tout calcul de rendement).

    PYTHONPATH=src uv run python -m kit.evenements_8k variables   # 8-K d'EDGAR, variables du mois, couverture
    PYTHONPATH=src uv run python -m kit.evenements_8k controle    # contrôle point dans le temps (avant tout calcul)
    PYTHONPATH=src uv run python -m kit.evenements_8k predire     # Ridge f-065 sur 2017-2020, contrôle (i)
    PYTHONPATH=src uv run python -m kit.evenements_8k ic          # IC 2017-2020 des variables et des signaux
    PYTHONPATH=src uv run python -m kit.evenements_8k valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.evenements_8k test        # refuse sans choix.json committé ; une seule lecture

Un 8-K (formulaire original, amendements exclus) est public à la date D = max(date de dépôt, date brute
d'acceptation), connu à la première séance qui suit D. Il est rattaché au permno par le lien CIK du mois de D
(avant 2015, par le lien de janvier 2015). Les variables du mois t comptent les 8-K dont D tombe dans les 1, 3 ou 6
derniers mois civils jusqu'à la fin du mois t : tous sont connus au plus tard à la formation (première séance après
la fin du mois t), où le livre se forme à la clôture. Les étapes `variables` et `controle` ne lisent aucun
rendement ; `predire` à `valider` ne lisent aucune cible ni aucun rendement postérieur à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import edgar as ED
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import reaction_resultats as RR
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "evenements_8k"
CACHE = C.CACHE / "evenements_8k"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = VR.PERIODES
VALIDATION = VR.VALIDATION
FORMES = ("8-K",)                            # amendements exclus : ils reprennent le plus souvent un 8-K déjà compté
ITEMS = {"i502": "5.02", "i101": "1.01", "i102": "1.02", "i201": "2.01", "i205": "2.05", "i206": "2.06",
         "i401": "4.01", "i402": "4.02", "i301": "3.01", "i801": "8.01"}
HORS_TOTAL = {"2.02", "9.01"}                # « tot » : 8-K qui porte au moins un item hors 2.02 et 9.01
GROUPES = tuple(ITEMS) + ("tot",)
FENETRES = (1, 3, 6)                         # mois civils jusqu'à la fin du mois t
ALERTE = ("i402", "i401", "i301")
FENETRE_ALERTE = 3
VARIABLES = tuple(f"{g}_{q}{k}" for g in GROUPES for q in ("n", "p") for k in FENETRES)
GROUPE_DEPARTAGE = 2
T_MIN = 1.5
MARGE_IR = 0.10
DEBUT_LIEN = pd.Timestamp("2015-01-31")
REGLE = "JOURNAL.md, événements 8-K d'EDGAR, 24/10 (règle committée avant tout calcul de rendement), règles de 14:35, 14:38 et 15:32"
LIGNES = {REFERENCE: "kit", "f-065_8k_ridge": "ridge", "f-066_8k_shorts": "departage"}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]
LIGNE_RIDGE = "f-065_8k_ridge"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. 8-K d'EDGAR rattachés aux titres ------------------------------------------------------------------------------

def depots_8k(depots: pd.DataFrame | None = None) -> pd.DataFrame:
    """8-K d'EDGAR (originaux) : CIK, date publique D, et une colonne booléenne par groupe d'items."""
    if depots is None:
        depots = pd.read_parquet(ED.DERIVES / "depots.parquet")
    d = depots[depots["form"].isin(FORMES)].copy()
    acc = pd.to_datetime(d["acceptation"]).dt.normalize()
    dep = pd.to_datetime(d["date_depot"]).dt.normalize()
    d["D"] = np.maximum(dep.values, acc.fillna(dep).values)
    items = d["items"].fillna("").str.split(",")
    for g, it in ITEMS.items():
        d[g] = items.map(lambda x, it=it: it in x)
    d["tot"] = items.map(lambda x: any(i.strip() and i.strip() not in HORS_TOTAL for i in x))
    return d[["cik", "accession", "date_depot", "acceptation", "D"] + list(GROUPES)].reset_index(drop=True)


def rattacher(ev: pd.DataFrame, lm: pd.DataFrame) -> pd.DataFrame:
    """8-K -> permno par le lien CIK du mois de D ; avant 2015-01, par le lien de 2015-01 (identité, pas de valeur)."""
    e = ev.assign(eom=(pd.to_datetime(ev["D"]) + pd.offsets.MonthEnd(0)).dt.normalize())
    e["eom_lien"] = e["eom"].where(e["eom"] >= DEBUT_LIEN, DEBUT_LIEN)
    l = lm[["cik", "permno", "eom"]].rename(columns={"eom": "eom_lien"})
    l = l.astype({"eom_lien": "datetime64[ns]"})
    e = e.astype({"eom_lien": "datetime64[ns]"})
    m = e.merge(l, on=["cik", "eom_lien"], how="inner")
    return m.drop(columns="eom_lien").reset_index(drop=True)


def num_mois(x) -> np.ndarray:
    t = pd.to_datetime(pd.Series(x))
    return (t.dt.year * 12 + t.dt.month - 1).to_numpy(np.int64)


def variables_mensuelles(cles: pd.DataFrame, ev: pd.DataFrame, lm: pd.DataFrame) -> pd.DataFrame:
    """Variables du mois t pour chaque ligne (permno, eom), dans l'ordre de `cles`.

    `ev` : 8-K rattachés (rattacher), avec D et les groupes d'items. Une ligne sans lien CIK au mois t : NaN partout
    (on ne sait pas) ; reliée et sans 8-K dans la fenêtre : 0.
    """
    base = pd.DataFrame({"permno": cles["permno"].to_numpy(np.int64), "mt": num_mois(cles["eom"])})
    e = ev.assign(mt=num_mois(ev["D"]))
    par_mois = e.groupby(["permno", "mt"])[list(GROUPES)].sum().astype(np.float64)
    out = {}
    decales = []
    for l in range(max(FENETRES)):
        k = base.assign(mt=base["mt"] - l)
        v = k.merge(par_mois, left_on=["permno", "mt"], right_index=True, how="left")[list(GROUPES)]
        decales.append(v.fillna(0.0).to_numpy())
    cum = np.cumsum(np.stack(decales), axis=0)                 # cum[k-1] : somme des k derniers mois
    for k in FENETRES:
        for i, g in enumerate(GROUPES):
            out[f"{g}_n{k}"] = cum[k - 1][:, i]
            out[f"{g}_p{k}"] = (cum[k - 1][:, i] > 0).astype(np.float64)
    v = pd.DataFrame(out)[list(VARIABLES)]
    relie = cles[["permno", "eom"]].astype({"eom": "datetime64[ns]"}).merge(
        lm[["permno", "eom"]].astype({"eom": "datetime64[ns]"}).assign(_l=True), on=["permno", "eom"],
        how="left")["_l"].fillna(False).to_numpy(bool)
    v.loc[~relie, :] = np.nan
    al = sum(v[f"{g}_n{FENETRE_ALERTE}"].to_numpy() for g in ALERTE)
    v["alerte"] = np.where(relie, (al > 0).astype(np.float64), np.nan)
    v.insert(0, "lien", relie.astype(np.float64))
    v.insert(0, "eom", cles["eom"].to_numpy())
    v.insert(0, "permno", cles["permno"].to_numpy(np.int64))
    return v


def construire_variables(force: bool = False) -> pd.DataFrame:
    """8-K rattachés et variables du mois (caches hors git)."""
    f_v, f_e = CACHE / "variables.parquet", CACHE / "evenements.parquet"
    if f_v.exists() and f_e.exists() and not force:
        return pd.read_parquet(f_v)
    t0 = time.time()
    lm = ED.lien()
    ev = rattacher(depots_8k(), lm)
    VR.ecrire_parquet(ev, f_e)
    cles, _, _ = M.rangs_mensuels()
    v = variables_mensuelles(cles[["permno", "eom"]], ev, lm)
    VR.ecrire_parquet(v, f_v)
    trace(f"{len(ev):,} 8-K rattachés à {ev['permno'].nunique():,} titres ; lignes reliées "
          f"{v['lien'].mean():.3f} ({time.time() - t0:.0f} s)")
    return v


# --- 2. Couverture, sans aucun rendement ------------------------------------------------------------------------------

def couverture_annuelle(v: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Par année : part des lignes reliées, part avec au moins un 8-K sur 6 mois, fréquence de chaque item sur 3 mois."""
    t = v.merge(panel[["permno", "eom", "me"]], on=["permno", "eom"], how="left")
    t["annee"] = pd.to_datetime(t["eom"]).dt.year
    out = []
    for (a, vend), g in t.groupby([t["annee"], t["me"] >= C.MANDAT.plancher_short_me]):
        d = {"annee": a, "univers": "vendable" if vend else "sous_500M", "lignes": len(g),
             "part_reliee": float(g["lien"].mean())}
        r = g[g["lien"] == 1]
        d["part_tot_6m"] = float(r["tot_p6"].mean())
        for gr in GROUPES:
            d[f"part_{gr}_3m"] = float(r[f"{gr}_p3"].mean())
        d["part_alerte"] = float(r["alerte"].mean())
        out.append(d)
    return pd.DataFrame(out)


def survivance(ev: pd.DataFrame, panel: pd.DataFrame, lm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Biais de survivance, comme evenements.survivance et sorties_sans_depot, avec les 8-K d'EDGAR (couverture seule).

    (1) Titres d'au moins 1 Md$ (maximum de leur historique) sortis du panel avant 2024, contre ceux présents à sa
    dernière date : part sans aucun 8-K rattaché, sans 8-K dans les 12 mois avant leur dernier mois, sans lien.
    (2) Année Y : part des titres présents dans Y qui ont un 8-K rattaché daté dans Y, selon leur sort.
    """
    fin_panel = panel["eom"].max()
    g = panel.groupby("permno").agg(derniere=("eom", "max"), me_max=("me", "max"))
    g = g[g["me_max"] >= 1000.0]
    groupes = {"sortis_avant_2024": g[g["derniere"] < pd.Timestamp("2024-01-01")],
               "presents_a_la_fin": g[g["derniere"] >= fin_panel]}
    e = ev[["permno", "D"]].copy()
    e["D"] = pd.to_datetime(e["D"])
    relies = set(lm["permno"].astype(np.int64))
    lignes = []
    for nom, h in groupes.items():
        x = e[e["permno"].isin(h.index)].merge(h[["derniere"]], left_on="permno", right_index=True)
        avant = x[(x["D"] <= x["derniere"]) & (x["D"] > x["derniere"] - pd.DateOffset(months=12))]
        lignes.append({"groupe": nom, "titres": len(h),
                       "sans_lien": int((~h.index.isin(relies)).sum()),
                       "sans_aucun_8k": int((~h.index.isin(set(x["permno"]))).sum()),
                       "sans_8k_12_mois_avant_la_fin": int((~h.index.isin(set(avant["permno"]))).sum())})
    sorties = pd.DataFrame(lignes)
    for c in ("sans_lien", "sans_aucun_8k", "sans_8k_12_mois_avant_la_fin"):
        sorties[f"part_{c}"] = sorties[c] / sorties["titres"]

    p = panel[["permno", "eom", "me"]].sort_values(["permno", "eom"]).copy()
    derniere = p.groupby("permno")["eom"].max()
    p["annee"] = p["eom"].dt.year
    cov = e.assign(annee=e["D"].dt.year)[["permno", "annee"]].drop_duplicates().assign(couvert=True)
    out = []
    for y, gy in p.groupby("annee"):
        if y >= fin_panel.year:
            continue
        t = gy.groupby("permno").first()[["me"]]
        t["derniere"] = derniere.reindex(t.index)
        t["sort"] = np.where(t["derniere"] >= fin_panel, "survit",
                             np.where(t["derniere"] <= pd.Timestamp(f"{y + 1}-12-31"), "sort_dans_l_annee_qui_suit",
                                      "sort_plus_tard"))
        c = cov[cov["annee"] == y].set_index("permno")["couvert"]
        t["couvert"] = c.reindex(t.index).astype("boolean").fillna(False).astype(bool)
        for univ, m in [("panel", np.ones(len(t), bool)), ("vendable", (t["me"] >= C.MANDAT.plancher_short_me).values)]:
            for s, h in t[m].groupby("sort"):
                out.append({"annee": y, "univers": univ, "sort": s, "n": len(h), "part_couverte": h["couvert"].mean()})
    o = pd.DataFrame(out)
    cou = o.pivot_table(index=["annee", "univers"], columns="sort", values="part_couverte")
    cou = cou.join(o.pivot_table(index=["annee", "univers"], columns="sort", values="n").add_prefix("n_")).reset_index()
    return sorties, cou


def frequences_items(ev: pd.DataFrame) -> pd.DataFrame:
    """Nombre de 8-K rattachés par année et par groupe d'items (D de 2014-07 à 2026-08)."""
    e = ev[(ev["D"] >= pd.Timestamp("2014-07-01")) & (ev["D"] <= pd.Timestamp(C.FIN_OOS))]
    e = e.drop_duplicates(["accession", "permno"])
    t = e.assign(annee=pd.to_datetime(e["D"]).dt.year).groupby("annee")[list(GROUPES)].sum()
    t.insert(0, "huit_k", e.groupby(pd.to_datetime(e["D"]).dt.year).size())
    return t.reset_index()


def decrire() -> None:
    """Variables, couverture et survivance : sorties/evenements_8k/couverture_*.csv (aucun rendement lu)."""
    v = construire_variables()
    ev = pd.read_parquet(CACHE / "evenements.parquet")
    lm = ED.lien()
    panel = D.panel()[["permno", "eom", "me"]]
    SORTIE.mkdir(parents=True, exist_ok=True)
    O.ecrire_atomique(couverture_annuelle(v, panel), SORTIE / "couverture_annuelle.csv")
    sorties, cou = survivance(ev, panel, lm)
    O.ecrire_atomique(sorties, SORTIE / "survivance_grandes_sorties.csv")
    O.ecrire_atomique(cou, SORTIE / "survivance_couverture.csv")
    O.ecrire_atomique(frequences_items(ev), SORTIE / "frequences_items.csv")
    trace("\n" + sorties.round(4).to_string(index=False))


# --- 3. Contrôle point dans le temps (avant toute simulation) --------------------------------------------------------

def controle_point_dans_le_temps(eom: str = "2019-06-30") -> dict:
    """Chaque 8-K compté est connu à la formation, et les variables d'un mois, recalculées avec les seuls dépôts publics
    au plus tard à la fin du mois et le lien des mois écoulés, sont identiques (valeurs et trous)."""
    v = pd.read_parquet(CACHE / "variables.parquet")
    ev = pd.read_parquet(CACHE / "evenements.parquet")
    dates = D.matrice_quotidienne()[0]
    # (a) tout 8-K du mois m est connu à la première séance après D, au plus tard la formation du mois m
    e = ev[(ev["D"] >= pd.Timestamp("2014-07-01")) & (ev["D"] <= dates[-2])]
    s1 = np.searchsorted(dates.values, e["D"].values.astype("datetime64[ns]"), side="right")
    fm = np.searchsorted(dates.values, e["eom"].values.astype("datetime64[ns]"), side="right")
    assert (s1 <= fm).all(), "un 8-K compté avant sa première séance publique"
    assert (pd.to_datetime(e["D"]).values >= pd.to_datetime(e["date_depot"]).values).all()
    assert (pd.to_datetime(e["D"]).values >= pd.to_datetime(e["acceptation"]).dt.normalize().values).all()
    # (b) recalcul sans rien de postérieur à la fin du mois
    eom = pd.Timestamp(eom)
    dep = pd.read_parquet(ED.DERIVES / "depots.parquet")
    dep = dep[(pd.to_datetime(dep["date_depot"]) <= eom)
              & (pd.to_datetime(dep["acceptation"]) < eom + pd.Timedelta(days=1))]
    lm = ED.lien()
    lm2 = lm[pd.to_datetime(lm["eom"]) <= eom]
    ev2 = rattacher(depots_8k(dep), lm2)
    lignes = v[pd.to_datetime(v["eom"]) == eom].reset_index(drop=True)
    v2 = variables_mensuelles(lignes[["permno", "eom"]], ev2, lm2)
    cols = list(VARIABLES) + ["alerte", "lien"]
    a, b = lignes[cols].to_numpy(np.float64), v2[cols].to_numpy(np.float64)
    ecart = float(np.nanmax(np.abs(a - b), initial=0.0))
    memes_trous = bool((np.isnan(a) == np.isnan(b)).all())
    if ecart > 0 or not memes_trous:
        raise SystemExit(f"contrôle point dans le temps échoué au {eom:%Y-%m} : écart {ecart}, trous {memes_trous}")
    return {"mois": f"{eom:%Y-%m}", "ecart_max": ecart, "lignes": int(len(lignes)),
            "huit_k_connus": int(len(ev2)), "huit_k_tous": int(len(ev)), "evenements_controles_a": int(len(e))}


# --- 4. Ridge f-065 : 147 rangs du kit + 66 rangs 8-K ----------------------------------------------------------------

def rangs_variables(cles: pd.DataFrame, v: pd.DataFrame) -> np.ndarray:
    """Rangs mensuels [-1, 1] des 66 variables, transformation de modele.rangs_mensuels, toutes lignes du mois."""
    if not (v["permno"].to_numpy() == cles["permno"].to_numpy()).all():
        raise ValueError("variables et rangs_cles ne sont pas dans le même ordre")
    V = v[list(VARIABLES)].to_numpy(dtype=np.float64)
    out = np.empty(V.shape, dtype=np.float32)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(V[idx]).astype(np.float32)
    return out


class ContexteRidge(RR.ContexteRidge):
    """Comme reaction_resultats.ContexteRidge, avec les 66 rangs 8-K à la place des trois rangs EAR."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        self.Z = np.hstack([X, rangs_variables(cles, variables_cache())])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    """Prévisions du kit pour une période (cache) : celles que F03 trade."""
    f = chemin_pred(periode, REFERENCE)
    if not f.exists():
        VR.ecrire_parquet(VR.kit_reference(periode), f)
    return pd.read_parquet(f)


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-065 et contrôle (i) : la référence par les sommes retombe sur le kit."""
    periodes = VALIDATION if etape == "validation" else ("test",)
    f_j = SORTIE / ("modele.json" if etape == "validation" else "modele_test.json")
    if f_j.exists() and all(chemin_pred(p, LIGNE_RIDGE).exists() for p in periodes):
        return json.loads(f_j.read_text(encoding="utf-8"))
    ctx = ContexteRidge()
    ref, j_ref = ctx.predire(False, etape)
    controle = {p: VR.controle_reference(ref[p], kit(p), p) for p in periodes}
    alphas = VR.alphas_reference()
    if etape == "validation":
        if abs(j_ref["modele_2021"]["alpha"] / alphas[2021] - 1) > 1e-6:
            raise SystemExit("contrôle (i) : pénalité de 2021 non retrouvée")
    else:
        ecarts = {a: (j_ref[str(a)]["alpha"], alphas[a]) for a in C.ANNEES_TEST
                  if abs(j_ref[str(a)]["alpha"] / alphas[a] - 1) > 1e-6}
        if ecarts:
            raise SystemExit(f"contrôle (i) : pénalités du kit non retrouvées {ecarts}")
    trace(f"contrôle (i) {etape} : {controle}")
    preds, jl = ctx.predire(True, etape)
    for p, t in preds.items():
        VR.ecrire_parquet(t, chemin_pred(p, LIGNE_RIDGE))
    journal = {"reference": {**j_ref, "controle_i": controle}, LIGNE_RIDGE: jl}
    SORTIE.mkdir(parents=True, exist_ok=True)
    VR.ecrire_json(f_j, journal)
    return journal


# --- 5. Signaux et départage des shorts ------------------------------------------------------------------------------

def variables_cache() -> pd.DataFrame:
    v = pd.read_parquet(CACHE / "variables.parquet")
    v["eom"] = pd.to_datetime(v["eom"])
    return v


def signal(periode: str, ligne: str) -> pd.DataFrame:
    """Prévisions passées au moteur pour une ligne (colonnes permno, eom, ridge)."""
    if LIGNES[ligne] == "ridge":
        return pd.read_parquet(chemin_pred(periode, LIGNE_RIDGE))[["permno", "eom", "ridge"]]
    return kit(periode)[["permno", "eom", "ridge"]]


def choisir_departage_alerte(s, elig_long, elig_short, w_actuel, ctx, pp):
    """f-066 : longs de F03 ; parmi les 2 x n plus faibles signaux vendables hors longs, une alerte (4.02, 4.01 ou
    3.01 sur 3 mois) départage : la variable passée à jambe_short.departager est -alerte (une alerte classe devant)."""
    from . import jambe_short as JS
    longs = JS.longs_retenue(s, elig_long, elig_short, w_actuel, pp)
    s2 = JS.departager(s, elig_short, -ctx["alerte"], GROUPE_DEPARTAGE * pp.n_short)
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def avec_departage(prep: dict) -> dict:
    al = RR.vecteurs_formation(prep, variables_cache(), "alerte")
    nJ = len(prep["permnos"])
    forms = {f: {**ctx, "alerte": np.nan_to_num(al.get(f, np.full(nJ, np.nan)), nan=0.0),
                 "choix_jambes": choisir_departage_alerte} for f, ctx in prep["formations"].items()}
    return {**prep, "formations": forms}


def alertes_parmi_shorts(periode: str) -> pd.DataFrame:
    """Pour information : titres en alerte parmi les 2 x n plus faibles vendables de F03 à chaque formation."""
    prep = avec_departage(B.preparer(kit(periode)[["permno", "eom", "ridge"]], "ridge",
                                     debut=PERIODES[periode][0]))
    pp = O.params_f03()
    out = []
    for f, c in prep["formations"].items():
        mt = VR.masque_tradable(c, pp)
        s = PF.neutraliser_signal(c["signal"], c, styles=True)
        Ei = np.flatnonzero(mt & ~np.isnan(s))
        groupe = Ei[np.argsort(s[Ei], kind="stable")][:GROUPE_DEPARTAGE * pp.n_short]
        out.append({"periode": periode, "formation": prep["dates"][f], "groupe": len(groupe),
                    "alertes_groupe": int(c["alerte"][groupe].sum()),
                    "alertes_moitie_basse": int(c["alerte"][groupe[:pp.n_short]].sum())})
    return pd.DataFrame(out)


# --- 6. IC : variables et signaux, tradables et neutralisés ----------------------------------------------------------

def ic_periode(periode: str) -> pd.DataFrame:
    """IC mensuels : variables 8-K (univers, tradables qui l'ont, neutralisées) et signaux des lignes (comme 15:25)."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = O.params_f03()
    v = variables_cache()
    cols = list(VARIABLES) + ["alerte"]
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    sig = {n: signal(periode, n) for n in LIGNES if LIGNES[n] != "departage"}
    univ = {n: VR.ic_mensuel(t.merge(ref[["permno", "eom", "ret_exc_lead1m", "mois_cible"]], on=["permno", "eom"]))
            for n, t in sig.items()}
    lignes = []
    for eom, g in ref.groupby("eom"):
        f = int(np.searchsorted(dates.values, np.datetime64(eom, "ns"), side="right"))
        if f not in prep["formations"]:
            continue
        c = prep["formations"][f]
        g = g[g["permno"].isin(j_de)]
        r = np.full(nJ, np.nan)
        r[g["permno"].map(j_de).to_numpy()] = g["ret_exc_lead1m"].to_numpy()
        mt = VR.masque_tradable(c, pp) & ~np.isnan(r)
        mc = pd.Timestamp(eom) + pd.offsets.MonthEnd(1)
        ve = v[v["eom"] == eom]
        ve = ve[ve["permno"].isin(j_de)]
        jv = ve["permno"].map(j_de).to_numpy()
        tout = g.merge(ve[["permno"] + cols], on="permno", how="left")
        for col in cols:
            x = np.full(nJ, np.nan)
            x[jv] = ve[col].to_numpy(np.float64)
            m = mt & ~np.isnan(x)
            xn = PF.neutraliser_signal(x, c, styles=True) if m.sum() > 10 else x
            tu = tout.dropna(subset=[col, "ret_exc_lead1m"])
            lignes.append({"periode": periode, "quoi": col, "mois_cible": mc,
                           "univers": RR.correlation_rang(tu[col].to_numpy(), tu["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]),
                           "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "n_tradables": int(m.sum()), "part_non_nulle_tradables": float(np.mean(x[m] > 0))
                           if m.any() else np.nan})
        for n, t in sig.items():
            tt = t[t["eom"] == eom]
            tt = tt[tt["permno"].isin(j_de)]
            s = np.full(nJ, np.nan)
            s[tt["permno"].map(j_de).to_numpy()] = tt["ridge"].to_numpy()
            m = mt & ~np.isnan(s)
            sn = PF.neutraliser_signal(s, c, styles=True)
            lignes.append({"periode": periode, "quoi": n, "mois_cible": mc, "univers": univ[n].get(mc, np.nan),
                           "tradables": RR.correlation_rang(s[m], r[m]), "neutralise": RR.correlation_rang(sn[m], r[m]),
                           "n_tradables": int(m.sum()), "part_non_nulle_tradables": np.nan})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for quoi in list(VARIABLES) + ["alerte"] + [n for n in LIGNES if LIGNES[n] != "departage"]:
            g = t[(t["quoi"] == quoi) & t["periode"].isin(pers)]
            d = {"periode": nom, "quoi": quoi, "tradables_moyens": float(g["n_tradables"].mean()),
                 "part_non_nulle_tradables": float(g["part_non_nulle_tradables"].mean()), "mois": int(len(g))}
            for col in ("univers", "tradables", "neutralise"):
                x = g[col].dropna()
                d[f"ic_{col}"] = float(x.mean()) if len(x) else np.nan
                d[f"t_{col}"] = float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan
                d[f"mois_{col}"] = int(len(x))
            out.append(d)
    return pd.DataFrame(out)


def ic(etape: str = "validation") -> pd.DataFrame:
    periodes = VALIDATION if etape == "validation" else ("test",)
    t = pd.concat([ic_periode(p) for p in periodes], ignore_index=True)
    groupes = ({"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)} if etape == "validation"
               else {"test": ["test"]})
    res = resumer_ic(t, groupes)
    nom = "ic_validation" if etape == "validation" else "ic_test"
    SORTIE.mkdir(parents=True, exist_ok=True)
    O.ecrire_atomique(t, SORTIE / f"{nom}_mensuel.csv")
    O.ecrire_atomique(res, SORTIE / f"{nom}.csv")
    trace("\n" + res[res["periode"] == ("2017-2020" if etape == "validation" else "test")].round(3).to_string(index=False))
    return res


# --- 7. Simulations, regroupement, choix ------------------------------------------------------------------------------

def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : préparation, simulation F03, mesures, séries gardées."""
    t0 = time.time()
    prep = B.preparer(signal(periode, ligne), "ridge", debut=PERIODES[periode][0])
    if LIGNES[ligne] == "departage":
        prep = avec_departage(prep)
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1])
        out.update(VR.mesurer(res), note="")
        VR.ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                          "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 3) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/evenements_8k/<période>.csv."""
    import os
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = [ex.submit(executer_ligne, p, n) for p, n in a_faire]
            for fu in futurs:
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    """2017-2020 : séries des deux périodes jointes (mise en œuvre de 14:38, point 1)."""
    from .validation_2017_2018 import regrouper_series
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    res = regrouper_series(*(lire_series(p, ligne) for p in VALIDATION))
    out.update(VR.mesurer(res), note="")
    return out, res


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """Colonnes de la différence mensuelle avec F03 pour chaque ligne d'une table."""
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in RR.t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle : filtres de 14:35, marge de 0,10 d'IR net et t >= 1,5 (15:32) ; le meilleur IR net des éligibles."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        note = r.get("note")
        filtres = bool(O.passe_filtres(r)) and not (isinstance(note, str) and note)
        dc = {"IR_net": float(r.get("IR_net", np.nan)), "beta_quotidien": float(r.get("beta_quotidien", np.nan)),
              "beta_mensuel": float(r.get("beta_mensuel", np.nan)), "rotation": float(r.get("rotation_9.3_%/an", np.nan)),
              "t_diff": float(r.get("t_diff", np.nan)), "diff_mensuelle_%": float(r.get("diff_mensuelle_%", np.nan)),
              "filtres": filtres}
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["eligible"] = dc["filtres"] and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    pit = {m: controle_point_dans_le_temps(m) for m in ("2019-06-30", "2017-01-31")}   # avant toute simulation
    trace(f"contrôle point dans le temps : {pit}")
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    lignes, jours = [], {}
    for n in LIGNES:
        d, res = regrouper(n, notes[n])
        lignes.append(d)
        jours[n] = None if res is None else res["jour"]
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tables[p] = ajouter_t(tables[p], jp)
        O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    ecarts = VR.verifier_reprise({"v1718": tables["v1718"], "v1920": tables["v1920"]}, reg)
    trace(f"contrôle (ii) : écarts d'IR net de F03 {ecarts}")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    al = pd.concat([alertes_parmi_shorts(p) for p in VALIDATION], ignore_index=True)
    O.ecrire_atomique(al, SORTIE / "alertes_shorts_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_ii_ecarts_IR_net=ecarts,
                 controle_point_dans_le_temps=pit,
                 alertes_parmi_les_2n_plus_faibles=float(al["alertes_groupe"].mean()),
                 test_2021_2026="ni prévu ni simulé avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    VR.ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; 8-K lus à temps."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    if (CACHE / "variables.parquet").exists() and (CACHE / "evenements.parquet").exists():
        ch["controle_recalcule"] = controle_point_dans_le_temps("2018-03-31")
    return ch


def choix_committe() -> dict:
    """choix.json existe et son contenu est committé (git), sinon le test est refusé."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : prévisions, IC, simulations, t, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        VR.ecrire_json(f_h, h)
    predire("test")
    ic("test")
    tables = lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    VR.ecrire_json(f_h, h)
    return tables["test"]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["variables", "controle", "predire", "ic", "valider", "test"])
    e = a.parse_args().etape
    if e == "variables":
        decrire()
    elif e == "controle":
        for mois in ("2019-06-30", "2017-01-31", "2015-03-31"):
            trace(f"contrôle point dans le temps : {controle_point_dans_le_temps(mois)}")
    elif e == "predire":
        predire("validation")
    elif e == "ic":
        ic("validation")
    elif e == "valider":
        valider()
    else:
        test()
