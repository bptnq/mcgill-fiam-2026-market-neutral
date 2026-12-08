"""Variables Carbon Arc dans la construction F03 (règle de JOURNAL.md, branche `carbon-arc-variables`).

    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes variables   # variables de tous les jeux, alignées sur le kit
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes controle    # contrôle point dans le temps (avant tout rendement)
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes survivance  # section 6.3, jeu par jeu
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes ic          # IC 2017-2020 (univers, tradables, neutralisé)
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes predire     # Ridge du bloc, 2017-2020, contrôle (i)
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes valider     # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes test        # refuse sans choix.json committé ; une seule lecture
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes valider_f04 # information : f-060 sur F04 à 271 lignes, 2017-2020
    PYTHONPATH=src uv run python -m kit.carbon_arc_variantes test_f04    # information : refuse sans 2017-2020 committé

Lignes : F03, `f-060_ca_bloc` (toutes les variables Carbon Arc et une indicatrice de couverture par jeu ajoutées au
Ridge) et `f-061_ca_var25` (la meilleure variable, choisie par l'IC neutralisé de 2017-2020, à 25 % du rang avec la
prévision du kit). Une variable n'entre que sur la période où son jeu existe.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import modele as M
from . import optimisation as O
from . import portefeuille as PF
from . import reaction_resultats as RR
from . import variantes_ridge as VR
from . import carbon_arc_variables as CV

SORTIE = C.SORTIES / "carbon_arc_variables"
CACHE = C.CACHE / "carbon_arc_variables"
REFERENCE = O.REFERENCE
PERIODES = VR.PERIODES
VALIDATION = VR.VALIDATION
POIDS_VAR = 0.25
T_MIN = 1.5
MARGE_IR = 0.10
MOIS_MIN_IC = 12
LIGNE_BLOC, LIGNE_VAR = "f-060_ca_bloc", "f-061_ca_var25"
LIGNES = {REFERENCE: "kit", LIGNE_BLOC: "ridge", LIGNE_VAR: "rang25"}
CANDIDATS = [LIGNE_BLOC, LIGNE_VAR]
REGLE = "JOURNAL.md, variables Carbon Arc, 24/10 (règle committée avant tout calcul de rendement), règles de 14:35, 14:38 et 15:32"
# La règle de 16:33 juge F03 et ses candidats au rendement de prix, le moteur de main quand elle a été écrite ;
# config.RENDEMENT_TOTAL est passé à True avec la fusion de F04 : les lignes F03 le fixent donc à False.
RENDEMENT_TOTAL_F03 = False
# Ligne d'information sur F04 à 271 lignes (JOURNAL 25/10 00:01, aucun choix) : nom -> ligne dont elle prend le signal
F04_REF = "F04"
LIGNES_F04 = {F04_REF: REFERENCE, "f-060_ca_bloc_F04": LIGNE_BLOC}
TOL_F04 = 0.005
REPRISE_F04 = C.SORTIES / "f04"


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Variables ----------------------------------------------------------------------------------------------------

def construire_variables(force: bool = False) -> pd.DataFrame:
    """Variables de tous les jeux retenus, dans l'ordre de rangs_cles (lignes du kit), cache hors git."""
    f = CACHE / "variables.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    cles, _, _ = M.rangs_mensuels()
    base = cles[["permno", "eom"]].copy()
    form = CV.formations_panel()
    meta = {}
    for code, jeu in CV.JEUX.items():
        try:
            long = CV.serie_longue(jeu)
        except FileNotFoundError as e:
            meta[code] = {"absent": str(e)}
            trace(f"{code} : absent ({e})")
            continue
        v = CV.variables_jeu(long, jeu, form)
        cols = [c for c in v.columns if c.startswith(code + "_")]
        if not v.loc[v["eom"] <= pd.Timestamp("2020-11-30"), cols].notna().any().any():
            meta[code] = {"hors_validation": str(long["fin"].min().date())}
            trace(f"{code} : exclu, aucune variable disponible avant le test")
            continue
        meta[code] = {"lignes": int(len(v)), "permno": int(long["permno"].nunique()),
                      "periodes": [str(long["fin"].min().date()), str(long["fin"].max().date())]}
        garde = ["permno", "eom"] + cols
        v = v[garde]
        base = base.merge(v, on=["permno", "eom"], how="left", validate="one_to_one")
        trace(f"{code} : {len(v):,} lignes, {meta[code]}")
    VR.ecrire_parquet(base, f)
    VR.ecrire_json(CACHE / "variables_meta.json", meta)
    return base


def jeux_presents(v: pd.DataFrame) -> list[str]:
    return [code for code in CV.JEUX if f"{code}_croissance" in v.columns]


def colonnes_variables(v: pd.DataFrame) -> list[str]:
    return [c for c in v.columns if any(c.startswith(code + "_") for code in jeux_presents(v))]


def couverture_variables(v: pd.DataFrame) -> pd.DataFrame:
    """Part des lignes du panel (et des plus de 2 Md$) qui ont la croissance de chaque jeu, par année."""
    p = D.panel()[["permno", "eom", "me"]]
    t = v.merge(p, on=["permno", "eom"], how="left").assign(annee=lambda x: pd.to_datetime(x["eom"]).dt.year)
    out = []
    for a, g in t.groupby("annee"):
        d = {"annee": a, "lignes": len(g), "lignes_2md": int((g["me"] >= 2000).sum())}
        for code in jeux_presents(v):
            c = f"{code}_croissance"
            d[code] = float(g[c].notna().mean())
            d[f"{code}_2md"] = float(g.loc[g["me"] >= 2000, c].notna().mean())
        out.append(d)
    return pd.DataFrame(out)


def controle_point_dans_le_temps(mois=("2019-06-30", "2020-03-31", "2023-06-30"), ecrire: bool = True) -> dict:
    """Chaque période lue est connue à la séance f - 1, et les variables d'un mois recalculées sans les périodes
    publiées après f - 1 sont identiques."""
    form = CV.formations_panel()
    out = {}
    presents = jeux_presents(variables_cache()) if (CACHE / "variables.parquet").exists() else list(CV.JEUX)
    for code, jeu in CV.JEUX.items():
        if code not in presents:
            continue
        try:
            long = CV.serie_longue(jeu)
        except FileNotFoundError as erreur:
            if "aucun lot téléchargé" not in str(erreur):
                raise
            out[code] = {"absent": True, "avertissement": str(erreur), "colonnes_millesime": []}
            continue
        v = CV.variables_jeu(long, jeu, form)
        v = v.merge(form[["permno", "eom", "limite"]], on=["permno", "eom"])
        assert (v["dispo_lue"] <= v["limite"]).all(), f"{code} : une période lue après la séance f - 1"
        ecarts = {}
        for e in mois:
            e = pd.Timestamp(e)
            f1 = form[form["eom"] == e]
            if f1.empty:
                continue
            lim = f1["limite"].iloc[0]
            court = long[long["fin"] + pd.Timedelta(days=jeu.delai_jours) <= lim]
            if court.empty:
                continue
            v2 = CV.variables_jeu(court, jeu, f1)
            a = v[v["eom"] == e].set_index("permno").sort_index()
            b = v2.set_index("permno").reindex(a.index)
            cols = [c for c in a.columns if c.startswith(code + "_")]
            x, y = a[cols].to_numpy(np.float64), b[cols].to_numpy(np.float64)
            if not (np.isnan(x) == np.isnan(y)).all():
                raise SystemExit(f"contrôle point dans le temps : {code} au {e:%Y-%m}, trous différents")
            ecarts[f"{e:%Y-%m}"] = float(np.nanmax(np.abs(x - y), initial=0.0))
        if ecarts and max(ecarts.values()) > 1e-9:
            raise SystemExit(f"contrôle point dans le temps : {code} {ecarts}")
        source = (sorted((CV.DEPOT / "CA0056").glob("hebdomadaire_*.parquet"))[0]
                  if code == "ca0056" else CV.dossier(jeu.tache) / "donnees.parquet")
        if source.exists():
            colonnes = pq.read_schema(source).names
        else:
            from .carbon_arc_jeux import lire_lots
            colonnes = lire_lots(jeu.tache).columns.tolist()
        versions = [c for c in colonnes if c.lower().replace(" ", "_") in
                    {"version", "as_of", "published_at", "loaded_at", "updated_at", "drop_partition",
                     "vendor_published_at", "ca_receipt_date"}]
        out[code] = {"ecart_max": ecarts, "dispo_max_moins_limite_j": float(
            (v["dispo_lue"] - v["limite"]).dt.days.max()), "colonnes_millesime": versions,
                     "millesime_reconstitue": False}
    if ecrire:
        SORTIE.mkdir(parents=True, exist_ok=True)
        VR.ecrire_json(SORTIE / "controle_point_dans_le_temps.json", out)
    return out


# --- 2. Survivance (section 6.3) -------------------------------------------------------------------------------------

def survivance() -> pd.DataFrame:
    """Radiées retrouvées dans la carte, couverture des sorties contre les survivantes, écart de rendement."""
    from . import carbon_arc_signal as SG
    p = D.panel()[["permno", "eom", "me", "gics", "ret_exc"]]
    p = p[p["eom"] <= "2020-12-31"]
    dern = D.panel().groupby("permno")["eom"].max()
    sortis = set(dern[dern < "2021-01-01"].index)
    vivants = set(dern[dern >= "2026-01-01"].index)
    lignes = []
    presents = jeux_presents(variables_cache())
    for code, jeu in CV.JEUX.items():
        if code not in presents:
            continue
        corr = (pd.read_parquet(CV.dossier(jeu.tache) / "correspondance.parquet") if jeu.tache.nom != "ca0056_hebdo"
                else pd.read_parquet(CV.DEPOT / "CA0056" / "correspondance_ticker_permno.parquet"))
        long = CV.serie_longue(jeu)
        couverts = set(long["permno"].unique())
        carte = pd.DataFrame({"ticker": corr["T"], "permno": corr["permno"]})
        rad = SG.resolution_radiees(carte)
        d = {"jeu": code, "radiees_retrouvees": int(rad["resolu"].sum()), "radiees": len(rad),
             "couverts": len(couverts), "part_sortis_avant_2021": len(couverts & sortis) / max(len(sortis), 1),
             "part_vivants_2026": len(couverts & vivants) / max(len(vivants), 1)}
        debut = max(pd.Timestamp("2015-01-31"), long["fin"].min() + pd.offsets.MonthEnd(0))
        for nom, filtre in (("tous", None), ("500m", 500.0)):
            q = p if filtre is None else p[p["me"] >= filtre]
            r = SG.ecart_rendement_couverts(q[["permno", "eom", "ret_exc"]], couverts, str(debut.date()), "2020-12-31")
            d[f"ecart_{nom}_%"], d[f"t_{nom}"], d[f"mois_{nom}"] = 100 * r["ecart_moyen"], r["t"], r["mois"]
        r = ecart_apparie(p, couverts, debut)
        d["ecart_apparie_%"], d["t_apparie"], d["mois_apparie"] = 100 * r["ecart"], r["t"], r["mois"]
        lignes.append(d)
    t = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    O.ecrire_atomique(t, SORTIE / "survivance.csv")
    trace("\n" + t.round(3).to_string(index=False))
    return t


def ecart_apparie(p: pd.DataFrame, couverts: set, debut: pd.Timestamp) -> dict:
    """Plus de 500 M$ : rendement moins la moyenne de sa case (mois, secteur, quintile de taille), couverts - non couverts."""
    q = p[(p["me"] >= 500.0) & (p["eom"] >= debut)].dropna(subset=["ret_exc"]).copy()
    q["sect"] = CV.secteur(q["gics"])
    q["quint"] = q.groupby("eom")["me"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    q["res"] = q["ret_exc"] - q.groupby(["eom", "sect", "quint"])["ret_exc"].transform("mean")
    q["couvert"] = q["permno"].isin(couverts)
    m = q.groupby(["eom", "couvert"])["res"].mean().unstack("couvert")
    if True not in m.columns or False not in m.columns:
        return {"ecart": np.nan, "t": np.nan, "mois": 0}
    e = (m[True] - m[False]).dropna()
    t = float(e.mean() / e.std(ddof=1) * np.sqrt(len(e))) if len(e) > 2 else np.nan
    return {"ecart": float(e.mean()), "t": t, "mois": int(len(e))}


# --- 3. Signaux des lignes -------------------------------------------------------------------------------------------

def variables_cache() -> pd.DataFrame:
    v = pd.read_parquet(CACHE / "variables.parquet")
    v["eom"] = pd.to_datetime(v["eom"])
    return v


def meilleure_variable() -> dict:
    return json.loads((SORTIE / "meilleure_variable.json").read_text(encoding="utf-8"))


def combiner(pred: pd.DataFrame, v: pd.DataFrame, col: str, poids: float = POIDS_VAR) -> pd.DataFrame:
    """f-061 : (1 - poids) x rang centré de la prévision + poids x rang centré de la variable ; sans valeur, 0."""
    t = pred[["permno", "eom", "ridge"]].merge(v[["permno", "eom", col]], on=["permno", "eom"], how="left",
                                               validate="one_to_one")
    s = np.full(len(t), np.nan)
    for idx in t.groupby("eom").indices.values():
        p = t["ridge"].to_numpy(np.float64)[idx]
        e = t[col].to_numpy(np.float64)[idx]
        e = np.where(np.isnan(p), np.nan, e)
        if np.isnan(e).all():
            s[idx] = p
            continue
        re = np.nan_to_num(RR.rang_centre(e), nan=0.0)
        s[idx] = (1 - poids) * RR.rang_centre(p) + poids * re
    t["ridge"] = s
    return t[["permno", "eom", "ridge"]]


def chemin_pred(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def kit(periode: str) -> pd.DataFrame:
    f = chemin_pred(periode, REFERENCE)
    if not f.exists():
        VR.ecrire_parquet(VR.kit_reference(periode), f)
    return pd.read_parquet(f)


def signal(periode: str, ligne: str) -> pd.DataFrame:
    mode = LIGNES[ligne]
    if mode == "ridge":
        return pd.read_parquet(chemin_pred(periode, LIGNE_BLOC))[["permno", "eom", "ridge"]]
    p = kit(periode)[["permno", "eom", "ridge"]]
    if mode == "rang25":
        return combiner(p, variables_cache(), meilleure_variable()["variable"])
    return p


# --- 4. IC -----------------------------------------------------------------------------------------------------------

def ic_periode(periode: str, avec_lignes: bool) -> pd.DataFrame:
    """IC mensuels de chaque variable (univers, tradables qui l'ont, neutralisée) et, si demandé, des signaux."""
    ref = kit(periode)
    prep = B.preparer(ref[["permno", "eom", "ridge"]], "ridge", debut=PERIODES[periode][0])
    pp = O.params_f03()
    v = variables_cache()
    cols = colonnes_variables(v)
    dates, j_de = prep["dates"], {int(x): i for i, x in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    sig = {n: signal(periode, n) for n in LIGNES} if avec_lignes else {}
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
            if m.sum() < 10:
                continue
            xn = PF.neutraliser_signal(x, c, styles=True)
            tu = tout.dropna(subset=[col, "ret_exc_lead1m"])
            lignes.append({"periode": periode, "quoi": col, "mois_cible": mc,
                           "univers": RR.correlation_rang(tu[col].to_numpy(), tu["ret_exc_lead1m"].to_numpy()),
                           "tradables": RR.correlation_rang(x[m], r[m]), "neutralise": RR.correlation_rang(xn[m], r[m]),
                           "n_tradables": int(m.sum()), "couverture_tradables": float(m.sum() / max(mt.sum(), 1))})
        for n, t in sig.items():
            tt = t[t["eom"] == eom]
            tt = tt[tt["permno"].isin(j_de)]
            s = np.full(nJ, np.nan)
            s[tt["permno"].map(j_de).to_numpy()] = tt["ridge"].to_numpy()
            m = mt & ~np.isnan(s)
            sn = PF.neutraliser_signal(s, c, styles=True)
            lignes.append({"periode": periode, "quoi": n, "mois_cible": mc, "univers": univ[n].get(mc, np.nan),
                           "tradables": RR.correlation_rang(s[m], r[m]), "neutralise": RR.correlation_rang(sn[m], r[m]),
                           "n_tradables": int(m.sum()), "couverture_tradables": 1.0})
    return pd.DataFrame(lignes)


def resumer_ic(t: pd.DataFrame, groupes: dict) -> pd.DataFrame:
    out = []
    for nom, pers in groupes.items():
        for quoi in t["quoi"].unique():
            g = t[(t["quoi"] == quoi) & t["periode"].isin(pers)]
            if g.empty:
                continue
            d = {"periode": nom, "quoi": quoi, "tradables_moyens": float(g["n_tradables"].mean()),
                 "couverture_tradables": float(g["couverture_tradables"].mean()), "mois": int(len(g)),
                 "premier_mois": str(g["mois_cible"].min())[:7]}
            for col in ("univers", "tradables", "neutralise"):
                s = g[col].dropna()
                d[f"ic_{col}"] = float(s.mean()) if len(s) else np.nan
                d[f"t_{col}"] = float(s.mean() / s.std() * np.sqrt(len(s))) if len(s) > 2 and s.std() > 0 else np.nan
            out.append(d)
    return pd.DataFrame(out)


def choisir_variable(res: pd.DataFrame) -> dict:
    """Règle : la variable de plus grand IC neutralisé moyen sur 2017-2020 (au moins 12 mois), sens positif fixé."""
    g = res[(res["periode"] == "2017-2020") & res["quoi"].isin(colonnes_variables(variables_cache()))]
    seuil = np.where(g["quoi"].str.startswith("ca0030_"), 3, MOIS_MIN_IC)
    g = g[g["mois"] >= seuil].sort_values("ic_neutralise", ascending=False)
    if g.empty:
        raise SystemExit("aucune variable n'a 12 mois d'IC sur 2017-2020")
    b = g.iloc[0]
    return {"variable": b["quoi"], "ic_neutralise": float(b["ic_neutralise"]), "t_neutralise": float(b["t_neutralise"]),
            "mois": int(b["mois"]), "premier_mois": b["premier_mois"], "regle": REGLE,
            "ecrit_le": datetime.now().isoformat(timespec="seconds")}


def ic(etape: str = "validation") -> pd.DataFrame:
    if etape == "validation":
        t = pd.concat([ic_periode(p, avec_lignes=False) for p in VALIDATION], ignore_index=True)
        res = resumer_ic(t, {"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)})
        SORTIE.mkdir(parents=True, exist_ok=True)
        O.ecrire_atomique(t, SORTIE / "ic_variables_mensuel.csv")
        O.ecrire_atomique(res, SORTIE / "ic_variables.csv")
        if not (SORTIE / "meilleure_variable.json").exists():
            VR.ecrire_json(SORTIE / "meilleure_variable.json", choisir_variable(res))
        trace("\n" + res[res["periode"] == "2017-2020"].round(3).to_string(index=False))
        return res
    t = pd.concat([ic_periode(p, avec_lignes=True) for p in ("test",)], ignore_index=True)
    res = resumer_ic(t, {"test": ["test"]})
    O.ecrire_atomique(t, SORTIE / "ic_test_mensuel.csv")
    O.ecrire_atomique(res, SORTIE / "ic_test.csv")
    return res


def ic_signaux_validation() -> pd.DataFrame:
    """IC des trois signaux sur 2017-2020 (après le choix de la variable)."""
    t = pd.concat([ic_periode(p, avec_lignes=True) for p in VALIDATION], ignore_index=True)
    t = t[t["quoi"].isin(list(LIGNES))]
    res = resumer_ic(t, {"v1718": ["v1718"], "v1920": ["v1920"], "2017-2020": list(VALIDATION)})
    O.ecrire_atomique(res, SORTIE / "ic_signaux_validation.csv")
    return res


# --- 5. Ridge du bloc ------------------------------------------------------------------------------------------------

def entrees_bloc(cles: pd.DataFrame, v: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Rangs mensuels [-1, 1] (transformation du kit) de toutes les variables, et une indicatrice de couverture par jeu."""
    if not (v["permno"].to_numpy() == cles["permno"].to_numpy()).all():
        raise ValueError("variables et rangs_cles ne sont pas dans le même ordre")
    cols = colonnes_variables(v)
    V = v[cols].to_numpy(dtype=np.float64)
    R = np.empty(V.shape, dtype=np.float32)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        R[idx] = VR.rangs_groupe(V[idx]).astype(np.float32)
    jeux = jeux_presents(v)
    ind = np.column_stack([v[[f"{code}_{c}" for c in ("croissance", "accel", "part", "secteur")]].notna()
                           .any(axis=1).to_numpy() for code in jeux]).astype(np.float32)
    return np.hstack([R, ind]), cols + [f"{code}_couvert" for code in jeux]


class ContexteBloc(RR.ContexteRidge):
    """Contexte Ridge du kit plus le bloc Carbon Arc (les 147 premières colonnes restent celles du kit)."""

    def __init__(self):
        cles, X, _ = M.rangs_mensuels()
        self.cles, self.X = cles, X
        self.eom = VR.mois(cles["eom"])
        self.mois_cible = self.eom + np.timedelta64(1, "M")
        self.y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        A, self.noms = entrees_bloc(cles, variables_cache())
        self.Z = np.hstack([X, A])
        t0 = time.time()
        self.S = VR.Sommes(self.Z, self.y, np.ones(len(self.y)), self.mois_cible)
        trace(f"sommes de {len(self.S.mois)} mois, {self.Z.shape[1]} entrées ({time.time() - t0:.0f} s)")


def predire(etape: str = "validation") -> dict:
    """Prévisions de f-060 et contrôle (i) : la référence par les sommes retombe sur le kit."""
    periodes = VALIDATION if etape == "validation" else ("test",)
    f_j = SORTIE / ("modele.json" if etape == "validation" else "modele_test.json")
    if f_j.exists() and all(chemin_pred(p, LIGNE_BLOC).exists() for p in periodes):
        return json.loads(f_j.read_text(encoding="utf-8"))
    ctx = ContexteBloc()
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
        VR.ecrire_parquet(t, chemin_pred(p, LIGNE_BLOC))
    journal = {"reference": {**j_ref, "controle_i": controle}, LIGNE_BLOC: jl, "entrees_ajoutees": ctx.noms}
    SORTIE.mkdir(parents=True, exist_ok=True)
    VR.ecrire_json(f_j, journal)
    return journal


# --- 6. Simulations, choix, test -------------------------------------------------------------------------------------

def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_ligne(periode: str, ligne: str) -> dict:
    t0 = time.time()
    prep = B.preparer(signal(periode, ligne), "ridge", debut=PERIODES[periode][0])
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1],
                        rendement_total=RENDEMENT_TOTAL_F03)
        out.update(VR.mesurer(res), note="")
        VR.ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                          "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 6, prefixe: str = "", executer=None) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie s'ajoute à sorties/.../<préfixe><période>.csv."""
    executer = executer or executer_ligne
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{prefixe}{p}.csv") if (SORTIE / f"{prefixe}{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = [ex.submit(executer, p, n) for p, n in a_faire]
            for fu in futurs:
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{prefixe}{p}.csv")
                trace(f"{p} {r['ligne']} : IR net {r.get('IR_net', np.nan):.3f}, rotation "
                      f"{r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} ({r['secondes']} s)")
    return tables


def lire_series(periode: str, ligne: str) -> dict:
    return pickle.loads(chemin_series(periode, ligne).read_bytes())


def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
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
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for k, x in RR.t_difference(jours[n], jours[REFERENCE]).items():
                t.loc[i, k] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Filtres de 14:35, marge de 0,10 d'IR net et t >= 1,5 sur la différence mensuelle ; le meilleur des éligibles."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        filtres = bool(O.passe_filtres(r)) and not (isinstance(r.get("note"), str) and r.get("note"))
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


def verifier_reprise(tables: dict, reg: pd.DataFrame) -> dict:
    """F03 redonne les IR nets de sorties/validation_2017_2018/ à 0,005 près."""
    ecarts = {}
    for p, t in {**tables, "regroupe": reg}.items():
        ref = pd.read_csv(C.SORTIES / "validation_2017_2018" / f"{p}.csv").set_index("ligne").loc[REFERENCE, "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[REFERENCE, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > 0.005:
        raise SystemExit(f"contrôle (ii) échoué : écarts d'IR net de F03 {ecarts}")
    return ecarts


def valider() -> dict:
    pit = json.loads((SORTIE / "controle_point_dans_le_temps.json").read_text(encoding="utf-8"))
    tables = lancer([(p, n) for p in VALIDATION for n in LIGNES])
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
    ecarts = verifier_reprise({"v1718": tables["v1718"], "v1920": tables["v1920"]}, reg)
    trace(f"contrôle (ii) : écarts d'IR net de F03 {ecarts}")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 variable_f032=meilleure_variable(), ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"), controle_ii_ecarts_IR_net=ecarts,
                 controle_point_dans_le_temps=pit, test_2021_2026="ni prévu ni simulé avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    VR.ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test ; périodes lues à temps."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    assert meilleure_variable()["ecrit_le"] < ch["ecrit_le"]
    ch["controle_pit_recalcule"] = controle_point_dans_le_temps(("2020-03-31",), ecrire=False)
    return ch


def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test() -> pd.DataFrame:
    """Une seule lecture du test : prévisions, IC, simulations, différence mensuelle, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        VR.ecrire_json(f_h, h)
    predire("test")
    ic("test")
    lancer([("test", n) for n in LIGNES], ouvriers=len(LIGNES))
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES}
    t = ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    VR.ecrire_json(f_h, h)
    return t


# --- 7. Ligne d'information sur F04 à 271 lignes (JOURNAL 25/10 00:01, aucun choix) ------------------------------------

def executer_ligne_f04(periode: str, ligne: str) -> dict:
    """F04 (f-110, trois tranches équilibrées, rendement total, 136 + 135 lignes) sur le signal de la ligne visée."""
    from . import f04 as F4
    from .interactions import annuel, mesurer_f04
    t0 = time.time()
    prep = B.preparer(signal(periode, LIGNES_F04[ligne]), "ridge", debut=PERIODES[periode][0])
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == F04_REF else "information"}
    try:
        res, obj = F4.simuler("equilibre", True, periode, prep, pp=F4.params(), nom=ligne)
        ini = F4.initiales(res, obj)
        out.update(mesurer_f04(res, ini), note="")
        VR.ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                          "initiales": ini, "annuel": annuel(res).assign(ligne=ligne, periode=periode)},
                         chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def ajouter_t_f04(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """t de la différence mensuelle de rendement net contre F04."""
    t = table.copy()
    for col in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[col] = np.nan
    for i, n in t["ligne"].items():
        if n != F04_REF and jours.get(n) is not None and jours.get(F04_REF) is not None:
            for k, x in RR.t_difference(jours[n], jours[F04_REF]).items():
                t.loc[i, k] = x
    return t


def regrouper_f04(ligne: str) -> dict:
    """2017-2020 sur F04 : périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = (lire_series(p, ligne) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def verifier_reprise_f04(tables: dict) -> dict:
    """F04 recalculée ici redonne l'IR net de f-110_etale3_equilibre (271 lignes) de sorties/f04/ à TOL_F04 près."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(REPRISE_F04 / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[F04_REF, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > TOL_F04:
        raise SystemExit(f"F04 recalculée s'écarte de sorties/f04/ : {ecarts}")
    return ecarts


def valider_f04() -> pd.DataFrame:
    """2017-2018, 2019-2020 et regroupés pour F04 et f-060 sur F04, t contre F04 ; aucun choix."""
    from .interactions import mesurer_f04
    lancer([(p, n) for p in VALIDATION for n in LIGNES_F04], ouvriers=4, prefixe="f04_", executer=executer_ligne_f04)
    tables = {p: pd.read_csv(SORTIE / f"f04_{p}.csv") for p in VALIDATION}
    ecarts = verifier_reprise_f04(tables)
    trace(f"reprise de F04 : écarts d'IR net {ecarts}")
    lignes, jours = [], {}
    for n in LIGNES_F04:
        notes = [x for x in (tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION)
                 if isinstance(x, str) and x]
        d = {"periode": "2017-2020", "ligne": n, "statut": "référence" if n == F04_REF else "information"}
        if notes:
            d["note"] = " ; ".join(notes)
            jours[n] = None
        else:
            res = regrouper_f04(n)
            d.update(mesurer_f04(res, res["initiales"]), note="")
            jours[n] = res["jour"]
        lignes.append(d)
    reg = ajouter_t_f04(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_series(p, n)["jour"] if chemin_series(p, n).exists() else None for n in LIGNES_F04}
        O.ecrire_atomique(ajouter_t_f04(tables[p], jp), SORTIE / f"f04_{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "f04_regroupe.csv")
    an = [lire_series(p, n)["annuel"] for p in VALIDATION for n in LIGNES_F04 if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "f04_annuel_2017_2020.csv")
    VR.ecrire_json(SORTIE / "f04_reprise.json", {"ecarts_IR_net": ecarts, "tolerance": TOL_F04,
                                                 "ecrit_le": datetime.now().isoformat(timespec="seconds")})
    return reg


def validation_f04_committee() -> None:
    """La lecture du test de la ligne F04 n'a lieu qu'une fois 2017-2020 committé."""
    for nom in ("f04_regroupe.csv", "f04_reprise.json"):
        f = SORTIE / nom
        r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
        suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True,
                               text=True)
        if not f.exists() or r.stdout.strip() or suivi.returncode != 0:
            raise SystemExit(f"{nom} n'est pas committé : la lecture du test sur F04 est refusée")


def test_f04() -> pd.DataFrame:
    """Une seule lecture du test pour F04 et f-060 sur F04 (information) ; prévisions de T52, rien n'est réestimé."""
    validation_f04_committee()
    if not chemin_pred("test", LIGNE_BLOC).exists():
        raise SystemExit("prévisions du test de f-060 absentes : rien n'est réestimé ici")
    f_h = SORTIE / "test_f04_horodatage.json"
    h = (json.loads(f_h.read_text(encoding="utf-8")) if f_h.exists()
         else {"debut_lecture": datetime.now().isoformat(timespec="seconds")})
    VR.ecrire_json(f_h, h)
    lancer([("test", n) for n in LIGNES_F04], ouvriers=2, prefixe="f04_", executer=executer_ligne_f04)
    jours = {n: lire_series("test", n)["jour"] if chemin_series("test", n).exists() else None for n in LIGNES_F04}
    t = ajouter_t_f04(pd.read_csv(SORTIE / "f04_test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "f04_test.csv")
    an = [lire_series("test", n)["annuel"] for n in LIGNES_F04 if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "f04_test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    VR.ecrire_json(f_h, h)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["variables", "controle", "survivance", "ic", "predire", "valider", "test",
                                     "valider_f04", "test_f04"])
    e = a.parse_args().etape
    if e == "variables":
        v = construire_variables(force=True)
        SORTIE.mkdir(parents=True, exist_ok=True)
        O.ecrire_atomique(couverture_variables(v), SORTIE / "couverture_variables.csv")
    elif e == "controle":
        trace(json.dumps(controle_point_dans_le_temps(), indent=1))
    elif e == "survivance":
        survivance()
    elif e == "ic":
        ic("validation")
    elif e == "predire":
        predire("validation")
        ic_signaux_validation()
    elif e == "valider":
        valider()
    elif e == "valider_f04":
        valider_f04()
    elif e == "test_f04":
        test_f04()
    else:
        test()
