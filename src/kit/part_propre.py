"""Part propre aux titres des variantes du 24/10 (règle JOURNAL.md 24/10 23:42, commit d1dfec4, écrite avant calcul).

    PYTHONPATH=src uv run python -m kit.part_propre valider   # 2017-2020 : mesures et choix.json, sans lire le test
    PYTHONPATH=src uv run python -m kit.part_propre test      # refuse sans choix.json committé ; test, corrélations

Rendement quotidien avant frais au-dessus du cash régressé sur les 14 facteurs Arcana-US bêta et styles, expositions
constantes estimées à part sur 2017-2020 regroupés et sur le test. La part propre est la constante annualisée ; la part
factorielle, la somme des expositions par la moyenne des facteurs. Les séries viennent des caches des branches, ou de
`kit.part_propre_resim` quand elles n'avaient pas été gardées.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from . import rapport as RP

SORTIE = C.SORTIES / "part_propre"
CACHE = C.CACHE / "part_propre"
SERIES = CACHE / "series"
FACTEURS = ["Market", "Beta Factor", "Size", "Quality", "Momentum", "Dividend Yield", "Earnings Yield",
            "Excess Beta", "Growth", "Leverage", "Liquidity", "Mid Cap", "Value", "Volatility"]
EXPOS = {"Quality": "expo_quality", "Growth": "expo_growth", "Earnings Yield": "expo_earnings_yield"}
GROUPES = {"2017-2020": ("v1718", "v1920"), "2019-2020": ("v1920",), "test": ("test",)}
NW_RETARDS = 5
T_MIN = 1.5
BORNE_BETA = 0.10
ROTATION_MAX = 400.0
GRAINE = 20261024
TIRAGES = 10_000
REGLE = "JOURNAL.md, part propre aux titres, 24/10 23:42 (commit d1dfec4 à 23:40:17)"
F03_CANONIQUE = C.SORTIES / "couts_equipe" / "f03_2017_2026_quotidien.csv"


def chemin_arcana() -> Path:
    """Facteurs Arcana-US (hors git) : ceux du worktree s'ils existent, sinon ceux du dépôt principal."""
    nom = Path("arcana") / "facteurs_quotidiens_arcana_us.csv"
    for racine in (C.EXTERNES, C.CACHE.resolve().parent / "donnees_externes"):
        if (racine / nom).exists():
            return racine / nom
    raise FileNotFoundError("facteurs Arcana-US introuvables")


def facteurs() -> pd.DataFrame:
    f = pd.read_csv(chemin_arcana(), parse_dates=["date"]).set_index("date")
    return f[FACTEURS].astype(np.float64)


# --- 1. Inventaire des lignes ---------------------------------------------------------------------------------------

@dataclass
class Ligne:
    nom: str
    famille: str
    source: str                         # "pkl", "regimes", "arcana", "canonique", "resim"
    dossier: str = ""                   # dossier des séries de la branche
    ref: str = "F03"                    # ligne de référence de la famille (même moteur)
    statut: str = "variante"            # "variante", "référence", "information"
    periodes: tuple = ("v1718", "v1920", "test")
    marque: str = ""
    tables: dict = field(default_factory=dict)


def _lignes() -> dict[str, Ligne]:
    L = {}

    def aj(nom, famille, source, dossier="", **kw):
        L[nom] = Ligne(nom, famille, source, dossier, **kw)

    aj("F03", "F03", "canonique", statut="référence")
    sans_1718 = "donnée absente avant 2019 : 2019-2020 seul, hors corrélations et hors choix"
    for n in ("f-001_departage", "f-002_score"):
        aj(n, "form4", "resim", periodes=("v1920", "test"),
           marque="formulaires 4 à partir de 2017, ventes routinières non identifiables avant 2019 ; " + sans_1718)
    aj("f-003_paquet", "paquet_signaux", "resim", periodes=("v1920", "test"),
       marque="carte CA0056 et Ridge du paquet à partir de 2019 ; " + sans_1718)
    for n in ("f-004_brut200", "f-005_conviction"):
        aj(n, "paquet_signaux", "resim")
    for n in ["f-012_mv"] + [f"f-013_mv_frais_k{k:g}" for k in (0.5, 1, 2, 4, 8)] + ["f-014_mv_vol12"]:
        aj(n, "optimisation", "resim")
    for n in [f"f-015_mv190_k{k}" for k in (1, 2, 4, 8)] + [f"f-016_mv190_b60_k{k}" for k in (1, 2, 4, 8)]:
        aj(n, "optimisation_brut", "resim")
    for n in ([f"f-017_stat{n}_k{k}" for n in (10, 20) for k in (2, 4, 8)] + [f"f-018_melange_k{k}" for k in (2, 4, 8)]
              + [f"f-019_ancre{a}_k{k}" for a in (25, 50, 75) for k in (2, 8)] + [f"f-020_rang_k{k}" for k in (2, 4, 8)]):
        aj(n, "optimisation_v2", "resim")
    for n in ("f-021_cible_rang", "f-022_poids_cap", "f-023_fenetre5", "f-024_mensuel", "f-025_8k",
              "f-026_secteur_ajout", "f-026_secteur_seul", "f-027_rang_cap"):
        aj(n, "variantes_ridge", "resim")
    for n in ("f-028_ear_ridge", "f-029_ear_departage", "f-030_ear_rang25"):
        aj(n, "reaction_resultats", "resim")
    for n in ("f-031_lazy_ridge", "f-032_lazy_departage", "f-033_lazy_rang25"):
        aj(n, "lazy_prices", "pkl", "lazy_prices", ref="F03@lazy_prices")
    for n in ("f-040_hebdo", "f-041_bihebdo", "f-042_mimois", "f-043_bande25", "f-043_bande50", "f-043_bande100",
              "f-044_evenements", "f-045_deux_demi"):
        aj(n, "rythmes", "resim")
    for n in ("f-050_etale5", "f-051_etale3", "f-052_paires20", "f-053_perte5", "f-054_perte8", "f-055_sous_ref3"):
        aj(n, "lot_construction", "pkl", "lot_construction", ref="F03@lot_construction")
    for n in ("f-065_8k_ridge", "f-066_8k_shorts"):
        aj(n, "evenements_8k", "pkl", "evenements_8k", ref="F03@evenements_8k")
    for n in ("f-070_shorts", "f-071_longs", "f-072_deux", "f-073_deux_mimois"):
        aj(n, "calendrier", "pkl", "calendrier", ref="F03@calendrier")
    for n in ("f-080", "f-081", "f-082"):
        aj(n, "neutralite_arcana", "arcana", "neutralite_arcana", ref="F03@neutralite_arcana")
    for n in ("f-090_moitie", "f-091_agite_f080", "f-092_mom_facteurs", "f-093_asym_calme"):
        aj(n, "regimes", "regimes", "regimes", ref="F03@regimes")
    L["f-091_agite_f080"].periodes = ("v1718", "v1920")
    L["f-091_agite_f080"].marque = "refusée par le code au test (neutralité rompue le 2021-02-01) : pas de test"
    for n in ("f-140_adv015", "f-141_adv010"):
        aj(n, "couts_equipe", "resim", ref="F03@couts_equipe")
    # références de famille (même moteur), comptées une seule fois sous le nom F03 dans les classements
    for fam, src in (("lazy_prices", "pkl"), ("lot_construction", "pkl"), ("evenements_8k", "pkl"),
                     ("calendrier", "pkl"), ("neutralite_arcana", "arcana"), ("regimes", "regimes")):
        aj(f"F03@{fam}", fam, src, fam, statut="référence de famille")
    aj("F03@couts_equipe", "couts_equipe", "resim", statut="référence de famille")
    # information : rendement total (dividendes), branche assemblage-f04 ; f-110 à 271 lignes est la base depuis 23:37
    for n in ("R", "f-110_etale3_equilibre", "F04"):
        aj(n, "f04", "pkl", "f04", ref="R", statut="information")
    return L


LIGNES = _lignes()
ABSENTES = {f"f-06{i}": "piste Carbon Arc en cours, aucune série" for i in range(5)}


def nom_fichier(ligne: Ligne) -> str:
    return ligne.nom.split("@")[0]


def lire_periode(ligne: Ligne, periode: str) -> dict | None:
    """Série quotidienne d'une période : {'jour', 'rebal'} ou {'refus'} ; None si absente."""
    n = nom_fichier(ligne)
    if ligne.source == "canonique":
        c = pd.read_csv(F03_CANONIQUE, parse_dates=["date"]).set_index("date")
        debut, fin = {"v1718": ("2017", "2018"), "v1920": ("2019", "2020"), "test": ("2021", "2026")}[periode]
        return {"jour": c.loc[debut:fin], "rebal": None}
    if ligne.source == "resim":
        f = SERIES / f"{periode}_{n}.pkl"
    elif ligne.source == "pkl":
        f = C.CACHE / ligne.dossier / "series" / f"{periode}_{n}.pkl"
    elif ligne.source == "regimes":
        f = C.CACHE / "regimes" / "series" / f"jour_{periode}_{n}.parquet"
        if not f.exists():
            return None
        rb = C.CACHE / "regimes" / "series" / f"rebal_{periode}_{n}.parquet"
        return {"jour": pd.read_parquet(f), "rebal": pd.read_parquet(rb) if rb.exists() else None}
    elif ligne.source == "arcana":
        f = C.SORTIES / "neutralite_arcana" / "attribution" / periode / f"{n}.csv"
        if not f.exists():
            return None
        a = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        ref = lire_periode(LIGNES["F03"], periode)["jour"].reindex(a.index)
        j = pd.DataFrame({"rf": ref["rf"], "bench": ref["bench"], "spx": ref["spx"]}, index=a.index)
        j["r_brut"] = a["total_avant_couts"] + j["rf"]
        j["r_net"] = a["total_net"] + j["rf"]
        j["cout_trading"] = a["total_avant_couts"] - a["total_net"]   # frais totaux (trading et emprunt)
        j["emprunt"] = 0.0
        return {"jour": j, "rebal": None}
    else:
        raise ValueError(ligne.source)
    if not f.exists():
        return None
    o = pd.read_pickle(f)
    if "refus" in o:
        return {"refus": o["refus"]}
    return {"jour": o["jour"], "rebal": o.get("rebal")}


def lire_groupe(ligne: Ligne, groupe: str) -> dict | None:
    """Périodes d'un groupe bout à bout ; None si une manque ; {'refus'} si le code en a refusé une."""
    morceaux = []
    for p in GROUPES[groupe]:
        if p not in ligne.periodes:
            return None
        s = lire_periode(ligne, p)
        if s is None:
            return None
        if "refus" in s:
            return {"refus": s["refus"]}
        morceaux.append(s)
    jour = pd.concat([m["jour"] for m in morceaux])
    if not jour.index.is_monotonic_increasing or jour.index.duplicated().any():
        raise ValueError(f"{ligne.nom} {groupe} : périodes qui se chevauchent")
    rebal = None
    if all(m["rebal"] is not None for m in morceaux):
        rebal = pd.concat([m["rebal"].iloc[1:] for m in morceaux], ignore_index=True)   # sans construction initiale
    return {"jour": jour, "rebal": rebal}


# --- 2. Tables des branches : IR du registre et rotation 9.3 ----------------------------------------------------------

TABLES = {
    "F03": {"v1718": "lot_construction/v1718.csv", "v1920": "lot_construction/v1920.csv",
            "2017-2020": "lot_construction/regroupe.csv", "test": "lot_construction/test.csv"},
    "calendrier": {"v1718": "calendrier/v1718.csv", "v1920": "calendrier/v1920.csv",
                   "2017-2020": "calendrier/regroupe.csv", "test": "calendrier/test.csv"},
    "evenements_8k": {"v1718": "evenements_8k/v1718.csv", "v1920": "evenements_8k/v1920.csv",
                      "2017-2020": "evenements_8k/regroupe.csv", "test": "evenements_8k/test.csv"},
    "lazy_prices": {"v1718": "lazy_prices/v1718.csv", "v1920": "lazy_prices/v1920.csv",
                    "2017-2020": "lazy_prices/regroupe.csv", "test": "lazy_prices/test.csv"},
    "lot_construction": {"v1718": "lot_construction/v1718.csv", "v1920": "lot_construction/v1920.csv",
                         "2017-2020": "lot_construction/regroupe.csv", "test": "lot_construction/test.csv"},
    "regimes": {"v1718": "regimes/v1718.csv", "v1920": "regimes/v1920.csv", "2017-2020": "regimes/regroupe.csv",
                "test": "regimes/test.csv"},
    "optimisation_v2": {"v1718": "optimisation_v2/v1718.csv", "v1920": "optimisation_v2/v1920.csv",
                        "2017-2020": "optimisation_v2/regroupe.csv", "test": "optimisation_v2/test.csv"},
    "variantes_ridge": {"v1718": "variantes_ridge/v1718.csv", "v1920": "variantes_ridge/v1920.csv",
                        "2017-2020": "variantes_ridge/regroupe.csv", "test": "variantes_ridge/test.csv"},
    "reaction_resultats": {"v1718": "reaction_resultats/v1718.csv", "v1920": "reaction_resultats/v1920.csv",
                           "2017-2020": "reaction_resultats/regroupe.csv", "test": "reaction_resultats/test.csv"},
    "rythmes": {"v1718": "rythmes/v1718.csv", "v1920": "rythmes/v1920.csv", "2017-2020": "rythmes/regroupe.csv",
                "test": "rythmes/test.csv"},
    "neutralite_arcana": {"2017-2020": "neutralite_arcana/validation.csv", "test": "neutralite_arcana/test.csv"},
    "paquet_signaux": {"v1920": "paquet_signaux/validation.csv", "test": "paquet_signaux/test.csv"},
    "optimisation": {"v1920": "optimisation/validation.csv", "test": "optimisation/test.csv"},
    "optimisation_brut": {"v1920": "optimisation_brut/validation.csv", "test": "optimisation_brut/test.csv",
                          "v1718": "validation_2017_2018/v1718.csv",
                          "2017-2020": "validation_2017_2018/regroupe.csv"},
    "form4": {"v1920": "form4/validation.csv", "test": "form4/test.csv"},
    "f04": {"v1718": "f04/v1718.csv", "v1920": "f04/v1920.csv", "2017-2020": "f04/regroupe.csv",
            "test": "f04/test.csv"},
}


def table_branche(famille: str, cle: str) -> pd.DataFrame | None:
    chemin = TABLES.get(famille, {}).get(cle)
    if chemin is None or not (C.SORTIES / chemin).exists():
        return None
    t = pd.read_csv(C.SORTIES / chemin)
    col = next(c for c in ("ligne", "variante") if c in t.columns)
    t = t.rename(columns={col: "ligne"})
    t["ligne"] = t["ligne"].replace({"retenue": "F03"})
    return t.drop_duplicates("ligne", keep="last").set_index("ligne")


def valeur_branche(ligne: Ligne, cle: str, colonne: str) -> float:
    n = nom_fichier(ligne)
    cle = "v1920" if cle == "2019-2020" else cle
    t = table_branche(ligne.famille, cle)
    if t is None or n not in t.index or colonne not in t.columns:
        return np.nan
    v = pd.to_numeric(pd.Series([t.loc[n, colonne]]), errors="coerce").iloc[0]
    return float(v)


def registre_couts(ligne: Ligne, cle: str) -> float:
    """IR du registre pour le plafond de volume (sorties/couts_equipe/test4.csv et JOURNAL.md 23:20)."""
    adv = {"f-140_adv015": 0.15, "f-141_adv010": 0.10, "F03": 0.25}.get(nom_fichier(ligne))
    if cle == "2017-2020":
        return {0.15: -1.234, 0.10: -1.082, 0.25: -1.349}[adv]
    t = pd.read_csv(C.SORTIES / "couts_equipe" / "test4.csv")
    per = {"v1920": "validation", "2019-2020": "validation", "test": "test"}.get(cle)
    if per is None:
        return np.nan
    r = t[(t["periode"] == per) & np.isclose(t["max_jours_adv"], adv)]
    return float(r["IR_net"].iloc[0]) if len(r) else np.nan


def ir_registre(ligne: Ligne, cle: str) -> float:
    if ligne.famille == "couts_equipe":
        return registre_couts(ligne, cle)
    return valeur_branche(ligne, cle, "IR_net")


# --- 3. Régression et mesures ----------------------------------------------------------------------------------------

def regression(jour: pd.DataFrame, F: pd.DataFrame) -> tuple[dict, pd.Series]:
    """MCO de r_brut - rf sur une constante et les 14 facteurs ; t classique et t de Newey-West de la constante."""
    y = (jour["r_brut"] - jour["rf"]).astype(np.float64)
    X = F.reindex(y.index)
    ok = X.notna().all(axis=1) & y.notna()
    y, X = y[ok], X[ok]
    A = np.column_stack([np.ones(len(y)), X.to_numpy()])
    b, *_ = np.linalg.lstsq(A, y.to_numpy(), rcond=None)
    e = y.to_numpy() - A @ b
    n, k = A.shape
    s2 = e @ e / (n - k)
    AtA_inv = np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(AtA_inv) * s2)
    # Newey-West (Bartlett, 5 retards) pour la constante
    u = A * e[:, None]
    S = u.T @ u
    for L_ in range(1, NW_RETARDS + 1):
        w = 1 - L_ / (NW_RETARDS + 1)
        G = u[L_:].T @ u[:-L_]
        S += w * (G + G.T)
    V_nw = AtA_inv @ S @ AtA_inv * n / (n - k)
    beta = dict(zip(FACTEURS, b[1:]))
    pp_quot = pd.Series(b[0] + e, index=y.index)        # part propre quotidienne = constante + résidu
    vol_res = float(np.std(e, ddof=k) * np.sqrt(252))
    out = {"jours": int(n), "jours_sans_facteur": int((~ok).sum()),
           "part_propre_%/an": 100 * 252 * b[0], "t_part_propre": b[0] / se[0],
           "t_part_propre_nw": b[0] / np.sqrt(V_nw[0, 0]),
           "part_factorielle_%/an": 100 * 252 * float(sum(beta[f] * X[f].mean() for f in FACTEURS)),
           "rendement_avant_frais_%/an": 100 * 252 * float(y.mean()),
           "vol_residuelle_%/an": 100 * vol_res,
           "R2": 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())}
    for f, c in EXPOS.items():
        out[c] = beta[f]
    out["expositions"] = beta
    return out, pp_quot


def mesurer(ligne: Ligne, groupe: str, F: pd.DataFrame) -> tuple[dict, pd.Series | None]:
    out = {"ligne": ligne.nom.split("@")[0] if ligne.statut != "référence de famille" else ligne.nom,
           "famille": ligne.famille, "statut": ligne.statut, "periode": groupe, "marque": ligne.marque}
    s = lire_groupe(ligne, groupe)
    if s is None:
        out["note"] = "série absente"
        return out, None
    if "refus" in s:
        out["note"] = f"refusé par le code : {s['refus']}"
        return out, None
    j = s["jour"]
    reg, ppq = regression(j, F)
    reg.pop("expositions")
    st = RP.stats_serie(j["r_net"], j)
    ans = len(j) / 252
    frais = 100 * float((j["cout_trading"] + j["emprunt"]).sum()) / ans
    out.update(reg)
    out["frais_%/an"] = frais
    out["IR_part_propre_apres_frais"] = (reg["part_propre_%/an"] - frais) / reg["vol_residuelle_%/an"]
    out["IR_net"] = st["ir"]
    out["beta_quotidien"], out["beta_mensuel"] = st["beta_j"], st["beta_m"]
    rot = valeur_branche(ligne, groupe, "rotation_9.3_%/an")
    out["rotation_source"] = "branche"
    if not np.isfinite(rot) and s["rebal"] is not None:
        rot = 100 * float(s["rebal"]["rotation"].sum()) / ans
        out["rotation_source"] = "recalculée"
    out["rotation_9.3_%/an"] = rot
    reg_ir = ir_registre(ligne, groupe)
    out["IR_net_registre"] = reg_ir
    out["ecart_registre"] = out["IR_net"] - reg_ir if np.isfinite(reg_ir) else np.nan
    ecarts = [out["ecart_registre"]]
    if len(GROUPES[groupe]) > 1:                       # contrôle période par période (2017-2018, 2019-2020)
        for p in GROUPES[groupe]:
            jp = lire_periode(ligne, p)["jour"]
            out[f"IR_net_{p}"] = RP.stats_serie(jp["r_net"], jp)["ir"]
            out[f"IR_net_registre_{p}"] = ir_registre(ligne, p)
            if np.isfinite(out[f"IR_net_registre_{p}"]):
                ecarts.append(out[f"IR_net_{p}"] - out[f"IR_net_registre_{p}"])
    ecarts = [e for e in ecarts if np.isfinite(e)]
    out["registre_controle"] = len(ecarts)
    out["note"] = "écart au registre > 0,01" if any(abs(e) > 0.01 for e in ecarts) else ""
    return out, ppq


def mensuel(pp: pd.Series) -> pd.Series:
    return pp.groupby(pp.index.to_period("M")).sum()


def t_difference(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """Différence mensuelle (a - b) des parts propres : moyenne annualisée en %, t de Student, nombre de mois."""
    d = (mensuel(a) - mensuel(b)).dropna()
    if len(d) < 3 or d.std() == 0:
        return np.nan, np.nan, len(d)
    return 100 * 12 * float(d.mean()), float(d.mean() / d.std() * np.sqrt(len(d))), len(d)


def tout_mesurer(groupe: str) -> tuple[pd.DataFrame, dict]:
    F = facteurs()
    lignes, pps = [], {}
    for nom, li in LIGNES.items():
        if groupe == "2019-2020" and li.periodes[0] != "v1920" and nom != "F03":
            continue
        m, ppq = mesurer(li, groupe, F)
        lignes.append(m)
        if ppq is not None:
            pps[nom] = ppq
    t = pd.DataFrame(lignes)
    # différences mensuelles : contre la référence du même moteur (F03, ou R pour la famille f04) et contre f-110
    t["diff_ref_%/an"], t["t_diff_ref"], t["mois_diff"] = np.nan, np.nan, np.nan
    t["diff_f110_%/an"], t["t_diff_f110"] = np.nan, np.nan
    for idx, row in t.iterrows():
        nom = row["ligne"]
        cle = nom if nom in LIGNES else None
        if cle is None or cle not in pps:
            continue
        ref = LIGNES[cle].ref
        ref = ref if ref in pps else "F03"
        if cle != ref and ref in pps:
            d, tt, n = t_difference(pps[cle], pps[ref])
            t.loc[idx, ["diff_ref_%/an", "t_diff_ref", "mois_diff"]] = [d, tt, n]
        if "f-110_etale3_equilibre" in pps and cle != "f-110_etale3_equilibre":
            d, tt, _ = t_difference(pps[cle], pps["f-110_etale3_equilibre"])
            t.loc[idx, ["diff_f110_%/an", "t_diff_f110"]] = [d, tt]
    return t, pps


# --- 4. Étape 1 : 2017-2020 et choix exploratoire --------------------------------------------------------------------

def eligible(r: pd.Series, f03: pd.Series) -> tuple[bool, str]:
    raisons = []
    if r["statut"] != "variante" or (isinstance(r.get("marque"), str) and r["marque"]):
        return False, "hors concours"
    if isinstance(r.get("note"), str) and r["note"].startswith(("série absente", "refusé")):
        return False, r["note"]
    if not r["IR_part_propre_apres_frais"] > f03["IR_part_propre_apres_frais"]:
        raisons.append("IR de part propre après frais sous F03")
    if not r["t_diff_ref"] >= T_MIN:
        raisons.append(f"t de la différence {r['t_diff_ref']:.2f} < {T_MIN}")
    if not (abs(r["beta_quotidien"]) <= BORNE_BETA and abs(r["beta_mensuel"]) <= BORNE_BETA):
        raisons.append("bêta hors ±0,10")
    if not r["rotation_9.3_%/an"] < ROTATION_MAX:
        raisons.append("rotation ≥ 400 %")
    return not raisons, " ; ".join(raisons)


def ecrire_atomique(t: pd.DataFrame, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


def ecrire_json(chemin: Path, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, chemin)


def refus_code(nom: str) -> str:
    """Refus du code sur une période quelconque (y compris un refus déjà consigné par la branche au test)."""
    li = LIGNES[nom]
    if "test" not in li.periodes and li.marque.startswith("refusée"):
        return li.marque
    for p in li.periodes:
        s = lire_periode(li, p) if p != "test" else None
        if s is not None and "refus" in s:
            return s["refus"]
    return ""


def valider() -> dict:
    t, pps = tout_mesurer("2017-2020")
    t19, _ = tout_mesurer("2019-2020")
    f03 = t.set_index("ligne").loc["F03"]
    t["eligible"], t["raison"] = False, ""
    for i, r in t.iterrows():
        ok, raison = eligible(r, f03)
        rc = refus_code(r["ligne"]) if r["ligne"] in LIGNES else ""
        if ok and rc:
            ok, raison = False, f"refusée par le code : {rc}"
        t.loc[i, ["eligible", "raison"]] = [ok, raison]
    ecrire_atomique(t, SORTIE / "mesures_2017_2020.csv")
    ecrire_atomique(t19, SORTIE / "mesures_2019_2020_seul.csv")
    el = t[t["eligible"]].sort_values("IR_part_propre_apres_frais", ascending=False)
    choix = {
        "regle": REGLE, "periode_de_choix": "2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
        "ecrit_le": datetime.now().isoformat(timespec="seconds"),
        "candidate_part_propre": el["ligne"].iloc[0] if len(el) else None,
        "eligibles": el[["ligne", "IR_part_propre_apres_frais", "t_diff_ref", "part_propre_%/an"]].to_dict("records"),
        "F03": {k: float(f03[k]) for k in ("part_propre_%/an", "t_part_propre", "IR_part_propre_apres_frais",
                                            "part_factorielle_%/an", "IR_net")},
        "lignes_mesurees": int(t["part_propre_%/an"].notna().sum()),
        "test_2021_2026": "ni recalculé ni relu pour ce choix ; déjà lu pour toutes ces variantes (T25 à T46)",
        "statut": "exploratoire ; config.py inchangé",
    }
    ecrire_json(SORTIE / "choix.json", choix)
    print(f"[{datetime.now():%H:%M:%S}] candidate part propre : {choix['candidate_part_propre']} "
          f"({len(el)} éligibles sur {choix['lignes_mesurees']} lignes mesurées)", flush=True)
    return choix


# --- 5. Étape 2 : test, corrélations de rang, graphique --------------------------------------------------------------

def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("choix.json absent : lancer l'étape valider")
    rel = str(f.relative_to(C.KIT))
    sale = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=C.KIT, capture_output=True, text=True)
    if sale.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé tel quel : arrêt avant tout calcul sur le test")
    return json.loads(f.read_text(encoding="utf-8"))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def correlations(val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Spearman 2017-2020 contre test pour trois classements, intervalles par bootstrap des lignes (mêmes tirages)."""
    garde = val["statut"].isin(["variante", "référence"]) & (val["marque"].fillna("").astype(str) == "")
    v = val[garde].set_index("ligne")
    te = test.set_index("ligne")
    noms = [n for n in v.index if n in te.index and np.isfinite(v.loc[n, "part_propre_%/an"])
            and np.isfinite(te.loc[n, "part_propre_%/an"])]
    mes = {"a_IR_net": "IR_net", "b_part_propre": "part_propre_%/an",
           "c_IR_part_propre_apres_frais": "IR_part_propre_apres_frais"}
    X = {k: (v.loc[noms, c].to_numpy(float), te.loc[noms, c].to_numpy(float)) for k, c in mes.items()}
    point = {k: spearman(*x) for k, x in X.items()}
    rng = np.random.default_rng(GRAINE)
    n = len(noms)
    tir = {k: np.empty(TIRAGES) for k in mes}
    for i in range(TIRAGES):
        idx = rng.integers(0, n, n)
        for k, (a, b) in X.items():
            tir[k][i] = spearman(a[idx], b[idx])
    tir["b_moins_a"] = tir["b_part_propre"] - tir["a_IR_net"]
    tir["c_moins_a"] = tir["c_IR_part_propre_apres_frais"] - tir["a_IR_net"]
    point["b_moins_a"] = point["b_part_propre"] - point["a_IR_net"]
    point["c_moins_a"] = point["c_IR_part_propre_apres_frais"] - point["a_IR_net"]
    out = {"lignes": n, "noms": noms, "tirages": TIRAGES, "graine": GRAINE}
    for k, x in tir.items():
        x = x[np.isfinite(x)]
        out[k] = {"point": point[k], "ic95": [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))],
                  "tirages_valides": int(len(x))}
    b = out["b_moins_a"]
    out["reponse"] = ("plus stable" if b["point"] > 0 and b["ic95"][0] > 0 else "pas démontré")
    return out


def graphique(val: pd.DataFrame, test: pd.DataFrame, chemin: Path) -> None:
    """Un point par ligne : part propre 2017-2020 en abscisse, au test en ordonnée. Trois couleurs au plus (palette
    catégorielle de référence, validée toutes paires), les références distinguées aussi par la forme et un libellé."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    encre, encre2, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    v = val.set_index("ligne")
    te = test.set_index("ligne")
    noms = [n for n in v.index if n in te.index and np.isfinite(v.loc[n, "part_propre_%/an"])
            and np.isfinite(te.loc[n, "part_propre_%/an"]) and not str(n).startswith("F03@")]
    x = lambda n: v.loc[n, "part_propre_%/an"]
    y = lambda n: te.loc[n, "part_propre_%/an"]
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    ax.axhline(0, color="#c9c8c3", lw=0.8, zorder=1)
    ax.axvline(0, color="#c9c8c3", lw=0.8, zorder=1)
    var = [n for n in noms if v.loc[n, "statut"] == "variante"]
    ax.scatter([x(n) for n in var], [y(n) for n in var], s=34, color="#2a78d6", edgecolor=surface, linewidth=1.0,
               label=f"variantes du 24/10 ({len(var)})", zorder=3)
    refs = {"F03": ("#1baf7a", "D", "F03"), "f-110_etale3_equilibre": ("#eb6834", "^", "f-110, 271 lignes (base)"),
            "R": (surface, "s", "R, F03 avec dividendes"), "F04": (surface, "o", "F04, 469 lignes")}
    for nom, (coul, mk, lib) in refs.items():
        if nom in noms:
            ax.scatter(x(nom), y(nom), s=80, color=coul, marker=mk, edgecolor=encre, linewidth=1.2, zorder=4,
                       label=lib)
            ax.annotate(lib.split(",")[0], (x(nom), y(nom)), fontsize=8, xytext=(6, -10), textcoords="offset points",
                        color=encre)
    choisis = list(dict.fromkeys(sorted(var, key=lambda n: -x(n))[:3] + sorted(var, key=lambda n: -y(n))[:3]
                                 + sorted(var, key=lambda n: x(n) + y(n))[:2]))
    courts = [n.split("_")[0] for n in choisis]
    for n, c in zip(choisis, courts):
        lib = c if courts.count(c) == 1 else f"{c} {n.split('_')[-1]}"
        ax.annotate(lib, (x(n), y(n)), fontsize=7, xytext=(5, 3), textcoords="offset points", color=encre2)
    ax.set_xlabel("Part propre 2017-2020, % par an (constante de la régression)", color=encre)
    ax.set_ylabel("Part propre au test 2021-2026, % par an", color=encre)
    ax.set_title("Part propre aux titres, 2017-2020 contre test (14 facteurs Arcana-US)", fontsize=11, color=encre)
    ax.tick_params(colors=encre2, labelsize=8)
    for c in ax.spines.values():
        c.set_color("#c9c8c3")
    ax.legend(fontsize=8, loc="best", frameon=False, labelcolor=encre)
    ax.grid(color="#e6e5e0", lw=0.6, zorder=0)
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, facecolor=surface)
    plt.close(fig)


def test() -> dict:
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    h = {"debut_lecture": datetime.now().isoformat(timespec="seconds"), "choix_ecrit_le": choix["ecrit_le"]}
    ecrire_json(f_h, h)
    val = pd.read_csv(SORTIE / "mesures_2017_2020.csv")
    te, _ = tout_mesurer("test")
    v19 = pd.read_csv(SORTIE / "mesures_2019_2020_seul.csv")
    tout = pd.concat([val, v19[v19["ligne"] != "F03"], te], ignore_index=True)
    ordre = list(dict.fromkeys(tout["ligne"]))
    tout["_o"] = tout["ligne"].map({n: i for i, n in enumerate(ordre)})
    tout = tout.sort_values(["_o", "periode"]).drop(columns="_o")
    ecrire_atomique(tout, SORTIE / "variantes.csv")
    cor = correlations(val, te)
    ecrire_json(SORTIE / "correlations.json", cor)
    graphique(val, te, SORTIE / "part_propre_2017_2020_contre_test.png")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    print(f"[{datetime.now():%H:%M:%S}] Spearman IR net {cor['a_IR_net']['point']:.2f}, part propre "
          f"{cor['b_part_propre']['point']:.2f}, IR part propre après frais "
          f"{cor['c_IR_part_propre_apres_frais']['point']:.2f} ; réponse : {cor['reponse']}", flush=True)
    return cor


def robustesse() -> dict:
    """Hors règle, calculé après la lecture du test : les mêmes corrélations sans les trois familles d'optimisation
    (33 lignes sur 78), et sur les moyennes par famille. Descriptif ; ne change ni la réponse ni le choix."""
    cor = json.loads((SORTIE / "correlations.json").read_text(encoding="utf-8"))
    t = pd.read_csv(SORTIE / "variantes.csv")
    noms = cor["noms"]
    v = t[t["periode"] == "2017-2020"].set_index("ligne").loc[noms]
    te = t[t["periode"] == "test"].set_index("ligne").loc[noms]
    mes = {"a_IR_net": "IR_net", "b_part_propre": "part_propre_%/an",
           "c_IR_part_propre_apres_frais": "IR_part_propre_apres_frais", "part_factorielle": "part_factorielle_%/an"}
    optim = {"optimisation", "optimisation_brut", "optimisation_v2"}

    def bloc(ix):
        out = {"lignes": len(ix)}
        rng = np.random.default_rng(GRAINE)
        tir = {k: [] for k in mes}
        for _ in range(TIRAGES):
            j = [ix[i] for i in rng.integers(0, len(ix), len(ix))]
            for k, c in mes.items():
                tir[k].append(spearman(v.loc[j, c].to_numpy(float), te.loc[j, c].to_numpy(float)))
        for k, c in mes.items():
            x = np.array(tir[k])
            out[k] = {"point": spearman(v.loc[ix, c].to_numpy(float), te.loc[ix, c].to_numpy(float)),
                      "ic95": [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]}
        d = np.array(tir["b_part_propre"]) - np.array(tir["a_IR_net"])
        out["b_moins_a"] = {"point": out["b_part_propre"]["point"] - out["a_IR_net"]["point"],
                            "ic95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]}
        return out

    hors = [n for n in noms if v.loc[n, "famille"] not in optim]
    seule = [n for n in noms if v.loc[n, "famille"] in optim]
    vm = v.groupby("famille")[list(mes.values())].mean()
    tm = te.groupby("famille")[list(mes.values())].mean()
    out = {"statut": "hors règle, calculé après la lecture du test (T50) ; descriptif",
           "sans_optimisation": bloc(hors), "optimisation_seule": bloc(seule),
           "moyennes_par_famille": {"familles": len(vm), **{k: spearman(vm[c].to_numpy(), tm[c].to_numpy())
                                                            for k, c in mes.items()}}}
    ecrire_json(SORTIE / "robustesse_hors_regle.json", out)
    return out


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["valider", "test", "robustesse"])
    e = a.parse_args().etape
    {"valider": valider, "test": test, "robustesse": robustesse}[e]()
