"""Sorties de cote : rendement de radiation selon Shumway (1997) et distributions datées à leur séance ex (28/10).

Deux défauts du moteur trouvés par l'Anomaly Agent (sorties/agent_anomalies/README.md, cas 2) :
1. un titre radié sans rendement de sortie dans le panel reçoit −30 % s'il est long, 0 s'il est court, quelle que
   soit la cause de la radiation (C.R. Bard, rachetée par Becton Dickinson, janvier 2018) ;
2. l'écart entre le rendement mensuel du panel et les rendements de prix quotidiens composés (dividendes, scissions,
   distributions) est compté à la dernière séance du mois, sur le poids tenu ce jour-là, même quand le livre a changé
   depuis la séance ex (Zurn, scission du 5/10/2021, short regrossi par la tranche du soir).

Règle écrite avant toute mesure (sorties/sorties_de_cote/REGLE.md) :
- radiations sans rendement de sortie dans le panel : la cause est lue dans les dépôts EDGAR de l'émetteur, équivalent
  des codes de radiation CRSP, absents des fichiers officiels. Fusion ou rachat (codes 200-399) : rendement de sortie 0,
  c'est-à-dire le dernier prix, pour les deux jambes. Radiation pour performance (codes 500 et 520-584) : −30 % sur le
  titre (Shumway 1997), donc pour les deux jambes. Liquidation de SPAC (SIC 6770) ou cause non documentée : règle
  actuelle du moteur, inchangée. Un
  rendement de sortie présent dans le panel n'est jamais touché ;
- distributions : un écart mensuel positif d'au moins SEUIL_DISTRIBUTION est porté à la séance du mois dont la baisse
  de prix l'explique (séance ex), au lieu de la dernière séance. Le rendement composé du mois ne change pas.

Les décisions du livre lisent prep["R"] (prix), jamais prep["R_total"] ni prep["sortie"] : la correction change la
comptabilité du rendement réalisé, pas l'information disponible à une formation. Rien ne sert tant que ACTIF est False
et qu'on n'appelle pas corriger() ou simuler(..., corriger=True).

    PYTHONPATH=src uv run python -m kit.sorties_de_cote recenser        # cas (sans P&L)
"""
from __future__ import annotations

import json
import sys
import zipfile
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

ACTIF = False                      # drapeau : False garde le gel ; la décision d'intégrer revient à l’équipe

# --- Règle (REGLE.md), fixée avant toute mesure -----------------------------------------------------------------------
RENDEMENT_PERFORMANCE = -0.30      # Shumway (1997), radiations pour performance sans rendement de radiation
RENDEMENT_FUSION = 0.0             # fusion ou rachat sans rendement de radiation : dernier prix
FENETRE_AVANT = 365                # jours avant la dernière séance cotée où l'on cherche la cause
FENETRE_APRES = 30                 # jours après (le 8-K de clôture, le Form 25 et le 15-12B suivent la radiation)
FENETRE_CLOTURE = 10               # 8-K item 5.01 (changement de contrôle) à ±10 jours de la dernière séance
FORMES_FUSION = ("DEFM14A", "DEFM14C", "PREM14A", "PREM14C", "SC 14D9", "SC TO-T", "SC 13E3", "425")
SEUIL_DISTRIBUTION = 0.05          # écart mensuel panel / prix au-delà duquel on cherche la séance ex
PART_EXPLIQUEE = 0.5               # la baisse de la séance ex doit expliquer au moins la moitié de la distribution

EDGAR = C.EXTERNES / "edgar"


# --- Cause d'une radiation (équivalent des codes CRSP) -----------------------------------------------------------------

def forme_de_base(f: str) -> str:
    """Formulaire sans le suffixe d'amendement (DEFM14A/A -> DEFM14A)."""
    return f[:-2] if f.endswith("/A") else f


def classer(depots: pd.DataFrame, derniere: pd.Timestamp, sic: str | None = None) -> tuple[str, str]:
    """Cause de la radiation d'après les dépôts datés de l'émetteur : (classe, preuve).

    classe : « fusion » (codes CRSP 200-399), « performance » (500, 520-584), « liquidation » (société de chèque en
    blanc, SIC 6770, sans fusion : liquidation du trust, codes 400) ou « inconnu ». depots : colonnes form, D (date
    publique), items (8-K). Preuves de fusion : formulaire de fusion ou d'offre publique dans la fenêtre, 8-K item 5.01
    à ±FENETRE_CLOTURE jours. Preuves de performance : 8-K item 1.03 dans la fenêtre, 8-K item 3.01 avant la clôture
    (hors ±FENETRE_CLOTURE jours, où il accompagne une fusion), NT 10-K ou NT 10-Q avant la dernière séance. Quand les
    deux existent, la preuve la plus récente l'emporte (une fusion annoncée puis une faillite : performance). Un Form
    25-NSE, déposé par la bourse aussi à la clôture d'une fusion, ne compte comme performance qu'en l'absence de fusion.
    """
    if depots is None or not len(depots):
        return ("liquidation", "SIC 6770, aucun dépôt") if sic == "6770" else ("inconnu", "aucun dépôt EDGAR")
    d = depots[(depots["D"] >= derniere - pd.Timedelta(days=FENETRE_AVANT))
               & (depots["D"] <= derniere + pd.Timedelta(days=FENETRE_APRES))].copy()
    d["base"] = d["form"].map(forme_de_base)
    d["it"] = d["items"].map(lambda x: set(str(x).split(",")))
    ecart = (d["D"] - derniere).abs() <= pd.Timedelta(days=FENETRE_CLOTURE)
    huitk = (d["base"] == "8-K").to_numpy()
    a = lambda item: d["it"].map(lambda s: item in s).to_numpy(dtype=bool)
    avant = (d["D"] <= derniere).to_numpy()
    ecart = ecart.to_numpy()
    fus = d[d["base"].isin(FORMES_FUSION).to_numpy() | (huitk & ecart & a("5.01"))]
    perf = d[(huitk & a("1.03")) | (huitk & ~ecart & avant & a("3.01"))
             | (d["base"].isin(("NT 10-K", "NT 10-Q")).to_numpy() & avant)]
    def preuve(x):
        it = ",".join(sorted(i for i in x["it"] if i in ("1.03", "3.01", "5.01")))
        return f"{x['form']}{' item ' + it if x['base'] == '8-K' else ''} du {x['D']:%Y-%m-%d}"
    if len(fus) and (not len(perf) or fus["D"].max() >= perf["D"].max()):
        return "fusion", preuve(fus.iloc[-1])
    if sic == "6770":
        return "liquidation", "SIC 6770 (chèque en blanc) sans dépôt de fusion"
    if len(perf):
        return "performance", preuve(perf.iloc[-1])
    nse = d[d["base"] == "25-NSE"]
    if len(nse):
        return "performance", preuve(nse.iloc[-1])
    return "inconnu", "aucun dépôt de fusion ni de performance dans la fenêtre"


def rendement_corrige(classe: str) -> float:
    """Rendement de sortie du titre selon la règle ; NaN : règle actuelle du moteur (−30 % long, 0 short)."""
    return {"fusion": RENDEMENT_FUSION, "performance": RENDEMENT_PERFORMANCE}.get(classe, np.nan)


@lru_cache(maxsize=1)
def _archive():
    z = zipfile.ZipFile(EDGAR / "submissions.zip")
    return z, frozenset(z.namelist())


def depots_cik(cik: int) -> pd.DataFrame | None:
    """Tous les dépôts d'un CIK dans submissions.zip (page récente et pages anciennes) ; None s'il est absent."""
    z, noms = _archive()
    racine = f"CIK{cik:010d}.json"
    if racine not in noms:
        return None
    d = json.loads(z.read(racine))
    pages = [d["filings"]["recent"]]
    for f in d["filings"].get("files", []):
        if f["name"] in noms:
            pages.append(json.loads(z.read(f["name"])))
    lignes = []
    for pg in pages:
        n = len(pg.get("form", []))
        items = pg.get("items", [""] * n)
        for k in range(n):
            lignes.append({"form": pg["form"][k], "accession": pg["accessionNumber"][k],
                           "date_depot": pg["filingDate"][k], "acceptation": pg["acceptanceDateTime"][k],
                           "items": items[k] or ""})
    if not lignes:
        return None
    t = pd.DataFrame(lignes)
    t["date_depot"] = pd.to_datetime(t["date_depot"])
    t["acceptation"] = pd.to_datetime(t["acceptation"].str.slice(0, 10), errors="coerce")
    t["D"] = t[["date_depot", "acceptation"]].max(axis=1)
    return t.drop_duplicates("accession").sort_values("D").reset_index(drop=True)


@lru_cache(maxsize=1)
def _sic() -> dict:
    e = pd.read_parquet(EDGAR / "derives" / "entites.parquet", columns=["cik", "sic"])
    return dict(zip(e["cik"].astype(int), e["sic"].astype(str)))


@lru_cache(maxsize=1)
def _lien() -> pd.DataFrame:
    return pd.read_parquet(EDGAR / "derives" / "lien_mensuel.parquet", columns=["permno", "eom", "cik"])


def cik_de(permno: int) -> int | None:
    """CIK du dernier mois du panel relié au permno (kit.edgar, lien daté)."""
    x = _lien()
    x = x[x["permno"] == permno]
    return None if not len(x) else int(x.sort_values("eom")["cik"].iloc[-1])


def radiations(prep: dict, debut: str, fin: str) -> pd.DataFrame:
    """Titres qui quittent le fichier quotidien entre debut (moins un mois) et fin, avec leur cause et le rendement de
    sortie du moteur et de la règle. Seuls ceux sans rendement de sortie dans le panel sont changés par la règle."""
    dates, der, so = prep["dates"], prep["derniere"], prep["sortie"]
    a, b = pd.Timestamp(debut) - pd.offsets.MonthEnd(1), pd.Timestamp(fin)
    js = np.where(der < len(dates) - 1)[0]
    js = js[(dates[der[js]] >= a) & (dates[der[js]] <= b)]
    noms = prep.get("noms")
    lignes = []
    for j in js:
        pn = int(prep["permnos"][j])
        dl = dates[der[j]]
        panel = bool(np.isfinite(so[j]))
        cik = classe = preuve = None
        if not panel:
            cik = cik_de(pn)
            classe, preuve = classer(depots_cik(cik) if cik else None, dl, _sic().get(cik) if cik else None)
        rc = rendement_corrige(classe) if not panel else np.nan
        lignes.append({"j": int(j), "permno": pn,
                       "ticker": None if noms is None or j not in noms.index else noms.loc[j, "ticker"],
                       "societe": None if noms is None or j not in noms.index else noms.loc[j, "company_name"],
                       "derniere_seance": dl, "sortie_panel": float(so[j]) if panel else np.nan,
                       "cik": cik, "classe": classe if not panel else "panel", "preuve": preuve,
                       "moteur_long": float(so[j]) if panel else -0.30, "moteur_short": float(so[j]) if panel else 0.0,
                       "regle_long": float(so[j]) if panel else (rc if np.isfinite(rc) else -0.30),
                       "regle_short": float(so[j]) if panel else (rc if np.isfinite(rc) else 0.0)})
    return pd.DataFrame(lignes)


# --- Distributions : séance ex ------------------------------------------------------------------------------------------

def distributions(prep: dict) -> pd.DataFrame:
    """Écarts mensuels panel / prix comptés en fin de mois, et séance ex retenue pour ceux d'au moins le seuil.

    L'écart d'un mois est relu dans R_total : (1 + R_total[fin]) / (1 + R[fin]) - 1 à la dernière séance du mois
    (backtest.rendements_totaux n'écrit que là sans calendrier de dividendes). Séance ex : celle du mois qui minimise
    |log(1 + r_t) + log(1 + écart)| ; retenue si r_t < 0 et si le reste ne dépasse pas PART_EXPLIQUEE de l'écart.
    """
    dates, R, RT = prep["dates"], prep["R"], prep["R_total"]
    mois = dates.to_period("M")
    s0 = int(np.searchsorted(dates, pd.Timestamp(prep["debut"]) - pd.offsets.MonthBegin(2)))
    out = []
    for m in pd.unique(mois[s0:]):
        ix = np.flatnonzero(mois == m)
        fin = ix[-1]
        r, rt = R[fin].astype(np.float64), RT[fin].astype(np.float64)
        ok = np.isfinite(r) & np.isfinite(rt) & (np.abs(rt - r) > 1e-9) & (r > -1)
        for j in np.flatnonzero(ok):
            ecart = (1.0 + rt[j]) / (1.0 + r[j]) - 1.0
            ligne = {"j": int(j), "permno": int(prep["permnos"][j]), "mois": str(m), "seance_fin": int(fin),
                     "ecart": float(ecart), "seance_ex": np.nan, "rendement_prix_ex": np.nan, "reste": np.nan,
                     "datee": False}
            if ecart >= SEUIL_DISTRIBUTION:
                rr = R[ix, j].astype(np.float64)
                v = np.isfinite(rr) & (rr > -1)
                if v.any():
                    d = np.log1p(ecart)
                    e = np.where(v, np.abs(np.log1p(np.where(v, rr, 0.0)) + d), np.inf)
                    k = int(np.argmin(e))
                    ligne.update(seance_ex=int(ix[k]), rendement_prix_ex=float(rr[k]), reste=float(e[k]),
                                 datee=bool(rr[k] < 0 and e[k] <= PART_EXPLIQUEE * d))
            out.append(ligne)
    return pd.DataFrame(out)


# --- Correction de la préparation --------------------------------------------------------------------------------------

def corriger(prep: dict, debut: str | None = None, fin: str = C.FIN_OOS,
             radiees: bool = True, datees: bool = True) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Copie de prep avec la règle appliquée : sortie des radiées sans rendement du panel, distributions à la séance ex.

    Rend (prep corrigé, table des radiations, table des distributions). prep n'est pas modifié.
    """
    debut = debut or prep["debut"]
    rad = radiations(prep, debut, fin)
    dist = distributions(prep)
    sortie = prep["sortie"].copy()
    if radiees and len(rad):
        x = rad[rad["classe"].isin(["fusion", "performance"])]
        sortie[x["j"].to_numpy()] = [rendement_corrige(c) for c in x["classe"]]
    RT = prep["R_total"].copy()
    if datees and len(dist):
        R = prep["R"]
        for _, x in dist[dist["datee"]].iterrows():
            j, t_ex, t_fin = int(x["j"]), int(x["seance_ex"]), int(x["seance_fin"])
            if t_ex == t_fin:
                continue
            RT[t_ex, j] = (1.0 + float(R[t_ex, j])) * (1.0 + x["ecart"]) - 1.0
            RT[t_fin, j] = R[t_fin, j]
    return {**prep, "sortie": sortie, "R_total": RT}, rad, dist


# --- Simulation de f-271-SB, même chaîne que pipeline_modeles.simuler --------------------------------------------------

def simuler(periode: str, corriger_: bool = ACTIF, lignes: list | None = None,
            radiees: bool = True, datees: bool = True) -> tuple[dict, object, dict, dict]:
    """f-271-SB (plafond et bêta visé de config.py) sur une période ; corriger_ applique la règle à la préparation.

    Sans correction, la chaîne est exactement celle de pipeline_modeles.simuler (même VL que le gel). Rend
    (résultat, objet des tranches, livre, tables de la correction).
    """
    from . import f04 as F4
    from . import moteur_rythmes as MR
    from . import pipeline_modeles as PM
    from . import plafond_f271 as PL
    from . import skfolio_f132 as SK

    pp = PM.params_f271()
    if PL.plafond(pp) is None:
        raise ValueError("sorties_de_cote.simuler suit f-271-SB : il faut config.PLAFOND_SECTEUR_F271")
    prep = PM.preparer("f-271", periode)
    tables = {}
    if corriger_:
        prep, tables["radiations"], tables["distributions"] = corriger(
            prep, F4.PERIODES[periode][0], F4.PERIODES[periode][1], radiees, datees)
    livre = SK.avec_crochet({**prep, "exclure_radies": PM.EXCLURE_RADIES_F271}, SK.BUDGET, pp, [])
    relevees = lignes if lignes is not None else []
    livre, poches, obj = PL.poches(periode, livre, pp, SK.cibler_avec_repli([]))
    res = MR.simuler(livre, poches, pp, C.ParamsCouts(), nom=SK.BUDGET, fin=F4.PERIODES[periode][1],
                     rendement_total=True, lignes=relevees)
    res["dates"] = livre["dates"]
    res["controle_plafond"] = PL.controler_livres(res, livre, relevees, obj)
    return res, obj, livre, tables


if __name__ == "__main__":
    if sys.argv[1:] == ["recenser"]:
        from . import f04 as F4
        from . import pipeline_modeles as PM
        for p in ("v1718", "v1920", "test"):
            prep = PM.preparer("f-271", p)
            rad = radiations(prep, *F4.PERIODES[p])
            print(p, rad["classe"].value_counts().to_dict())
