"""Dossier du jury pour F04 à 271 lignes, et le même pour f-172 : description, aucune décision.

    PYTHONPATH=src uv run python -m kit.jury                  # tout recalculer (quelques minutes) : sorties/jury/
    PYTHONPATH=src uv run python -m kit.jury --essai v1920    # répétition sur 2019-2020, écrite dans cache/jury/essai/
    PYTHONPATH=src uv run python -m kit.jury --modele f-172   # le même dossier pour f-172 : sorties/jury_f172/
    PYTHONPATH=src uv run python -m kit.jury --cote-a-cote    # tableaux F04 / f-172 depuis les deux dossiers écrits

F04 = `f-110_etale3_equilibre` à 136 longs et 135 shorts (décision de l’équipe, 24/10 23:37), paramètres dans
sorties/f04/parametres_271.json, simulée avec le code de kit.f04 (famille « equilibre », rendement total, trois
tranches équilibrées). Le calcul sur le test 2021-2026 est une lecture descriptive inscrite au registre (T56) : rien
de ce qui sort d'ici ne sert à choisir, et config.py ne change pas.

Ce que le module écrit (une section de docs/jury-analyses.md par point) :
1. tableau 9.1 (avant et après frais, référence, S&P en contexte, emprunt prudent) ;
2. décomposition sur les facteurs Arcana-US, année par année de 2017 à 2026 (bêta et styles ; plus les secteurs
   à partir de 2021) ;
3. revue Arcana : sélection contre dimensionnement, taux de réussite, décroissance de l'alpha, publications de
   résultats, scénarios de stress ;
4. capacité : F04 simulée avec 0,5 à 10 Md$ de capital de départ, mêmes réglages ;
5. sensibilité aux coûts ;
6. bootstrap de l'IR par blocs de 3 mois ;
7. positions au format de l'Upload History d'Arcana.

f-172 = `f-172_arcana_moitie` de kit.expositions_arcana (règle de 00:30, commit 84413dc) : F04 dont les expositions
estimées à Quality, Growth, Earnings Yield et Excess Beta sont ramenées à la moitié. Mêmes paramètres, mêmes analyses ;
seuls changent les contextes de simulation (colonnes Arcana ajoutées) et la règle des tranches (EtaleVise). Sa lecture
du test est une seconde lecture descriptive (T59). Les analyses lisent toujours le contexte de F04 (quatre styles du
panel), pour que les deux dossiers se comparent ligne à ligne.
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Callable
from unittest import mock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import attribution as AT
from . import backtest as B
from . import calendrier_publications as CP
from . import config as C
from . import controles as K
from . import couts as CO
from . import evenements as E
from . import expositions_arcana as EA
from . import f04 as F4
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import part_propre as PP
from . import pipeline_modeles as PM
from . import plafond_f271 as PL
from . import portefeuille as PF
from . import rapport as RP
from . import rythmes as RY
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK

SORTIE = C.SORTIES / "jury"
CACHE = C.CACHE / "jury"
PARAMETRES = C.SORTIES / "f04" / "parametres_271.json"
NOM = "F04_271"
LECTURE = "T56"
SERIE_F04 = "f-110_etale3_equilibre"          # nom de la même ligne dans cache/f04/series/ (contrôle de reprise)
CAPITAUX = (0.5e9, 1e9, 2e9, 5e9, 10e9)
TAILLE_MAX_CSV = 1_000_000                    # octets : au-delà, un fichier par année ou hors git

# sensibilité aux coûts : nom -> (coefficient d'impact, écarts multipliés par, emprunt prudent)
SENSIBILITE = {
    "impact 0,3": (0.3, 1.0, False),
    "impact 0,5 (F04)": (0.5, 1.0, False),
    "impact 1,0": (1.0, 1.0, False),
    "impact 0,3 + emprunt prudent": (0.3, 1.0, True),
    "impact 0,5 + emprunt prudent": (0.5, 1.0, True),
    "impact 1,0 + emprunt prudent": (1.0, 1.0, True),
    "écarts achat-vente doublés": (0.5, 2.0, False),
    "écarts doublés + emprunt prudent": (0.5, 2.0, True),
}

# épisodes de stress : (nom, période simulée, première séance comptée, dernière séance comptée)
EPISODES = [
    ("Covid : krach du 20 février au 23 mars 2020", "v1920", "2020-02-20", "2020-03-23"),
    ("Covid : mois de mars 2020", "v1920", "2020-03-01", "2020-03-31"),
    ("Hausse des taux : 4 janvier au 16 juin 2022", "test", "2022-01-04", "2022-06-16"),
    ("Hausse des taux : année 2022", "test", "2022-01-01", "2022-12-31"),
    ("Faillite de SVB : 9 au 15 mars 2023", "test", "2023-03-09", "2023-03-15"),
    ("Débouclage du carry trade sur le yen : 1er au 5 août 2024", "test", "2024-08-01", "2024-08-05"),
    ("Droits de douane : 3 au 8 avril 2025", "test", "2025-04-03", "2025-04-08"),
]
CHOC_SEANCES = 21                             # choc de facteur : pire et meilleur cumul sur 21 séances, 2017-2026
STYLES_SUIVIS = {"Quality": "expo_quality", "Growth": "expo_growth", "Earnings Yield": "expo_earnings_yield"}


@dataclass(frozen=True)
class Modele:
    """Un modèle décrit : nom dans le moteur, dossiers, lecture du test, série gardée pour la reprise, construction."""
    cle: str
    nom: str
    libelle: str                         # titres des figures
    sortie: Path
    cache: Path
    lecture: str
    serie: Callable[[str], Path]         # série de la même ligne gardée par son module d'origine (contrôle de reprise)
    etale: type                          # règle des tranches
    ligne_arcana: str | None = None      # ligne de kit.expositions_arcana dont les contextes enrichis servent à simuler
    previsions: Callable[[str], pd.DataFrame] | None = None


F04 = Modele("F04", NOM, "F04 (271 names)", SORTIE, CACHE, LECTURE, lambda p: F4.chemin_series(p, SERIE_F04),
             F4.EtaleEquilibre)
F172 = Modele("f-172", "f-172_arcana_moitie", "f-172 (271 names)", C.SORTIES / "jury_f172", C.CACHE / "jury_f172",
              "T59", lambda p: EA.chemin_series(p, "f-172_arcana_moitie"), EA.EtaleVise, "f-172_arcana_moitie")
F132 = Modele("f-132", "f-132_estimations", "f-132 (271 names)", C.SORTIES / "jury_f132", C.CACHE / "f132_suite",
              "T62", lambda p: RM.chemin_serie(p, "f-132_estimations"), F4.EtaleEquilibre,
              previsions=lambda p: RM.previsions(p, "f-132_estimations"))
F271 = Modele("f-271", SK.BUDGET, "f-271 (271 names)", C.SORTIES / "jury_f271", C.CACHE / "jury_f271",
              "T73", lambda p: SK.chemin_serie(p, SK.BUDGET), F4.EtaleEquilibre,
              previsions=lambda p: RM.previsions(p, "f-132_estimations"))
MODELES = {m.cle: m for m in (F04, F172, F132, F271)}


def preparer_modele(periode: str, modele: Modele) -> dict:
    """Prépare les mêmes rendements que F04 avec la prévision du modèle décrit."""
    if modele.previsions is None:
        return F4.preparer(periode)
    return B.preparer(modele.previsions(periode), "ridge", debut=F4.PERIODES[periode][0])


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def ecrire_json(chemin, obj) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False,
                              default=lambda v: v.item() if hasattr(v, "item") else str(v)), encoding="utf-8")
    os.replace(tmp, chemin)


def ecrire_csv(t: pd.DataFrame, chemin, **kw) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, **{"index": False, "float_format": "%.6g", **kw})
    os.replace(tmp, chemin)


# --- 1. Simulation de F04 à 271 lignes, avec relevés sans effet sur le calcul ---------------------------------------

def parametres() -> tuple[C.ParamsPortefeuille, dict]:
    """Paramètres de F04 à 271 lignes ; refuse un fichier qui ne décrit pas la famille « equilibre »."""
    pp, opts = F4.charger_parametres(PARAMETRES)
    if opts["famille"] != "equilibre" or opts["tranches"] != F4.TRANCHES or not opts["rendement_total"]:
        raise ValueError(f"{PARAMETRES} ne décrit pas F04 (equilibre, trois tranches, rendement total) : {opts}")
    return pp, opts


def capacite_formation(ctx: dict, cible: np.ndarray, nav: float, pp: C.ParamsPortefeuille, m=C.MANDAT) -> dict:
    """Capacité vue à une formation : filtre de 0,25 jour de volume, lignes au plafond, taille en jours de volume.

    Reprend les définitions de portefeuille.cibles : un titre du signal est retiré par le filtre de capacité quand sa
    ligne à poids égal dépasse max_jours_adv x ADV ; une ligne est « au plafond » quand son poids atteint
    max_jours_adv x ADV / VL et que ce plafond est sous les 5 % du mandat.
    """
    adv = np.asarray(ctx["adv"], dtype=np.float64)
    if "styles_f04" in ctx:
        # f-172 : signal mêlé des résidus sans et avec les colonnes Arcana (expositions_arcana.cibles_partielles) ;
        # seul son motif de valeurs manquantes sert ici, et la somme des deux résidus a le même
        s = (PF.neutraliser_signal(ctx["signal"], {**ctx, "styles": ctx["styles_f04"]})
             + PF.neutraliser_signal(ctx["signal"], ctx))
    else:
        s = PF.neutraliser_signal(ctx["signal"], ctx, styles=pp.neutralite == "facteurs",
                                  secteur=getattr(pp, "neutre_secteur", False))
    base = ~np.isnan(s) & ctx["cote"] & ~np.isnan(adv) & (adv > 0)
    plancher = (ctx["me_formation"] >= m.plancher_short_me) & (ctx["me_eom"] >= m.plancher_short_me)
    cap_l = base & (adv * pp.max_jours_adv >= pp.brut_cible / 2 / pp.n_long * nav)
    cap_s = base & plancher & (adv * pp.max_jours_adv >= pp.brut_cible / 2 / pp.n_short * nav)
    with np.errstate(invalid="ignore", divide="ignore"):
        plafond_adv = np.where(adv > 0, pp.max_jours_adv * adv / nav, np.nan)
        jours = np.abs(cible) * nav / adv
    lie = (np.abs(cible) >= plafond_adv * (1 - 1e-6)) & (plafond_adv < m.poids_max) & (cible != 0)
    lo, sh = cible > 0, cible < 0
    return {"seance": int(ctx["seance"]), "date": ctx["date"], "nav": float(nav),
            "n_long": int(lo.sum()), "n_short": int(sh.sum()),
            "au_plafond_long": int((lie & lo).sum()), "au_plafond_short": int((lie & sh).sum()),
            "univers_long": int(base.sum()), "eligibles_long": int(cap_l.sum()),
            "univers_short": int((base & plancher).sum()), "eligibles_short": int(cap_s.sum()),
            "jours_adv_long": jours[lo], "jours_adv_short": jours[sh],
            "me_short": np.asarray(ctx["me_formation"], dtype=np.float64)[sh], "adv_short": adv[sh]}


class Journal:
    """Relève la capacité à chaque formation ; la cible rendue est celle de portefeuille.cibles, inchangée."""

    def __init__(self):
        self.formations = []

    def cibler(self, ctx, w, nav, pp):
        cible, info = PF.cibles(ctx, w, nav, pp)
        self.formations.append(capacite_formation(ctx, cible, nav, pp))
        return cible, info


@contextmanager
def ordres_releves():
    """Relève chaque ordre (montant en dollars, ADV connu du moteur) sans changer le coût rendu par couts.cout_ordres.

    Un élément par appel, donc un par ligne de res["rebal"], dans l'ordre.
    """
    releve = []
    f = CO.cout_ordres

    def cout_ordres(montant, adv, vol, groupe, pc):
        c = f(montant, adv, vol, groupe, pc)
        mt = np.asarray(montant, dtype=np.float64)
        nz = np.flatnonzero(mt > 0)
        releve.append((nz, mt[nz], np.asarray(adv, dtype=np.float64)[nz]))
        return c

    with mock.patch.object(CO, "cout_ordres", cout_ordres):
        yield releve


def preparer_simulation(periode: str, prep: dict, modele: Modele = F04) -> dict:
    """Contextes de simulation : ceux de F04 tels quels ; pour f-172, enrichis des colonnes Arcana estimées.

    Les estimations sont lues dans cache/expositions_arcana/ (calculées et gardées par kit.expositions_arcana).
    """
    if modele is F271:
        pp = PM.params_f271()
        livre = SK.avec_crochet({**prep, "exclure_radies": PM.EXCLURE_RADIES_F271}, SK.BUDGET, pp, [])
        return livre if PL.plafond(pp) is None else PL.avec_plafond(livre, PL.plafond(pp), PL.beta_vise(pp))
    if modele.ligne_arcana is None:
        return prep
    return EA.enrichir(prep, modele.ligne_arcana, EA.estimations(periode, prep))


def simuler(periode: str, prep: dict, capital: float = C.MANDAT.capital_initial, pc: C.ParamsCouts | None = None,
            emprunt: dict | None = None, lignes: list | None = None, releve: list | None = None,
            journal: Journal | None = None, modele: Modele = F04) -> tuple[dict, object]:
    """F04 à 271 lignes (ou f-172) sur une période, comme kit.f04.simuler, avec un capital de départ au choix.

    `prep` : contextes de simulation (preparer_simulation) ; pour F04, ceux de kit.f04.preparer.
    """
    pp, opts = parametres()
    if modele is F271:
        pp = PM.params_f271()       # plafond sectoriel de config.py (kit.plafond_f271)
    s0, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    cibleur = SK.cibler_avec_repli([]) if modele is F271 else PF.cibles
    if journal is not None:
        def cibler(ctx, w, nav, pp):
            cible, info = cibleur(ctx, w, nav, pp)
            journal.formations.append(capacite_formation(ctx, cible, nav, pp))
            return cible, info
    else:
        cibler = cibleur
    if modele is F271 and PL.plafond(pp) is not None:
        obj = PL.EtalePlafond(F4.TRANCHES, prep["derniere"], cibler, prep.get("exclure_radies", False),
                              PL.beta_vise(pp))
    else:
        obj = modele.etale(F4.TRANCHES, cibler=cibler)
    regle = F4.avec_releve(obj.regle, releve) if releve is not None else obj.regle
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    res = MR.simuler(prep, [{"part": 1.0, "calendrier": cal, "regle": regle}], pp, pc or C.ParamsCouts(),
                     emprunt=emprunt, nom=modele.nom, fin=F4.PERIODES[periode][1],
                     mandat=replace(C.MANDAT, capital_initial=capital), lignes=lignes,
                     rendement_total=opts["rendement_total"])
    res["dates"] = prep["dates"]
    return res, obj


def reprise(periode: str, res: dict, modele: Modele = F04) -> dict:
    """Écart de VL avec la série de la même ligne gardée par son module (kit.f04 ou kit.expositions_arcana)."""
    f = C.SORTIES / "rendu_f271" / f"serie_{periode}.csv" if modele is F271 else modele.serie(periode)
    if not f.exists():
        return {"periode": periode, "serie_f04": "absente"}
    ref = pd.read_csv(f, index_col="date", parse_dates=True)["nav"] if modele is F271 else F4.lire_pickle(f)["jour"]["nav"]
    nav = res["jour"]["nav"].reindex(ref.index)
    ecart = float(np.nanmax(np.abs(nav.to_numpy() / ref.to_numpy() - 1)))
    if modele is F271 and ecart > 1e-12:
        raise AssertionError(f"f-271 {periode} : la VL ne retrouve pas le rendu corrigé, écart {ecart}")
    j = res["jour"]
    return {"periode": periode, "ecart_relatif_VL_max": ecart, "IR_net": RP.stats_serie(j["r_net"], j)["ir"],
            "ok": bool(ecart <= 1e-9)}


def positions_formation(prep: dict, obj) -> pd.DataFrame:
    """Cible de chaque formation (date, permno, poids) : le livre que la décision vise, avant les tranches."""
    permnos, dates = prep["permnos"], prep["dates"]
    out = []
    for f, w in obj.cibles:
        j = np.flatnonzero(w)
        out.append(pd.DataFrame({"date": dates[f], "permno": permnos[j], "poids": w[j]}))
    return pd.concat(out, ignore_index=True)


def positions_tranches(prep: dict, obj, res: dict) -> pd.DataFrame:
    """Même cible répétée aux séances de ses tranches : sert à dire de quel côté est un ordre (kit.evenements)."""
    rb = res["rebal"]
    ex = pd.DatetimeIndex(rb.loc[rb["motif"] == "programme", "date"])
    form = positions_formation(prep, obj)
    fd = pd.DatetimeIndex(sorted(form["date"].unique()))
    cycle = fd[np.searchsorted(fd, ex, side="right") - 1]
    out = [form[form["date"] == c].assign(date=d) for d, c in zip(ex, cycle)]
    return pd.concat(out, ignore_index=True)


# --- 2. Décomposition sur les facteurs Arcana-US ---------------------------------------------------------------------

def facteurs_arcana() -> tuple[pd.DataFrame, pd.DataFrame]:
    """14 facteurs bêta et styles (2017-2026) et 60 secteurs (2021-2026) d'Arcana-US, rendements quotidiens."""
    F = PP.facteurs()
    ind = pd.read_csv(PP.chemin_arcana().with_name("industries_quotidiennes_arcana_us.csv"),
                      parse_dates=["date"]).set_index("date").astype(np.float64)
    return F, ind


def regresser(y: pd.Series, X: pd.DataFrame) -> dict:
    """MCO de y sur une constante et X ; parts annualisées (x 252) : y moyen = part propre + part factorielle."""
    X = X.reindex(y.index)
    ok = X.notna().all(axis=1) & y.notna()
    yy, XX = y[ok].to_numpy(np.float64), X[ok].to_numpy(np.float64)
    A = np.column_stack([np.ones(len(yy)), XX])
    b, *_ = np.linalg.lstsq(A, yy, rcond=None)
    e = yy - A @ b
    n, k = A.shape
    s2 = e @ e / max(n - np.linalg.matrix_rank(A), 1)
    se0 = float(np.sqrt(np.linalg.pinv(A.T @ A)[0, 0] * s2))
    moy = XX.mean(axis=0)
    contrib = dict(zip(X.columns, 252 * b[1:] * moy))
    return {"jours": int(n), "regresseurs": int(k - 1), "rendement_%/an": 100 * 252 * yy.mean(),
            "part_facteurs_%/an": 100 * sum(contrib.values()), "part_propre_%/an": 100 * 252 * b[0],
            "t_part_propre": b[0] / se0 if se0 > 0 else np.nan,
            "R2": 1 - float(e @ e) / float(((yy - yy.mean()) ** 2).sum()),
            "vol_residuelle_%/an": 100 * float(np.std(e, ddof=min(k, n - 1)) * np.sqrt(252)),
            "expositions": dict(zip(X.columns, b[1:])), "contributions_%/an": {c: 100 * v for c, v in contrib.items()}}


def decomposer(jours: dict[str, pd.DataFrame], F: pd.DataFrame, ind: pd.DataFrame) -> pd.DataFrame:
    """Année par année et par période : bêta + styles (14), puis bêta + styles + secteurs (74) à partir de 2021.

    y = r_brut - rf (rendement avant frais au-dessus du cash), expositions constantes dans chaque bloc.
    """
    FI = F.join(ind, how="inner")
    blocs = []
    for periode, j in jours.items():
        for a in sorted(set(j.index.year)):
            blocs.append((str(a), periode, j[j.index.year == a]))
    val = [j for p, j in jours.items() if p in ("v1718", "v1920")]
    if val:
        blocs.append(("2017-2020", "v1718+v1920", pd.concat(val).sort_index()))
    if "test" in jours:
        blocs.append(("2021-2026", "test", jours["test"]))
    blocs.sort(key=lambda b: (len(b[0]) > 4, b[0]))           # années dans l'ordre, puis les périodes
    lignes = []
    for nom, periode, j in blocs:
        y = (j["r_brut"] - j["rf"]).astype(np.float64)
        frais = 100 * 252 * float((j["cout_trading"] + j["emprunt"]).mean())
        specs = [("beta_styles", F)]
        if y.index.min() >= ind.index.min():
            specs.append(("beta_styles_secteurs", FI))
        for spec, X in specs:
            r = regresser(y, X)
            ligne = {"bloc": nom, "periode_simulee": periode, "facteurs": spec,
                     **{k: v for k, v in r.items() if k not in ("expositions", "contributions_%/an")},
                     "frais_%/an": frais}
            for f, c in STYLES_SUIVIS.items():
                ligne[c] = r["expositions"][f]
                ligne[f"contribution_{c[5:]}_%/an"] = r["contributions_%/an"][f]
            ligne["expo_market"] = r["expositions"]["Market"]
            ligne["expo_excess_beta"] = r["expositions"]["Excess Beta"]
            if spec == "beta_styles_secteurs":
                ligne["contribution_secteurs_%/an"] = sum(v for c, v in r["contributions_%/an"].items()
                                                          if c in ind.columns)
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def expositions_periode(j: pd.DataFrame, F: pd.DataFrame) -> dict[str, float]:
    """Expositions constantes aux 14 facteurs sur une période (pour les chocs et les épisodes)."""
    return regresser((j["r_brut"] - j["rf"]).astype(np.float64), F)["expositions"]


# --- 3. Revue Arcana : sélection, réussite, décroissance, publications, stress ----------------------------------------

def attribution(res: dict, prep: dict, lignes: list) -> dict:
    """attribution.attribuer au rendement total des deux côtés (livre et univers de référence)."""
    prep_total = {**prep, "R": prep["R_total"]}
    att = AT.attribuer({**res, "lignes": lignes}, prep_total)
    rs = AT.resume(att, res)
    sel = att["selection"]
    an = (100 * sel.groupby(sel.index.year).sum()).reset_index(names="annee")
    an["total_avant_frais_%"] = 100 * att["decomposition"]["total_avant_couts"].groupby(
        att["decomposition"].index.year).sum().to_numpy()
    return {"att": att, "resume": rs, "selection_annuelle": an}


def fenetres(res: dict, prep: dict, lignes: list, ordres: list, emprunts: list, pos_tranches: pd.DataFrame) -> tuple:
    """Rendement en fenêtre de résultats (jour 0 réalisé ± 5 séances) et hors fenêtre, calendrier 2.02 d'EDGAR."""
    pub = CP.publications_cache()
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    nT, nJ = len(prep["dates"]), len(prep["permnos"])
    z = CP.jour0_realise(pub, prep["dates"], j_de)
    z = z[z["i0"] < nT]
    fen, connu = E.matrices_fenetres(z["i0"].to_numpy(), z["j"].to_numpy(), nT, nJ)
    tab, pa = E.part_fenetres({**res, "lignes": lignes, "positions": pos_tranches}, prep, fen, connu, ordres, emprunts)
    j = res["jour"]
    ans = len(j) / 252
    controle = {"brut_moteur_%/an": 100 * (j["r_brut"] - j["rf"]).sum() / ans, "brut_lignes_%/an": tab["brut_pct_an"].sum(),
                "emprunt_moteur_%/an": 100 * j["emprunt"].sum() / ans, "emprunt_lignes_%/an": tab["emprunt_pct_an"].sum(),
                "cout_moteur_%/an": 100 * j["cout_trading"].sum() / ans,
                "cout_lignes_%/an": tab["cout_transaction_pct_an"].sum(), "publications_edgar": int(len(z))}
    return E.ajouter_livre(tab), pa, controle


def rendement_cumule(r: pd.Series) -> float:
    return float((1 + r).prod() - 1)


def episodes(jours: dict[str, pd.DataFrame], F: pd.DataFrame, expos: dict[str, dict]) -> pd.DataFrame:
    """Épisodes datés : rendement net de F04, référence, S&P, et rendement prévu par les expositions de la période."""
    out = []
    for nom, periode, debut, fin in EPISODES:
        if periode not in jours:
            continue
        j = jours[periode]
        s = j.loc[debut:fin]
        if s.empty:
            continue
        b = expos[periode]
        f = F.reindex(s.index).fillna(0.0)
        prevu = float(sum(b[c] * f[c].sum() for c in F.columns))
        out.append({"episode": nom, "periode_simulee": periode, "premiere_seance": s.index[0].date(),
                    "derniere_seance": s.index[-1].date(), "seances": len(s),
                    "F04_net_%": 100 * rendement_cumule(s["r_net"]), "F04_avant_frais_%": 100 * rendement_cumule(s["r_brut"]),
                    "reference_%": 100 * rendement_cumule(s["bench"]), "SP500_%": 100 * rendement_cumule(s["spx"]),
                    "actif_net_%": 100 * (rendement_cumule(s["r_net"]) - rendement_cumule(s["bench"])),
                    "prevu_par_les_facteurs_%": 100 * prevu,
                    "pire_seance_F04_%": 100 * float(s["r_net"].min())})
    return pd.DataFrame(out)


def pires(j: pd.DataFrame, periode: str, n: int = 5) -> pd.DataFrame:
    """Pires mois et pires séances (rendement net), avec le S&P et la référence du même mois ou du même jour."""
    m = j[["r_net", "bench", "spx"]].groupby(j.index.to_period("M")).apply(lambda d: (1 + d).prod() - 1)
    pm = m.nsmallest(n, "r_net").reset_index(names="quand").assign(type="mois")
    pj = j[["r_net", "bench", "spx"]].nsmallest(n, "r_net").reset_index(names="quand").assign(type="séance")
    pj["quand"] = pj["quand"].dt.date
    out = pd.concat([pm, pj], ignore_index=True)
    out["quand"] = out["quand"].astype(str)
    for c in ("r_net", "bench", "spx"):
        out[c] = 100 * out[c]
    return out.rename(columns={"r_net": "F04_net_%", "bench": "reference_%", "spx": "SP500_%"}).assign(periode=periode)


def baisse_max(j: pd.DataFrame) -> dict:
    """Pire baisse de la VL nette : sommet, creux, retour au sommet (ou non)."""
    vl = (1 + j["r_net"]).cumprod()
    dd = vl / vl.cummax() - 1
    creux = dd.idxmin()
    sommet = vl.loc[:creux].idxmax()
    apres = vl.loc[creux:]
    retour = apres[apres >= vl.loc[sommet]]
    return {"baisse_max_%": 100 * float(dd.min()), "sommet": sommet.date(), "creux": creux.date(),
            "retour": retour.index[0].date() if len(retour) else "pas encore"}


def chocs_facteurs(F: pd.DataFrame, expos: dict[str, float], seances: int = CHOC_SEANCES) -> pd.DataFrame:
    """Choc de facteur simple : pire et meilleur cumul de chaque facteur sur 21 séances (2017-2026), x l'exposition.

    L'exposition est celle de la période décrite (expositions constantes aux 14 facteurs) ; l'effet est un ordre de
    grandeur, un facteur à la fois, sans les secteurs ni le reste du livre.
    """
    cum = F.rolling(seances).sum()
    out = []
    for c in F.columns:
        for sens, quand in (("pire", cum[c].idxmin()), ("meilleur", cum[c].idxmax())):
            choc = float(cum.loc[quand, c])
            out.append({"facteur": c, "choc": sens, "fin_des_21_seances": quand.date(),
                        "choc_facteur_%": 100 * choc, "exposition_periode": expos[c],
                        "effet_sur_F04_%": 100 * expos[c] * choc})
    return pd.DataFrame(out).sort_values("effet_sur_F04_%", ignore_index=True)


# --- 4. Capacité ---------------------------------------------------------------------------------------------------------

def quantiles(x: np.ndarray, prefixe: str) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {f"{prefixe}_mediane": np.nan, f"{prefixe}_p90": np.nan, f"{prefixe}_max": np.nan}
    return {f"{prefixe}_mediane": float(np.median(x)), f"{prefixe}_p90": float(np.percentile(x, 90)),
            f"{prefixe}_max": float(x.max())}


def mesures_ordres(ordres: list, rebal: pd.DataFrame) -> pd.DataFrame:
    """Un ordre par ligne : date, montant, taille en jours de volume (montant / ADV connu du moteur)."""
    if len(ordres) != len(rebal):
        raise ValueError("relevé des ordres et rééquilibrages ne s'alignent pas")
    out = []
    for (iz, mt, adv), (_, rb) in zip(ordres, rebal.iterrows()):
        if len(iz):
            with np.errstate(divide="ignore", invalid="ignore"):
                out.append(pd.DataFrame({"date": rb["date"], "motif": rb["motif"], "j": iz, "montant": mt,
                                         "jours_adv": np.where(adv > 0, mt / adv, np.inf)}))
    return pd.concat(out, ignore_index=True)


def resume_capacite(capital: float, res: dict, obj, journal: Journal, ordres: list) -> dict:
    """IR, frais, lignes au plafond de 0,25 jour, titres retirés par le filtre, tailles en jours de volume."""
    j = res["jour"]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    fo = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("jours_adv")} for d in journal.formations])
    n = fo["n_long"] + fo["n_short"]
    part_plafond = (fo["au_plafond_long"] + fo["au_plafond_short"]) / n
    retire_l = 1 - fo["eligibles_long"] / fo["univers_long"]
    retire_s = 1 - fo["eligibles_short"] / fo["univers_short"]
    od = mesures_ordres(ordres, res["rebal"])
    fini = od[np.isfinite(od["jours_adv"])]
    premier, dernier = journal.formations[0], journal.formations[-1]
    out = {"capital_depart_Md$": capital / 1e9, "IR_net": s_net["ir"], "IR_avant_frais": s_brut["ir"],
           "IR_cash_net": s_net["sharpe"], "VL_finale_Md$": float(j["nav"].iloc[-1]) / 1e9,
           "multiple_VL": float(j["nav"].iloc[-1]) / capital, "CAGR_net_%": 100 * s_net["tcac"],
           "trading_%VL_an": 100 * j["cout_trading"].sum() / ans, "emprunt_%VL_an": 100 * j["emprunt"].sum() / ans,
           "rotation_9.3_%/an": F4.mesurer(res, obj)["rotation_9.3_%/an"],
           "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"],
           "lignes_au_plafond_%_moyenne": 100 * float(part_plafond.mean()),
           "lignes_au_plafond_%_premiere": 100 * float(part_plafond.iloc[0]),
           "lignes_au_plafond_%_derniere": 100 * float(part_plafond.iloc[-1]),
           "titres_retires_par_le_filtre_long_%": 100 * float(retire_l.mean()),
           "titres_retires_par_le_filtre_short_%": 100 * float(retire_s.mean()),
           "titres_retires_long_%_derniere": 100 * float(retire_l.iloc[-1]),
           "titres_retires_short_%_derniere": 100 * float(retire_s.iloc[-1]),
           "eligibles_long_derniere": int(fo["eligibles_long"].iloc[-1]),
           "eligibles_short_derniere": int(fo["eligibles_short"].iloc[-1]),
           "ordres": int(len(od)), "ordres_sans_adv": int((~np.isfinite(od["jours_adv"])).sum()),
           **quantiles(fini["jours_adv"], "ordre_jours_adv"),
           "ordres_plus_de_10%_adv_part_du_montant_%": 100 * float(fini.loc[fini["jours_adv"] > 0.10, "montant"].sum()
                                                                     / fini["montant"].sum()),
           "ordres_plus_de_20%_adv_part_du_montant_%": 100 * float(fini.loc[fini["jours_adv"] > 0.20, "montant"].sum()
                                                                     / fini["montant"].sum()),
           "lignes_max": int(j["n"].max())}
    for nom, d in (("depart", premier), ("fin", dernier)):
        out[f"VL_formation_{nom}_Md$"] = d["nav"] / 1e9
        out[f"date_formation_{nom}"] = str(pd.Timestamp(d["date"]).date())
        out.update(quantiles(d["jours_adv_long"], f"position_jours_adv_long_{nom}"))
        out.update(quantiles(d["jours_adv_short"], f"position_jours_adv_short_{nom}"))
    return out


def tailles_par_formation(journal: Journal) -> pd.DataFrame:
    """Taille des positions en jours de volume à chaque formation, longs et shorts : médiane, p90, maximum."""
    out = []
    for d in journal.formations:
        out.append({"date": pd.Timestamp(d["date"]).date(), "VL_Md$": d["nav"] / 1e9,
                    **quantiles(d["jours_adv_long"], "long"), **quantiles(d["jours_adv_short"], "short"),
                    "au_plafond_long": d["au_plafond_long"], "au_plafond_short": d["au_plafond_short"],
                    "eligibles_long": d["eligibles_long"], "univers_long": d["univers_long"],
                    "eligibles_short": d["eligibles_short"], "univers_short": d["univers_short"]})
    return pd.DataFrame(out)


# --- 5 et 6. Coûts, bootstrap --------------------------------------------------------------------------------------------

def couts_hypothese(impact: float, ecarts: float) -> C.ParamsCouts:
    base = C.ParamsCouts()
    return replace(base, coef_impact=impact, demi_spread={k: v * ecarts for k, v in base.demi_spread.items()})


def mesure_couts(nom: str, res: dict) -> dict:
    j = res["jour"]
    ans = len(j) / 252
    s, sb = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    return {"hypothese": nom, "IR_net": s["ir"], "IR_avant_frais": sb["ir"], "IR_cash_net": s["sharpe"],
            "VL_finale_Md$": float(j["nav"].iloc[-1]) / 1e9, "trading_%VL_an": 100 * j["cout_trading"].sum() / ans,
            "emprunt_%VL_an": 100 * j["emprunt"].sum() / ans}


# --- 7. Positions pour l'Upload History d'Arcana ----------------------------------------------------------------------------

def positions_dates(res: dict, prep: dict, livres: dict, quand: list) -> pd.DataFrame:
    """Livre tenu à la clôture de chaque date de `quand`, au format Arcana (Date, Ticker, Name, Weight, Market Value)."""
    from . import donnees as D
    dates, permnos = prep["dates"], prep["permnos"]
    panel = D.panel()[["permno", "eom", "ticker", "company_name"]]
    morceaux = []
    for d in quand:
        t = int(np.searchsorted(dates, d))
        if t not in livres:
            continue
        w = livres[t]
        j = np.flatnonzero(w)
        mois = (d - pd.offsets.MonthEnd(1)).normalize()
        noms = panel[(panel["eom"] <= mois) & panel["permno"].isin(permnos[j])].dropna(subset=["ticker", "company_name"])
        noms = noms.sort_values("eom").groupby("permno").tail(1).set_index("permno")
        p = pd.DataFrame({"permno": permnos[j], "poids": w[j]})
        p["ticker"] = p["permno"].map(noms["ticker"]).fillna(p["permno"].astype(str))
        p["nom"] = p["permno"].map(noms["company_name"]).fillna("")
        nav = float(res["jour"].loc[d, "nav"])
        morceaux.append(pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "Ticker": p["ticker"], "Name": p["nom"],
                                      "Weight": p["poids"].round(8), "Market Value (USD)": (p["poids"] * nav).round(0)}))
    return pd.concat(morceaux, ignore_index=True)


def ecrire_positions(pos: pd.DataFrame, dossier, prefixe: str) -> list[str]:
    """Un seul fichier s'il pèse moins de 1 Mo, sinon un par année ; renvoie les noms écrits."""
    for vieux in dossier.glob(f"{prefixe}*.csv"):
        vieux.unlink()
    tout = dossier / f"{prefixe}.csv"
    pos.to_csv(tout, index=False)
    if tout.stat().st_size <= TAILLE_MAX_CSV:
        return [tout.name]
    tout.unlink()
    noms = []
    for annee, g in pos.groupby(pos["Date"].str[:4]):
        f = dossier / f"{prefixe}_{annee}.csv"
        g.to_csv(f, index=False)
        noms.append(f.name)
    return noms


# --- Figures --------------------------------------------------------------------------------------------------------------

def figure_decomposition(dec: pd.DataFrame, chemin, libelle: str = F04.libelle) -> None:
    """Part des facteurs et part propre, année par année (bêta et styles), avec les frais."""
    d = dec[(dec["facteurs"] == "beta_styles") & dec["bloc"].str.fullmatch(r"\d{4}")]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(x - 0.2, d["part_facteurs_%/an"], width=0.38, color=RP.GRIS, label="Arcana-US factors (beta + 13 styles)")
    ax.bar(x + 0.2, d["part_propre_%/an"], width=0.38, color=RP.BLEU, label="Stock-specific (intercept)")
    ax.plot(x, d["rendement_%/an"], color=RP.ENCRE2, marker="o", lw=1.2, label="Return before costs, above cash")
    ax.axhline(0, color=RP.GRIS, lw=0.8)
    avant = int((d["bloc"].astype(int) < 2021).sum())
    if 0 < avant < len(d):
        ax.axvline(avant - 0.5, color=RP.ENCRE2, lw=0.8, ls="--")
    ax.set_xticks(x, [b + (" (Jan-Aug)" if b == "2026" else "") for b in d["bloc"]])
    ax.set_ylabel("% per year (daily mean x 252)")
    ax.set_title(f"{libelle}: factor vs stock-specific return by year (left of dashed line: 2017-2020)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_capacite(cap: pd.DataFrame, chemin) -> None:
    """IR net et frais selon le capital de départ ; part des lignes au plafond ; un capital refusé est signalé."""
    from matplotlib.ticker import NullFormatter
    ok = cap.dropna(subset=["IR_net"])
    refuses = cap.loc[cap["IR_net"].isna(), "capital_depart_Md$"]
    tous = list(cap["capital_depart_Md$"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    x = ok["capital_depart_Md$"]
    ax[0].plot(x, ok["IR_net"], color=RP.BLEU, marker="o", label="IR net")
    ax[0].plot(x, ok["IR_avant_frais"], color=RP.AQUA, marker="o", label="IR before costs")
    ax[0].axhline(0, color=RP.GRIS, lw=0.8)
    for v in refuses:
        ax[0].axvline(v, color=RP.ORANGE, lw=0.8, ls="--")
        ax[0].annotate("refused by the\nneutrality check", (v, 0), xytext=(-4, 8), textcoords="offset points",
                       ha="right", fontsize=7, color=RP.ORANGE)
    ax[0].set_title("Information ratio vs T-bill + 4%, 2021-2026")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].plot(x, ok["trading_%VL_an"], color=RP.ORANGE, marker="o", label="Trading cost, % NAV/yr")
    ax[1].plot(x, ok["titres_retires_par_le_filtre_long_%"] / 10, color=RP.VIOLET, marker="o",
               label="Long candidates removed by the ADV filter, % / 10")
    ax[1].set_title("Costs and capacity constraint")
    ax[1].legend(fontsize=8, loc="upper left")
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(tous, [f"{v:g}" for v in tous])
        a.xaxis.set_minor_formatter(NullFormatter())
        a.set_xlabel("Starting capital, US$ bn")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figure_tailles(journal: Journal, chemin, libelle: str = F04.libelle) -> None:
    """Taille des positions en jours de volume, première et dernière formation côte à côte, longs et shorts."""
    d0, d1 = journal.formations[0], journal.formations[-1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    bins = np.linspace(0, 0.26, 27)
    for a, d in zip(ax, (d0, d1)):
        a.hist(np.clip(d["jours_adv_long"], 0, 0.26), bins=bins, color=RP.BLEU, alpha=0.75, label="Long")
        a.hist(np.clip(d["jours_adv_short"], 0, 0.26), bins=bins, color=RP.ORANGE, alpha=0.6, label="Short")
        a.axvline(0.25, color=RP.ENCRE2, lw=0.8, ls="--")
        a.set_title(f"{pd.Timestamp(d['date']):%Y-%m-%d}, NAV US${d['nav'] / 1e9:.2f} bn")
        a.set_xlabel("Position size, days of average daily volume")
    ax[0].set_ylabel("Number of positions")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{libelle.split(' (')[0]} position size in days of ADV, first and last formation (dashed: 0.25-day cap)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def figures_9_4(res: dict, prep: dict, lignes: list, journal: Journal, dossier) -> list[str]:
    """Les huit pièces de la section 9.4 pour F04 (rapport.figures), à partir du livre tenu chaque séance.

    Poids moyen : livre tenu en début de séance, moyenné sur les séances ; contribution : w x VL de la veille x r,
    comme backtest.simuler ; livre short et tailles en jours de volume : cibles des formations.
    """
    j = res["jour"]
    nJ = len(prep["permnos"])
    nav_veille = j["nav"].shift(1).fillna(C.MANDAT.capital_initial).to_numpy()
    somme_w, contrib = np.zeros(nJ), np.zeros(nJ)
    for k, (t, idx, w, r) in enumerate(lignes):
        somme_w[idx] += w
        contrib[idx] += w * nav_veille[k] * r
    r_fig = {"jour": j, "poids_moyen": somme_w / len(lignes), "contrib": contrib,
             "formations": [{c: d[c] for c in ("me_short", "adv_short", "jours_adv_long", "jours_adv_short")}
                            for d in journal.formations]}
    return RP.figures(r_fig, prep, dossier)


# --- Tout ----------------------------------------------------------------------------------------------------------------

def etiqueter(t: pd.DataFrame, modele: Modele) -> pd.DataFrame:
    """Colonnes et libellés « F04 » renommés au nom du modèle décrit ; rien ne change pour F04."""
    if modele is F04:
        return t
    nom = modele.cle.replace("-", "")
    t = t.rename(columns=lambda c: c.replace("F04", nom) if isinstance(c, str) else c)
    for c in t.columns:
        if t[c].dtype == object or pd.api.types.is_string_dtype(t[c]):
            t[c] = t[c].map(lambda v: v.replace("F04", nom) if isinstance(v, str) else v)
    return t


def refaire_decomposition(modele: Modele = F04) -> pd.DataFrame:
    """Décomposition Arcana et figures de capacité, refaites depuis le cache et capacite.csv (aucune simulation)."""
    jours = {p: pd.read_csv(modele.cache / f"serie_quotidienne_{p}.csv", parse_dates=["date"], index_col="date")
             for p in ("v1718", "v1920", "test")}
    F, ind = facteurs_arcana()
    dec = decomposer(jours, F, ind)
    ecrire_csv(dec, modele.sortie / "decomposition_arcana.csv")
    figure_decomposition(dec, modele.sortie / "decomposition_arcana.png", modele.libelle)
    figure_capacite(pd.read_csv(modele.sortie / "capacite.csv"), modele.sortie / "capacite.png")
    return dec


def lancer(periode_test: str = "test", essai: bool = False, modele: Modele = F04) -> dict:
    """Tout le dossier d'un modèle. `periode_test` = période décrite (le test, ou v1920 pour une répétition dans
    <cache du modèle>/essai/). Les simulations lisent les contextes du modèle, les analyses ceux de F04."""
    sortie = modele.cache / "essai" if essai else modele.sortie
    cache = modele.cache / "essai" if essai else modele.cache
    sortie.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    horodatage = {"debut": datetime.now().isoformat(timespec="seconds"), "periode_decrite": periode_test,
                  "lecture": modele.lecture if periode_test == "test" else "aucune (répétition hors test)"}
    if modele is not F04:
        horodatage["modele"] = modele.nom
    if not essai:
        ecrire_json(sortie / "test_horodatage.json", horodatage)
    pp, opts = parametres()
    controles = {"parametres_271_egaux_a_F03": asdict(pp) == asdict(F4.params()), "parametres": str(PARAMETRES)}
    if modele is not F04:
        controles["modele"] = modele.nom
    F, ind = facteurs_arcana()

    # 1. simulation décrite, avec tous les relevés
    trace(f"simulation de {periode_test} ({modele.nom})")
    prep = preparer_modele(periode_test, modele)
    sim = preparer_simulation(periode_test, prep, modele)
    lignes, releve, journal = [], [], Journal()
    with ordres_releves() as ordres_cap, E.couts_par_ligne() as (ordres, emprunts):
        res, obj = simuler(periode_test, sim, lignes=lignes, releve=releve, journal=journal, modele=modele)
    controles["reprise"] = {periode_test: reprise(periode_test, res, modele)}
    if isinstance(obj, PL.EtalePlafond):
        controles["plafond_secteur"] = PL.controler_livres(res, sim, lignes, obj)
        expo_sect = PL.expositions_secteurs(res, sim, lignes, obj)
        ecrire_csv(expo_sect, sortie / "expositions_secteurs.csv", date_format="%Y-%m-%d", float_format="%.8f")
        (sortie / "figures").mkdir(parents=True, exist_ok=True)
        PL.figure_secteurs(expo_sect, sortie / "figures" / "fig9_expositions_secteurs.png",
                           "test period, Jan 2021 to Aug 2026" if periode_test == "test" else periode_test)
    j = res["jour"]
    trace(f"IR net {RP.stats_serie(j['r_net'], j)['ir']:.4f}")
    res_prudent, _ = simuler(periode_test, sim, emprunt=C.EMPRUNT_PRUDENT, modele=modele)
    tab = F4.tableau_9_1(res, releve, res_prudent, prep)
    ecrire_csv(tab, sortie / "tableau_9_1.csv")
    (sortie / "tableau_9_1.md").write_text(RP.en_markdown(tab), encoding="utf-8")
    j.to_csv(cache / f"serie_quotidienne_{periode_test}.csv", date_format="%Y-%m-%d", float_format="%.8g")
    if len(lignes) != len(j):
        raise ValueError("relevé du livre et séances simulées ne s'alignent pas")
    figures_9_4(res, prep, lignes, journal, sortie / "figures")
    an = F4.O.annuel(res)
    ecrire_csv(an, sortie / "annuel.csv")

    # séries des autres périodes (2017-2020) pour la décomposition et le stress
    jours = {periode_test: j}
    if periode_test == "test":
        for p in F4.VALIDATION:
            trace(f"simulation de {p}")
            pr = preparer_modele(p, modele)
            rp, _ = simuler(p, preparer_simulation(p, pr, modele), modele=modele)
            controles["reprise"][p] = reprise(p, rp, modele)
            jours[p] = rp["jour"]
            rp["jour"].to_csv(cache / f"serie_quotidienne_{p}.csv", date_format="%Y-%m-%d", float_format="%.8g")
            del pr
        val = pd.concat([jours["v1718"], jours["v1920"]]).sort_index()
        s_val = RP.stats_serie(val["r_net"], val)
        an_val = pd.concat([F4.O.annuel({"jour": jours[p]}) for p in F4.VALIDATION], ignore_index=True)
        ecrire_csv(an_val, sortie / "annuel_2017_2020.csv")
    else:
        val, s_val = None, None

    # 2. décomposition Arcana
    trace("décomposition Arcana")
    dec = decomposer(jours, F, ind)
    ecrire_csv(dec, sortie / "decomposition_arcana.csv")
    figure_decomposition(dec, sortie / "decomposition_arcana.png", modele.libelle)

    # 3. revue Arcana
    trace("sélection contre dimensionnement, réussite")
    at = attribution(res, prep, lignes)
    ecrire_csv(at["resume"], sortie / "attribution_resume.csv")
    ecrire_csv(at["att"]["reussite"], sortie / "reussite.csv")
    ecrire_csv(at["selection_annuelle"], sortie / "selection_dimensionnement_annuel.csv")
    at["att"]["decomposition"].to_csv(cache / "attribution_decomposition.csv", date_format="%Y-%m-%d",
                                      float_format="%.8g")
    at["att"]["selection"].to_csv(cache / "attribution_selection.csv", date_format="%Y-%m-%d", float_format="%.8g")
    s_att = at["att"]["decomposition"]
    controles["attribution_somme"] = float(np.abs(
        s_att[["marche", *AT.STYLES, "propre"]].sum(axis=1) - s_att["total_avant_couts"]).max())
    sel = at["att"]["selection"]
    controles["selection_somme"] = float(np.abs(sel.sum(axis=1) - s_att["total_avant_couts"].reindex(sel.index)).max())

    trace("décroissance de l'alpha")
    pos_f = positions_formation(prep, obj)
    dc = E.decroissance({"positions": pos_f}, prep)
    ecrire_csv(dc, sortie / "decroissance_alpha.csv")

    trace("fenêtres de résultats")
    pos_t = positions_tranches(prep, obj, res)
    fen, fen_an, ctl_fen = fenetres(res, prep, lignes, ordres, emprunts, pos_t)
    ecrire_csv(fen, sortie / "fenetres_resultats.csv")
    ecrire_csv(fen_an, sortie / "fenetres_resultats_par_annee.csv")
    controles["fenetres"] = ctl_fen

    trace("stress")
    expos = {p: expositions_periode(jj, F) for p, jj in jours.items()}
    ep = episodes(jours, F, expos)
    ecrire_csv(etiqueter(ep, modele), sortie / "stress_episodes.csv")
    pr_ = [pires(j, periode_test)]
    if val is not None:
        pr_.append(pires(val, "2017-2020"))
    ecrire_csv(etiqueter(pd.concat(pr_, ignore_index=True), modele), sortie / "stress_pires_mois_seances.csv")
    ch = chocs_facteurs(F, expos[periode_test])
    ecrire_csv(etiqueter(ch, modele), sortie / "stress_chocs_facteurs.csv")
    bm = {periode_test: baisse_max(j)}
    if val is not None:
        bm["2017-2020"] = baisse_max(val)

    # 4. capacité (la ligne à 1 Md$ doit redonner la simulation décrite)
    trace("capacité")
    cap, journaux = [], {}
    for capital in CAPITAUX:
        jn = Journal()
        try:
            with ordres_releves() as od:
                rc, oc = simuler(periode_test, sim, capital=capital, journal=jn, modele=modele)
            cap.append(resume_capacite(capital, rc, oc, jn, od))
            journaux[capital] = jn
            if capital == C.MANDAT.capital_initial:
                controles["capacite_1Md_egale_simulation"] = bool(
                    np.allclose(rc["jour"]["nav"].to_numpy(), j["nav"].to_numpy(), rtol=1e-12, atol=0))
        except K.Violation as e:
            cap.append({"capital_depart_Md$": capital / 1e9, "note": f"refusé par les contrôles : {e}"})
        trace(f"capital {capital / 1e9:g} Md$ : {cap[-1].get('IR_net', cap[-1].get('note'))}")
    cap = pd.DataFrame(cap)
    ecrire_csv(cap, sortie / "capacite.csv")
    figure_capacite(cap, sortie / "capacite.png")
    ecrire_csv(tailles_par_formation(journal), sortie / "taille_positions_jours_adv.csv")
    figure_tailles(journal, sortie / "taille_positions_jours_adv.png", modele.libelle)
    od1 = mesures_ordres(ordres_cap, res["rebal"])
    od1 = od1[np.isfinite(od1["jours_adv"])]
    od1.groupby(od1["date"].dt.year)["jours_adv"].describe(percentiles=[0.5, 0.9, 0.99]).reset_index(names="annee") \
       .pipe(lambda t: ecrire_csv(t, sortie / "ordres_jours_adv_par_annee.csv"))

    # 5. coûts
    trace("sensibilité aux coûts")
    sens = []
    for nom, (impact, ecarts, prudent) in SENSIBILITE.items():
        rs, _ = simuler(periode_test, sim, pc=couts_hypothese(impact, ecarts),
                        emprunt=C.EMPRUNT_PRUDENT if prudent else None, modele=modele)
        sens.append(mesure_couts(nom, rs))
    sens = pd.DataFrame(sens)
    ecrire_csv(etiqueter(sens, modele), sortie / "sensibilite_couts.csv")

    # 6. bootstrap
    trace("bootstrap")
    boot = {periode_test: F4.bootstrap_ir(j)}
    if val is not None:
        boot["2017-2020"] = F4.bootstrap_ir(val)
    ecrire_json(sortie / "bootstrap_ir.json", boot)

    # 7. positions Arcana
    trace("positions Arcana")
    livres = F4.livres_quotidiens(lignes, len(prep["permnos"]))
    pos = F4.positions_arcana(res, prep, livres)
    noms_pos = ecrire_positions(pos, sortie, "positions_arcana_dollars")
    pos[pos["Date"] == pos["Date"].max()].to_csv(sortie / "positions_arcana_derniere.csv", index=False)
    rb = res["rebal"]
    ex = list(pd.DatetimeIndex(rb.loc[rb["motif"] == "programme", "date"]))
    positions_dates(res, prep, livres, ex).to_csv(cache / "positions_arcana_dollars_toutes_tranches.csv", index=False)

    # résumé chiffré pour docs/jury-analyses.md (F04) ou docs/jury-f172-contre-f04.md (f-172)
    s_net = RP.stats_serie(j["r_net"], j)
    resume = {"periode": periode_test, "IR_net": s_net["ir"], "VL_finale_Md$": s_net["fin"],
              "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"], "baisse_max": bm,
              "IR_net_2017_2020": s_val["ir"] if s_val else None,
              "bootstrap": boot, "positions": {"fichiers": noms_pos, "dates": int(pos["Date"].nunique()),
                                               "lignes": int(len(pos))}}
    if modele is not F04:
        resume["modele"] = modele.nom
    ecrire_json(sortie / "resume.json", resume)
    ecrire_json(sortie / "controles.json", controles)
    if not essai:
        horodatage["fin"] = datetime.now().isoformat(timespec="seconds")
        ecrire_json(sortie / "test_horodatage.json", horodatage)
    trace("fini")
    return {"resume": resume, "controles": controles}


# --- Côte à côte : F04 et f-172, depuis les deux dossiers écrits ----------------------------------------------------------

def fr(x, d: int = 2, signe: bool = False, suffixe: str = "") -> str:
    """Nombre à la française : virgule décimale, espace des milliers, signe forcé au besoin ; vide si absent."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(x):
        return ""
    x = round(x, d) + 0.0                    # pas de « -0,00 »
    t = f"{x:+,.{d}f}" if signe else f"{x:,.{d}f}"
    return t.replace(",", " ").replace(".", ",") + suffixe


def tableau_md(lignes: list[list[str]], entete: list[str], aligne: str | None = None) -> str:
    """Tableau markdown ; première colonne à gauche, les autres à droite sauf mention."""
    aligne = aligne or "l" + "r" * (len(entete) - 1)
    sep = ["---" if a == "l" else "---:" for a in aligne]
    out = ["| " + " | ".join(entete) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(l) + " |" for l in lignes]
    return "\n".join(out)


def lire_dossier(dossier: Path) -> dict:
    """Sorties d'un dossier jury, lues pour la comparaison."""
    lire = lambda n: pd.read_csv(dossier / n)
    d = {n[:-4]: lire(n) for n in ("tableau_9_1.csv", "annuel.csv", "annuel_2017_2020.csv", "decomposition_arcana.csv",
                                   "attribution_resume.csv", "reussite.csv", "decroissance_alpha.csv",
                                   "fenetres_resultats.csv", "stress_episodes.csv", "stress_pires_mois_seances.csv",
                                   "stress_chocs_facteurs.csv", "capacite.csv", "sensibilite_couts.csv",
                                   "selection_dimensionnement_annuel.csv")}
    d["resume"] = json.loads((dossier / "resume.json").read_text(encoding="utf-8"))
    d["controles"] = json.loads((dossier / "controles.json").read_text(encoding="utf-8"))
    pos = [f for f in sorted(dossier.glob("positions_arcana_dollars*.csv"))]
    d["positions"] = pd.concat([pd.read_csv(f) for f in pos], ignore_index=True)
    d["fichiers_positions"] = [f.name for f in pos]
    return d


def premiere_colonne(t: pd.DataFrame, motif: str) -> pd.Series:
    return t[[c for c in t.columns if motif in c][0]]


def nombres(texte: str) -> list[float]:
    """Nombres d'une cellule du tableau 9.1 (point décimal, virgule des milliers)."""
    import re
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(texte))]


def cote_a_cote(a: dict, b: dict, na: str = "F04", nb: str = "f-172") -> dict[str, str]:
    """Un tableau markdown par analyse, F04 et f-172 côte à côte (mêmes définitions que les deux dossiers)."""
    out = {}
    t9a, t9b = (x["tableau_9_1"].set_index("Metric") for x in (a, b))
    net, avant = "Strategy (net of costs)", "Strategy (before costs)"
    cell = lambda t, m, c=net: t.loc[m, c]
    num = lambda t, m, c=net, k=0: nombres(cell(t, m, c))[k]
    L = []
    for lib, m, c, k, d, suf in [
            ("Valeur finale du milliard", "Ending value of the endowment", net, 0, 3, " Md$"),
            ("Rendement annualisé (TCAC)", "Annualised return (CAGR, ties to ending value)", net, 0, 2, " %"),
            ("Volatilité", "Annualised volatility", net, 0, 2, " %"),
            ("IR net contre T-bill + 4 %", "Information ratio vs T-bill + 4%", net, 0, 2, ""),
            ("IR avant frais", "Information ratio vs T-bill + 4%", avant, 0, 2, ""),
            ("Sharpe net", "Sharpe ratio", net, 0, 2, ""),
            ("Bêta mensuel", "Beta vs S&P 500 - monthly", net, 0, 2, ""),
            ("Bêta quotidien", "Beta vs S&P 500 - daily", net, 0, 2, ""),
            ("Alpha contre le S&P, % par an", "Annualised alpha vs S&P 500", net, 0, 2, ""),
            ("Pire baisse", "Maximum drawdown", net, 0, 1, " %"),
            ("Pire mois", "Maximum one-month loss", net, 0, 1, " %"),
            ("Pire séance", "Maximum one-day loss", net, 0, 2, " %"),
            ("Lignes en moyenne", "Positions held", net, 0, 0, ""),
            ("Brut moyen", "Gross exposure", net, 0, 0, " %"),
            ("Net moyen", "Net exposure", net, 0, 1, " %"),
            ("Rotation par cycle", "One-way turnover", net, 0, 1, " %"),
            ("Rotation par an", "One-way turnover", net, 1, 0, " %"),
            ("Rotation par an, garde-fous compris", "One-way turnover", net, 3, 0, " %"),
            ("Durée de détention mesurée", "Average holding period", net, 0, 0, " séances"),
            ("Capitalisation médiane des shorts", "Short book median market cap", net, 0, 0, " M$"),
            ("Frais de transaction, % VL par an", "Trading cost", net, 0, 2, ""),
            ("Emprunt, % VL par an", "Borrow cost", net, 0, 2, ""),
            ("IR net, emprunt prudent", "Information ratio, net, flat borrow (50 bp large / 5% other)", net, 0, 2, ""),
            ("Emprunt prudent, % VL par an", "Borrow cost, flat borrow assumption", net, 0, 2, "")]:
        L.append([lib, fr(num(t9a, m, c, k), d, suffixe=suf), fr(num(t9b, m, c, k), d, suffixe=suf)])
    out["9.1"] = tableau_md(L, ["Mesure, test 2021-2026", na, nb])

    an_a, an_b = a["annuel"].set_index("annee"), b["annuel"].set_index("annee")
    L = [[str(y) + (" (janvier-août)" if y == 2026 else ""), fr(an_a.loc[y, "rendement_net_%"], 1, suffixe=" %"),
          fr(an_b.loc[y, "rendement_net_%"], 1, suffixe=" %"), fr(an_a.loc[y, "reference_%"], 1, suffixe=" %"),
          fr(an_a.loc[y, "IR_net"], 2), fr(an_b.loc[y, "IR_net"], 2), fr(an_a.loc[y, "beta_mensuel"], 2),
          fr(an_b.loc[y, "beta_mensuel"], 2)] for y in an_a.index]
    va, vb = a["annuel_2017_2020"].set_index("annee"), b["annuel_2017_2020"].set_index("annee")
    L += [[str(y), fr(va.loc[y, "rendement_net_%"], 1, suffixe=" %"), fr(vb.loc[y, "rendement_net_%"], 1, suffixe=" %"),
           fr(va.loc[y, "reference_%"], 1, suffixe=" %"), fr(va.loc[y, "IR_net"], 2), fr(vb.loc[y, "IR_net"], 2),
           fr(va.loc[y, "beta_mensuel"], 2), fr(vb.loc[y, "beta_mensuel"], 2)] for y in va.index]
    L.append(["2017-2020, IR net", "", "", "", fr(a["resume"]["IR_net_2017_2020"], 2), fr(b["resume"]["IR_net_2017_2020"], 2),
              "", ""])
    out["annuel"] = tableau_md(sorted(L[:-1], key=lambda l: l[0]) + L[-1:],
                               ["Année", f"{na} net", f"{nb} net", "Référence", f"IR {na}", f"IR {nb}",
                                f"Bêta mois {na}", f"Bêta mois {nb}"])

    da, db = (x["decomposition_arcana"] for x in (a, b))
    sel = lambda d, spec: d[d["facteurs"] == spec].set_index("bloc")
    a14, b14, a74, b74 = sel(da, "beta_styles"), sel(db, "beta_styles"), sel(da, "beta_styles_secteurs"), \
        sel(db, "beta_styles_secteurs")
    lib_bloc = lambda x: x + (" (8 mois)" if x == "2026" else "")
    L = [[lib_bloc(k), fr(a14.loc[k, "rendement_%/an"], 1, suffixe=" %"), fr(b14.loc[k, "rendement_%/an"], 1, suffixe=" %"),
          fr(a14.loc[k, "part_facteurs_%/an"], 1, suffixe=" %"), fr(b14.loc[k, "part_facteurs_%/an"], 1, suffixe=" %"),
          f"{fr(a14.loc[k, 'part_propre_%/an'], 1, True, ' %')} ({fr(a14.loc[k, 't_part_propre'], 2)})",
          f"{fr(b14.loc[k, 'part_propre_%/an'], 1, True, ' %')} ({fr(b14.loc[k, 't_part_propre'], 2)})",
          fr(a14.loc[k, "R2"], 2), fr(b14.loc[k, "R2"], 2)] for k in a14.index]
    out["arcana_14"] = tableau_md(L, ["Bloc", f"Avant frais {na}", f"Avant frais {nb}", f"Facteurs {na}",
                                      f"Facteurs {nb}", f"Part propre {na} (t)", f"Part propre {nb} (t)", f"R² {na}",
                                      f"R² {nb}"])
    L = [[lib_bloc(k)] + [fr(x.loc[k, c], 2) for c in ("expo_quality", "expo_growth", "expo_earnings_yield",
                                                       "expo_excess_beta") for x in (a14, b14)] for k in a14.index]
    out["arcana_expositions"] = tableau_md(L, ["Bloc"] + [f"{f} {n}" for f in ("Quality", "Growth", "Earnings Yield",
                                                                                "Excess Beta") for n in (na, nb)])
    L = [[lib_bloc(k), f"{fr(a74.loc[k, 'part_propre_%/an'], 1, True, ' %')} ({fr(a74.loc[k, 't_part_propre'], 2)})",
          f"{fr(b74.loc[k, 'part_propre_%/an'], 1, True, ' %')} ({fr(b74.loc[k, 't_part_propre'], 2)})",
          fr(a74.loc[k, "R2"], 2), fr(b74.loc[k, "R2"], 2), fr(a74.loc[k, "contribution_secteurs_%/an"], 1, True, " %"),
          fr(b74.loc[k, "contribution_secteurs_%/an"], 1, True, " %"), fr(a74.loc[k, "frais_%/an"], 2, suffixe=" %"),
          fr(b74.loc[k, "frais_%/an"], 2, suffixe=" %")] for k in a74.index]
    out["arcana_74"] = tableau_md(L, ["Bloc", f"Part propre {na} (t)", f"Part propre {nb} (t)", f"R² {na}", f"R² {nb}",
                                      f"Secteurs {na}", f"Secteurs {nb}", f"Frais {na}", f"Frais {nb}"])
    L = [[k] + [fr(x.loc[k, f"contribution_{c}_%/an"], 1, True, " %") for c in ("quality", "growth", "earnings_yield")
                for x in (a14, b14)] for k in ("2017-2020", "2021-2026")]
    out["arcana_contributions"] = tableau_md(L, ["Bloc"] + [f"{f} {n}" for f in ("Quality", "Growth", "Earnings Yield")
                                                           for n in (na, nb)])

    ra, rb = (x["attribution_resume"].set_index("composante") for x in (a, b))
    noms = [("selection_long", "Choix des titres, longs"), ("selection_short", "Choix des titres, shorts"),
            ("dimensionnement_long", "Dimensionnement, longs"), ("dimensionnement_short", "Dimensionnement, shorts"),
            ("exposition_nette", "Exposition nette"), ("total_avant_couts", "Total avant frais"),
            ("propre", "Part propre sur les quatre styles du panel"), ("couts", "Frais")]
    L = [[lib, fr(ra.loc[k, "moyenne_%_an"], 1, True), fr(ra.loc[k, "t"], 1), fr(rb.loc[k, "moyenne_%_an"], 1, True),
          fr(rb.loc[k, "t"], 1)] for k, lib in noms]
    sa = ra.loc["selection_long", "moyenne_%_an"] + ra.loc["selection_short", "moyenne_%_an"]
    sb = rb.loc["selection_long", "moyenne_%_an"] + rb.loc["selection_short", "moyenne_%_an"]
    ga = ra.loc["dimensionnement_long", "moyenne_%_an"] + ra.loc["dimensionnement_short", "moyenne_%_an"]
    gb = rb.loc["dimensionnement_long", "moyenne_%_an"] + rb.loc["dimensionnement_short", "moyenne_%_an"]
    L.insert(4, ["Choix des titres, deux jambes", fr(sa, 1, True), "", fr(sb, 1, True), ""])
    L.insert(5, ["Dimensionnement, deux jambes", fr(ga, 1, True), "", fr(gb, 1, True), ""])
    out["selection"] = tableau_md(L, ["Composante, % VL par an", na, f"t {na}", nb, f"t {nb}"])
    sa_, sb_ = (x["selection_dimensionnement_annuel"].set_index("annee") for x in (a, b))
    L = [[str(y)] + [fr(x.loc[y, "selection_long"] + x.loc[y, "selection_short"], 1, True) for x in (sa_, sb_)]
         + [fr(x.loc[y, "dimensionnement_long"] + x.loc[y, "dimensionnement_short"], 1, True) for x in (sa_, sb_)]
         for y in sa_.index]
    out["selection_annuelle"] = tableau_md(L, ["Année", f"Choix {na}", f"Choix {nb}", f"Dimensionnement {na}",
                                               f"Dimensionnement {nb}"])

    ua, ub = (x["reussite"].set_index(["base", "jambe"]) for x in (a, b))
    L = []
    for k in [("ligne-mois", "long"), ("ligne-mois", "short"), ("ligne-mois", "livre"), ("sejour", "long"),
              ("sejour", "short"), ("sejour", "livre")]:
        L.append([f"{k[0].replace('sejour', 'séjour')}, {k[1].replace('long', 'longs').replace('short', 'shorts')}",
                  fr(ua.loc[k, "n"], 0), fr(ub.loc[k, "n"], 0),
                  fr(100 * ua.loc[k, "taux_reussite"], 1, suffixe=" %"), fr(100 * ub.loc[k, "taux_reussite"], 1, suffixe=" %"),
                  fr(ua.loc[k, "gain_sur_perte"], 2), fr(ub.loc[k, "gain_sur_perte"], 2),
                  fr(100 * ua.loc[k, "taux_reussite_contre_univers"], 1, suffixe=" %"),
                  fr(100 * ub.loc[k, "taux_reussite_contre_univers"], 1, suffixe=" %"),
                  fr(ua.loc[k, "gain_sur_perte_contre_univers"], 2), fr(ub.loc[k, "gain_sur_perte_contre_univers"], 2)])
    out["reussite"] = tableau_md(L, ["Base, jambe", f"Lignes {na}", f"Lignes {nb}", f"Réussite {na}", f"Réussite {nb}",
                                     f"Gain/perte {na}", f"Gain/perte {nb}", f"Contre l'univers {na}",
                                     f"Contre l'univers {nb}", f"Ratio contre l'univers {na}",
                                     f"Ratio contre l'univers {nb}"])
    out["sejours"] = (f"Séjour moyen : {fr(ua.loc[('sejour', 'livre'), 'seances_moyennes'], 0)} séances pour {na}, "
                      f"{fr(ub.loc[('sejour', 'livre'), 'seances_moyennes'], 0)} pour {nb}.")

    ca, cb = (x["decroissance_alpha"].set_index("seances") for x in (a, b))
    L = [[str(h), f"{fr(ca.loc[h, 'alpha_cumule_pct'], 2, True, ' %')} ({fr(ca.loc[h, 'alpha_cumule_t'], 1)})",
          f"{fr(cb.loc[h, 'alpha_cumule_pct'], 2, True, ' %')} ({fr(cb.loc[h, 'alpha_cumule_t'], 1)})",
          f"{fr(ca.loc[h, 'alpha_marginal_pct'], 2, True, ' %')} ({fr(ca.loc[h, 'alpha_marginal_t'], 1)})",
          f"{fr(cb.loc[h, 'alpha_marginal_pct'], 2, True, ' %')} ({fr(cb.loc[h, 'alpha_marginal_t'], 1)})"]
         for h in ca.index]
    out["decroissance"] = tableau_md(L, ["Séances après la formation", f"Alpha cumulé {na} (t)", f"Alpha cumulé {nb} (t)",
                                         f"Marginal {na} (t)", f"Marginal {nb} (t)"])
    out["formations"] = f"Formations : {int(ca['formations'].iloc[0])} pour {na}, {int(cb['formations'].iloc[0])} pour {nb}."

    fa, fb = (x["fenetres_resultats"].query("jambe == 'livre'").set_index("classe") for x in (a, b))
    noms = [("fenetre", "En fenêtre"), ("hors_fenetre", "Hors fenêtre"), ("sans_calendrier", "Sans calendrier")]
    L = [[lib, fr(100 * fa.loc[k, "part_de_l_exposition"], 1, suffixe=" %"),
          fr(100 * fb.loc[k, "part_de_l_exposition"], 1, suffixe=" %"), fr(fa.loc[k, "anormal_pct_an"], 2),
          fr(fb.loc[k, "anormal_pct_an"], 2), fr(100 * fa.loc[k, "part_de_l_anormal"], 1, suffixe=" %"),
          fr(100 * fb.loc[k, "part_de_l_anormal"], 1, suffixe=" %"), fr(fa.loc[k, "anormal_par_unite_expo_pct_an"], 2, suffixe=" %"),
          fr(fb.loc[k, "anormal_par_unite_expo_pct_an"], 2, suffixe=" %")] for k, lib in noms]
    out["fenetres"] = tableau_md(L, ["Livre", f"Exposition {na}", f"Exposition {nb}", f"Anormal %VL/an {na}",
                                     f"Anormal %VL/an {nb}", f"Part de l'anormal {na}", f"Part de l'anormal {nb}",
                                     f"Par unité d'exposition {na}", f"Par unité d'exposition {nb}"])

    ea, eb = a["stress_episodes"].set_index("episode"), b["stress_episodes"].set_index("episode")
    ca_, cb_ = premiere_colonne(ea, "_net_%"), premiere_colonne(eb, "_net_%")
    L = [[k.replace(" : ", ", ") + (" (validation)" if ea.loc[k, "periode_simulee"] != "test" else ""),
          fr(ca_.loc[k], 1, True, " %"), fr(cb_.loc[k], 1, True, " %"), fr(ea.loc[k, "SP500_%"], 1, True, " %"),
          fr(ea.loc[k, "reference_%"], 1, True, " %"), fr(ea.loc[k, "prevu_par_les_facteurs_%"], 1, True, " %"),
          fr(eb.loc[k, "prevu_par_les_facteurs_%"], 1, True, " %")] for k in ea.index]
    out["stress_episodes"] = tableau_md(L, ["Épisode", na, nb, "S&P 500", "Référence", f"Prévu par les facteurs {na}",
                                            f"Prévu par les facteurs {nb}"])
    pa, pb = a["stress_pires_mois_seances"], b["stress_pires_mois_seances"]
    lignes_p = []
    for typ in ("mois", "séance"):
        for x, n in ((pa, na), (pb, nb)):
            q = x[(x["type"] == typ) & (x["periode"] == "test")].head(3)
            col = premiere_colonne(q, "_net_%")
            lignes_p.append([f"Pires mois, {n}" if typ == "mois" else f"Pires séances, {n}",
                             " ; ".join(f"{d} {fr(v, 2 if typ == 'séance' else 1, suffixe=' %')} (S&P {fr(s, 1, suffixe=' %')})"
                                        for d, v, s in zip(q["quand"], col, q["SP500_%"]))])
    for n, x in ((na, a), (nb, b)):
        bm = x["resume"]["baisse_max"]["test"]
        lignes_p.append([f"Pire baisse, {n}", f"{fr(bm['baisse_max_%'], 1, suffixe=' %')} du {bm['sommet']} au "
                                              f"{bm['creux']}, regagnée : {bm['retour']}"])
    out["stress_pires"] = tableau_md(lignes_p, ["Test 2021-2026", "Détail"], "ll")
    ka, kb = a["stress_chocs_facteurs"], b["stress_chocs_facteurs"]
    eff_a, eff_b = premiere_colonne(ka, "effet_sur_"), premiere_colonne(kb, "effet_sur_")
    ka = ka.assign(effet=eff_a).set_index(["facteur", "choc"])
    kb = kb.assign(effet=eff_b).set_index(["facteur", "choc"])
    pires_ch = list(dict.fromkeys(list(ka.nsmallest(4, "effet").index) + list(kb.nsmallest(4, "effet").index)))
    L = [[f"{f} ({c}, fin {ka.loc[(f, c), 'fin_des_21_seances']})", fr(ka.loc[(f, c), "choc_facteur_%"], 1, True, " %"),
          fr(ka.loc[(f, c), "exposition_periode"], 2), fr(kb.loc[(f, c), "exposition_periode"], 2),
          fr(ka.loc[(f, c), "effet"], 1, True, " %"), fr(kb.loc[(f, c), "effet"], 1, True, " %")] for f, c in pires_ch]
    out["stress_chocs"] = tableau_md(L, ["Choc de 21 séances", "Cumul du facteur", f"Exposition {na}", f"Exposition {nb}",
                                         f"Effet {na}", f"Effet {nb}"])

    pa_, pb_ = a["capacite"].set_index("capital_depart_Md$"), b["capacite"].set_index("capital_depart_Md$")
    caps = list(pa_.index)
    lib_cap = lambda c: fr(c, 1 if c < 1 else 0) + " Md$"
    def rangee(lib, col, d, suf="", fois=1.0):
        r = [lib]
        for c in caps:
            for x in (pa_, pb_):
                v = x.loc[c, col] if c in x.index and col in x.columns else np.nan
                r.append(fr(v * fois, d, suffixe=suf) if np.isfinite(v) else "refusé")
        return r
    ent = ["Mesure"] + [f"{lib_cap(c)} {n}" for c in caps for n in (na, nb)]
    L = [rangee("IR net", "IR_net", 2), rangee("IR avant frais", "IR_avant_frais", 2),
         rangee("VL finale, Md$", "VL_finale_Md$", 2), rangee("Frais de transaction, % VL/an", "trading_%VL_an", 2),
         rangee("Rotation 9.3, %/an", "rotation_9.3_%/an", 0),
         rangee("Lignes au plafond, moyenne", "lignes_au_plafond_%_moyenne", 1, " %"),
         rangee("Lignes au plafond, première formation", "lignes_au_plafond_%_premiere", 1, " %"),
         rangee("Candidats longs retirés par le filtre", "titres_retires_par_le_filtre_long_%", 0, " %"),
         rangee("Candidats shorts retirés par le filtre", "titres_retires_par_le_filtre_short_%", 0, " %"),
         rangee("Ordres, médiane en % du volume", "ordre_jours_adv_mediane", 2, " %", 100.0),
         rangee("Ordres, 90e centile en % du volume", "ordre_jours_adv_p90", 1, " %", 100.0)]
    out["capacite"] = tableau_md(L, ent)
    notes = []
    for n, x in ((na, pa_), (nb, pb_)):
        if "note" in x.columns:
            for c, v in x["note"].dropna().items():
                notes.append(f"{n} à {lib_cap(c)} : {v}")
    out["capacite_refus"] = "\n".join(f"- {t}" for t in notes)

    sa2, sb2 = a["sensibilite_couts"], b["sensibilite_couts"]
    L = [[sa2.loc[i, "hypothese"].replace(" (F04)", " (base)").replace(" + ", ", "),
          fr(sa2.loc[i, "IR_net"], 2), fr(sb2.loc[i, "IR_net"], 2), fr(sa2.loc[i, "IR_avant_frais"], 2),
          fr(sb2.loc[i, "IR_avant_frais"], 2), fr(sa2.loc[i, "trading_%VL_an"], 2, suffixe=" %"),
          fr(sb2.loc[i, "trading_%VL_an"], 2, suffixe=" %"), fr(sa2.loc[i, "emprunt_%VL_an"], 2, suffixe=" %"),
          fr(sb2.loc[i, "emprunt_%VL_an"], 2, suffixe=" %"), fr(sa2.loc[i, "VL_finale_Md$"], 2), fr(sb2.loc[i, "VL_finale_Md$"], 2)]
         for i in sa2.index]
    out["couts"] = tableau_md(L, ["Hypothèse", f"IR net {na}", f"IR net {nb}", f"IR avant frais {na}",
                                  f"IR avant frais {nb}", f"Transaction {na}", f"Transaction {nb}", f"Emprunt {na}",
                                  f"Emprunt {nb}", f"VL finale {na}", f"VL finale {nb}"])

    L = []
    for per, lib in (("test", "Test 2021-2026"), ("2017-2020", "2017-2020")):
        for n, x in ((na, a), (nb, b)):
            bt = x["resume"]["bootstrap"][per]
            L.append([f"{lib}, {n}", fr(bt["IR"], 2), f"de {fr(bt['IR_p05'], 2)} à {fr(bt['IR_p95'], 2, True)}",
                      fr(100 * bt["part_tirages_negatifs"], 1, suffixe=" %")])
    out["bootstrap"] = tableau_md(L, ["Période, modèle", "IR", "Intervalle à 90 %", "Tirages négatifs"])

    L = []
    for n, x in ((na, a), (nb, b)):
        g = x["positions"].groupby("Date")["Weight"]
        taille = (fr(g.size().min(), 0) if g.size().min() == g.size().max()
                  else f"{fr(g.size().min(), 0)} à {fr(g.size().max(), 0)}")
        L.append([n, fr(g.ngroups, 0), fr(len(x["positions"]), 0), taille,
                  fr(100 * g.apply(lambda w: w.abs().sum()).mean(), 0, suffixe=" %"),
                  f"{fr(100 * g.sum().min(), 1, True, ' %')} à {fr(100 * g.sum().max(), 1, True, ' %')}",
                  fr(100 * g.apply(lambda w: w.abs().max()).max(), 2, suffixe=" %")])
    out["positions"] = tableau_md(L, ["Modèle", "Dates", "Lignes", "Titres par date", "Brut moyen", "Net",
                                      "Plus grosse ligne"])
    da_ = a["positions"].groupby("Date")["Ticker"].apply(set)
    db_ = b["positions"].groupby("Date")["Ticker"].apply(set)
    communs = [len(da_[d] & db_[d]) / len(da_[d]) for d in da_.index if d in db_.index]
    out["positions_communes"] = (f"Titres communs aux deux livres à la même date : {fr(100 * np.mean(communs), 0)} % en "
                                 f"moyenne (de {fr(100 * min(communs), 0)} à {fr(100 * max(communs), 0)} %), sur "
                                 f"{len(communs)} dates.")
    return out


def ecrire_cote_a_cote() -> dict[str, str]:
    """Tableaux F04 / f-172 dans sorties/jury_f172/cote_a_cote.md, depuis sorties/jury/ et sorties/jury_f172/."""
    t = cote_a_cote(lire_dossier(F04.sortie), lire_dossier(F172.sortie))
    texte = "\n\n".join(f"## {k}\n\n{v}" for k, v in t.items()) + "\n"
    f = F172.sortie / "cote_a_cote.md"
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(texte, encoding="utf-8")
    os.replace(tmp, f)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--essai", choices=["v1718", "v1920"], help="répétition sur une période de validation")
    a.add_argument("--decomposition", action="store_true", help="refaire la décomposition depuis les séries gardées")
    a.add_argument("--modele", choices=list(MODELES), default="F04", help="modèle décrit (F04 par défaut)")
    a.add_argument("--cote-a-cote", action="store_true", help="tableaux F04 / f-172 depuis les deux dossiers écrits")
    x = a.parse_args()
    mo = MODELES[x.modele]
    if x.cote_a_cote:
        ecrire_cote_a_cote()
    elif x.decomposition:
        refaire_decomposition(mo)
    else:
        lancer(x.essai or "test", essai=bool(x.essai), modele=mo)
