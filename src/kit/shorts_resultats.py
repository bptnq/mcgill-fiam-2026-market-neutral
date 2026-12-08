"""Shorts autour des publications de résultats, et fréquence de renouvellement des noms (règle du 24/10, JOURNAL.md).

    PYTHONPATH=src uv run python -m kit.shorts_resultats validation   # variantes et phases sur 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.shorts_resultats test         # le test, lu une fois, après choix.json

Base : la retenue de sorties/retenue.json, rééquilibrée chaque mois.

A. Pas de short autour des publications (ParamsPortefeuille.resultats_k). À la formation, un titre dont la prochaine
   publication prévue tombe 0 à k séances plus tard n'est pas éligible à la jambe short : il n'entre pas, ou il sort,
   et la sélection habituelle prend le suivant. Date prévue : dépôt 2.02 connu à la formation (déposé avant la date de
   la séance de formation) + 364 jours, comme evenements.prevoir_dates. La date réalisée ne sert qu'à mesurer.
   La règle ne joue qu'à la formation : une publication prévue plus tard dans le mois est tenue.
B. Fréquence. `noms_n_mois` (ParamsPortefeuille.renouvellement) : poids refaits chaque mois sur les lignes tenues,
   noms renouvelés tous les n mois ; c'est la forme qui reste dans le mandat (rééquilibrage du quotidien au
   mensuel). `tous_les_n_mois` : le livre n'est reformé qu'une formation sur n, hors mandat, pour information.

Chaque variante est mesurée aussi en fenêtre de résultats (jour 0 réalisé ± 5 séances, evenements.part_fenetres).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import evenements as E
from . import rapport as RP
from .secteur_risque import params_retenue

SORTIE = C.SORTIES / "shorts_resultats"
DECALAGE_JOURS = 364          # date prévue = dépôt du même trimestre l'an dernier + 364 jours (même jour de la semaine)
MARGE_JOURS = 10              # une date prévue juste avant la formation peut encore tomber sur sa séance
CANDIDATS = ("k5_shorts", "k10_shorts", "noms_2_mois", "noms_3_mois")
CONTROLES = ("k5_deux_jambes", "k10_deux_jambes")
HORS_MANDAT = ("tous_les_2_mois", "tous_les_3_mois")
VARIANTES = {
    "retenue": {},
    "k5_shorts": {"resultats_k": 5},
    "k10_shorts": {"resultats_k": 10},
    "k5_deux_jambes": {"resultats_k": 5, "resultats_jambes": "deux"},
    "k10_deux_jambes": {"resultats_k": 10, "resultats_jambes": "deux"},
    "noms_2_mois": {"renouvellement": 2},
    "noms_3_mois": {"renouvellement": 3},
    "tous_les_2_mois": {"espacement": 2},
    "tous_les_3_mois": {"espacement": 3},
}
CHAMPS_PP = {f.name for f in fields(C.ParamsPortefeuille)}


def phases_validation() -> dict:
    """Les autres phases des variantes de fréquence, calculées sur la validation pour information."""
    out = {}
    for n in (2, 3):
        for p in range(2, n + 1):
            out[f"noms_{n}_mois_phase_{p}"] = {"renouvellement": n, "renouvellement_phase": p}
            out[f"tous_les_{n}_mois_phase_{p}"] = {"espacement": n, "phase": p}
    return out


def statut(nom: str) -> str:
    """Rôle d'une variante dans la règle du 24/10."""
    if nom == "retenue":
        return "retenue"
    if nom in CANDIDATS:
        return "candidat"
    if nom in CONTROLES:
        return "contrôle"
    if nom in HORS_MANDAT:
        return "hors mandat"
    return "phase, information"


# --- Date prévue de la prochaine publication, connue à la formation -------------------------------------------

def depots_connus(cal: pd.DataFrame) -> pd.DataFrame:
    """Publications du calendrier dédoublonné (evenements.calendrier) : permno et date de dépôt, triées."""
    return cal[["permno", "date_depot"]].sort_values(["permno", "date_depot"]).reset_index(drop=True)


def seances_avant_publication(depots: pd.DataFrame, dates: pd.DatetimeIndex, f: int, j_de: dict, nJ: int,
                              ecart: int = E.ECART_MIN_JOURS, decalage: int = DECALAGE_JOURS) -> np.ndarray:
    """Séances entre la formation f et la première séance de la prochaine publication prévue, par titre ; NaN sans date.

    Connus : les dépôts datés avant le jour de la séance f (section 6.5 : un dépôt daté t sert à partir de la séance
    qui suit t). Chaque dépôt connu d donne d + 364 jours. Une date prévue à moins de `ecart` jours de la dernière
    publication connue du titre est déjà passée. On garde la plus proche dont la première séance est f ou après.
    """
    jour = dates[f]
    connus = depots[depots["date_depot"] < jour]
    out = np.full(nJ, np.nan)
    if connus.empty:
        return out
    derniere = connus.groupby("permno")["date_depot"].max()
    recents = connus[connus["date_depot"] >= jour - pd.Timedelta(days=decalage + MARGE_JOURS)]
    prevue = recents["date_depot"] + pd.Timedelta(days=decalage)
    i0 = np.searchsorted(dates.values, prevue.values, side="left")
    loin = (prevue - recents["permno"].map(derniere)).dt.days.to_numpy() >= ecart
    garde = (i0 >= f) & loin
    t = pd.DataFrame({"permno": recents["permno"].to_numpy()[garde], "i0": i0[garde]})
    prochaine = t.groupby("permno")["i0"].min()
    j = prochaine.index.map(lambda p: j_de.get(int(p), -1)).to_numpy()
    ok = j >= 0
    out[j[ok]] = prochaine.to_numpy()[ok] - f
    return out


def annoter(prep: dict, cal: pd.DataFrame | None = None) -> None:
    """Ajoute à chaque formation seances_avant_publication et mois_formation, tous deux connus à la formation."""
    depots = depots_connus(E.calendrier() if cal is None else cal)
    dates = prep["dates"]
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    for f, ctx in prep["formations"].items():
        ctx["seances_avant_publication"] = seances_avant_publication(depots, dates, f, j_de, nJ)
        ctx["mois_formation"] = int(dates[f].month)


def espacer(prep: dict, n: int, phase: int = 1) -> dict:
    """Copie de prep réduite aux formations des mois civils égaux à `phase` modulo n ; la première formation reste."""
    jours = sorted(prep["formations"])
    garde = {f: prep["formations"][f] for i, f in enumerate(jours)
             if i == 0 or (prep["dates"][f].month - phase) % n == 0}
    return {**prep, "formations": garde}


# --- Mesure d'une variante ------------------------------------------------------------------------------------

def resume(res: dict) -> dict:
    """IR, bêtas, volatilité, pire baisse, rotation 9.3 hors construction initiale, coûts (comme secteur_risque)."""
    j, rb = res["jour"], res["rebal"].iloc[1:]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    return {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
            "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
            "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
            "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
            "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
            "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
            "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
            "lignes_min": int(j["n"].min()),
            "formations": int((res["rebal"]["motif"] == "programme").sum())}


def resume_fenetres(tab: pd.DataFrame) -> dict:
    """Jambe short (et longue) en fenêtre de résultats, et part de l'exposition short sans calendrier."""
    t = tab.set_index(["jambe", "classe"])
    out = {}
    for jambe in ("short", "long"):
        f = t.loc[(jambe, "fenetre")]
        out[f"{jambe}_fenetre_brut_%/an"] = f["brut_pct_an"]
        out[f"{jambe}_fenetre_net_%/an"] = f["net_pct_an"]
        out[f"{jambe}_fenetre_part_expo"] = f["part_de_l_exposition"]
        out[f"{jambe}_fenetre_par_unite_%/an"] = f["brut_par_unite_expo_pct_an"]
    out["short_hors_fenetre_par_unite_%/an"] = t.loc[("short", "hors_fenetre"), "brut_par_unite_expo_pct_an"]
    out["short_sans_calendrier_part_expo"] = t.loc[("short", "sans_calendrier"), "part_de_l_exposition"]
    out["short_sans_calendrier_brut_%/an"] = t.loc[("short", "sans_calendrier"), "brut_pct_an"]
    return out


def mesurer(prep: dict, nom: str, opts: dict, fin: str, fen: np.ndarray, connu: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Une variante : simulation avec relevé des coûts ligne par ligne, résumé, rendement en fenêtre de résultats."""
    pp = replace(params_retenue(), **{k: v for k, v in opts.items() if k in CHAMPS_PP})
    prep_v = espacer(prep, opts["espacement"], opts.get("phase", 1)) if "espacement" in opts else prep
    with E.couts_par_ligne() as (ordres, emprunts):
        res = B.simuler(prep_v, pp, C.ParamsCouts(), nom=nom, fin=fin)
    tab, _ = E.part_fenetres(res, prep_v, fen, connu, ordres, emprunts)
    j = res["jour"]
    ecart = abs(tab["brut_pct_an"].sum() - 100 * (j["r_brut"] - j["rf"]).sum() / (len(j) / 252))
    if ecart > 1e-6:
        raise ValueError(f"{nom} : le rendement ligne par ligne ne retombe pas sur le moteur ({ecart:.2e})")
    return {**resume(res), **resume_fenetres(tab)}, E.ajouter_livre(tab).assign(variante=nom)


def preparer(periode: str, cal: pd.DataFrame | None = None) -> tuple[dict, str, np.ndarray, np.ndarray]:
    """Préparation annotée de la période ('validation' 2019-2020 ou 'test'), et matrices des fenêtres réalisées."""
    pp0 = params_retenue()
    if periode == "validation":
        prep = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp0.signal,
                          debut=E.VALIDATION[0])
        fin = E.VALIDATION[1]
    else:
        prep = B.preparer(pd.read_parquet(C.SORTIES / "predictions.parquet"), pp0.signal)
        fin = C.FIN_OOS
    cal = E.calendrier() if cal is None else cal
    annoter(prep, cal)
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    c = cal[cal["permno"].isin(j_de)]
    fen, connu = E.matrices_fenetres(c["i0"].to_numpy(), c["permno"].map(j_de).to_numpy(), len(prep["dates"]),
                                     len(prep["permnos"]))
    return prep, fin, fen, connu


def lancer(periode: str, variantes: dict) -> pd.DataFrame:
    """Toutes les variantes d'une période ; table et détail des fenêtres écrits dans SORTIE."""
    prep, fin, fen, connu = preparer(periode)
    lignes, tabs = [], []
    for nom, opts in variantes.items():
        try:
            ligne, tab = mesurer(prep, nom, opts, fin, fen, connu)
            tabs.append(tab)
            note = ""
        except K.Violation as e:                        # refus du mandat : noté, pas contourné
            ligne, note = {}, f"refusé par les contrôles : {e}"
        lignes.append({"periode": periode, "variante": nom, "statut": statut(nom), **ligne, "note": note})
        print(pd.DataFrame(lignes[-1:])[["variante", "IR_net", "IR_avant_couts", "beta_quotidien", "beta_mensuel",
                                         "rotation_9.3_%/an", "short_fenetre_brut_%/an"]
                                        if not note else ["variante", "note"]].round(3).to_string(
            index=False, header=len(lignes) == 1), flush=True)
    t = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE / f"{periode}.csv", index=False, float_format="%.4f")
    pd.concat(tabs, ignore_index=True).to_csv(SORTIE / f"fenetres_{periode}.csv", index=False, float_format="%.4f")
    if periode == "validation":
        exclusions(prep, fin).to_csv(SORTIE / "exclusions_validation.csv", index=False, float_format="%.4f")
        precision_dates(prep, E.calendrier()).to_csv(SORTIE / "dates_prevues_validation.csv", index=False,
                                                     float_format="%.4f")
    return t


def precision_dates(prep: dict, cal: pd.DataFrame, k: int = 10, avant: int = 3, apres: int = 30) -> pd.DataFrame:
    """Par formation, puis toutes ensemble : part du vendable qui a une date prévue ; parmi les titres vendables
    signalés à k, part qui publie entre `avant` séances avant et `apres` séances après la formation, et écart en
    séances entre la publication réalisée et la prévue. Mesure descriptive sur les dates réalisées, jamais une décision."""
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    lignes, ecarts_tous, n_sig, n_trouves = [], [], 0, 0
    for f, ctx in sorted(prep["formations"].items()):
        av = ctx["seances_avant_publication"]
        vend = ctx["univers"] & (ctx["me_formation"] >= C.MANDAT.plancher_short_me)
        c = cal[(cal["i0"] >= f - avant) & (cal["i0"] <= f + apres)]
        c = c.assign(j=c["permno"].map(j_de)).dropna(subset=["j"])
        reel = c.groupby(c["j"].astype(int))["i0"].min()
        signales = np.flatnonzero(vend & (np.nan_to_num(av, nan=np.inf) <= k))
        trouves = [j for j in signales if j in reel.index]
        ecart = np.abs(np.array([reel[j] - f - av[j] for j in trouves], dtype=float))
        ecarts_tous.append(ecart)
        n_sig, n_trouves = n_sig + len(signales), n_trouves + len(trouves)
        lignes.append({"date": prep["dates"][f].date(), "vendables": int(vend.sum()),
                       "part_avec_date_prevue": float((~np.isnan(av[vend])).mean()), f"signales_k{k}": len(signales),
                       "part_publiee": len(trouves) / max(len(signales), 1),
                       "ecart_median_seances": float(np.median(ecart)) if len(ecart) else np.nan,
                       "part_a_2_seances": float((ecart <= 2).mean()) if len(ecart) else np.nan})
    t = pd.DataFrame(lignes)
    e = np.concatenate(ecarts_tous)
    toutes = {"date": "toutes", "vendables": t["vendables"].mean(), "part_avec_date_prevue": t["part_avec_date_prevue"].mean(),
              f"signales_k{k}": n_sig, "part_publiee": n_trouves / max(n_sig, 1),
              "ecart_median_seances": float(np.median(e)), "part_a_2_seances": float((e <= 2).mean())}
    return pd.concat([t, pd.DataFrame([toutes])], ignore_index=True)


def exclusions(prep: dict, fin: str, ks=(5, 10)) -> pd.DataFrame:
    """Shorts de la retenue (mensuelle) qui tomberaient sous la règle A à chaque formation : nombre et poids."""
    res = B.simuler(prep, params_retenue(), C.ParamsCouts(), nom="retenue", fin=fin)
    t_de = {d: i for i, d in enumerate(prep["dates"])}
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    lignes = []
    for d, g in res["positions"].groupby("date"):
        ctx = prep["formations"][t_de[pd.Timestamp(d)]]
        s = g[g["poids"] < 0]
        av = ctx["seances_avant_publication"][s["permno"].map(j_de).to_numpy()]
        ligne = {"date": d, "shorts": len(s), "shorts_avec_date_prevue": int((~np.isnan(av)).sum())}
        for k in ks:
            m = np.nan_to_num(av, nan=np.inf) <= k
            ligne[f"shorts_sous_k{k}"] = int(m.sum())
            ligne[f"poids_sous_k{k}_%jambe"] = 100 * s["poids"].to_numpy()[m].sum() / s["poids"].sum()
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# --- Règle de choix (JOURNAL.md, 24/10) -----------------------------------------------------------------------

def choisir(v: pd.DataFrame, borne_beta: float = 0.10, marge_ir: float = 0.10) -> dict:
    """Parmi les candidats aux bêtas dans ±borne et à rotation 9.3 sous le seuil, le meilleur IR net ; il ne
    remplace la retenue que s'il la bat d'au moins `marge_ir`. Contrôles et variantes hors mandat n'y entrent pas."""
    t = v.set_index("variante")
    ref = float(t.loc["retenue", "IR_net"])
    choix = {"variante": "retenue", "IR_net_retenue": ref, "periode_de_choix": "validation 2019-01 à 2020-12",
             "regle": "JOURNAL.md, shorts autour des publications et fréquence, 24/10", "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index or pd.isna(t.loc[c, "IR_net"]):
            choix["candidats"][c] = {"passe": False, "note": "absent ou refusé par les contrôles"}
            continue
        r = t.loc[c]
        d = {"IR_net": float(r["IR_net"]), "beta_quotidien": float(r["beta_quotidien"]),
             "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"])}
        d["passe"] = bool(abs(d["beta_quotidien"]) <= borne_beta and abs(d["beta_mensuel"]) <= borne_beta
                          and d["rotation"] < 100 * C.ROTATION_MAX_ANNUELLE)
        choix["candidats"][c] = d
        if d["passe"] and (meilleur is None or d["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["variante"] = meilleur
    return choix


def validation() -> dict:
    """La retenue, les huit variantes et les autres phases sur 2019-2020, puis le choix écrit dans choix.json."""
    t = lancer("validation", {**VARIANTES, **phases_validation()})
    choix = choisir(t[t["variante"].isin(VARIANTES)])
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def test(relire: bool = False) -> pd.DataFrame:
    """Le test, lu une fois pour la retenue et les huit variantes ensemble, après choix.json."""
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : lancer la validation d'abord")
    if (SORTIE / "test.csv").exists() and not relire:
        raise SystemExit("test.csv existe déjà : le test se lit une fois (--relire pour le recalculer)")
    return lancer("test", VARIANTES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("periode", choices=["validation", "test"])
    ap.add_argument("--relire", action="store_true", help="recalculer un test déjà lu")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    validation() if a.periode == "validation" else test(a.relire)
