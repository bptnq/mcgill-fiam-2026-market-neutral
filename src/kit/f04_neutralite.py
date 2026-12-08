"""Neutralité élargie montée sur F04 à 271 lignes (règle du 24/10, 23:56, dans JOURNAL.md, commit f87c6a7).

    PYTHONPATH=src uv run python -m kit.f04_neutralite controles   # point dans le temps des contextes enrichis
    PYTHONPATH=src uv run python -m kit.f04_neutralite valider     # F04, puis f-160 à f-162 sur 2017-2018 et 2019-2020
    PYTHONPATH=src uv run python -m kit.f04_neutralite test        # refuse sans choix.json committé ; lecture unique

Base F04 : f-110 (trois tranches équilibrées, rendement total) avec les 136 longs et 135 shorts de F03
(sorties/f04/parametres_271.json). Variantes : f-160, colonnes de style qmj et ni_me en plus (f-080) ; f-161, plus
une indicatrice par secteur GICS (f-081) ; f-162, f-161 avec un tampon de 8. Les colonnes ajoutées passent par la
neutralisation du signal, la correction des poids, la correction après la bande et celle de chaque tranche ; le code
refuse tout livre (cible ou tranche) dont l'exposition au bêta ou à une colonne dépasse 0,05.
Les étapes `controles` et `valider` ne lisent ni rendement ni cible postérieurs à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import f04 as F4
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import neutralite_arcana as NA
from . import optimisation as O
from . import portefeuille as PF
from . import rythmes as RY

SORTIE = C.SORTIES / "f04_neutralite"
CACHE = C.CACHE / "f04_neutralite"
PERIODES = F4.PERIODES
VALIDATION = F4.VALIDATION
REGLE = "JOURNAL.md, neutralité élargie sur F04, 24/10 23:56 (commit f87c6a7)"
REFERENCE = "F04"
CONTEXTE = "F03"                       # test seulement : F03 d'origine, rendement de prix
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an
BAISSE_R2 = 10.0                       # points de R², critère (b)
PERTE_IR_B = 0.10                      # critère (b) : IR net au moins F04 - 0,10
TOL_REPRISE = 0.005                    # F04 recalculée contre sorties/f04/
TAMPON_LARGE = 8.0
# ligne -> (neutralité de neutralite_arcana à ajouter, tampon)
VARIANTES = {"f-160_qualite_rendement": ("f-080", None), "f-161_plus_secteurs": ("f-081", None),
             "f-162_secteurs_tampon8": ("f-081", TAMPON_LARGE)}
CANDIDATS = list(VARIANTES)
ARCANA = C.EXTERNES / "arcana"

trace, ecrire_json, ecrire_pickle, lire_pickle = RY.trace, RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


# --- 1. Tranches contrôlées sur toutes les colonnes ------------------------------------------------------------------

def expo_max(w: np.ndarray, ctx: dict) -> float:
    """Plus grande exposition absolue au bêta ex ante (inconnu = 1) et à chaque colonne de styles du contexte."""
    return float(np.abs(F4.matrice_expositions(ctx) @ w).max())


class EtaleElargi(F4.EtaleEquilibre):
    """f-110 ; la cible et chaque tranche sont contrôlées sur toutes les colonnes du contexte de la formation."""

    def __init__(self, n: int, cibler=PF.cibles, tol: float = C.TOLERANCE_NEUTRALITE):
        super().__init__(n, cibler, tol)
        self.expo_elargie = []     # (séance, k, exposition maximale sur le bêta et toutes les colonnes)

    def regle(self, ctx, w, nav, pp):
        wn, info = super().regle(ctx, w, nav, pp)
        if ctx["formation"]:
            e = expo_max(self.cible, self.ctx_f)
            if e > self.tol + 1e-8:
                raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : cible, exposition élargie {e:.4f} > {self.tol}")
        if info.get("execution"):
            e = expo_max(wn, self.ctx_f)
            if e > self.tol + 1e-8:
                raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : tranche {self.k}, exposition élargie "
                                  f"{e:.4f} > {self.tol}")
            self.expo_elargie.append((ctx["seance"], self.k, e))
        return wn, info


# --- 2. Une ligne ------------------------------------------------------------------------------------------------------

def params(ligne: str) -> C.ParamsPortefeuille:
    """F04 à 271 lignes (F03) ; f-162 change seulement le tampon."""
    pp = F4.params()
    tampon = VARIANTES.get(ligne, (None, None))[1]
    return replace(pp, tampon=tampon) if tampon else pp


def panel_styles() -> pd.DataFrame:
    return D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]


def poches(periode: str, prep: dict) -> tuple[list[dict], EtaleElargi]:
    """Poche unique : trois tranches équilibrées, contrôle élargi."""
    _, s1 = F4.bornes(prep["dates"], periode)
    mensuel = LC.formations_periode(prep)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    obj = EtaleElargi(F4.TRANCHES)
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    return [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], obj


def simuler(ligne: str, periode: str, prep: dict, panel: pd.DataFrame | None = None,
            lignes: list | None = None) -> tuple[dict, object]:
    """F04 (kit.f04), F03 d'origine (backtest.simuler, prix) ou une variante (contextes enrichis, tranches contrôlées)."""
    fin = PERIODES[periode][1]
    if ligne == REFERENCE:
        return F4.simuler("equilibre", True, periode, prep, pp=F4.params(), nom=ligne, lignes=lignes)
    if ligne == CONTEXTE:
        res = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=fin, rendement_total=False)
        res["dates"] = prep["dates"]
        return res, None
    p = NA.enrichir(prep, VARIANTES[ligne][0], panel if panel is not None else panel_styles())
    po, obj = poches(periode, p)
    res = MR.simuler(p, po, params(ligne), C.ParamsCouts(), nom=ligne, fin=fin, rendement_total=True, lignes=lignes)
    res["dates"] = prep["dates"]
    return res, obj


def initiales(res: dict, obj) -> list:
    return LC.seances_initiales("", res, obj)


# --- 3. Mesures --------------------------------------------------------------------------------------------------------

def facteurs_arcana(industries: bool) -> pd.DataFrame:
    """Rendements quotidiens Arcana-US : 14 facteurs bêta et styles, plus les 60 industries si demandé (depuis 2021)."""
    noms = ["facteurs_quotidiens_arcana_us.csv"] + (["industries_quotidiennes_arcana_us.csv"] if industries else [])
    return pd.concat([pd.read_csv(ARCANA / n, parse_dates=["date"]).set_index("date") for n in noms], axis=1)


def regression_arcana(jour: pd.DataFrame, x: pd.DataFrame) -> dict:
    """MCO avec constante de r_brut - rf sur les facteurs : R², constante annualisée (part propre) et son t."""
    y = jour["r_brut"] - jour["rf"]
    xx = x.reindex(y.index)
    ok = xx.notna().all(axis=1) & y.notna()
    n, k = int(ok.sum()), xx.shape[1] + 1
    if n < k + 20:
        raise ValueError("facteurs Arcana insuffisants ou dates décalées")
    X = np.column_stack([np.ones(n), xx.loc[ok].to_numpy(dtype=float)])
    Y = y.loc[ok].to_numpy(dtype=float)
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ coef
    s2 = e @ e / (n - k)
    se0 = float(np.sqrt(s2 * np.linalg.pinv(X.T @ X)[0, 0]))
    return {"R2_%": 100 * float(1 - e @ e / ((Y - Y.mean()) @ (Y - Y.mean()))),
            "part_propre_%/an": 100 * 252 * float(coef[0]), "t_part_propre": float(coef[0] / se0), "seances": n}


def mesurer(res: dict, obj, ini: list, avec_industries: bool = False) -> dict:
    """Mesures de kit.f04 (rotation 9.3 sans la construction initiale), frais, expositions, R² Arcana."""
    out = LC.mesurer(res, ini)
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    out["lignes_max"] = int(res["jour"]["n"].max())
    if isinstance(obj, LC.Etale):
        out.update(LC.extra(obj, res))
    if isinstance(obj, EtaleElargi):
        out["expo_elargie_max"] = float(max(e for _, _, e in obj.expo_elargie))
    for suffixe, ind in [("14", False)] + ([("74", True)] if avec_industries else []):
        for c, v in regression_arcana(res["jour"], facteurs_arcana(ind)).items():
            out[f"{c}_{suffixe}"] = v
    return out


def numero(ligne: str) -> int:
    m = re.match(r"f-(\d+)", ligne)
    return int(m.group(1)) if m else 0


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_lot(periode: str, noms: list[str], exporter: str | None = None) -> list[dict]:
    """Plusieurs lignes d'une période dans un processus : une préparation, une simulation par ligne, séries gardées."""
    prep = F4.preparer(periode)
    panel = panel_styles() if any(n in VARIANTES for n in noms) else None
    out = []
    for nom in noms:
        t0 = time.time()
        d = {"periode": periode, "ligne": nom}
        releve = [] if nom == exporter else None
        try:
            res, obj = simuler(nom, periode, prep, panel, lignes=releve)
            ini = initiales(res, obj)
            d.update(mesurer(res, obj, ini, avec_industries=periode == "test"), note="")
            garde = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"], "initiales": ini,
                     "annuel": O.annuel(res).assign(ligne=nom, periode=periode),
                     "expo_elargie": getattr(obj, "expo_elargie", None)}
            if releve is not None:
                garde["positions"] = F4.positions_arcana(res, prep, F4.livres_quotidiens(releve, len(prep["permnos"])))
            ecrire_pickle(garde, chemin_series(periode, nom))
        except K.Violation as e:
            d["note"] = f"refusé par les contrôles : {e}"
        d["secondes"] = round(time.time() - t0, 1)
        out.append(d)
    return out


def lancer(lots: list[tuple], ouvriers: int = 6) -> list[dict]:
    """Lots [(période, noms[, ligne à exporter])] en parallèle, chacun dans un processus à part."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    lignes = []
    with ProcessPoolExecutor(max_workers=min(ouvriers, len(lots)), mp_context=get_context("spawn")) as ex:
        futurs = [ex.submit(executer_lot, *lot) for lot in lots]
        for fu in as_completed(futurs):
            for d in fu.result():
                lignes.append(d)
                trace(f"{d['periode']} {d['ligne']} : IR net {d.get('IR_net', np.nan):.3f}, "
                      f"R² {d.get('R2_%_14', np.nan):.2f} %, {d['note']} ({d['secondes']} s)")
    return lignes


# --- 4. Regroupement et choix ------------------------------------------------------------------------------------------

def regrouper(ligne: str) -> dict:
    """2017-2020 : les deux périodes bout à bout, rotation sans leurs constructions initiales (comme f04.regrouper)."""
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    expo = [e for x in (a, b) for e in (x["expo_elargie"] or [])]
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"]),
            "expo_elargie_max": max((e for _, _, e in expo), default=np.nan)}


def ajouter_t(table: pd.DataFrame, jours: dict) -> pd.DataFrame:
    """Différence des rendements nets mensuels avec F04 et son t."""
    t = table.copy()
    for c in ("diff_mensuelle_%", "t_diff", "mois_diff"):
        t[c] = np.nan
    for i, n in t["ligne"].items():
        if n != REFERENCE and jours.get(n) is not None and jours.get(REFERENCE) is not None:
            for c, x in F4.t_contre(jours[n], jours[REFERENCE]).items():
                t.loc[i, c] = x
    return t


def choisir(reg: pd.DataFrame) -> dict:
    """Règle de 23:56 : critère (a) d'abord (meilleur IR net), sinon (b) (plus forte baisse du R²), sinon F04."""
    t = reg.set_index("ligne")
    f = t.loc[REFERENCE]
    ir_f, r2_f = float(f["IR_net"]), float(f["R2_%_14"])
    choix = {"ligne": REFERENCE, "statut": "F04 reste", "IR_net_F04": ir_f, "R2_%_14_F04": r2_f, "candidats": {}}
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "R2_%_14", "expo_elargie_max")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["a_marge"] = bool(dc["IR_net"] >= ir_f + MARGE_IR)
        dc["a_t"] = bool(dc["t_diff"] >= T_MIN)
        dc["b_baisse_R2"] = bool(dc["R2_%_14"] <= r2_f - BAISSE_R2)
        dc["b_IR"] = bool(dc["IR_net"] >= ir_f - PERTE_IR_B)
        base = (not refuse) and dc["betas"] and dc["rotation"]
        dc["critere_a"] = bool(base and dc["a_marge"] and dc["a_t"])
        dc["critere_b"] = bool(base and dc["b_baisse_R2"] and dc["b_IR"])
        choix["candidats"][c] = dc
    cd = choix["candidats"]
    a = [c for c in cd if cd[c]["critere_a"]]
    b = [c for c in cd if cd[c]["critere_b"]]
    par_r2 = lambda c: (cd[c]["R2_%_14"], -cd[c]["IR_net"], numero(c))
    if a:
        choix.update(ligne=min(a, key=lambda c: (-cd[c]["IR_net"], numero(c))), statut="désignée, critère (a)")
    elif b:
        choix.update(ligne=min(b, key=par_r2), statut="candidate produit, critère (b)")
    non_refuses = [c for c in cd if not cd[c]["refuse"]]
    choix["export"] = choix["ligne"] if choix["ligne"] != REFERENCE else (min(non_refuses, key=par_r2)
                                                                        if non_refuses else None)
    choix["passent_a"], choix["passent_b"] = a, b
    return choix


def verifier_reprise(tables: dict) -> dict:
    """F04 recalculée redonne l'IR net de f-110_etale3_equilibre de sorties/f04/ à TOL_REPRISE près."""
    ecarts = {}
    for p, t in tables.items():
        ref = pd.read_csv(F4.SORTIE / f"{p}.csv").set_index("ligne").loc["f-110_etale3_equilibre", "IR_net"]
        ecarts[p] = float(t.set_index("ligne").loc[REFERENCE, "IR_net"] - ref)
    if max(abs(x) for x in ecarts.values()) > TOL_REPRISE:
        raise SystemExit(f"F04 recalculée s'écarte de sorties/f04/ : {ecarts}")
    return ecarts


def valider() -> dict:
    """F04 (reprise contrôlée), puis f-160 à f-162 sur 2017-2018 et 2019-2020 ; regroupement ; choix.json."""
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    SORTIE.mkdir(parents=True, exist_ok=True)
    t_ref = pd.DataFrame(lancer([(p, [REFERENCE]) for p in VALIDATION]))
    ecarts = verifier_reprise({p: t_ref[t_ref["periode"] == p] for p in VALIDATION})
    trace(f"reprise de F04 : écarts d'IR net {ecarts}")
    t_var = pd.DataFrame(lancer([(p, [n]) for p in VALIDATION for n in CANDIDATS]))
    tables = pd.concat([t_ref, t_var], ignore_index=True)
    noms = [REFERENCE] + CANDIDATS
    lignes, jours = [], {}
    for n in noms:
        notes = " ; ".join(x for x in tables.loc[tables["ligne"] == n, "note"] if isinstance(x, str) and x)
        d = {"periode": "2017-2020", "ligne": n}
        if notes:
            d["note"], jours[n] = notes, None
        else:
            res = regrouper(n)
            d.update(LC.mesurer(res, res["initiales"]), note="")
            d["frais_%VL/an"] = d["cout_trading_%VL/an"] + d["emprunt_%VL/an"]
            d["lignes_max"] = int(res["jour"]["n"].max())
            d["expo_elargie_max"] = res["expo_elargie_max"]
            d.update({f"{c}_14": v for c, v in regression_arcana(res["jour"], facteurs_arcana(False)).items()})
            jours[n] = res["jour"]
        lignes.append(d)
    reg = ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        tp = tables[tables["periode"] == p].copy()
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in noms}
        O.ecrire_atomique(ajouter_t(tp, jp), SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in noms if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 reprise_F04=ecarts, ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier", config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} ({choix['statut']}), export {choix['export']}")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert (ref["ligne"], ref["statut"], ref["export"]) == (ch["ligne"], ch["statut"], ch["export"]), (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        assert ch["ecrit_le"] < json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
    return ch


# --- 5. Test : lecture unique ------------------------------------------------------------------------------------------

def choix_committe() -> dict:
    """choix.json existe et est committé tel quel, sinon refus."""
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : test refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : test refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def ecrire_positions(pos: pd.DataFrame, ligne: str) -> list[str]:
    """Positions Arcana : un fichier par année si l'historique dépasse 1 Mo, sinon un seul ; dernière date à part."""
    for vieux in SORTIE.glob("positions_arcana_*.csv"):
        vieux.unlink()
    CACHE.mkdir(parents=True, exist_ok=True)
    tout = CACHE / f"positions_arcana_{ligne}.csv"
    pos.to_csv(tout, index=False)
    if tout.stat().st_size <= 1_000_000:
        noms = [f"positions_arcana_{ligne}.csv"]
        pos.to_csv(SORTIE / noms[0], index=False)
    else:
        noms = []
        for annee, g in pos.groupby(pos["Date"].str[:4]):
            noms.append(f"positions_arcana_{ligne}_{annee}.csv")
            g.to_csv(SORTIE / noms[-1], index=False)
    pos[pos["Date"] == pos["Date"].max()].to_csv(SORTIE / f"positions_arcana_{ligne}_derniere.csv", index=False)
    return noms


def test() -> pd.DataFrame:
    """Lecture unique du test : F04, F03 d'origine et les trois variantes ; positions de la ligne exportée."""
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(f_h, h)
    noms = [REFERENCE, CONTEXTE] + CANDIDATS
    exporter = choix["export"]
    t = pd.DataFrame(lancer([("test", [n], exporter if n == exporter else None) for n in noms], ouvriers=5))
    t = t.set_index("ligne").loc[noms].reset_index()
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in noms}
    t = ajouter_t(t, jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in noms if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    if exporter and chemin_series("test", exporter).exists():
        h["positions"] = ecrire_positions(lire_pickle(chemin_series("test", exporter))["positions"], exporter)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


# --- 6. Contrôles avant la validation ------------------------------------------------------------------------------------

def controle_point_dans_le_temps(periode: str = "v1718", rang: tuple[int, ...] = (0, 11, 23)) -> list[dict]:
    """Contextes enrichis (f-081, la plus large) d'une formation identiques sans les mois de panel postérieurs et
    avec les rendements perturbés à partir de la formation ; la ligne de panel lue précède la formation."""
    prep = F4.preparer(periode)
    panel = panel_styles()
    fs = sorted(prep["formations"])
    rng = np.random.default_rng(20261024)
    out = []
    for i in rang:
        f = fs[i]
        eom = (prep["dates"][f] - pd.offsets.MonthEnd(1)).normalize()
        avant = {k: v for k, v in prep["formations"].items() if k <= f}
        plein = NA.enrichir({**prep, "formations": avant}, "f-081", panel)["formations"][f]
        R = prep["R"].copy()
        R[f:] = rng.normal(0, 0.05, R[f:].shape).astype(R.dtype)
        coupe = NA.enrichir({**prep, "formations": avant, "R": R}, "f-081", panel[panel["eom"] <= eom])["formations"][f]
        ok = (np.array_equal(plein["styles"], coupe["styles"])
              and np.array_equal(plein["beta_ex_ante"], coupe["beta_ex_ante"], equal_nan=True))
        lue = panel.loc[panel["eom"] == eom, "date"].max()
        if not ok or not lue < prep["dates"][f]:
            raise K.Violation(f"point dans le temps rompu à la formation du {prep['dates'][f]:%Y-%m-%d}")
        out.append({"formation": f"{prep['dates'][f]:%Y-%m-%d}", "mois_du_panel": f"{eom:%Y-%m-%d}",
                    "derniere_date_lue": f"{lue:%Y-%m-%d}", "colonnes": int(plein["styles"].shape[1])})
    return out


def controles() -> dict:
    res = {"point_dans_le_temps": controle_point_dans_le_temps(), "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    ecrire_json(SORTIE / "controles.json", res)
    trace(f"contrôles : {res}")
    return res


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["controles", "valider", "test"])
    e = a.parse_args().etape
    {"controles": controles, "valider": valider, "test": test}[e]()
