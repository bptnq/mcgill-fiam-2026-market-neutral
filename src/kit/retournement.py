"""Poche hebdomadaire de retournement de court terme résiduel, seule et ajoutée à F03 (règle du 24/10, JOURNAL.md).

    PYTHONPATH=src uv run python -m kit.retournement controle     # moteur à deux poches = backtest.simuler (validation)
    PYTHONPATH=src uv run python -m kit.retournement validation   # 2019-2020, toutes les lignes, puis choix.json
    PYTHONPATH=src uv run python -m kit.retournement test         # 01/2021-08/2026, lu une fois, après choix.json
    PYTHONPATH=src uv run python -m kit.retournement glissante    # information hors règle, après le test

Signal (Lehmann 1990 ; Da, Liu et Schaumburg 2014). À la formation f (première séance de chaque semaine
civile), rendement composé des k séances f-k .. f-1, chaque rendement quotidien écrêté à ±30 % (piège du
23/10), puis résidu d'une régression en coupe sur les indicatrices de secteur GICS à 2 chiffres et le bêta
ex ante (252 séances jusqu'à f-1, rendements écrêtés, rétréci vers 1). On achète les plus forts perdants
résiduels et on vend les plus forts gagnants. Univers : capitalisation d'au moins 2 Md$ à la fin du dernier
mois connu et à f-1, une cotation le jour de la formation, et un volume moyen qui garde la ligne à poids égal
sous 0,25 jour de volume. Le panel lu à f est celui du dernier mois dont la dernière séance précède f.

Construction : N_PAR_JAMBE lignes par jambe, réparties entre secteurs au prorata de l'univers, poids égaux
dans chaque jambe, puis les poids les plus proches qui annulent le bêta ex ante et l'exposition de chaque
secteur (portefeuille.ajuster_facteurs : même brut, côté inchangé, plancher d'un quart du poids égal), donc
neutre en dollars, en bêta et en secteur. Plafonds : 5 % et 0,25 jour de volume. Tout ce que lit une
décision prise à la clôture de f est connu à la clôture de f-1, sauf la cotation du jour, condition
d'exécution reprise de backtest.preparer ; le livre gagne d'abord le rendement de f+1.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import couts as CO
from . import donnees as D
from . import moteur_hebdo as MH
from . import portefeuille as PF
from . import rapport as RP
from . import secteur_risque as SR

SORTIE = C.SORTIES / "retournement"
ECRETAGE = 0.30
ME_MIN = 2000.0                 # M$, à la fin du dernier mois connu et à f-1
N_PAR_JAMBE = 100
MAX_JOURS_ADV = 0.25
POIDS_CONTRAINTE = 1e5         # moindres carrés : neutralités tenues à mieux que 1e-4 (1e3 dans la retenue, tolérance 0,05)
TOLERANCE_POCHE = 1e-3          # |net|, |bêta ex ante| et |chaque secteur| de la poche, en fraction de la VL
BRUT = C.ParamsPortefeuille().brut_cible
# nom : (k séances, part de la poche hebdomadaire dans le brut, poche mensuelle F03 présente)
LIGNES = {
    "F03": (0, 0.0, True),
    "f-006_retour5": (5, 1.0, False),
    "f-007_retour10": (10, 1.0, False),
    "poche5_a20": (5, 0.2, False),
    "poche5_a40": (5, 0.4, False),
    "poche10_a20": (10, 0.2, False),
    "poche10_a40": (10, 0.4, False),
    "f-008_retour5_part20": (5, 0.2, True),
    "f-009_retour5_part40": (5, 0.4, True),
    "f-010_retour10_part20": (10, 0.2, True),
    "f-011_retour10_part40": (10, 0.4, True),
}
# candidat : la ligne « poche seule à sa taille » qui doit passer le filtre des frais
POCHE_DU_CANDIDAT = {
    "f-006_retour5": "f-006_retour5", "f-007_retour10": "f-007_retour10",
    "f-008_retour5_part20": "poche5_a20", "f-009_retour5_part40": "poche5_a40",
    "f-010_retour10_part20": "poche10_a20", "f-011_retour10_part40": "poche10_a40",
}
CANDIDATS = tuple(POCHE_DU_CANDIDAT)
PERIODES = {"validation": ("2019-01-01", "2020-12-31", "predictions_validation.parquet"),
            "test": (C.DEBUT_OOS, C.FIN_OOS, "predictions.parquet")}


# --- Signal --------------------------------------------------------------------------------------------------

def ecreter(R: np.ndarray) -> np.ndarray:
    """Rendements quotidiens écrêtés à ±30 % ; les trous restent des trous."""
    return np.clip(R, -ECRETAGE, ECRETAGE)


def rendement_passe(Rc: np.ndarray, fin: int, k: int) -> np.ndarray:
    """Rendement composé des séances fin-k+1 .. fin ; NaN si l'une manque."""
    return np.prod(1.0 + Rc[fin - k + 1:fin + 1].astype(np.float64), axis=0) - 1.0


def seances_hebdo(dates: pd.DatetimeIndex, debut: str, fin: str) -> list[int]:
    """Première séance de chaque semaine civile (ISO) entre debut et fin."""
    s0 = int(np.searchsorted(dates, pd.Timestamp(debut)))
    s1 = int(np.searchsorted(dates, pd.Timestamp(fin), side="right"))
    iso = dates.isocalendar()
    sem = (iso["year"] * 100 + iso["week"]).to_numpy()
    return [t for t in range(s0, s1) if t == s0 or sem[t] != sem[t - 1]]


def residu(x: np.ndarray, beta: np.ndarray, secteur: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Résidu de x après régression en coupe sur les indicatrices de secteur et le bêta, sur l'univers U."""
    X = np.column_stack([PF.indicatrices_secteur(secteur[U]), beta[U]])
    coef, *_ = np.linalg.lstsq(X, x[U], rcond=None)
    out = np.full(len(x), np.nan)
    out[U] = x[U] - X @ coef
    return out


def panel_mensuel(p: pd.DataFrame, permnos: np.ndarray, dates: pd.DatetimeIndex) -> list[dict]:
    """Un dictionnaire par mois du panel, aligné sur l'index des titres, trié par date d'information."""
    j_de = {int(x): i for i, x in enumerate(permnos)}
    nJ = len(permnos)
    out = []
    for eom, g in p.groupby("eom"):
        g = g[g["permno"].isin(j_de)]
        j = g["permno"].map(j_de).to_numpy(np.int64)
        d = {"eom": eom, "date_info": g["date"].max(),
             "seance_info": int(np.searchsorted(dates, g["date"].max(), side="right")) - 1}
        for cle, col in (("me_eom", "me"), ("adv", "dolvol_126d"), ("vol", "rvol_21d")):
            d[cle] = np.full(nJ, np.nan)
            d[cle][j] = g[col].to_numpy(np.float64)
        d["groupe"] = np.full(nJ, 4, dtype=np.int8)
        d["groupe"][j] = CO.code_groupe(g["size_grp"].values)
        d["secteur"] = np.zeros(nJ, dtype=np.int16)
        d["secteur"][j] = PF.code_secteur(g["gics"].values)
        out.append(d)
    return sorted(out, key=lambda x: x["date_info"])


def mois_connu(mois: list[dict], date_formation) -> dict:
    """Le dernier mois du panel dont la dernière séance précède strictement la formation."""
    connus = [x for x in mois if x["date_info"] < pd.Timestamp(date_formation)]
    if not connus:
        raise ValueError(f"aucun mois du panel connu avant le {pd.Timestamp(date_formation):%Y-%m-%d}")
    return connus[-1]


def contexte(R: np.ndarray, Rc: np.ndarray, spx: np.ndarray, dates, f: int, pm: dict, ks=(5, 10)) -> dict:
    """Contexte d'une formation hebdomadaire à la séance f : tout est lu jusqu'à f-1, sauf la cotation de f."""
    K.verifier_information([pm["date_info"]], dates[f], f"panel {pm['eom']:%Y-%m} (poche hebdomadaire)")
    fin = f - 1
    if pm["seance_info"] > fin:
        raise K.Violation(f"panel {pm['eom']:%Y-%m} : séance d'information {pm['seance_info']} après f-1 = {fin}")
    croissance = np.prod(1.0 + np.nan_to_num(Rc[pm["seance_info"] + 1:fin + 1].astype(np.float64)), axis=0)
    me_f = pm["me_eom"] * croissance
    beta = B.betas_ex_ante(Rc, spx, fin)
    vol = np.where(np.isnan(pm["vol"]), np.nanmedian(pm["vol"]), pm["vol"])
    cote = ~np.isnan(R[f])
    base = (cote & ~np.isnan(R[fin]) & (pm["me_eom"] >= ME_MIN) & (me_f >= ME_MIN)
            & ~np.isnan(pm["adv"]) & (pm["adv"] > 0))
    b = np.nan_to_num(beta, nan=1.0)
    ctx = {"fin_info": fin, "eom_panel": pm["eom"], "me_eom": pm["me_eom"], "me_formation": me_f,
           "adv": pm["adv"], "vol": vol, "groupe": pm["groupe"], "secteur": pm["secteur"],
           "beta_ex_ante": beta, "cote": cote}
    for k in ks:
        brut = rendement_passe(Rc, fin, k)
        U = base & ~np.isnan(brut)
        ctx[f"signal_{k}"] = residu(np.nan_to_num(brut), b, pm["secteur"], U)
    return ctx


def contextes(prep: dict, debut: str, fin: str, ks=(5, 10)) -> dict:
    """Tous les contextes hebdomadaires d'une période, à partir des tableaux de backtest.preparer."""
    dates, R = prep["dates"], prep["R"]
    Rc = ecreter(R)
    spx = prep["bm"]["spx"].to_numpy()
    p = D.panel()[["permno", "eom", "date", "me", "dolvol_126d", "rvol_21d", "size_grp", "gics"]]
    p = p[(p["eom"] >= pd.Timestamp(debut) - pd.offsets.MonthEnd(3)) & (p["eom"] <= pd.Timestamp(fin))]
    mois = panel_mensuel(p, prep["permnos"], dates)
    return {f: contexte(R, Rc, spx, dates, f, mois_connu(mois, dates[f]), ks) for f in seances_hebdo(dates, debut, fin)}


# --- Construction de la poche --------------------------------------------------------------------------------

def quotas(compte: np.ndarray, n: int) -> np.ndarray:
    """Lignes par secteur et par jambe : prorata de l'univers, plus forts restes, au plus la moitié du secteur."""
    plafond = compte // 2
    cible = min(n, int(plafond.sum()))
    ideal = cible * compte / compte.sum()
    q = np.minimum(np.floor(ideal).astype(np.int64), plafond)
    while q.sum() < cible:
        q[int(np.argmax(np.where(q < plafond, ideal - q, -np.inf)))] += 1
    return q


def cibles_poche(ctx: dict, nav: float, brut: float, k: int, n: int = N_PAR_JAMBE,
                 max_jours_adv: float = MAX_JOURS_ADV, m=C.MANDAT) -> tuple[np.ndarray, dict]:
    """Poids de la poche : perdants résiduels en long, gagnants en short, neutre en dollars, bêta et secteur."""
    s = ctx[f"signal_{k}"]
    nJ = len(s)
    w = np.zeros(nJ)
    if brut <= 0:
        return w, {}
    pos = brut / 2 / n * nav
    elig = ~np.isnan(s) & (ctx["adv"] * max_jours_adv >= pos)
    sect = ctx["secteur"]
    groupes = np.unique(sect[elig])
    compte = np.array([(elig & (sect == g)).sum() for g in groupes])
    q = quotas(compte, n)
    longs, shorts = [], []
    for g, kg in zip(groupes, q):
        if kg == 0:
            continue
        idx = np.flatnonzero(elig & (sect == g))
        ordre = idx[np.argsort(s[idx], kind="stable")]
        longs += ordre[:kg].tolist()
        shorts += ordre[-kg:].tolist()
    longs, shorts = np.array(longs, dtype=np.int64), np.array(shorts, dtype=np.int64)
    plafond = np.minimum(m.poids_max, max_jours_adv * ctx["adv"] / nav)
    w[longs] = brut / 2 / len(longs)
    w[shorts] = -brut / 2 / len(shorts)
    tenus = np.concatenate([longs, shorts])
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    A = np.vstack([b[tenus], PF.indicatrices_secteur(sect[tenus]).T])
    w[tenus] = PF.ajuster_facteurs(w[tenus], A, plafond[tenus], brut, poids_contrainte=POIDS_CONTRAINTE)
    ecarts = {"net": abs(w.sum()), "beta": abs(w @ b),
              "secteur": max(abs(w[sect == g].sum()) for g in np.unique(sect[tenus]))}
    if max(ecarts.values()) > TOLERANCE_POCHE:
        raise K.Violation(f"poche hebdomadaire : neutralité rompue {ecarts}")
    return w, {"n_long": len(longs), "n_short": len(shorts), "n_elig": int(elig.sum()),
               "beta_ex_ante": float(w @ b), "net": float(w.sum())}


# --- Simulations et mesures ----------------------------------------------------------------------------------

def simuler_ligne(prep: dict, heb: dict, nom: str, fin: str, pp=None) -> dict:
    """Une ligne de LIGNES : F03 seule, poche seule à sa taille, ou les deux."""
    k, part, avec_f03 = LIGNES[nom]
    pp = pp or SR.params_retenue()
    brut_h = part * BRUT
    cibles = (lambda ctx, nav: cibles_poche(ctx, nav, brut_h, k)) if part > 0 else None
    part_m = (1.0 - part) if avec_f03 else 0.0
    return MH.simuler(prep, pp, C.ParamsCouts(), hebdo=heb if part > 0 else {}, cibles_hebdo=cibles,
                      part_mensuelle=part_m, nom=nom, fin=fin)


def mesurer(res: dict) -> dict:
    """IR, bêtas, rotation 9.3, coûts et part des frais d'une simulation."""
    j, rb = res["jour"], res["rebal"]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    rend = 100 * (j["r_brut"] - j["rf"]).mean() * 252
    cout = 100 * j["cout_trading"].sum() / ans
    prog = rb[rb["motif"].str.startswith("programme")]
    sej = res["sejours"]
    fo = pd.DataFrame(res["formations"])
    return {"variante": res["nom"], "IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
            "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
            "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
            "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
            "rend_avant_frais_%/an": rend, "cout_trading_%VL/an": cout,
            "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
            "part_frais": cout / rend if rend > 0 else np.nan,
            "rotation_9.3_%/an": 100 * rb["rotation"].iloc[1:].sum() / ans,
            "rotation_par_reequilibrage_%": 100 * prog["rotation"].iloc[1:].mean(),
            "reequilibrages_par_an": (len(prog) - 1) / ans,
            "detention_jours": float((sej[:, 0] * sej[:, 1]).sum() / sej[:, 1].sum()) if len(sej) else np.nan,
            "lignes_min": int(fo["n"].min()), "lignes_max": int(fo["n"].max()),
            "communs_moyen": float(fo["communs"].mean()), "jours_adv_max": float(fo["jours_adv_max"].max()),
            "gardes_mensuelles": int(fo["garde_mensuelle"].fillna(0).sum()) if "garde_mensuelle" in fo else 0,
            "brut_max": float(fo["brut"].max()), "net_min": float(fo["net"].min()), "net_max": float(fo["net"].max())}


def preparer(periode: str) -> tuple[dict, dict, str]:
    debut, fin, fichier = PERIODES[periode]
    prep = B.preparer(pd.read_parquet(C.SORTIES / fichier), SR.params_retenue().signal, debut=debut)
    return prep, contextes(prep, debut, fin), fin


def lancer(periode: str) -> pd.DataFrame:
    """Toutes les lignes sur une période ; écrit le tableau, les séries quotidiennes et les corrélations."""
    prep, heb, fin = preparer(periode)
    lignes, series = [], {}
    for nom in LIGNES:
        try:
            res = simuler_ligne(prep, heb, nom, fin)
        except K.Violation as e:
            print(f"{nom} refusée par les contrôles : {e}", flush=True)
            lignes.append({"variante": nom, "refus": str(e)})
            continue
        lignes.append({**mesurer(res), "refus": ""})
        series[nom] = res["jour"][["r_net", "r_brut", "cout_trading", "emprunt", "rf", "bench", "spx"]]
        print(pd.DataFrame(lignes[-1:]).drop(columns="refus").round(3).to_string(index=False), flush=True)
    t = pd.DataFrame(lignes)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t.to_csv(SORTIE / f"{periode}.csv", index=False, float_format="%.4f")
    pd.concat({f"{nom}|{c}": s[c] for nom, s in series.items() for c in s.columns}, axis=1).to_parquet(
        SORTIE / f"series_{periode}.parquet")
    correlations(series).to_csv(SORTIE / f"correlations_{periode}.csv", index=False, float_format="%.4f")
    return t


def correlations(series: dict) -> pd.DataFrame:
    """Corrélation de F03 seule avec chaque poche seule : rendement avant frais moins le cash, quotidien et mensuel."""
    out = []
    f03 = series["F03"]
    for nom in ("f-006_retour5", "f-007_retour10"):
        if nom not in series:
            continue
        p = series[nom]
        for quoi, col in (("avant_frais", "r_brut"), ("net", "r_net")):
            a, b = f03[col] - f03["rf"], p[col] - p["rf"]
            am = (1 + f03[col]).groupby(f03.index.to_period("M")).prod() - (1 + f03["rf"]).groupby(f03.index.to_period("M")).prod()
            bm = (1 + p[col]).groupby(p.index.to_period("M")).prod() - (1 + p["rf"]).groupby(p.index.to_period("M")).prod()
            out.append({"poche": nom, "rendement": quoi, "correlation_quotidienne": a.corr(b),
                        "correlation_mensuelle": am.corr(bm), "seances": len(a)})
    return pd.DataFrame(out)


def passe_frais(ligne: pd.Series, borne_beta: float = 0.10) -> bool:
    """Filtre de la poche seule à sa taille : bêtas dans ±0,10, frais au plus la moitié du rendement avant frais."""
    return bool(abs(ligne["beta_quotidien"]) <= borne_beta and abs(ligne["beta_mensuel"]) <= borne_beta
                and ligne["rend_avant_frais_%/an"] > 0
                and ligne["cout_trading_%VL/an"] <= 0.5 * ligne["rend_avant_frais_%/an"])


def choisir(v: pd.DataFrame, borne_beta: float = 0.10, marge_ir: float = 0.10) -> dict:
    """Règle écrite dans JOURNAL.md avant tout calcul : F03 reste, sauf candidat éligible meilleur de 0,10 d'IR net."""
    v = v.set_index("variante")
    ref = float(v.loc["F03", "IR_net"])
    detail = {}
    for c in CANDIDATS:
        p = POCHE_DU_CANDIDAT[c]
        refuse = bool(v.loc[c, "refus"]) if isinstance(v.loc[c, "refus"], str) else False
        refuse = refuse or (isinstance(v.loc[p, "refus"], str) and bool(v.loc[p, "refus"]))
        ok_frais = (not refuse) and passe_frais(v.loc[p], borne_beta)
        ok_beta = (not refuse) and abs(v.loc[c, "beta_quotidien"]) <= borne_beta and abs(v.loc[c, "beta_mensuel"]) <= borne_beta
        detail[c] = {"refus_controles": bool(refuse), "filtre_frais_poche": bool(ok_frais), "betas": bool(ok_beta),
                     "IR_net": None if refuse else float(v.loc[c, "IR_net"])}
    eligibles = {c: d["IR_net"] for c, d in detail.items() if d["filtre_frais_poche"] and d["betas"]}
    choix = "F03"
    if eligibles:
        meilleur = max(eligibles, key=eligibles.get)
        if eligibles[meilleur] >= ref + marge_ir:
            choix = meilleur
    return {"variante": choix, "IR_net_F03": ref, "candidats": detail}


def verifier_choix() -> dict:
    """Le choix écrit est celui que la règle recalcule depuis validation.csv."""
    ecrit = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    recalcule = choisir(pd.read_csv(SORTIE / "validation.csv", keep_default_na=False, na_values=[""]))
    assert recalcule["variante"] == ecrit["variante"], (recalcule["variante"], ecrit["variante"])
    return ecrit


# --- Contrôles -----------------------------------------------------------------------------------------------

def controle_moteur(prep: dict | None = None, fin: str = "2020-12-31") -> float:
    """Le moteur à deux poches, sans poche hebdomadaire, redonne backtest.simuler sur F03 (écart max de VL)."""
    pp = SR.params_retenue()
    if prep is None:
        prep = B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), pp.signal, debut="2019-01-01")
    a = B.simuler(prep, pp, C.ParamsCouts(), nom="F03", fin=fin)["jour"]
    b = MH.simuler(prep, pp, C.ParamsCouts(), nom="F03", fin=fin)["jour"]
    return float(np.max(np.abs(a["nav"].to_numpy() - b["nav"].to_numpy())))


def controle_sans_futur(prep: dict, dates_formation: list[int], ks=(5, 10)) -> int:
    """Remplacer tous les rendements après f-1 (sauf la cotation de f) ne change ni le contexte ni la cible."""
    dates, R = prep["dates"], prep["R"]
    spx = prep["bm"]["spx"].to_numpy()
    p = D.panel()[["permno", "eom", "date", "me", "dolvol_126d", "rvol_21d", "size_grp", "gics"]]
    n = 0
    for f in dates_formation:
        p_f = p[(p["eom"] >= dates[f] - pd.offsets.MonthEnd(3)) & (p["eom"] <= dates[f])]
        mois = panel_mensuel(p_f, prep["permnos"], dates)
        pm = mois_connu(mois, dates[f])
        R2 = R.copy()
        bruit = np.random.default_rng(f).normal(0, 0.5, size=R2[f:].shape).astype(np.float32)
        R2[f:] = np.where(np.isnan(R[f:]), np.nan, bruit)       # mêmes trous : la cotation de f reste la même
        a = contexte(R, ecreter(R), spx, dates, f, pm, ks)
        b = contexte(R2, ecreter(R2), spx, dates, f, pm, ks)
        for cle in ["me_formation", "beta_ex_ante", *[f"signal_{k}" for k in ks]]:
            assert np.array_equal(a[cle], b[cle], equal_nan=True), (dates[f], cle)
        for k in ks:
            wa, _ = cibles_poche(a, 1e9, BRUT, k)
            wb, _ = cibles_poche(b, 1e9, BRUT, k)
            assert np.array_equal(wa, wb), (dates[f], k)
        n += 1
    return n


def signal_a_la_main(prep: dict, f: int, k: int = 5) -> float:
    """Recalcul indépendant du signal d'une formation (pandas, moyenne par secteur puis pente sur le bêta)."""
    dates, R, permnos = prep["dates"], prep["R"], prep["permnos"]
    spx = prep["bm"]["spx"].to_numpy()
    p = D.panel()[["permno", "eom", "date", "me", "dolvol_126d", "rvol_21d", "size_grp", "gics"]]
    p = p[(p["eom"] >= dates[f] - pd.offsets.MonthEnd(3)) & (p["eom"] <= dates[f])]
    pm = mois_connu(panel_mensuel(p, permnos, dates), dates[f])
    ctx = contexte(R, ecreter(R), spx, dates, f, pm, (k,))
    bloc = pd.DataFrame(R[f - k:f].astype(np.float64)).clip(-ECRETAGE, ECRETAGE)
    r5 = (1 + bloc).prod(skipna=False) - 1
    U = ~np.isnan(ctx[f"signal_{k}"])
    df = pd.DataFrame({"r": r5.to_numpy()[U], "b": np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)[U],
                       "g": ctx["secteur"][U]})
    # Frisch-Waugh : centrer r et b dans chaque secteur, puis pente commune
    rc = df["r"] - df.groupby("g")["r"].transform("mean")
    bc = df["b"] - df.groupby("g")["b"].transform("mean")
    attendu = (rc - (rc @ bc) / (bc @ bc) * bc).to_numpy()
    return float(np.max(np.abs(attendu - ctx[f"signal_{k}"][U])))


# --- Validation glissante (information) ----------------------------------------------------------------------

def stats_fenetre(s: pd.DataFrame) -> dict:
    """Mesures de choix d'une série quotidienne recollée (IR net, bêtas, rendement avant frais, frais)."""
    j = s[["rf", "bench", "spx"]]
    s_net = RP.stats_serie(s["r_net"], j)
    ans = len(s) / 252
    return {"IR_net": s_net["ir"], "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"],
            "rend_avant_frais_%/an": 100 * (s["r_brut"] - s["rf"]).mean() * 252,
            "cout_trading_%VL/an": 100 * s["cout_trading"].sum() / ans, "refus": ""}


def glissante() -> pd.DataFrame:
    """Chaque année de 2021 à 2026 choisit par la même règle sur ses deux années précédentes ; séries recollées."""
    sv = pd.read_parquet(SORTIE / "series_validation.parquet")
    st = pd.read_parquet(SORTIE / "series_test.parquet")
    tout = pd.concat([sv, st]).sort_index()

    def serie(df, nom):
        return df[[c for c in df.columns if c.startswith(nom + "|")]].rename(columns=lambda c: c.split("|")[1])
    lignes, morceaux = [], []
    for an in range(2021, 2027):
        fen = tout[(tout.index >= f"{an - 2}-01-01") & (tout.index <= f"{an - 1}-12-31")]
        presentes = [nom for nom in LIGNES if f"{nom}|r_net" in fen.columns]
        v = pd.DataFrame([{"variante": nom, **stats_fenetre(serie(fen, nom))} for nom in presentes])
        ch = choisir(v)["variante"]
        bloc = serie(st[(st.index >= f"{an}-01-01") & (st.index <= f"{an}-12-31")], ch)
        morceaux.append(bloc)
        lignes.append({"annee": an, "choix": ch, "fenetre": f"{an - 2}-{an - 1}"})
    serie = pd.concat(morceaux)
    s = RP.stats_serie(serie["r_net"], serie[["rf", "bench", "spx"]])
    lignes.append({"annee": "2021-2026", "choix": "série recollée", "fenetre": f"IR net {s['ir']:.3f}"})
    t = pd.DataFrame(lignes)
    t.to_csv(SORTIE / "glissante.csv", index=False)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["controle", "validation", "test", "glissante"])
    etape = ap.parse_args().etape
    SORTIE.mkdir(parents=True, exist_ok=True)
    if etape == "controle":
        prep, _, _ = preparer("validation")
        ecart = controle_moteur(prep)
        heb = seances_hebdo(prep["dates"], "2019-01-01", "2020-12-31")
        n = controle_sans_futur(prep, [heb[0], heb[len(heb) // 2], heb[-1]])
        e_sig = signal_a_la_main(prep, heb[len(heb) // 2])
        out = {"ecart_vl_moteur_contre_backtest": ecart, "formations_sans_futur": n, "ecart_signal_a_la_main": e_sig}
        (SORTIE / "controles.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(out)
    elif etape == "validation":
        t = lancer("validation")
        ch = choisir(t)
        ch["ecrit_a"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (SORTIE / "choix.json").write_text(json.dumps(ch, indent=1, ensure_ascii=False), encoding="utf-8")
        print("choix sur la validation :", ch["variante"])
    elif etape == "test":
        if not (SORTIE / "choix.json").exists():
            raise SystemExit("choix.json absent : la validation d'abord")
        debut = time.strftime("%Y-%m-%d %H:%M:%S")
        lancer("test")
        (SORTIE / "test_horodatage.json").write_text(json.dumps({"test_lu_a": debut, "choix": json.loads(
            (SORTIE / "choix.json").read_text(encoding="utf-8"))["variante"]}, indent=1), encoding="utf-8")
    else:
        print(glissante().to_string(index=False))
