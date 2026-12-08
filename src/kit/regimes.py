"""Régimes de marché autour de F03 (règle du 24/10, 22:35, dans JOURNAL.md, commits f2add04 et 8ee461b).

    PYTHONPATH=src uv run python -m kit.regimes signaux      # régime de Markov et momentum des facteurs, toutes formations
    PYTHONPATH=src uv run python -m kit.regimes controles    # point dans le temps sur les vraies données, moteur
    PYTHONPATH=src uv run python -m kit.regimes valider      # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.regimes test         # refuse sans choix.json committé ; une seule lecture
    PYTHONPATH=src uv run python -m kit.regimes information  # part du temps par régime et dates de bascule

Régime de Markov : Hamilton à deux états (moyenne et variance propres à chaque état) sur les rendements quotidiens
du SPY, réestimé à chaque formation sur toutes les séances strictement avant elle ; probabilité filtrée de l'état
agité (plus grande variance) à la dernière séance de la fenêtre.
f-090 : agité, brut divisé par deux ; f-091 : agité, construction f-080 ; f-093 : calme, 100 longs et 250 shorts.
f-092 : construction f-080 si Growth a gagné et Quality perdu sur les douze mois civils avant la formation (Arcana).
Les étapes `signaux`, `controles` et `valider` ne lisent aucun rendement de livre postérieur à 2020-12.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import warnings
from dataclasses import replace
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import neutralite_arcana as NA
from . import optimisation as O
from . import portefeuille as PF
from . import rapport as RP

SORTIE = C.SORTIES / "regimes"
CACHE = C.CACHE / "regimes"
SPY = C.EXTERNES / "SPY_daily.csv"
ARCANA = C.EXTERNES / "arcana" / "facteurs_quotidiens_arcana_us.csv"
REGLE = "JOURNAL.md, régimes de marché, 24/10 22:35 (commit f2add04), précision de 22:40 (commit 8ee461b)"
PERIODES = NA.PERIODES
REFERENCE = "F03"
LIGNES = (REFERENCE, "f-090_moitie", "f-091_agite_f080", "f-092_mom_facteurs", "f-093_asym_calme")
CANDIDATS = LIGNES[1:]
SEUIL = 0.5
DEBUT_SPY = "2015-01-05"
N_LONG_CALME, N_SHORT_CALME = 100, 250
MIN_SEANCES_MOMENTUM = 240
T_MIN, MARGE_IR, BORNE_BETA = 1.5, 0.10, 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an


# --- 1. Signaux -------------------------------------------------------------------------------------------------------

def rendements_spy() -> pd.Series:
    """Rendements quotidiens simples du SPY ajusté, en pour cent, depuis le 5 janvier 2015."""
    s = pd.read_csv(SPY, parse_dates=["date"]).set_index("date")["spy_close_ajuste"].sort_index()
    r = 100 * s.pct_change()
    return r[r.index >= DEBUT_SPY].dropna()


def facteurs_arcana() -> pd.DataFrame:
    """Rendements quotidiens Arcana-US de Growth et Quality (fractions)."""
    f = pd.read_csv(ARCANA, parse_dates=["date"]).set_index("date").sort_index()
    return f[["Growth", "Quality"]]


def modele(y: np.ndarray):
    """Modèle de Hamilton à deux états, moyenne et variance propres à chaque état."""
    import statsmodels.api as sm
    return sm.tsa.MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)


def etat_markov(r: pd.Series, date) -> dict:
    """Régime à la formation `date` : estimation sur les séances strictement avant `date`, probabilité filtrée."""
    fenetre = r[r.index < pd.Timestamp(date)]
    y = fenetre.to_numpy(dtype=float)
    out = {"date": pd.Timestamp(date), "n_markov": len(y),
           "fin_fenetre": fenetre.index[-1] if len(y) else pd.NaT}
    try:
        m = modele(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = m.fit(disp=False, em_iter=50, maxiter=500)
        noms = list(m.param_names)
        sig = np.array([res.params[noms.index(f"sigma2[{i}]")] for i in range(2)])
        mu = np.array([res.params[noms.index(f"const[{i}]")] for i in range(2)])
        ag = int(np.argmax(sig))
        p = float(res.filtered_marginal_probabilities[-1, ag])
        converge = bool(res.mle_retvals.get("converged", False))
        echec = (not converge) or not np.isfinite(p)
        out.update({"p_agite": p, "agite": bool(p > SEUIL) and not echec, "echec_markov": echec,
                    "etat_agite": ag, "mu_calme": mu[1 - ag], "mu_agite": mu[ag],
                    "vol_calme": float(np.sqrt(sig[1 - ag])), "vol_agite": float(np.sqrt(sig[ag])),
                    "params": json.dumps([float(x) for x in res.params])})
    except Exception as e:                          # échec compté, la formation prend F03
        out.update({"p_agite": np.nan, "agite": False, "echec_markov": True, "erreur": repr(e)[:200]})
    return out


def momentum_facteurs(fac: pd.DataFrame, date) -> dict:
    """Rendements composés de Growth et Quality sur les douze mois civils avant le mois de `date`, séances avant `date`."""
    d = pd.Timestamp(date)
    debut = d.to_period("M").to_timestamp() - pd.DateOffset(months=12)
    f = fac[(fac.index >= debut) & (fac.index < d)]
    g, q = ((1 + f["Growth"]).prod() - 1), ((1 + f["Quality"]).prod() - 1)
    assez = len(f) >= MIN_SEANCES_MOMENTUM
    return {"date": d, "n_momentum": len(f), "growth_12m": float(g) if assez else np.nan,
            "quality_12m": float(q) if assez else np.nan,
            "mom_f080": bool(assez and g > 0 and q < 0)}


def calculer_signaux(dates, r: pd.Series | None = None, fac: pd.DataFrame | None = None) -> pd.DataFrame:
    """Les deux signaux pour chaque date de formation."""
    r = rendements_spy() if r is None else r
    fac = facteurs_arcana() if fac is None else fac
    lignes = [{**etat_markov(r, d), **momentum_facteurs(fac, d)} for d in sorted(set(pd.to_datetime(dates)))]
    return pd.DataFrame(lignes).set_index("date")


def dates_formation() -> list:
    """Première séance de chaque mois, de janvier 2017 à août 2026 (calendrier du fichier quotidien)."""
    dates = D.matrice_quotidienne()[0]
    s = pd.Series(dates, index=dates)
    s = s[(s >= "2017-01-01") & (s <= C.FIN_OOS)]
    return list(s.groupby(s.index.to_period("M")).min())


def signaux(recalculer: bool = False) -> pd.DataFrame:
    """Signaux de toutes les formations 2017-2026, gardés dans cache/regimes/ (aucun rendement de livre)."""
    chemin = CACHE / "signaux.parquet"
    if chemin.exists() and not recalculer:
        return pd.read_parquet(chemin)
    s = calculer_signaux(dates_formation())
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    s.to_parquet(tmp)
    os.replace(tmp, chemin)
    return s


# --- 2. Construction ----------------------------------------------------------------------------------------------------

def cibles_modifiees(ctx, w_actuel, nav, pp, m, **changements):
    """F03 avec d'autres paramètres de portefeuille pour cette seule formation."""
    c = {k: v for k, v in ctx.items() if k != "cibles"}
    return PF.cibles(c, w_actuel, nav, replace(pp, **changements), m)


def actif(ligne: str, s: pd.Series) -> bool:
    """Vrai si le régime de la formation change la construction de la ligne."""
    if ligne in ("f-090_moitie", "f-091_agite_f080"):
        return bool(s["agite"])
    if ligne == "f-093_asym_calme":
        return not bool(s["agite"]) and not bool(s["echec_markov"])
    if ligne == "f-092_mom_facteurs":
        return bool(s["mom_f080"])
    return False


def formations_ligne(prep: dict, f080: dict, sig: pd.DataFrame, ligne: str, pp: C.ParamsPortefeuille) -> dict:
    """Contexte de chaque formation selon le régime de sa date ; F03 quand le régime ne change rien."""
    if ligne == REFERENCE:
        return prep
    forms = {}
    for f, ctx in prep["formations"].items():
        d = prep["dates"][f]
        if not actif(ligne, sig.loc[d]):
            forms[f] = ctx
        elif ligne in ("f-091_agite_f080", "f-092_mom_facteurs"):
            forms[f] = f080[f]
        elif ligne == "f-090_moitie":
            forms[f] = {**ctx, "cibles": partial(cibles_modifiees, brut_cible=pp.brut_cible / 2)}
        else:
            forms[f] = {**ctx, "cibles": partial(cibles_modifiees, n_long=N_LONG_CALME, n_short=N_SHORT_CALME)}
    return {**prep, "formations": forms}


def preparer_periode(periode: str) -> tuple[dict, dict]:
    """Préparation de F03 et contextes f-080 de la période (prévisions figées, liens en lecture seule)."""
    prep = B.preparer(NA.predictions(periode), "ridge", debut=PERIODES[periode][0])
    panel = D.panel()[["permno", "eom", "date", "qmj", "ni_me"]]
    return prep, NA.enrichir(prep, "f-080", panel)["formations"]


def simuler_ligne(prep: dict, f080: dict, sig: pd.DataFrame, ligne: str, periode: str) -> dict:
    """Une ligne d'une période ; un refus du code est rendu, pas masqué."""
    pp = O.params_f03()
    p = formations_ligne(prep, f080, sig, ligne, pp)
    dates_f = [prep["dates"][f] for f in sorted(prep["formations"])]
    part = float(np.mean([actif(ligne, sig.loc[d]) for d in dates_f]))
    try:
        res = B.simuler(p, pp, C.ParamsCouts(), nom=ligne, fin=PERIODES[periode][1])
    except K.Violation as e:
        return {"refuse": str(e), "part_actif": part}
    return {"res": res, "refuse": "", "part_actif": part}


# --- 3. Mesures et choix ------------------------------------------------------------------------------------------------

def reunir(series: list[dict]) -> dict:
    """Joint les périodes sans compter deux fois la construction initiale (voir neutralite_arcana.reunir)."""
    return NA.reunir(series)


def mesurer(res: dict, ref: pd.DataFrame | None = None) -> dict:
    """IR, risque, rotation 9.3 hors construction initiale, frais, différence mensuelle avec F03."""
    j = res["jour"]
    s, sb = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    ans = len(j) / 252
    rb = res["rebal"].drop(res["rebal"].index[0])
    delta = t = np.nan
    if ref is not None:
        d = RP.mensuel(j["r_net"]) - RP.mensuel(ref["r_net"])
        delta, t = float(d.mean() * 12), float(ttest_1samp(d, 0).statistic)
    return {"IR_net": s["ir"], "IR_avant_frais": sb["ir"], "IR_cash": s["sharpe"],
            "difference_F03_%_an": 100 * delta, "t_difference_F03": t,
            "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
            "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
            "trading_%/an": 100 * j["cout_trading"].sum() / ans, "emprunt_%/an": 100 * j["emprunt"].sum() / ans,
            "vol_%": 100 * s["vol"], "pire_baisse_%": 100 * s["mdd"], "lignes_min": int(j["n"].min()),
            "lignes_max": int(j["n"].max()), "brut_moyen_%": 100 * float(j["brut"].mean())}


def choisir(t: pd.DataFrame) -> dict:
    """Règle de 22:35 appliquée littéralement : filtres, t >= 1,5, marge de 0,10 sur F03, meilleur IR net."""
    x = t.set_index("ligne")
    ir_ref = float(x.loc[REFERENCE, "IR_net"])
    passes = [n for n in CANDIDATS if n in x.index and not x.loc[n, "refuse"] and
              x.loc[n, "t_difference_F03"] >= T_MIN and
              abs(x.loc[n, "beta_quotidien"]) <= BORNE_BETA and abs(x.loc[n, "beta_mensuel"]) <= BORNE_BETA and
              x.loc[n, "rotation_9.3_%/an"] < ROTATION_MAX and x.loc[n, "IR_net"] >= ir_ref + MARGE_IR]
    ligne = max(passes, key=lambda n: (x.loc[n, "IR_net"], n)) if passes else REFERENCE
    return {"ligne": ligne, "eligibles": passes, "IR_net_F03": ir_ref, "regle": REGLE,
            "periode": "2017-2018 et 2019-2020 regroupés", "test_lu": False}


def ecrire_json(chemin, obj) -> None:
    tmp = chemin.with_name(chemin.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n")
    os.replace(tmp, chemin)


def executer(periode: str, sig: pd.DataFrame) -> dict:
    """Les cinq lignes d'une période, séries gardées dans cache/regimes/."""
    prep, f080 = preparer_periode(periode)
    out = {}
    for ligne in LIGNES:
        r = simuler_ligne(prep, f080, sig, ligne, periode)
        if r.get("res") is not None:
            d = CACHE / "series"
            d.mkdir(parents=True, exist_ok=True)
            r["res"]["jour"].to_parquet(d / f"jour_{periode}_{ligne}.parquet")
            r["res"]["rebal"].to_parquet(d / f"rebal_{periode}_{ligne}.parquet", index=False)
        out[ligne] = r
        print(f"{periode} {ligne} fini {'(refus : ' + r['refuse'] + ')' if r['refuse'] else ''}", flush=True)
    return out


def tableau(par_periode: list[dict]) -> pd.DataFrame:
    """Mesures des lignes sur les périodes jointes ; une ligne refusée une fois est marquée refusée."""
    ref = reunir([p[REFERENCE]["res"] for p in par_periode])["jour"]
    lignes = []
    for nom in LIGNES:
        refus = "; ".join(p[nom]["refuse"] for p in par_periode if p[nom]["refuse"])
        part = float(np.mean([p[nom]["part_actif"] for p in par_periode]))
        if refus:
            lignes.append({"ligne": nom, "refuse": refus, "part_formations_actives": part})
            continue
        rs = reunir([p[nom]["res"] for p in par_periode])
        lignes.append({"ligne": nom, "refuse": "", "part_formations_actives": part,
                       **mesurer(rs, None if nom == REFERENCE else ref)})
    return pd.DataFrame(lignes)


def annuel(res: dict) -> pd.DataFrame:
    """Année par année : rendement net, référence, IR net, bêtas (optimisation.annuel), frais en plus."""
    a = O.annuel(res)
    j = res["jour"]
    frais = j.groupby(j.index.year).apply(lambda x: 100 * (x["cout_trading"].sum() + x["emprunt"].sum()))
    return a.assign(**{"frais_%": a["annee"].map(frais).to_numpy()})


def valider() -> None:
    """2017-2018 et 2019-2020 simulés à part, joints, choix écrit avant toute lecture du test."""
    sig = signaux()
    v = {p: executer(p, sig) for p in ("v1718", "v1920")}
    SORTIE.mkdir(parents=True, exist_ok=True)
    for p in v:
        tableau([v[p]]).to_csv(SORTIE / f"{p}.csv", index=False)
    t = tableau([v["v1718"], v["v1920"]])
    t.to_csv(SORTIE / "regroupe.csv", index=False)
    an = pd.concat([annuel(v[p][n]["res"]).assign(ligne=n) for p in v for n in LIGNES if v[p][n].get("res")])
    an.to_csv(SORTIE / "annuel_2017_2020.csv", index=False)
    controle = json.loads((SORTIE / "controles.json").read_text())
    ir_f03 = float(t.set_index("ligne").loc[REFERENCE, "IR_net"])
    if abs(ir_f03 - controle["IR_F03_attendu"]) > 0.005:
        raise ValueError(f"F03 sur 2017-2020 : {ir_f03:.4f} contre {controle['IR_F03_attendu']} attendu")
    choix = choisir(t)
    choix["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "choix.json", choix)
    print(t.to_string(index=False), flush=True)
    print(choix, flush=True)


def verifier_choix() -> dict:
    """Recalcule le choix depuis regroupe.csv et le compare à choix.json ; config.py doit rester F03."""
    ch = json.loads((SORTIE / "choix.json").read_text())
    t = pd.read_csv(SORTIE / "regroupe.csv", keep_default_na=False, na_values=[""])
    t["refuse"] = t["refuse"].fillna("").astype(str)
    assert choisir(t)["ligne"] == ch["ligne"], (choisir(t)["ligne"], ch["ligne"])
    assert set(t["ligne"]) == set(LIGNES)
    pp = O.params_f03()
    assert abs(pp.brut_cible - 1.90) < 1e-12 and (pp.n_long, pp.n_short) == (136, 135), (pp.n_long, pp.n_short)
    return ch


def test() -> None:
    """Lit le test une seule fois, pour F03 et les quatre candidats, après le choix committé."""
    ch = json.loads((SORTIE / "choix.json").read_text())
    if ch.get("test_lu"):
        raise ValueError("test déjà lu")
    sale = subprocess.run(["git", "status", "--porcelain", "--", "sorties/regimes/choix.json"],
                          capture_output=True, text=True, check=True).stdout
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", "sorties/regimes/choix.json"],
                           capture_output=True, text=True).returncode == 0
    if sale or not suivi:
        raise ValueError("choix.json non committé")
    debut = datetime.now().isoformat(timespec="seconds")
    r = executer("test", signaux())
    t = tableau([r])
    t.to_csv(SORTIE / "test.csv", index=False)
    pd.concat([annuel(r[n]["res"]).assign(ligne=n) for n in LIGNES if r[n].get("res")]).to_csv(
        SORTIE / "test_annuel.csv", index=False)
    ch.update(test_lu=True, test_lu_le=debut)
    ecrire_json(SORTIE / "choix.json", ch)
    ecrire_json(SORTIE / "test_horodatage.json", {"debut": debut, "fin": datetime.now().isoformat(timespec="seconds"),
                                                  "lignes": list(LIGNES)})
    print(t.to_string(index=False), flush=True)


# --- 4. Contrôles -------------------------------------------------------------------------------------------------------

def perturber(x: pd.Series | pd.DataFrame, date) -> pd.Series | pd.DataFrame:
    """Données à partir de `date` (jour compris) changées : signe inversé, triplées, décalées."""
    y = x.copy()
    apres = y.index >= pd.Timestamp(date)
    y.loc[apres] = -3 * y.loc[apres] + 0.01
    return y


def controle_point_dans_le_temps(r: pd.Series, fac: pd.DataFrame, dates) -> list[dict]:
    """Régime et momentum identiques avec les données d'après la formation supprimées ou perturbées."""
    out = []
    for d in pd.to_datetime(dates):
        a, b, c = (etat_markov(x, d) for x in (r, r[r.index < d], perturber(r, d)))
        ma, mb, mc = (momentum_facteurs(x, d) for x in (fac, fac[fac.index < d], perturber(fac, d)))
        for x in (b, c):
            assert x["p_agite"] == a["p_agite"] and x["agite"] == a["agite"], (d, a["p_agite"], x["p_agite"])
        for x in (mb, mc):
            assert x["growth_12m"] == ma["growth_12m"] and x["mom_f080"] == ma["mom_f080"], d
        out.append({"date": str(d.date()), "p_agite": a["p_agite"], "agite": a["agite"],
                    "growth_12m": ma["growth_12m"], "quality_12m": ma["quality_12m"], "mom_f080": ma["mom_f080"]})
    return out


DATES_CONTROLE = ("2018-03-01", "2020-04-01", "2023-06-01")


def controles() -> None:
    """Point dans le temps sur les vraies données, puis moteur : régime toujours calme = F03 à écart de VL nul."""
    r, fac = rendements_spy(), facteurs_arcana()
    pit = controle_point_dans_le_temps(r, fac, DATES_CONTROLE)
    prep, f080 = preparer_periode("v1920")
    sig = signaux()
    calme = sig.assign(agite=False, mom_f080=False, echec_markov=False)
    agite = sig.assign(agite=True, mom_f080=False, echec_markov=False)
    ref = B.simuler(prep, O.params_f03(), C.ParamsCouts(), nom="F03", fin=PERIODES["v1920"][1])["jour"]["nav"]
    ecarts = {}
    for ligne, s in (("f-090_moitie", calme), ("f-091_agite_f080", calme), ("f-093_asym_calme", agite)):
        nav = simuler_ligne(prep, f080, s, ligne, "v1920")["res"]["jour"]["nav"]
        ecarts[ligne] = float((nav / ref - 1).abs().max())
        assert ecarts[ligne] < 1e-9, (ligne, ecarts[ligne])
    out = {"point_dans_le_temps": pit, "moteur_ecart_VL_max": ecarts, "IR_F03_attendu": -1.349,
           "echecs_markov": int(sig["echec_markov"].sum()), "formations": len(sig),
           "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    SORTIE.mkdir(parents=True, exist_ok=True)
    ecrire_json(SORTIE / "controles.json", out)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str), flush=True)


# --- 5. Information, sans choix -----------------------------------------------------------------------------------------

def probabilites_quotidiennes(r: pd.Series, sig: pd.DataFrame) -> pd.DataFrame:
    """Probabilité filtrée de chaque séance avec les paramètres de la dernière estimation mensuelle avant elle."""
    dates = list(sig.index)
    lignes = []
    for i, d in enumerate(dates):
        s = sig.loc[d]
        if s["echec_markov"] or not isinstance(s.get("params"), str):
            continue
        fin = dates[i + 1] if i + 1 < len(dates) else pd.Timestamp(C.FIN_OOS) + pd.Timedelta(days=1)
        y = r[r.index < fin]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = modele(y.to_numpy(dtype=float)).filter(np.array(json.loads(s["params"])))
        p = pd.Series(f.filtered_marginal_probabilities[:, int(s["etat_agite"])], index=y.index)
        p = p[(p.index >= d) & (p.index < fin)]
        lignes.append(pd.DataFrame({"p_agite": p, "estimation": d}))
    return pd.concat(lignes)


def information() -> None:
    """Part des formations et des séances dans chaque état par année, dates de bascule, part de f-092 en f-080."""
    sig = signaux()
    q = probabilites_quotidiennes(rendements_spy(), sig)
    q.to_parquet(CACHE / "probabilites_quotidiennes.parquet")
    an = pd.DataFrame({
        "formations": sig.groupby(sig.index.year).size(),
        "formations_agitees": sig.groupby(sig.index.year)["agite"].sum(),
        "part_formations_agitees_%": 100 * sig.groupby(sig.index.year)["agite"].mean(),
        "part_seances_agitees_%": 100 * (q["p_agite"] > SEUIL).groupby(q.index.year).mean(),
        "p_agite_moyenne": q.groupby(q.index.year)["p_agite"].mean(),
        "part_formations_f092_en_f080_%": 100 * sig.groupby(sig.index.year)["mom_f080"].mean(),
        "echecs_markov": sig.groupby(sig.index.year)["echec_markov"].sum()})
    an.index.name = "annee"
    an.to_csv(SORTIE / "regimes_par_annee.csv")
    etat = sig["agite"].astype(int)
    bascule = sig.loc[etat.diff().fillna(0) != 0, ["p_agite", "agite"]]
    bascule.assign(vers=np.where(bascule["agite"], "agité", "calme")).to_csv(SORTIE / "bascules.csv")
    mom = sig["mom_f080"].astype(int)
    sig.loc[mom.diff().fillna(0) != 0, ["growth_12m", "quality_12m", "mom_f080"]].to_csv(
        SORTIE / "bascules_f092.csv")
    sig.drop(columns=["params"]).to_csv(SORTIE / "signaux.csv")
    print(an.round(2).to_string(), flush=True)
    print(bascule.to_string(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=("signaux", "controles", "valider", "test", "information"))
    etape = a.parse_args().etape
    if etape == "signaux":
        print(signaux(recalculer=True).drop(columns=["params"]).to_string(), flush=True)
    else:
        {"controles": controles, "valider": valider, "test": test, "information": information}[etape]()
