"""Paquet de signaux ajouté d'un coup au Ridge, et construction contre la référence (règle du 24/10 dans JOURNAL.md,
écrite et committée avant tout calcul).

    PYTHONPATH=src uv run python -m kit.paquet_signaux previsions   # contrôle, dix variables, Ridge à 162 variables
    PYTHONPATH=src uv run python -m kit.paquet_signaux validation   # 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.paquet_signaux test         # refuse sans choix.json ; une seule lecture
    PYTHONPATH=src uv run python -m kit.paquet_signaux glissante    # information hors règle, après le test

Lignes, toutes dans la construction de F03 (sorties/retenue.json) :
- F03 : la retenue, signal du Ridge du kit ;
- f-003_paquet : le Ridge du kit sur 147 + 15 variables (3 EDGAR, carte CA0056 et son indicatrice de couverture,
  10 variables en rang dans leur secteur) ;
- f-004_brut200 : brut cible à 199,9 %, garde-fou quotidien à 200 % ;
- f-005_conviction : poids de départ proportionnels au signal neutralisé au lieu de 1 / rvol_21d.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import edgar as ED
from . import modele as M
from . import modele_pistes as MP
from . import rapport as RP

SORTIE = C.SORTIES / "paquet_signaux"
CACHE = C.CACHE / "paquet_signaux"
CARTE = C.KIT / "donnees_carbon_arc" / "CA0056"
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}
ALPHAS_RIDGE = (10.0 ** np.arange(-1, 8.1, 0.1)) * 0.5     # grille de modele.walk_forward
BORNE_BETA = 0.10
MARGE_IR = 0.10
DELAI_CARTE_JOURS = 3
SEMAINES = 4
DECALAGE_AN_JOURS = 364
N_SECTEUR = 10
PLANCHER_CONVICTION = 0.10       # fraction de la médiane de la jambe
VARIABLES_EDGAR = ("sue_bpa", "sue_ca", "croissance_ca")
VARIABLES_CARTE = ("carte_croissance_1an", "carte_couvert")
REFERENCE = "F03"
LIGNES = {
    REFERENCE: {"signal": "ridge", "pp": {}, "conviction": False},
    "f-003_paquet": {"signal": "paquet", "pp": {}, "conviction": False},
    "f-004_brut200": {"signal": "ridge", "pp": {"brut_cible": 1.999, "brut_garde": 2.00}, "conviction": False},
    "f-005_conviction": {"signal": "ridge", "pp": {}, "conviction": True},
}
CANDIDATS = tuple(n for n in LIGNES if n != REFERENCE)


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# --- 1. Variables ----------------------------------------------------------------------------------------------------

def rang_dense(b: np.ndarray) -> np.ndarray:
    """Rang dense dans [-1, 1], trous comblés par la médiane du bloc (0 si tout manque), comme modele.rangs_mensuels."""
    b = np.asarray(b, dtype=np.float64)
    if not np.isfinite(b).any():
        return np.zeros(len(b))
    b = np.where(np.isfinite(b), b, np.nanmedian(b))
    u, inv = np.unique(b, return_inverse=True)
    mx = len(u) - 1
    return (inv / mx * 2 - 1) if mx > 0 else np.zeros(len(b))


def par_groupe(x: np.ndarray, groupes: list[np.ndarray], fn) -> np.ndarray:
    """Applique fn à chaque groupe défini par les clés (mois, ou mois et secteur)."""
    out = np.zeros(len(x), dtype=np.float32)
    idx = pd.DataFrame({f"g{k}": g for k, g in enumerate(groupes)}).groupby(
        [f"g{k}" for k in range(len(groupes))], sort=False).indices
    for _, i in idx.items():
        out[i] = fn(x[i])
    return out


def colonnes_panel(cles: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Colonnes du panel alignées sur les clés de modele.rangs_mensuels (même ordre)."""
    p = D.panel()[["permno", "eom"] + colonnes].copy()
    p["eom"] = pd.to_datetime(p["eom"]).astype(cles["eom"].dtype)
    m = cles[["permno", "eom"]].merge(p, on=["permno", "eom"], how="left", validate="one_to_one")
    if len(m) != len(cles):
        raise ValueError("panel et clés des rangs ne s'alignent pas")
    return m


def secteur2(gics) -> np.ndarray:
    """Secteur GICS à 2 chiffres ; 0 quand il manque (un groupe à part)."""
    s = pd.Series(gics).astype(str).str[:2]
    return pd.to_numeric(s, errors="coerce").fillna(0).astype(np.int16).to_numpy()


def edgar_brut(cles: pd.DataFrame) -> pd.DataFrame:
    """Les trois variables EDGAR du mois t (surprise_edgar.construire), alignées sur les clés, et leurs dates connues."""
    sm = pd.read_parquet(ED.DERIVES / "surprise_mensuelle.parquet")
    sm["eom"] = pd.to_datetime(sm["eom"]).astype(cles["eom"].dtype)
    garde = ["permno", "eom", "date"] + [c for v in VARIABLES_EDGAR for c in (v, f"connue_{v}")]
    m = cles[["permno", "eom"]].merge(sm[garde], on=["permno", "eom"], how="left", validate="one_to_one")
    for v in VARIABLES_EDGAR:
        c = m[f"connue_{v}"]
        if (c.notna() & (c > m["date"])).any():
            raise K.Violation(f"{v} : une valeur déposée après la dernière séance du mois")
    return m


def lire_carte() -> pd.DataFrame:
    """Dépenses hebdomadaires par ticker, deux modes additionnés (date = vendredi de la semaine)."""
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(CARTE / "hebdomadaire_*.parquet")))],
                  ignore_index=True)
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[ns]")
    return d.groupby(["ticker", "date"], as_index=False)["depense"].sum()


def croissance_carte(hebdo: pd.DataFrame, derniere_seance: pd.Series) -> pd.DataFrame:
    """Par (ticker, mois) : log du rapport entre les quatre dernières semaines connues à la dernière séance du mois
    (vendredi + 3 jours au plus tard ce jour-là) et les quatre mêmes semaines 52 semaines plus tôt, huit présentes."""
    large = hebdo.pivot_table(index="date", columns="ticker", values="depense", aggfunc="sum")
    vendredis = large.index
    lignes = []
    for eom, jour in derniere_seance.items():
        limite = pd.Timestamp(jour) - pd.Timedelta(days=DELAI_CARTE_JOURS)
        connus = vendredis[vendredis <= limite]
        if len(connus) == 0:
            continue
        der = connus.max()
        recents = [der - pd.Timedelta(days=7 * k) for k in range(SEMAINES)]
        anciens = [x - pd.Timedelta(days=DECALAGE_AN_JOURS) for x in recents]
        if not all(x in large.index for x in recents + anciens):
            continue
        a, b = large.loc[recents], large.loc[anciens]
        ok = a.notna().all() & b.notna().all()
        sa, sb = a.sum(), b.sum()
        ok &= (sa > 0) & (sb > 0)
        g = np.log(sa[ok] / sb[ok])
        lignes.append(pd.DataFrame({"ticker": g.index, "eom": eom, "croissance": g.to_numpy(),
                                    "derniere_semaine": der, "connue": der + pd.Timedelta(days=DELAI_CARTE_JOURS)}))
    if not lignes:
        return pd.DataFrame(columns=["ticker", "eom", "croissance", "derniere_semaine", "connue"])
    return pd.concat(lignes, ignore_index=True)


def carte_brut(cles: pd.DataFrame) -> pd.DataFrame:
    """Croissance d'un an de la carte et indicatrice de couverture, rattachées par le ticker du panel du mois t."""
    p = colonnes_panel(cles, ["date", "ticker"])
    der = p.groupby("eom")["date"].max()
    corr = pd.read_parquet(CARTE / "correspondance_ticker_permno.parquet")
    corr = corr[~corr["ticker_multi_permno"] & ~corr["permno_multi_ticker"]][["T", "permno"]].drop_duplicates()
    g = croissance_carte(lire_carte(), der)
    g = g[g["ticker"].isin(set(corr["T"]))]
    m = p.merge(corr, left_on=["ticker", "permno"], right_on=["T", "permno"], how="left")
    m = m.merge(g.rename(columns={"ticker": "T"}), on=["T", "eom"], how="left")
    if len(m) != len(cles):
        raise ValueError("carte : rattachement non unique")
    if (m["connue"].notna() & (m["connue"] > m.groupby("eom")["date"].transform("max"))).any():
        raise K.Violation("carte : une semaine connue après la dernière séance du mois")
    return m[["permno", "eom", "date", "croissance", "derniere_semaine", "connue"]]


def colonnes_ajoutees(cles: pd.DataFrame, dix: list[str]) -> tuple[np.ndarray, list[str], dict]:
    """Les quinze colonnes de f-003_paquet, en rangs comme le kit, et leur couverture."""
    eom = cles["eom"].to_numpy()
    e = edgar_brut(cles)
    cols, noms = [], []
    for v in VARIABLES_EDGAR:
        cols.append(par_groupe(e[v].to_numpy(np.float64), [eom], rang_dense))
        noms.append(v)
    k = carte_brut(cles)
    couvert = k["croissance"].notna().to_numpy()
    x = k["croissance"].to_numpy(np.float64)

    def rang_couverts(b):
        ok = np.isfinite(b)
        out = np.zeros(len(b))
        if ok.sum() >= 2:
            out[ok] = rang_dense(b[ok])
        return out

    cols.append(par_groupe(x, [eom], rang_couverts))
    noms.append(VARIABLES_CARTE[0])
    cols.append(couvert.astype(np.float32))
    noms.append(VARIABLES_CARTE[1])
    p = colonnes_panel(cles, ["gics"] + dix)
    sect = secteur2(p["gics"].to_numpy())
    for v in dix:
        cols.append(par_groupe(p[v].to_numpy(np.float64), [eom, sect], rang_dense))
        noms.append(f"{v}_secteur")
    annee = pd.to_datetime(cles["eom"]).dt.year.to_numpy()
    couverture = {"edgar_" + v: {int(a): float(np.mean(e[v].notna().to_numpy()[annee == a])) for a in np.unique(annee)}
                  for v in VARIABLES_EDGAR}
    couverture["carte"] = {int(a): float(np.mean(couvert[annee == a])) for a in np.unique(annee)}
    return np.column_stack(cols).astype(np.float32), noms, couverture


# --- 2. Ridge du kit, coefficients gardés ---------------------------------------------------------------------------

def fenetres(cles: pd.DataFrame, annee: int):
    d = C.decoupage(annee)
    mc = cles["eom"] + pd.offsets.MonthEnd(1)
    tr = ((mc >= d["train_debut"]) & (mc <= d["train_fin"])).to_numpy()
    va = ((mc >= d["val_debut"]) & (mc <= d["val_fin"])).to_numpy()
    te = ((mc >= d["test_debut"]) & (mc <= d["test_fin"])
          & (cles["eom"] <= pd.Timestamp(C.FIN_OOS) - pd.offsets.MonthEnd(1))).to_numpy()
    return tr, va, te, d


def ridge(cles: pd.DataFrame, X: np.ndarray, noms: list[str], nom: str):
    """Ridge du kit (modele.walk_forward) ; renvoie prévisions de validation (coefficients de 2021), de test,
    journal des pénalités et coefficients standardisés de chaque estimation."""
    y = cles["ret_exc_lead1m"].to_numpy(np.float64)
    connu = ~np.isnan(y)
    val, tests, journal, coefs = None, [], [], {}
    for annee in C.ANNEES_TEST:
        f_tr, va_tous, te, d = fenetres(cles, annee)
        tr, va = f_tr & connu, va_tous & connu
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        ymoy = y[tr].mean()
        G, Xy = M._gram(Xtr, y[tr] - ymoy)
        del Xtr
        vp, V = np.linalg.eigh(G)
        Vxy = V.T @ Xy
        cand = [V @ (Vxy / (vp + a)) for a in ALPHAS_RIDGE]
        mse = [np.mean((y[va] - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in cand]
        k = int(np.argmin(mse))
        coef = cand[k].astype(np.float32)

        def prevoir(lignes):
            return ((X[lignes] - mu) / sd).astype(np.float32) @ coef + ymoy

        tests.append(pd.DataFrame({"permno": cles.loc[te, "permno"].to_numpy(), "eom": cles.loc[te, "eom"].to_numpy(),
                                   "prevision": prevoir(te)}))
        if annee == C.ANNEES_TEST[0]:
            val = pd.DataFrame({"permno": cles.loc[va_tous, "permno"].to_numpy(),
                                "eom": cles.loc[va_tous, "eom"].to_numpy(), "prevision": prevoir(va_tous)})
        coefs[annee] = dict(zip(noms, cand[k].tolist()))
        journal.append({"modele": nom, "annee_test": annee, "alpha": float(ALPHAS_RIDGE[k]), "mse_val": float(mse[k]),
                        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())})
    return val, pd.concat(tests, ignore_index=True), journal, coefs


def ecart_au_kit(val: pd.DataFrame, test: pd.DataFrame) -> float:
    """Plus grand écart entre une prévision réécrite et la colonne ridge des prévisions du kit."""
    ecarts = []
    for p, nom in [(val, "predictions_validation.parquet"), (test, "predictions.parquet")]:
        kit = pd.read_parquet(C.SORTIES / nom, columns=["permno", "eom", "ridge"])
        kit["eom"] = pd.to_datetime(kit["eom"]).astype("datetime64[ns]")
        m = p.assign(eom=pd.to_datetime(p["eom"]).astype("datetime64[ns]")).merge(
            kit, on=["permno", "eom"], how="inner", validate="one_to_one")
        if len(m) != len(kit):
            raise ValueError(f"{nom} : {len(m)} lignes communes sur {len(kit)}")
        ecarts.append(float(np.abs(m["prevision"] - m["ridge"]).max()))
    return max(ecarts)


def dix_variables(coefs_2021: dict) -> list[str]:
    """Les N_SECTEUR variables de plus grand coefficient standardisé absolu dans l'estimation de 2021."""
    return [k for k, _ in sorted(coefs_2021.items(), key=lambda kv: -abs(kv[1]))[:N_SECTEUR]]


def previsions() -> dict:
    """Contrôle du Ridge réécrit, liste des dix variables, puis Ridge à 162 variables ; tout en cache."""
    if (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json existe : les prévisions sont figées")
    SORTIE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cles, X, caracs = M.rangs_mensuels()
    cles = cles.copy()
    cles["eom"] = pd.to_datetime(cles["eom"]).astype("datetime64[ns]")
    trace("contrôle : Ridge réécrit sur les 147 variables")
    v0, t0, j0, c0 = ridge(cles, X, caracs, "controle_147")
    ecart = ecart_au_kit(v0, t0)
    if ecart > 1e-5:
        raise ValueError(f"le Ridge réécrit ne redonne pas le kit : {ecart:.2e}")
    dix = dix_variables(c0[C.ANNEES_TEST[0]])
    (SORTIE / "dix_variables.json").write_text(json.dumps(
        {"variables": dix, "poids": {v: abs(c0[C.ANNEES_TEST[0]][v]) for v in dix},
         "estimation": "2021 (mois cibles d'entraînement 2015-02 à 2018-12)", "ecrit_le": datetime.now().isoformat(
             timespec="seconds")}, ensure_ascii=False, indent=1), encoding="utf-8")
    trace(f"contrôle : écart au kit {ecart:.1e} ; dix variables {dix}")
    Xa, noms_a, couverture = colonnes_ajoutees(cles, dix)
    X162 = np.column_stack([X, Xa])
    del X
    v, t, j, c = ridge(cles, X162, caracs + noms_a, "paquet_162")
    del X162
    for periode, p in [("validation", v), ("test", t)]:
        p.rename(columns={"prevision": "paquet"}).to_parquet(CACHE / f"paquet_{periode}.parquet", index=False)
    pd.DataFrame(j0 + j).to_csv(SORTIE / "ridge_penalites.csv", index=False, float_format="%.6g")
    lignes = []
    for annee, cs in c.items():
        rang = {k: r for r, (k, _) in enumerate(sorted(cs.items(), key=lambda kv: -abs(kv[1])), start=1)}
        for nm in noms_a:
            lignes.append({"annee_test": annee, "variable": nm, "coef_standardise": cs[nm], "rang_sur_162": rang[nm],
                           "coef_abs_median_des_147": float(np.median([abs(cs[x]) for x in caracs]))})
    pd.DataFrame(lignes).to_csv(SORTIE / "coefficients.csv", index=False, float_format="%.6g")
    controles = {"ecart_max_au_kit": ecart, "colonnes_ajoutees": noms_a, "couverture_par_annee": couverture}
    (SORTIE / "controles.json").write_text(json.dumps(controles, ensure_ascii=False, indent=1), encoding="utf-8")
    trace("Ridge à 162 variables écrit")
    return controles


# --- 3. Signaux, IC et simulations ----------------------------------------------------------------------------------

def signaux(periode: str) -> pd.DataFrame:
    source = "predictions_validation.parquet" if periode == "validation" else "predictions.parquet"
    base = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge", "ret_exc_lead1m"]]
    base["eom"] = pd.to_datetime(base["eom"]).astype("datetime64[ns]")
    p = pd.read_parquet(CACHE / f"paquet_{periode}.parquet")
    p["eom"] = pd.to_datetime(p["eom"]).astype("datetime64[ns]")
    s = base.merge(p, on=["permno", "eom"], how="left", validate="one_to_one")
    if s["paquet"].isna().any():
        raise ValueError(f"{periode} : prévisions du paquet manquantes")
    return s


def ic(sig: pd.DataFrame, periode: str) -> pd.DataFrame:
    """IC de rang moyen mensuel des deux signaux contre ret_exc_lead1m, tout l'univers et vendable (≥ 500 M$)."""
    me = D.panel()[["permno", "eom", "me"]].copy()
    me["eom"] = pd.to_datetime(me["eom"]).astype("datetime64[ns]")
    d = sig.merge(me, on=["permno", "eom"], how="left", validate="one_to_one")
    out = []
    for col in ("ridge", "paquet"):
        ligne = {"periode": periode, "signal": col}
        for univ, m in [("tout", np.ones(len(d), dtype=bool)), ("vendable", (d["me"] >= C.MANDAT.plancher_short_me).to_numpy())]:
            x = MP.ic_mensuel(d.loc[m, "eom"], d.loc[m, col], d.loc[m, "ret_exc_lead1m"])
            ligne[f"IC_{univ}"] = float(x.mean())
            ligne[f"IC_{univ}_t"] = float(x.mean() / x.std() * np.sqrt(len(x)))
        out.append(ligne)
    return pd.DataFrame(out)


def poids_conviction(s: np.ndarray, longs: np.ndarray, shorts: np.ndarray, ctx: dict) -> np.ndarray:
    """Poids de départ proportionnels au signal neutralisé (sens x s), plancher à 10 % de la médiane de la jambe."""
    out = np.ones(len(s))
    for jambe, sens in ((longs, 1.0), (shorts, -1.0)):
        if len(jambe) == 0:
            continue
        c = sens * s[jambe]
        med = float(np.nanmedian(c))
        if not med > 0:
            continue
        out[jambe] = np.maximum(np.nan_to_num(c, nan=0.0), PLANCHER_CONVICTION * med)
    return out


def params(ligne: str) -> C.ParamsPortefeuille:
    from .secteur_risque import params_retenue
    return replace(params_retenue(), **LIGNES[ligne]["pp"])


def mesurer(res: dict) -> dict:
    from .shorts_resultats import resume
    j = res["jour"]
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    ans = len(j) / 252
    return {**resume(res), "IR_cash_net": s_net["sharpe"], "IR_cash_avant_couts": s_brut["sharpe"],
            "rendement_net_%/an": 100 * s_net["tcac"], "brut_moyen_%": 100 * j["brut"].mean(),
            "brut_max_%": 100 * j["brut"].max(), "rotation_garde_%/an": 100 * res["rebal"].loc[
                res["rebal"]["motif"] == "garde", "rotation"].sum() / ans}


def garder_series(res: dict, periode: str, ligne: str) -> None:
    d = CACHE / "series"
    d.mkdir(parents=True, exist_ok=True)
    res["jour"][["r_net", "r_brut", "rf", "bench", "spx", "cout_trading", "emprunt", "nav"]].to_parquet(
        d / f"jour_{periode}_{ligne}.parquet")
    res["rebal"].to_parquet(d / f"rebal_{periode}_{ligne}.parquet", index=False)


def ecrire_atomique(t: pd.DataFrame, chemin) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    os.replace(tmp, chemin)


def lancer(periode: str) -> pd.DataFrame:
    """Toutes les lignes d'une période ; chaque ligne est écrite dès qu'elle finit ; un refus des contrôles est noté."""
    chemin = SORTIE / f"{periode}.csv"
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=["periode", "ligne"])
    sig = signaux(periode)
    debut, fin = PERIODES[periode]
    preps = {}
    for nom, d in LIGNES.items():
        if (t["ligne"] == nom).any():
            continue
        ligne = {"periode": periode, "ligne": nom, "statut": "référence" if nom == REFERENCE else "candidat"}
        t0 = time.time()
        col = d["signal"]
        if col not in preps:
            preps[col] = B.preparer(sig[["permno", "eom", col]], col, debut=debut)
        prep = preps[col]
        if d["conviction"]:
            prep = {**prep, "formations": {f: {**ctx, "poids_depart": poids_conviction}
                                           for f, ctx in prep["formations"].items()}}
        try:
            res = B.simuler(prep, params(nom), C.ParamsCouts(), nom=nom, fin=fin)
            ligne.update(mesurer(res), note="")
            garder_series(res, periode, nom)
        except K.Violation as e:
            ligne["note"] = f"refusé par les contrôles : {e}"
        ligne["secondes"] = round(time.time() - t0, 1)
        t = pd.concat([t, pd.DataFrame([ligne])], ignore_index=True)
        ecrire_atomique(t, chemin)
        print(t.iloc[[-1]].reindex(columns=["ligne", "IR_net", "IR_cash_net", "IR_avant_couts", "beta_quotidien",
                                            "beta_mensuel", "rotation_9.3_%/an", "cout_trading_%VL/an", "vol_livre_%",
                                            "note"]).round(3).to_string(index=False), flush=True)
    return t


def choisir(v: pd.DataFrame, borne_beta: float = BORNE_BETA, marge_ir: float = MARGE_IR) -> dict:
    """Règle du 24/10 : bêtas dans ±borne, rotation 9.3 sous le seuil, pas de refus ; le meilleur IR net remplace F03
    s'il la bat d'au moins `marge_ir`."""
    t = v.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index or pd.isna(t.loc[c].get("IR_net", np.nan)):
            choix["candidats"][c] = {"passe": False, "note": str(t.loc[c, "note"]) if c in t.index else "absent"}
            continue
        r = t.loc[c]
        dc = {"IR_net": float(r["IR_net"]), "beta_quotidien": float(r["beta_quotidien"]),
              "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"])}
        dc["passe"] = bool(abs(dc["beta_quotidien"]) <= borne_beta and abs(dc["beta_mensuel"]) <= borne_beta
                           and dc["rotation"] < 100 * C.ROTATION_MAX_ANNUELLE)
        choix["candidats"][c] = dc
        if dc["passe"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["ligne"] = meilleur
    return choix


def empreinte(chemin) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def validation() -> dict:
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    t = lancer("validation")
    ic(signaux("validation"), "validation").to_csv(SORTIE / "ic_validation.csv", index=False, float_format="%.5f")
    choix = choisir(t)
    choix.update(regle="JOURNAL.md, paquet de signaux et construction, 24/10", periode_de_choix="validation 2019-01 à 2020-12",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def verifier_choix() -> dict:
    """choix.json suit la règle recalculée sur validation.csv, qui n'a pas changé, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    recalcule = choisir(pd.read_csv(SORTIE / "validation.csv"))
    if recalcule["ligne"] != choix["ligne"]:
        raise AssertionError(f"la règle donne {recalcule['ligne']}, choix.json dit {choix['ligne']}")
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
        if not (h["lu_le"] >= choix["ecrit_le"] and h["choix_ecrit_le"] == choix["ecrit_le"]):
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


def test() -> pd.DataFrame:
    f_choix = SORTIE / "choix.json"
    if not f_choix.exists():
        raise SystemExit("choix.json absent : la validation d'abord")
    choix = verifier_choix()
    f_h = SORTIE / "test_horodatage.json"
    if not f_h.exists():
        f_h.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                   "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
    t = lancer("test")
    ic(signaux("test"), "test").to_csv(SORTIE / "ic_test.csv", index=False, float_format="%.5f")
    return t


# --- 4. Validation glissante (information, après le test) -----------------------------------------------------------

def series(ligne: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = CACHE / "series"
    jv, jt = (pd.read_parquet(d / f"jour_{p}_{ligne}.parquet") for p in ("validation", "test"))
    rv, rt = (pd.read_parquet(d / f"rebal_{p}_{ligne}.parquet") for p in ("validation", "test"))
    return pd.concat([jv, jt]), pd.concat([rv.iloc[1:], rt.iloc[1:]], ignore_index=True)


def glissante() -> dict:
    """Chaque année de test choisit, par la règle, sur ses deux années précédentes ; information hors règle."""
    if not (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("information hors règle : seulement après la lecture du test")
    tv = pd.read_csv(SORTIE / "test.csv")
    lignes = [l for l in LIGNES if l in set(tv.loc[tv["IR_net"].notna(), "ligne"])]
    S = {l: series(l) for l in lignes}
    annees, morceaux, fen_tout = [], [], []
    for annee in range(2021, 2027):
        fen = []
        for l in lignes:
            j, rb = S[l]
            jj = j[(j.index.year >= annee - 2) & (j.index.year <= annee - 1)]
            rr = rb[(pd.to_datetime(rb["date"]).dt.year >= annee - 2) & (pd.to_datetime(rb["date"]).dt.year <= annee - 1)]
            s = RP.stats_serie(jj["r_net"], jj)
            fen.append({"ligne": l, "IR_net": s["ir"], "beta_quotidien": s["beta_j"], "beta_mensuel": s["beta_m"],
                        "rotation_9.3_%/an": 100 * rr["rotation"].sum() / (len(jj) / 252), "note": ""})
        v = pd.DataFrame(fen)
        ch = choisir(v)
        fen_tout.append(v.assign(annee=annee, choisie=v["ligne"] == ch["ligne"]))
        j = S[ch["ligne"]][0]
        morceaux.append(j[j.index.year == annee])
        annees.append({"annee": annee, "ligne_choisie": ch["ligne"], "meilleur_candidat": ch["meilleur_candidat"]})
    j = pd.concat(morceaux)
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    out = {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"], "IR_cash_net": s_net["sharpe"],
           "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"], "annees": annees,
           "note": "information hors règle ; un changement de livre au 1er janvier n'est pas simulé"}
    (SORTIE / "glissante.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.concat(fen_tout, ignore_index=True).to_csv(SORTIE / "glissante_fenetres.csv", index=False, float_format="%.4f")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["previsions", "validation", "test", "glissante"])
    e = a.parse_args().etape
    {"previsions": previsions, "validation": validation, "test": test, "glissante": glissante}[e]()
