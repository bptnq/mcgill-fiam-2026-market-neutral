"""Univers liquide : apprendre et trader sur les mêmes grandes capitalisations (règle du 24/10, JOURNAL.md).

Hypothèse : un fonds d'un milliard ne trade que des grandes capitalisations, et un modèle appris sur tout
l'univers apprend des relations qui ne valent pas là où il trade. Deux univers, connus à la fin du mois t :
- liquide_2md : me du mois t d'au moins 2 000 M$ et volume quotidien moyen du mois t (dolvol / séances du mois)
  d'au moins quatre lignes moyennes de la retenue sur le capital initial (1,90 x 1 Md$ / 271 = 7,0 M$) ;
- top1000 : les 1 000 plus grosses capitalisations me du mois t.
Pour chacun, le Ridge du kit est réentraîné sur l'univers seul (rangs refaits dans l'univers) et le livre retenu
est construit dans l'univers. Étapes, dans cet ordre ; chacune reprend là où elle s'est arrêtée :

    PYTHONPATH=src uv run python -m kit.univers_liquide univers      # taille des univers par année
    PYTHONPATH=src uv run python -m kit.univers_liquide previsions   # Ridge réentraîné par univers, contrôle du Ridge
    PYTHONPATH=src uv run python -m kit.univers_liquide validation   # 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.univers_liquide test         # refuse sans choix.json ; toutes les lignes ensemble
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import attribution as AT
from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import modele as M
from . import modele_pistes as MP
from . import rapport as RP
from .balayage import batterie_trop_basse
from .secteur_risque import params_retenue

SORTIE = C.SORTIES / "univers_liquide"
CACHE = C.CACHE / "univers_liquide"
ME_MIN = 2000.0                 # M$, capitalisation du mois t
TOP_N = 1000
UNIVERS = ("liquide_2md", "top1000")
# ligne -> (signal, univers de trading) ; None = tout l'univers du kit
LIGNES = {
    "retenue": ("actuelle", None),
    "liquide_2md": ("liquide_2md", "liquide_2md"),
    "top1000": ("top1000", "top1000"),
    "actuelle_dans_liquide_2md": ("actuelle", "liquide_2md"),
    "actuelle_dans_top1000": ("actuelle", "top1000"),
}
CANDIDATS = ("liquide_2md", "top1000")       # les lignes « actuelle_dans_* » informent, elles ne concourent pas
BORNE_BETA = 0.10
MARGE_IR = 0.10
PERIODES = MP.PERIODES


def seuil_volume(n_lignes: int | None = None, max_jours_adv: float | None = None) -> float:
    """Volume quotidien (dollars) sous lequel une ligne moyenne de la retenue dépasserait max_jours_adv jour de volume."""
    r = json.loads((C.SORTIES / "retenue.json").read_text(encoding="utf-8"))
    n = n_lignes or int(r["n_long"]) + int(r["n_short"])
    jours = max_jours_adv or float(r["max_jours_adv"])
    return C.ParamsPortefeuille().brut_cible * C.MANDAT.capital_initial / n / jours


# --- 1. Univers ---------------------------------------------------------------------------------------
def seances_par_mois(dates: pd.DatetimeIndex) -> pd.Series:
    """Nombre de séances du fichier quotidien dans chaque mois civil, indexé par la fin de mois."""
    fins = pd.DatetimeIndex(dates).to_period("M").to_timestamp(how="end").normalize()
    return pd.Series(1, index=fins).groupby(level=0).sum()


def definir_univers(t: pd.DataFrame, seances: pd.Series, me_min: float = ME_MIN, adv_min: float | None = None,
                    top_n: int = TOP_N) -> pd.DataFrame:
    """Appartenance aux deux univers de chaque ligne (permno, eom, me, dolvol), avec les seules données du mois t."""
    adv_min = seuil_volume() if adv_min is None else adv_min
    out = t[["permno", "eom"]].copy()
    n_seances = pd.Series(t["eom"]).map(seances).to_numpy(dtype=np.float64)
    out["adv21"] = t["dolvol"].to_numpy(dtype=np.float64) / n_seances
    me = t["me"].to_numpy(dtype=np.float64)
    out["liquide_2md"] = (me >= me_min) & (out["adv21"].to_numpy() >= adv_min)
    # rang de capitalisation dans le mois, la plus grosse d'abord ; à égalité, le plus petit permno
    ordre = pd.DataFrame({"eom": t["eom"].to_numpy(), "me": me, "permno": t["permno"].to_numpy()})
    ordre = ordre.sort_values(["eom", "me", "permno"], ascending=[True, False, True], na_position="last")
    k = np.empty(len(t), dtype=np.int64)
    k[ordre.index.to_numpy()] = ordre.groupby("eom").cumcount().to_numpy()
    out["top1000"] = (k < top_n) & ~np.isnan(me)
    return out


def univers(force: bool = False) -> pd.DataFrame:
    """Univers de chaque ligne du panel, dans l'ordre de cache/rangs_cles.parquet."""
    f = CACHE / "univers.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    cles, _, _ = M.rangs_mensuels()
    p = D.panel()[["permno", "eom", "date", "me", "dolvol_126d"]]
    if not (p["permno"].to_numpy() == cles["permno"].to_numpy()).all() or not (p["eom"] == cles["eom"]).all():
        raise ValueError("panel et rangs_cles ne sont pas dans le même ordre")
    dv = D.lire_parquet(C.CHARS, ["permno", "eom", "dolvol"])
    dv["eom"] = pd.to_datetime(dv["eom"])
    dv["permno"] = dv["permno"].astype(np.int64)
    t = p.merge(dv, on=["permno", "eom"], how="left", validate="one_to_one")
    dates, _, _, _ = D.matrice_quotidienne()
    seances = seances_par_mois(dates)
    if pd.Series(t["eom"].unique()).map(seances).isna().any():
        raise ValueError("un mois du panel n'a aucune séance dans le fichier quotidien")
    t = t.reset_index(drop=True)
    u = definir_univers(t, seances)
    u["me"] = t["me"].to_numpy()
    u["dolvol_126d"] = t["dolvol_126d"].to_numpy()
    CACHE.mkdir(parents=True, exist_ok=True)
    u.to_parquet(f, index=False)
    return u


def taille_univers(u: pd.DataFrame) -> pd.DataFrame:
    """Par année du mois t : titres par mois en moyenne, titres distincts, part de la capitalisation, seuil du top 1000."""
    u = u.assign(annee=pd.to_datetime(u["eom"]).dt.year, me0=np.nan_to_num(u["me"].to_numpy(dtype=np.float64)))
    u["vendable"] = u["me"] >= C.MANDAT.plancher_short_me
    u["capacite_kit"] = u["dolvol_126d"] >= seuil_volume()         # filtre du moteur, au capital initial
    u["les_deux"] = u["liquide_2md"] & u["top1000"]
    lignes = []
    for annee, g in u.groupby("annee"):
        mois = g.groupby("eom")
        ligne = {"annee": annee, "mois": mois.ngroups, "panel_par_mois": len(g) / mois.ngroups}
        for col in ["vendable", "capacite_kit", "liquide_2md", "top1000", "les_deux"]:
            ligne[f"{col}_par_mois"] = g[col].sum() / mois.ngroups
            ligne[f"{col}_distincts"] = g.loc[g[col], "permno"].nunique()
            ligne[f"{col}_part_capi_%"] = 100 * g.loc[g[col], "me0"].sum() / g["me0"].sum()
        ligne["me_min_top1000_M$_median"] = float(g[g["top1000"]].groupby("eom")["me"].min().median())
        ligne["liquide_2md_hors_top1000_par_mois"] = (g["liquide_2md"] & ~g["top1000"]).sum() / mois.ngroups
        lignes.append(ligne)
    return pd.DataFrame(lignes)


# --- 2. Modèle : rangs refaits dans l'univers, Ridge walk-forward du kit ------------------------------
def rang_bloc(bloc: np.ndarray) -> np.ndarray:
    """Rangs [-1, 1] d'un mois, colonne par colonne, trous comblés par la médiane (calcul de modele.rangs_mensuels)."""
    med = np.nanmedian(np.where(np.isnan(bloc).all(0), 0.0, bloc), axis=0) if len(bloc) else 0
    bloc = np.where(np.isnan(bloc), med, bloc)
    r = rankdata(bloc, method="dense", axis=0) - 1.0
    mx = r.max(axis=0)
    return np.where(mx > 0, r / np.where(mx > 0, mx, 1) * 2 - 1, 0.0)


def rangs_dans(brut: np.ndarray, eom: np.ndarray, masque: np.ndarray) -> np.ndarray:
    """Rangs mensuels calculés parmi les seules lignes du masque ; NaN hors du masque."""
    X = np.full(brut.shape, np.nan, dtype=np.float32)
    idx_m = np.flatnonzero(masque)
    for _, idx in pd.Series(np.asarray(eom)[idx_m]).groupby(np.asarray(eom)[idx_m]).indices.items():
        lignes = idx_m[idx]
        X[lignes] = rang_bloc(brut[lignes].astype(np.float64)).astype(np.float32)
    return X


def ridge_walk_forward(cles: pd.DataFrame, X: np.ndarray, y: np.ndarray, nom: str = "") -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Ridge du kit (modele.walk_forward) sur les lignes données : pénalité choisie chaque année sur la validation.

    Prévisions sur toutes les lignes données de chaque année de test, et sur la validation 2019-2020 avec les
    coefficients de 2021, comme le kit.
    """
    connu = ~np.isnan(y)
    val, tests, journal = None, [], []
    for annee in C.ANNEES_TEST:
        f_tr, f_va, te, d = MP.fenetres(cles, annee)
        tr, va = f_tr & connu, f_va & connu
        K.verifier_decoupage(cles["eom"][tr], cles["eom"][va], cles["eom"][te], d)
        mu = X[tr].mean(axis=0, dtype=np.float64)
        sd = X[tr].std(axis=0, dtype=np.float64)
        sd[sd == 0] = 1.0
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xva = ((X[va] - mu) / sd).astype(np.float32)
        ytr, yva = y[tr], y[va]
        ymoy = ytr.mean()
        G, Xy = M._gram(Xtr, ytr - ymoy)
        vp, V = np.linalg.eigh(G)
        Vxy = V.T @ Xy
        coefs = [V @ (Vxy / (vp + a)) for a in MP.ALPHAS_RIDGE]
        mse = [np.mean((yva - (Xva @ c.astype(np.float32) + ymoy)) ** 2) for c in coefs]
        k = int(np.argmin(mse))
        coef = coefs[k].astype(np.float32)

        def prevoir(lignes):
            return ((X[lignes] - mu) / sd).astype(np.float32) @ coef + ymoy

        tests.append(pd.DataFrame({"permno": cles.loc[te, "permno"].to_numpy(), "eom": cles.loc[te, "eom"].to_numpy(),
                                   "signal": prevoir(te)}))
        if annee == C.ANNEES_TEST[0]:
            val = pd.DataFrame({"permno": cles.loc[f_va, "permno"].to_numpy(), "eom": cles.loc[f_va, "eom"].to_numpy(),
                                "signal": prevoir(f_va)})
        journal.append({"modele": nom, "annee_test": annee, "alpha": float(MP.ALPHAS_RIDGE[k]), "mse_val": float(mse[k]),
                        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())})
    return val, pd.concat(tests, ignore_index=True), journal


def controle_rangs(brut: np.ndarray, cles: pd.DataFrame, X_kit: np.ndarray, mois=("2016-03-31", "2020-06-30", "2025-11-30")) -> float:
    """rangs_dans sur tout l'univers redonne les rangs du kit, sur quelques mois."""
    ecart = 0.0
    for m in mois:
        idx = np.flatnonzero((cles["eom"] == pd.Timestamp(m)).to_numpy())
        X = rangs_dans(brut[idx], cles["eom"].to_numpy()[idx], np.ones(len(idx), dtype=bool))
        ecart = max(ecart, float(np.abs(X - X_kit[idx]).max()))
    if ecart > 1e-6:
        raise ValueError(f"les rangs recalculés ne redonnent pas ceux du kit (écart {ecart:.2e})")
    return ecart


def controle_ridge(val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Le Ridge d'ici, sur tout l'univers et les rangs du kit, redonne sorties/predictions*.parquet."""
    out = {}
    for periode, ici, source in [("validation", val, "predictions_validation.parquet"), ("test", test, "predictions.parquet")]:
        kit = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]]
        kit["eom"] = pd.to_datetime(kit["eom"]).astype("datetime64[ns]")
        ici = ici.assign(eom=pd.to_datetime(ici["eom"]).astype("datetime64[ns]"))
        m = kit.merge(ici, on=["permno", "eom"], how="outer", indicator=True)
        out[periode] = {"lignes_kit": int(len(kit)), "lignes_ici": int(len(ici)),
                        "lignes_communes": int((m["_merge"] == "both").sum()),
                        "ecart_max": float((m["ridge"] - m["signal"]).abs().max())}
        x = out[periode]
        if x["lignes_communes"] != x["lignes_kit"] or x["lignes_ici"] != x["lignes_kit"] or x["ecart_max"] > 1e-5:
            raise ValueError(f"le Ridge d'ici ne redonne pas celui du kit ({periode}) : {x}")
    return out


def previsions() -> None:
    """Contrôles, Ridge réentraîné sur chaque univers, puis les tables de signaux de validation et de test."""
    CACHE.mkdir(parents=True, exist_ok=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    u = univers()
    cles, X_kit, caracs = M.rangs_mensuels()
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    f_ridge = CACHE / "ridge.parquet"
    if not f_ridge.exists():
        controles = {}
        v, t, _ = ridge_walk_forward(cles, X_kit, y, "kit_controle")
        controles["ridge"] = controle_ridge(v, t)
        MP.trace("Ridge d'ici = Ridge du kit")
        brut = D.panel()[caracs].to_numpy(dtype=np.float32)
        controles["rangs_ecart_max"] = controle_rangs(brut, cles, X_kit)
        del X_kit
        MP.trace("rangs d'ici = rangs du kit")
        sorties, journal = [], []
        for nom in UNIVERS:
            masque = u[nom].to_numpy()
            idx = np.flatnonzero(masque)
            Xu = rangs_dans(brut[idx], cles["eom"].to_numpy()[idx], np.ones(len(idx), dtype=bool))
            cu = cles.iloc[idx].reset_index(drop=True)
            v, t, jr = ridge_walk_forward(cu, Xu, y[idx], nom)
            sorties += [v.assign(modele=nom, periode="validation"), t.assign(modele=nom, periode="test")]
            journal += jr
            MP.trace(f"Ridge {nom} : {len(idx):,} lignes")
        pd.concat(sorties, ignore_index=True).to_parquet(f_ridge, index=False)
        kit = {x["annee_test"]: x["alpha_ridge"] for x in json.loads((C.SORTIES / "modele_journal.json").read_text())}
        jr = pd.DataFrame(journal)
        jr["alpha_kit"] = jr["annee_test"].map(kit)
        jr.to_csv(SORTIE / "ridge_penalites.csv", index=False, float_format="%.6g")
        (SORTIE / "controles.json").write_text(json.dumps(controles, indent=1), encoding="utf-8")
    ridge = pd.read_parquet(f_ridge)
    u = u.assign(eom=pd.to_datetime(u["eom"]).astype("datetime64[ns]"))
    for periode, source in [("validation", "predictions_validation.parquet"), ("test", "predictions.parquet")]:
        base = pd.read_parquet(C.SORTIES / source)[["permno", "eom", "ridge"]].rename(columns={"ridge": "actuelle"})
        base["eom"] = pd.to_datetime(base["eom"]).astype("datetime64[ns]")
        base = base.merge(u[["permno", "eom", *UNIVERS]].rename(columns={n: f"dans_{n}" for n in UNIVERS}),
                          on=["permno", "eom"], how="left", validate="one_to_one")
        for nom in UNIVERS:
            base[f"dans_{nom}"] = base[f"dans_{nom}"].fillna(False).astype(bool)
            base = MP._a_la_colonne(base, ridge[(ridge["modele"] == nom) & (ridge["periode"] == periode)], nom)
            if not (base[nom].notna() == base[f"dans_{nom}"]).all():
                raise ValueError(f"{nom} ({periode}) : prévisions hors de l'univers ou manquantes dedans")
        base.to_parquet(CACHE / f"signaux_{periode}.parquet", index=False)
        MP.trace(f"signaux {periode} : {len(base):,} lignes, " +
                 ", ".join(f"{n} {base[f'dans_{n}'].mean():.0%}" for n in UNIVERS))


# --- 3. Simulation et mesures ---------------------------------------------------------------------------
def signal_de_ligne(sig: pd.DataFrame, ligne: str) -> pd.DataFrame:
    """(permno, eom, signal_ligne) : le signal de la ligne, NaN hors de son univers de trading."""
    source, univ = LIGNES[ligne]
    s = sig[source].to_numpy(dtype=np.float64).copy()
    if univ is not None:
        s[~sig[f"dans_{univ}"].to_numpy(dtype=bool)] = np.nan
    return pd.DataFrame({"permno": sig["permno"].to_numpy(), "eom": sig["eom"].to_numpy(), "signal_ligne": s})


def avec_univers_du_kit(prep: dict, prep_kit: dict) -> dict:
    """Copie de prep dont l'univers et les scores de style viennent du kit, pour une attribution comparable."""
    if set(prep["formations"]) != set(prep_kit["formations"]):
        raise ValueError("les deux préparations n'ont pas les mêmes formations")
    form = {f: {**ctx, "univers": prep_kit["formations"][f]["univers"], "styles": prep_kit["formations"][f]["styles"]}
            for f, ctx in prep["formations"].items()}
    return {**prep, "formations": form}


def capitalisations(res: dict, prep: dict) -> dict:
    """Capitalisation médiane à la formation des longs et des shorts, sur toutes les lignes-formations (M$)."""
    j_de = {int(x): i for i, x in enumerate(prep["permnos"])}
    t_de = {d: i for i, d in enumerate(prep["dates"])}
    me = {"long": [], "short": []}
    for d, g in res["positions"].groupby("date"):
        ctx = prep["formations"][t_de[d]]
        jj = g["permno"].map(j_de).to_numpy()
        me["long"].append(ctx["me_formation"][jj[g["poids"].to_numpy() > 0]])
        me["short"].append(ctx["me_formation"][jj[g["poids"].to_numpy() < 0]])
    return {f"me_mediane_{k}_M$": float(np.nanmedian(np.concatenate(v))) for k, v in me.items()}


def an_t(x: pd.Series) -> tuple[float, float]:
    """Moyenne quotidienne annualisée en points, et son t."""
    return 100 * 252 * x.mean(), x.mean() / x.std() * np.sqrt(len(x)) if x.std() > 0 else np.nan


def attribution(res: dict, prep: dict, suffixe: str) -> dict:
    """Part factorielle, part propre, longs et shorts contre l'univers à poids égaux de prep."""
    att = AT.attribuer(res, prep)
    dec, sel = att["decomposition"], att["selection"]
    facteurs = dec[["marche", *AT.STYLES]].sum(axis=1)
    out = {}
    for nom, x in [("facteurs", facteurs), ("propre", dec["propre"]),
                   ("longs_contre_univers", sel["selection_long"]), ("shorts_contre_univers", sel["selection_short"])]:
        out[f"{nom}_{suffixe}_%/an"], out[f"{nom}_{suffixe}_t"] = an_t(x)
    return out


def mesurer(res: dict, prep: dict, prep_kit: dict) -> dict:
    """IR, bêtas, rotation 9.3 (hors construction initiale), coûts, capitalisations, attributions."""
    j, rb = res["jour"], res["rebal"].iloc[1:]
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    out = {"IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
           "beta_quotidien": s_net["beta_j"], "beta_quotidien_se": s_net["beta_j_se"],
           "beta_mensuel": s_net["beta_m"], "beta_mensuel_se": s_net["beta_m_se"],
           "vol_livre_%": 100 * s_net["vol"], "pire_baisse_%": 100 * s_net["mdd"],
           "rotation_9.3_%/an": 100 * rb["rotation"].sum() / ans,
           "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
           "emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
           "lignes_min": int(j["n"].min()),
           "elig_long_moyen": float(np.mean([f["n_elig_long"] for f in res["formations"]])),
           "elig_short_moyen": float(np.mean([f["n_elig_short"] for f in res["formations"]]))}
    out.update(capitalisations(res, prep))
    out.update(attribution(res, avec_univers_du_kit(prep, prep_kit), "kit"))
    out.update(attribution(res, prep, "ligne"))
    return out


def ic_table(sig: pd.DataFrame, periode: str) -> pd.DataFrame:
    """IC de rang moyen contre ret_exc_lead1m, par univers et par signal défini sur cet univers."""
    cible = pd.read_parquet(C.SORTIES / ("predictions_validation.parquet" if periode == "validation" else "predictions.parquet"),
                            columns=["permno", "eom", "ret_exc_lead1m"])
    cible["eom"] = pd.to_datetime(cible["eom"]).astype("datetime64[ns]")
    d = sig.merge(cible, on=["permno", "eom"], how="left", validate="one_to_one")
    lignes = []
    for univ in ("tout", *UNIVERS):
        m = np.ones(len(d), dtype=bool) if univ == "tout" else d[f"dans_{univ}"].to_numpy(dtype=bool)
        for signal in ["actuelle"] + ([univ] if univ != "tout" else []):
            ic = MP.ic_mensuel(d.loc[m, "eom"], d.loc[m, signal], d.loc[m, "ret_exc_lead1m"])
            lignes.append({"periode": periode, "univers": univ, "signal": signal, "IC_rang_moyen": float(ic.mean()),
                           "IC_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))), "mois": int(len(ic)),
                           "titres_par_mois": float(m.sum() / d.loc[m, "eom"].nunique())})
    return pd.DataFrame(lignes)


def simuler_ligne(sig: pd.DataFrame, ligne: str, periode: str, prep_kit: dict) -> dict:
    """Une ligne du tableau : la retenue de main, construite dans l'univers de trading de la ligne."""
    debut, fin = PERIODES[periode]
    prep = prep_kit if LIGNES[ligne][1] is None else B.preparer(signal_de_ligne(sig, ligne), "signal_ligne", debut=debut)
    t0 = time.time()
    res = B.simuler(prep, params_retenue(), C.ParamsCouts(), nom=ligne, fin=fin)
    out = mesurer(res, prep, prep_kit)
    out["secondes"] = round(time.time() - t0)
    return out


def lancer(periode: str) -> pd.DataFrame:
    """Les cinq lignes sur une période ; chaque ligne est écrite dès qu'elle est finie, une reprise saute le fait."""
    sig = pd.read_parquet(CACHE / f"signaux_{periode}.parquet")
    chemin = SORTIE / f"{periode}.csv"
    faits = set(pd.read_csv(chemin)["ligne"]) if chemin.exists() else set()
    debut = PERIODES[periode][0]
    prep_kit = B.preparer(signal_de_ligne(sig, "retenue"), "signal_ligne", debut=debut)
    pp = params_retenue()
    for ligne in LIGNES:
        if ligne in faits:
            continue
        if batterie_trop_basse():
            print("batterie basse en décharge : arrêt, reprise possible", flush=True)
            sys.exit(3)
        info = {"ligne": ligne, "signal": LIGNES[ligne][0], "univers_trading": LIGNES[ligne][1] or "kit",
                "candidat": ligne in CANDIDATS, "n_long": pp.n_long, "n_short": pp.n_short, "tampon": pp.tampon,
                "taille_risque": pp.taille_risque}
        try:
            info.update(simuler_ligne(sig, ligne, periode, prep_kit), note="")
        except K.Violation as e:
            info["note"] = f"refusé par les contrôles : {e}"
        MP.ajouter_ligne(chemin, info)
        MP.trace(f"{periode} {ligne} : IR net {info.get('IR_net', np.nan):.3f}, bêtas {info.get('beta_quotidien', np.nan):.2f} "
                 f"et {info.get('beta_mensuel', np.nan):.2f}, rotation {info.get('rotation_9.3_%/an', np.nan):.0f} %")
    f_ic = SORTIE / f"ic_{periode}.csv"
    if not f_ic.exists():
        ic_table(sig, periode).to_csv(f_ic, index=False, float_format="%.5f")
    return pd.read_csv(chemin)


# --- 4. Règle, choix, test --------------------------------------------------------------------------------
def passe(ligne: pd.Series, borne_beta: float = BORNE_BETA) -> bool:
    """Bêtas quotidien et mensuel dans ±0,10, rotation 9.3 sous le seuil du kit, et pas de refus des contrôles."""
    if pd.isna(ligne.get("IR_net")):
        return False
    return (abs(ligne["beta_quotidien"]) <= borne_beta and abs(ligne["beta_mensuel"]) <= borne_beta
            and ligne["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)


def choisir(v: pd.DataFrame, borne_beta: float = BORNE_BETA, marge_ir: float = MARGE_IR) -> dict:
    """Règle du 24/10 : parmi les candidats qui passent, le meilleur IR net, s'il bat la retenue d'au moins 0,10."""
    ref = float(v.set_index("ligne").loc["retenue", "IR_net"])
    cand = v[v["ligne"].isin(CANDIDATS)]
    ok = cand[cand.apply(lambda r: passe(r, borne_beta), axis=1)] if len(cand) else cand
    choix = {"ligne": "retenue", "IR_net_retenue": ref, "candidats_qui_passent": ok["ligne"].tolist()}
    if len(ok):
        meilleur = ok.loc[ok["IR_net"].idxmax()]
        choix["meilleur_candidat"] = str(meilleur["ligne"])
        choix["IR_net_meilleur"] = float(meilleur["IR_net"])
        if meilleur["IR_net"] >= ref + marge_ir:
            choix["ligne"] = str(meilleur["ligne"])
    return choix


def ecrire_choix() -> dict:
    """Applique la règle à validation.csv et l'écrit dans choix.json ; refusé une fois le test lu."""
    if (SORTIE / "test.json").exists():
        raise RuntimeError("le test a déjà été lu : le choix ne se refait pas")
    v = pd.read_csv(SORTIE / "validation.csv")
    if set(v["ligne"]) != set(LIGNES):
        raise RuntimeError("validation incomplète")
    choix = choisir(v)
    choix.update(regle="candidats liquide_2md et top1000 : bêtas quotidien et mensuel de validation 2019-2020 dans "
                       "±0,10 et rotation 9.3 sous 400 % par an, puis le meilleur IR net, qui ne remplace la retenue "
                       "que s'il la bat d'au moins 0,10 (JOURNAL.md, 24/10)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=MP.empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False), encoding="utf-8")
    return choix


def lancer_test() -> pd.DataFrame:
    """Le test 01/2021-08/2026, lu une fois pour les cinq lignes ensemble ; ne change pas le choix."""
    f_choix = SORTIE / "choix.json"
    if not f_choix.exists():
        raise RuntimeError("choix.json absent : la règle s'applique sur la validation avant toute simulation de test")
    choix = json.loads(f_choix.read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != MP.empreinte(SORTIE / "validation.csv"):
        raise RuntimeError("validation.csv a changé depuis l'écriture du choix")
    f_meta = SORTIE / "test.json"
    if not f_meta.exists():
        f_meta.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"),
                                      "choix_ecrit_le": choix["ecrit_le"], "ligne_choisie": choix["ligne"]},
                                     indent=1, ensure_ascii=False), encoding="utf-8")
    return lancer("test")


def verifier_choix() -> dict:
    """Le choix écrit suit la règle recalculée sur la validation, et précède la lecture du test."""
    choix = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    v = pd.read_csv(SORTIE / "validation.csv")
    if choix["empreinte_validation"] != MP.empreinte(SORTIE / "validation.csv"):
        raise AssertionError("validation.csv a changé depuis le choix")
    if choisir(v)["ligne"] != choix["ligne"]:
        raise AssertionError(f"la règle donne {choisir(v)['ligne']}, choix.json dit {choix['ligne']}")
    f_meta = SORTIE / "test.json"
    if f_meta.exists():
        meta = json.loads(f_meta.read_text(encoding="utf-8"))
        if not meta["lu_le"] >= choix["ecrit_le"] or meta["choix_ecrit_le"] != choix["ecrit_le"]:
            raise AssertionError("le test a été lu avant que le choix ne soit écrit")
    return choix


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["univers", "previsions", "validation", "test"])
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    SORTIE.mkdir(parents=True, exist_ok=True)
    if a.etape == "univers":
        t = taille_univers(univers())
        t.to_csv(SORTIE / "taille_univers.csv", index=False, float_format="%.1f")
        print(t.round(1).to_string(index=False))
    elif a.etape == "previsions":
        previsions()
    elif a.etape == "validation":
        print(lancer("validation").round(3).to_string(index=False))
        print(json.dumps(ecrire_choix(), indent=1, ensure_ascii=False))
    else:
        print(lancer_test().round(3).to_string(index=False))
