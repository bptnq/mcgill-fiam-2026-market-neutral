"""Signaux d'Open Source Asset Pricing (Chen et Zimmermann, version 2025.10) : audit avant tout test.

    PYTHONPATH=src uv run python -m kit.osap aligner   # 209 signaux alignés sur les (permno, mois) du panel, en cache
    PYTHONPATH=src uv run python -m kit.osap audit     # fin des données, couverture des vendables, signaux absents

L'audit ne lit ni rendement ni cible. Il écrit `sorties/osap/audit.json` et `sorties/osap/audit_signaux.csv`.
Données : `donnees_externes/osap/release_2025_10/` (hors git, voir son README.md), lues en parquet sans exécuter
aucun code téléchargé. Convention d'OSAP : la valeur datée `yyyymm` est connue à la fin du mois `yyyymm` et sert
au rendement du mois suivant, comme notre ligne `eom`.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

from . import config as C
from . import donnees as D

VERSION = "2025.10 (code v2.0.0)"
DOSSIER = C.EXTERNES / "osap" / "release_2025_10"
PREDICTEURS = DOSSIER / "predictors"
SIGNALDOC = DOSSIER / "SignalDoc.csv"
CACHE = C.CACHE / "osap"
SORTIE = C.SORTIES / "osap"
REGLE = "consigne de l’équipe du 25/10 (étape 1, audit) ; règle écrite dans JOURNAL.md, 25/10 07:16, commit 0097bd9"

SEUIL_CORR = 0.90            # au-delà, le signal double une de nos 147 colonnes
SEUIL_COUVERTURE = 0.70      # part minimale des vendables couverte chaque année du test
FIN_EXIGEE = 202501          # des données au moins jusqu'à janvier 2025 (« pas d'arrêt avant 2025 »)
ANNEES = list(range(2015, 2027))
ANNEES_TEST = list(range(2021, 2027))
DERNIERE_FORMATION = 202607  # dernière formation du test (rendement d'août 2026)
MOIS_CORR = (201501, 202412)  # mois où les signaux OSAP de prix et nos colonnes coexistent
MIN_PAIRES = 30

# Trois signaux d'OSAP ne sont pas dans les fichiers (ils viennent de CRSP par WRDS) ; ils sont dans nos 147.
SIGNAUX_CRSP = {"Price": "prc", "Size": "market_equity", "STreversal": "ret_1_0"}

# Correspondance par définition entre un signal OSAP et une colonne JKP de notre panel (même article ou même
# construction). Elle s'ajoute au test de corrélation : un signal est « présent » s'il figure ici OU si sa
# corrélation de rang moyenne avec une de nos colonnes dépasse 0,9 en valeur absolue.
CORRESPONDANCES = {
    "AssetGrowth": "at_gr1", "BM": "be_me", "BMdec": "be_me", "AM": "at_me", "cfp": "ocf_me", "CF": "ocf_me",
    "EP": "ni_me", "SP": "sale_me", "GP": "gp_at", "OperProf": "ope_be", "CBOperProf": "cop_at",
    "OperProfRD": "op_at", "RoE": "ni_be", "roaq": "niq_at", "Accruals": "oaccruals_at", "PctAcc": "oaccruals_ni",
    "PctTotAcc": "taccruals_ni", "TotalAccruals": "taccruals_at", "dNoa": "noa_gr1a", "NOA": "noa_at",
    "ChInv": "inv_gr1a", "InvGrowth": "inv_gr1", "InvestPPEInv": "ppeinv_gr1a", "grcapx": "capx_gr2",
    "grcapx3y": "capx_gr3", "Investment": "capex_abn", "DelCOA": "coa_gr1a", "DelCOL": "col_gr1a",
    "DelLTI": "lti_gr1a", "DelNetFin": "nfna_gr1a", "DelFINL": "fnl_gr1a", "DelEqu": "be_gr1a", "ChEQ": "be_gr1a",
    "ChNNCOA": "nncoa_gr1a", "ChNWC": "cowc_gr1a", "ChTax": "tax_gr1a", "ShareIss1Y": "chcsho_12m",
    "NetEquityFinance": "eqnetis_at", "NetDebtFinance": "dbnetis_at", "XFIN": "netis_at",
    "CompositeDebtIssuance": "debt_gr3", "NetPayoutYield": "eqnpo_me", "PayoutYield": "eqpo_me",
    "DivYieldST": "div12m_me", "EquityDuration": "eq_dur", "NetDebtPrice": "netdebt_me", "Leverage": "debt_me",
    "BookLeverage": "at_be", "EBM": "bev_mev", "EntMult": "ebitda_mev", "tang": "tangibility", "Cash": "cash_at",
    "hire": "emp_gr1", "RevenueSurprise": "saleq_su", "EarningsSurprise": "niq_su", "PS": "f_score",
    "OScore": "o_score", "RD": "rd_me", "RDcap": "rd5_at", "Tax": "pi_nix", "NumEarnIncrease": "ni_inc8q",
    "OPLeverage": "opex_at", "GrLTNOA": "lnoa_gr1a", "GrSaleToGrInv": "dsale_dinv",
    "GrSaleToGrOverhead": "dsale_dsga", "Mom12m": "ret_12_1", "Mom6m": "ret_6_1", "IntMom": "ret_12_7",
    "LRreversal": "ret_60_12", "MomSeasonShort": "seas_1_1an", "MomSeason": "seas_2_5an",
    "MomOffSeason": "seas_2_5na", "Mom12mOffSeason": "seas_1_1na", "ResidualMomentum": "resff3_12_1",
    "High52": "prc_highprc_252d", "MaxRet": "rmax1_21d", "RealizedVol": "rvol_21d", "IdioVol3F": "ivol_ff3_21d",
    "IdioVolAHT": "ivol_capm_252d", "ReturnSkew": "rskew_21d", "ReturnSkew3F": "iskew_ff3_21d",
    "CoskewACX": "coskew_21d", "Coskewness": "coskew_21d", "Beta": "beta_60m", "BetaFP": "betabab_1260d",
    "DolVol": "dolvol_126d", "ShareVol": "turnover_126d", "VolMkt": "turnover_126d",
    "std_turn": "turnover_var_126d", "VolSD": "dolvol_var_126d", "Illiquidity": "ami_126d",
    "BidAskSpread": "bidaskhl_21d", "zerotrade1M": "zero_trades_21d", "zerotrade6M": "zero_trades_126d",
    "zerotrade12M": "zero_trades_252d", "FirmAge": "age", "MeanRankRevGrowth": "sale_gr3",
    **SIGNAUX_CRSP,
}

# Décalage ajouté au calendrier d'OSAP (`time_avail_m`), en mois, selon la source (code v2.0.0, DataDownloads/) :
# Compustat annuel = date de clôture + 6 mois, tenu 12 mois ; trimestriel = max(clôture + 3 mois, mois de rdq) ;
# IBES = mois de statpers ou d'annonce ; intérêt vendeur = mois de la date de règlement, publié environ deux
# semaines après ; 13F = mois de fin de trimestre, déposé jusqu'à 45 jours après ; PIN = année + 11 mois.
DECALAGE_SOURCE = {"Accounting": 1, "Price": 0, "Trading": 0, "Analyst": 0, "Options": 0, "Event": 0,
                   "Other": 1, "13F": 2}
DECALAGE_SIGNAL = {"ShortInterest": 1, "Recomm_ShortInterest": 1, "IO_ShortInterest": 2}
DELAI_DOCUMENTE = {
    "Accounting": "Compustat : annuel clôture + 6 mois (tenu 12 mois), trimestriel max(clôture + 3 mois, rdq)",
    "Price": "CRSP mensuel ou quotidien jusqu'à la fin du mois",
    "Trading": "CRSP jusqu'à la fin du mois ; intérêt vendeur au mois de règlement",
    "Analyst": "IBES au mois de statpers (consensus) ou d'annonce (recommandations)",
    "Options": "OptionMetrics à la fin du mois",
    "Event": "mois de l'événement (CRSP)",
    "Other": "sources diverses (brevets, gouvernance, segments), au moins un an",
    "13F": "mois de fin de trimestre du rapport 13F",
}


def decalage(signal: str, categorie: str) -> int:
    """Mois ajoutés au calendrier d'OSAP : au moins un pour le comptable."""
    return DECALAGE_SIGNAL.get(signal, DECALAGE_SOURCE.get(categorie, 1))


def doc() -> pd.DataFrame:
    """Documentation des 212 prédicteurs (acronyme, données, article)."""
    d = pd.read_csv(SIGNALDOC)
    d = d[d["Cat.Signal"] == "Predictor"]
    return d[["Acronym", "Cat.Data", "Cat.Form", "Authors", "Year", "LongDescription", "Sign"]].rename(
        columns={"Acronym": "signal", "Cat.Data": "categorie", "Cat.Form": "forme", "Authors": "auteurs",
                 "Year": "annee", "LongDescription": "description", "Sign": "signe"}).reset_index(drop=True)


def fichiers() -> list[str]:
    """Signaux téléchargés, un parquet par signal."""
    return sorted(p.stem for p in PREDICTEURS.glob("*.parquet"))


def disponibilite_auteurs() -> pd.DataFrame:
    """Tableau de disponibilité publié avec la version (storage_checks.txt) : début, fin, titres par mois."""
    lignes = (DOSSIER / "storage_checks.txt").read_text(encoding="utf-8").splitlines()
    debut = next(i for i, x in enumerate(lignes) if "Downloadable signal data availability summary" in x)
    sortie = []
    for x in lignes[debut + 2:]:
        morceaux = x.split()
        if len(morceaux) != 5 or not morceaux[0].isdigit():
            break
        sortie.append({"signal": morceaux[1], "debut_auteurs": int(morceaux[2]), "fin_auteurs": int(morceaux[3]),
                       "titres_par_mois_auteurs": int(morceaux[4])})
    return pd.DataFrame(sortie)


def mois_int(eom: pd.Series) -> np.ndarray:
    """Date de fin de mois vers l'entier AAAAMM d'OSAP."""
    eom = pd.to_datetime(eom)
    return (eom.dt.year * 100 + eom.dt.month).to_numpy(np.int64)


def decaler(yyyymm: np.ndarray, mois: int) -> np.ndarray:
    """AAAAMM moins un nombre de mois."""
    t = (yyyymm // 100) * 12 + (yyyymm % 100 - 1) - mois
    return (t // 12) * 100 + t % 12 + 1


def cles_panel() -> pd.DataFrame:
    """(permno, eom, yyyymm, me, vendable) de tout le panel, sans cible ni rendement."""
    p = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom", "me"])
    p["yyyymm"] = mois_int(p["eom"])
    p["vendable"] = p["me"] >= C.MANDAT.plancher_short_me
    return p


def charger(signal: str, debut: int = 201301) -> pd.DataFrame:
    """Un signal OSAP (permno, yyyymm, valeur) à partir de debut."""
    t = pq.read_table(PREDICTEURS / f"{signal}.parquet", filters=[("yyyymm", ">=", debut)])
    df = t.to_pandas()
    df.columns = ["permno", "yyyymm", "valeur"]
    return df.dropna(subset=["valeur"])


def aligner(force: bool = False) -> pd.DataFrame:
    """Les 209 signaux sur les (permno, yyyymm) du panel, de 2013 à 2026, sans décalage (cache)."""
    chemin = CACHE / "signaux_panel.parquet"
    if chemin.exists() and not force:
        return pd.read_parquet(chemin)
    cles = cles_panel()
    permnos = np.unique(cles["permno"].to_numpy())
    mois = np.array(sorted(set(decaler(cles["yyyymm"].to_numpy(), 0)) | set(
        decaler(cles["yyyymm"].to_numpy(), 2))), dtype=np.int64)
    grille = pd.MultiIndex.from_product([permnos, mois], names=["permno", "yyyymm"])
    sortie = pd.DataFrame(index=grille)
    for s in fichiers():
        df = charger(s, int(mois.min()))
        df = df[df["permno"].isin(permnos)]
        assert not df.duplicated(["permno", "yyyymm"]).any(), s
        sortie[s] = df.set_index(["permno", "yyyymm"])["valeur"].astype(np.float32).reindex(grille).to_numpy()
    sortie = sortie.dropna(how="all").reset_index()
    CACHE.mkdir(parents=True, exist_ok=True)
    sortie.to_parquet(chemin, index=False)
    return sortie


def fins(signaux: pd.DataFrame) -> pd.DataFrame:
    """Dernier mois de chaque signal, dans le fichier et sur les permno du panel."""
    lignes = []
    for s in fichiers():
        tout = pq.read_table(PREDICTEURS / f"{s}.parquet", columns=["yyyymm"]).column(0).to_numpy()
        col = signaux[["yyyymm", s]].dropna()
        par_mois = col.groupby("yyyymm").size()
        fin_panel = int(par_mois.index.max()) if len(par_mois) else None
        lignes.append({"signal": s, "debut_fichier": int(tout.min()), "fin_fichier": int(tout.max()),
                       "fin_panel": fin_panel, "titres_dernier_mois": int(par_mois.iloc[-1]) if len(par_mois) else 0})
    return pd.DataFrame(lignes)


def couverture(signaux: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    """Part des vendables couverte, par année de formation, avec le décalage de chaque signal."""
    cles = cles_panel()
    v = cles[cles["vendable"] & (cles["yyyymm"] <= DERNIERE_FORMATION) & (cles["yyyymm"] >= 201501)].copy()
    v["annee"] = v["yyyymm"] // 100
    idx = signaux.set_index(["permno", "yyyymm"])
    lignes = []
    for s in fichiers():
        lag = int(info.loc[s, "decalage"])
        src = pd.MultiIndex.from_arrays([v["permno"].to_numpy(), decaler(v["yyyymm"].to_numpy(), lag)])
        ok = idx[s].reindex(src).notna().to_numpy()
        part = pd.Series(ok).groupby(v["annee"].to_numpy()).mean()
        lignes.append({"signal": s, **{f"couv_{a}": float(part.get(a, 0.0)) for a in ANNEES}})
    return pd.DataFrame(lignes)


def _rangs(M: np.ndarray) -> np.ndarray:
    """Rangs moyens par colonne, trous gardés."""
    R = np.full(M.shape, np.nan)
    for j in range(M.shape[1]):
        ok = ~np.isnan(M[:, j])
        if ok.sum() > 1:
            R[ok, j] = rankdata(M[ok, j])
    return R


def _pearson_paires(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corrélations de Pearson de chaque colonne de A avec chaque colonne de B, paires complètes."""
    Ma, Mb = (~np.isnan(A)).astype(float), (~np.isnan(B)).astype(float)
    A0, B0 = np.nan_to_num(A), np.nan_to_num(B)
    n = Ma.T @ Mb
    sa, sb = A0.T @ Mb, Ma.T @ B0
    saa, sbb = (A0 * A0).T @ Mb, Ma.T @ (B0 * B0)
    sab = A0.T @ B0
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sab - sa * sb / n
        va, vb = saa - sa * sa / n, sbb - sb * sb / n
        r = cov / np.sqrt(va * vb)
    r[n < MIN_PAIRES] = np.nan
    return r, n


def correlations(signaux: pd.DataFrame) -> pd.DataFrame:
    """Corrélation de rang moyenne (par mois, vendables) de chaque signal avec nos 147 colonnes brutes."""
    caracs = D.liste_caracs()
    p = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom", "me"] + caracs)
    p["yyyymm"] = mois_int(p["eom"])
    p = p[(p["me"] >= C.MANDAT.plancher_short_me) & p["yyyymm"].between(*MOIS_CORR)]
    noms = fichiers()
    p = p.reset_index(drop=True)
    m = p[["permno", "yyyymm"]].merge(signaux[["permno", "yyyymm"] + noms], how="left", on=["permno", "yyyymm"])
    assert len(m) == len(p)
    SA = m[noms].to_numpy(np.float64)
    SB = p[caracs].to_numpy(np.float64)
    groupes = list(p.groupby("yyyymm").indices.values())
    somme = np.zeros((len(noms), len(caracs)))
    compte = np.zeros((len(noms), len(caracs)))
    for idx in groupes:
        r, _ = _pearson_paires(_rangs(SA[idx]), _rangs(SB[idx]))
        ok = ~np.isnan(r)
        somme[ok] += r[ok]
        compte[ok] += 1
    with np.errstate(invalid="ignore"):
        moy = somme / compte
    # Recalcul exact (rangs refaits sur les paires complètes) des couples proches du seuil.
    proches = np.argwhere(np.abs(np.nan_to_num(moy)) >= SEUIL_CORR - 0.10)
    exact = moy.copy()
    for i, j in proches:
        vals = []
        for idx in groupes:
            a, b = SA[idx, i], SB[idx, j]
            ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.sum() >= MIN_PAIRES:
                vals.append(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])
        exact[i, j] = np.mean(vals) if vals else np.nan
    lignes = []
    for i, s in enumerate(noms):
        a = np.abs(exact[i])
        if np.isnan(a).all():
            lignes.append({"signal": s, "corr_max_abs": np.nan, "colonne_proche": "", "mois_corr": 0})
            continue
        j = int(np.nanargmax(a))
        lignes.append({"signal": s, "corr_max_abs": float(a[j]), "corr_signe": float(exact[i, j]),
                       "colonne_proche": caracs[j], "mois_corr": int(compte[i, j])})
    return pd.DataFrame(lignes)


def audit() -> dict:
    """Écrit l'audit : fin des données, couverture, signaux absents, décalage et verdict."""
    signaux = aligner()
    d = doc()
    table = d.merge(disponibilite_auteurs(), on="signal", how="left")
    table["telecharge"] = table["signal"].isin(fichiers())
    table["decalage"] = [decalage(s, c) for s, c in zip(table["signal"], table["categorie"])]
    info = table.set_index("signal").loc[fichiers()]
    table = (table.merge(fins(signaux), on="signal", how="left").merge(couverture(signaux, info), on="signal",
                                                                         how="left")
             .merge(correlations(signaux), on="signal", how="left"))
    table["correspondance_nom"] = table["signal"].map(CORRESPONDANCES).fillna("")
    table["absent_par_nom"] = table["correspondance_nom"] == ""
    table["absent"] = table["absent_par_nom"] & ~(table["corr_max_abs"] > SEUIL_CORR)
    table["corr_mesuree"] = table["corr_max_abs"].notna()
    table["delai_documente"] = table["categorie"].map(DELAI_DOCUMENTE)
    couv_test = table[[f"couv_{a}" for a in ANNEES_TEST]].min(axis=1, skipna=False)
    table["couv_min_test"] = couv_test
    # Dernière valeur utilisable = fin mesurée sur le panel (sinon fin publiée par les auteurs) + décalage.
    fin = table["fin_panel"].fillna(table["fin_auteurs"]).fillna(0).astype(int)
    table["fin_utilisable"] = [int(decaler(np.array([f]), -lag)[0]) if f else 0
                               for f, lag in zip(fin, table["decalage"])]
    table["date_ok"] = table["fin_utilisable"] >= FIN_EXIGEE
    table["couverture_ok"] = couv_test >= SEUIL_COUVERTURE
    table["retenu"] = table["absent"] & table["corr_mesuree"] & table["date_ok"] & table["couverture_ok"]
    table["motif"] = [motif(r) for _, r in table.iterrows()]
    SORTIE.mkdir(parents=True, exist_ok=True)
    table.sort_values(["retenu", "absent", "signal"], ascending=[False, False, True]).to_csv(
        SORTIE / "audit_signaux.csv", index=False, float_format="%.4f")
    ab = table[table["absent"]]
    resume = {
        "version": VERSION, "regle": REGLE, "ecrit_le": datetime.now().isoformat(timespec="seconds"),
        "predicteurs_doc": int(len(d)), "fichiers_telecharges": int(table["telecharge"].sum()),
        "crsp_hors_fichier": sorted(SIGNAUX_CRSP),
        "fin_auteurs_par_mois": table["fin_auteurs"].value_counts().sort_index().astype(int).to_dict(),
        "fin_auteurs_max": int(table["fin_auteurs"].max()),
        "presents_par_nom": int((~table["absent_par_nom"]).sum()),
        "presents_par_correlation_seule": int((table["absent_par_nom"] & (table["corr_max_abs"] > SEUIL_CORR)).sum()),
        "absents_par_nom": int(table["absent_par_nom"].sum()),
        "absents_correlation_mesuree": int((ab["corr_mesuree"]).sum()),
        "absents": int(len(ab)),
        "absents_date_ok": int(ab["date_ok"].sum()),
        "absents_date_et_couverture_ok": int((ab["date_ok"] & ab["couverture_ok"]).sum()),
        "absents_date_ok_non_mesures": sorted(ab.loc[ab["date_ok"] & ab["couv_min_test"].isna(), "signal"]),
        "retenus": sorted(table.loc[table["retenu"], "signal"]),
        "couverture_vendables_un_signal_au_moins": couverture_globale(signaux, info),
    }
    resume["verdict"] = "test" if resume["retenus"] else "arret"
    (SORTIE / "audit.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2, default=str),
                                       encoding="utf-8")
    return resume


def motif(r: pd.Series) -> str:
    """Pourquoi un signal est retenu ou non, dans l'ordre des filtres."""
    if r["correspondance_nom"]:
        return f"présent par nom ({r['correspondance_nom']})"
    if r["corr_max_abs"] > SEUIL_CORR:
        return f"présent par corrélation ({r['colonne_proche']}, {r['corr_max_abs']:.2f})"
    if not r["date_ok"]:
        return f"fin avant 2025 (dernière valeur utilisable {int(r['fin_utilisable'])})"
    if r["fin_utilisable"] < 202601:
        return f"fin en {int(r['fin_utilisable'])} : aucune valeur en 2026"
    if not r["telecharge"]:
        return "non téléchargé (quota de Google Drive) : couverture et corrélation non mesurées"
    if not r["couverture_ok"]:
        annees = [a for a in ANNEES_TEST if r[f"couv_{a}"] < SEUIL_COUVERTURE]
        return f"couverture sous 70 % en {', '.join(map(str, annees))} (minimum {r['couv_min_test']:.0%})"
    return "retenu"


def couverture_globale(signaux: pd.DataFrame, info: pd.DataFrame) -> dict:
    """Part des vendables qui ont au moins un signal OSAP, par année, décalages appliqués."""
    cles = cles_panel()
    v = cles[cles["vendable"] & cles["yyyymm"].between(201501, DERNIERE_FORMATION)]
    idx = signaux.set_index(["permno", "yyyymm"])
    un = np.zeros(len(v), dtype=bool)
    for s in fichiers():
        src = pd.MultiIndex.from_arrays([v["permno"].to_numpy(), decaler(v["yyyymm"].to_numpy(),
                                                                          int(info.loc[s, "decalage"]))])
        un |= idx[s].reindex(src).notna().to_numpy()
    part = pd.Series(un).groupby((v["yyyymm"] // 100).to_numpy()).mean()
    return {int(a): round(float(x), 4) for a, x in part.items()}


def correlation_decalee(signaux: pd.DataFrame, noms: list[str], decalages=range(0, 13)) -> pd.DataFrame:
    """Diagnostic hors règle : corrélation de rang maximale quand la valeur OSAP est prise k mois plus tard.

    Les annuels d'OSAP arrivent à clôture + 6 mois, ceux du panel JKP plus tôt (mises à jour trimestrielles) : un
    même signal peut paraître différent par simple décalage de calendrier. Mois de juin et décembre 2015-2024.
    """
    caracs = D.liste_caracs()
    p = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom", "me"] + caracs)
    p["yyyymm"] = mois_int(p["eom"])
    p = p[(p["me"] >= C.MANDAT.plancher_short_me) & p["yyyymm"].between(*MOIS_CORR)
          & (p["yyyymm"] % 100).isin([6, 12])].reset_index(drop=True)
    SB = p[caracs].to_numpy(np.float64)
    groupes = list(p.groupby("yyyymm").indices.values())
    RB = [_rangs(SB[idx]) for idx in groupes]
    lignes = []
    for k in decalages:
        cle = p[["permno"]].assign(yyyymm=decaler(p["yyyymm"].to_numpy(), -k))
        SA = cle.merge(signaux[["permno", "yyyymm"] + noms], how="left", on=["permno", "yyyymm"])[noms].to_numpy(
            np.float64)
        somme, compte = np.zeros((len(noms), len(caracs))), np.zeros((len(noms), len(caracs)))
        for idx, rb in zip(groupes, RB):
            r, _ = _pearson_paires(_rangs(SA[idx]), rb)
            ok = ~np.isnan(r)
            somme[ok] += r[ok]
            compte[ok] += 1
        with np.errstate(invalid="ignore"):
            moy = np.abs(somme / compte)
        for i, s in enumerate(noms):
            j = int(np.nanargmax(moy[i]))
            lignes.append({"signal": s, "decalage_mois": k, "corr_max_abs": float(moy[i, j]), "colonne": caracs[j]})
    t = pd.DataFrame(lignes)
    return t.loc[t.groupby("signal")["corr_max_abs"].idxmax()].reset_index(drop=True)


# --- Étape 2 : f-280 à f-282, seulement si l'audit retient des signaux ---------------------------------------------------

F132 = "f-132_estimations"
CONTEXTE = ("F04", F132)
CONTROLE = "f-132_controle"          # f-132 refaite ici avec les 147 colonnes seules : doit redonner f-132
VARIANTES = ("f-280_bloc", "f-281_ic", "f-282_melange")
CALCULEES = (CONTROLE, "f-280_bloc", "f-281_ic")
VALIDATION = ("v1718", "v1920")
POIDS_MELANGE = 0.25
T_IC = 1.96                          # IC moyen d'entraînement significatif à 5 %, bilatéral
MOIS_IC_MIN = 12
T_MIN, MARGE_IR, BORNE_BETA, ROTATION_MAX = 1.5, 0.10, 0.10, 400.0
TOL_PREV = 1e-10                     # écart absolu toléré entre f-132 refaite et f-132 archivée
GRAINE = 280
DEBUT_BRUIT_PIT = "2018-12"          # contrôle point dans le temps de 2017-2018


def retenus() -> list[str]:
    """Signaux retenus par l'audit committé."""
    return list(json.loads((SORTIE / "audit.json").read_text(encoding="utf-8"))["retenus"])


def signes(noms: list[str]) -> np.ndarray:
    """Sens documenté par les auteurs (colonne Sign de SignalDoc : +1 si la valeur haute précède un rendement haut)."""
    d = doc().set_index("signal")
    return d.loc[noms, "signe"].astype(float).to_numpy()


def valeurs_decalees(cles: pd.DataFrame, noms: list[str], signaux: pd.DataFrame | None = None) -> np.ndarray:
    """Valeurs OSAP brutes de chaque ligne (permno, eom) prises au mois eom - décalage du signal."""
    signaux = aligner() if signaux is None else signaux
    cat = doc().set_index("signal")["categorie"]
    ym = mois_int(cles["eom"])
    idx = signaux.set_index(["permno", "yyyymm"])
    V = np.full((len(cles), len(noms)), np.nan)
    for j, s in enumerate(noms):
        src = pd.MultiIndex.from_arrays([cles["permno"].to_numpy(), decaler(ym, decalage(s, cat[s]))])
        V[:, j] = idx[s].reindex(src).to_numpy(np.float64)
    return V


def rangs_osap(cles: pd.DataFrame, V: np.ndarray) -> np.ndarray:
    """Rangs mensuels [-1, 1] de chaque signal, médiane du mois pour les trous (transformation du kit)."""
    from . import variantes_ridge as VR
    out = np.empty(V.shape, dtype=np.float32)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        out[idx] = VR.rangs_groupe(V[idx]).astype(np.float32)
    return out


def contexte_etendu(fin_cibles: str, V: np.ndarray | None = None, bruit_cibles: str | None = None):
    """Clés, Z = (147 rangs du kit, rangs OSAP), mois cibles, sommes, valeurs brutes et cibles."""
    from . import modele as M
    from . import variantes_ridge as VR
    cles, X, _ = M.rangs_mensuels()
    V = valeurs_decalees(cles, retenus()) if V is None else V
    Z = np.hstack([X, rangs_osap(cles, V)])
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64).copy()
    y[mc > VR.m(fin_cibles)] = np.nan
    if bruit_cibles is not None:
        sel = (mc >= VR.m(bruit_cibles)) & ~np.isnan(y)
        y[sel] = np.random.default_rng(GRAINE).normal(scale=0.2, size=int(sel.sum()))
    S = VR.Sommes(Z, y, np.ones(len(y)), mc)
    return cles, Z, mc, S, V, y


def fin_ic(annee: int) -> np.datetime64:
    """Dernier mois cible lu par la sélection de f-281 : fin d'entraînement de l'estimation, au plus décembre Y-3."""
    from . import ridge_moyenne as RM
    from . import variantes_ridge as VR
    return min(RM.calendrier(annee)[0], VR.m(f"{annee - 3}-12"))


def ic_entrainement(V: np.ndarray, y: np.ndarray, mc: np.ndarray, annee: int) -> pd.DataFrame:
    """IC de rang mensuel de chaque signal sur les mois cibles de l'entraînement de l'estimation `annee`."""
    from . import variantes_ridge as VR
    fin = fin_ic(annee)
    lignes = []
    mois = np.unique(mc[(mc >= VR.DEBUT_TRAIN) & (mc <= fin)])
    for j in range(V.shape[1]):
        ics = []
        for m_ in mois:
            idx = np.flatnonzero((mc == m_) & ~np.isnan(y) & ~np.isnan(V[:, j]))
            if len(idx) >= MIN_PAIRES:
                ics.append(np.corrcoef(rankdata(V[idx, j]), rankdata(y[idx]))[0, 1])
        ics = np.array(ics)
        n = len(ics)
        t = float(ics.mean() / ics.std(ddof=1) * np.sqrt(n)) if n >= 2 and ics.std(ddof=1) > 0 else np.nan
        lignes.append({"colonne": j, "mois": n, "IC": float(ics.mean()) if n else np.nan, "t": t,
                       "retenu": bool(n >= MOIS_IC_MIN and abs(t) >= T_IC)})
    out = pd.DataFrame(lignes)
    out["annee"], out["fin_cibles_lues"] = annee, str(fin)
    return out


def apprendre_cols(S, annee: int, cols: np.ndarray) -> dict:
    """RM.apprendre restreint aux colonnes `cols` des sommes (même calendrier, même grille de pénalités)."""
    from . import ridge_moyenne as RM
    from . import variantes_ridge as VR
    fin, dv, fv = RM.calendrier(annee)
    assert fv < VR.m(f"{annee}-01")

    def sous(t):
        return {**t, "sx": t["sx"][cols], "sxy": t["sxy"][cols], "sxx": t["sxx"][np.ix_(cols, cols)]}
    mod = VR.ajuster(sous(S.total(RM.debut_fenetre(fin, None), fin)), sous(S.total(dv, fv)))
    mod["cols"] = cols
    return mod


def colonnes(ligne: str, annee: int, k: int, sel: dict) -> np.ndarray:
    """Colonnes de Z utilisées par l'estimation `annee` de la ligne."""
    base = np.arange(147)
    if ligne == CONTROLE:
        return base
    if ligne == "f-280_bloc":
        return np.arange(147 + k)
    return np.concatenate([base, 147 + np.flatnonzero(sel[annee]["retenu"].to_numpy())])


def predire(periode: str, ctx, lignes=CALCULEES, annees: tuple | None = None, eom_seul: str | None = None):
    """Prévisions des lignes Ridge (moyenne des trois dernières estimations, comme f-132) ; sélections de f-281."""
    from . import ridge_moyenne as RM
    from . import variantes_ridge as VR
    cles, Z, mc, S, V, y = ctx
    k = V.shape[1]
    eom = VR.mois(cles["eom"])
    mods, sel, morceaux = {}, {}, {ligne: [] for ligne in lignes}
    for annee in annees or RM.ANNEES[periode]:
        indices = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            indices = indices[eom[indices] <= VR.m("2026-07")]
        if eom_seul is not None:
            indices = indices[eom[indices] == VR.m(eom_seul)]
        if not len(indices):
            continue
        ans = list(range(max(2017, annee - 2), annee + 1))
        assert max(RM.calendrier(a)[2] for a in ans) < mc[indices].min()
        for ligne in lignes:
            prevs = []
            for a in ans:
                if "f-281" in ligne and a not in sel:
                    sel[a] = ic_entrainement(V, y, mc, a)
                    assert VR.m(sel[a]["fin_cibles_lues"].iloc[0]) < VR.m(f"{a}-01")
                cols = colonnes(ligne, a, k, sel)
                cle = (ligne if ligne != CONTROLE else CONTROLE, a)
                if cle not in mods:
                    mods[cle] = apprendre_cols(S, a, cols)
                prevs.append(VR.prevoir(Z[:, cols], indices, mods[cle]))
            out = cles.loc[indices, ["permno", "eom"]].copy()
            out["ridge"] = np.mean(prevs, axis=0)
            morceaux[ligne].append(out)
    preds = {ligne: pd.concat(m_, ignore_index=True) for ligne, m_ in morceaux.items()}
    journal = {"penalites": {f"{l}_{a}": mods[(l, a)]["alpha"] for (l, a) in mods},
               "selection_f281": {str(a): t.assign(signal=[retenus_ou(V, c) for c in t["colonne"]]).to_dict("records")
                                  for a, t in sel.items()}}
    return preds, journal


def retenus_ou(V: np.ndarray, j: int) -> str:
    """Nom du j-ième signal retenu."""
    noms = retenus()
    return noms[j] if j < len(noms) else f"colonne_{j}"


def composite(cles: pd.DataFrame, V: np.ndarray, noms: list[str]) -> pd.DataFrame:
    """f-282 : moyenne des rangs centrés signés des signaux retenus, par mois (trous ignorés)."""
    from . import reaction_resultats as RR
    sg = signes(noms)
    R = np.full(V.shape, np.nan)
    for idx in pd.Series(np.arange(len(V))).groupby(cles["eom"].to_numpy()).indices.values():
        for j in range(V.shape[1]):
            R[idx, j] = sg[j] * RR.rang_centre(V[idx, j])
    with np.errstate(invalid="ignore"):
        c = np.nanmean(R, axis=1)
    out = cles[["permno", "eom"]].copy()
    out["osap"] = c
    return out


def chemin_prev(periode: str, ligne: str):
    return CACHE / "previsions" / f"{periode}_{ligne}.parquet"


def ecrire_parquet(t: pd.DataFrame, chemin) -> None:
    import os
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(f"{chemin.name}.{os.getpid()}.tmp")
    t.to_parquet(tmp, index=False)
    os.replace(tmp, chemin)


def ecrire_json(chemin, obj) -> None:
    import os
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(f"{chemin.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, chemin)


def score_melange(periode: str, ctx) -> pd.DataFrame:
    """f-282 : f-132 archivée, 25 % du rang du composite OSAP (melanger de la saisonnalité)."""
    from . import ridge_moyenne as RM
    from . import saisonnalite as SA
    cles, _, _, _, V, _ = ctx
    base = RM.previsions(periode, F132)[["permno", "eom", "ridge"]]
    return SA.melanger(base, composite(cles, V, retenus()), "osap", POIDS_MELANGE)


def ecart_previsions(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Écart absolu maximal entre deux jeux de prévisions aux mêmes clés, dans le même ordre."""
    assert len(a) == len(b)
    assert np.array_equal(a["permno"].to_numpy(), b["permno"].to_numpy())
    assert np.array_equal(pd.to_datetime(a["eom"]).to_numpy(), pd.to_datetime(b["eom"]).to_numpy())
    return float(np.max(np.abs(a["ridge"].to_numpy() - b["ridge"].to_numpy())))


def produire(periode: str, ctx) -> dict:
    """Prévisions des quatre lignes calculées de la période, gardées hors git."""
    preds, journal = predire(periode, ctx)
    preds["f-282_melange"] = score_melange(periode, ctx)
    for ligne, t in preds.items():
        ecrire_parquet(t, chemin_prev(periode, ligne))
    return journal


def previsions(periode: str, ligne: str) -> pd.DataFrame:
    from . import ridge_moyenne as RM
    if ligne in CONTEXTE:
        return RM.previsions(periode, ligne)[["permno", "eom", "ridge"]]
    return pd.read_parquet(chemin_prev(periode, ligne))


# --- Simulation et mesures (moteur F04 à 271 lignes, comme vintages_f132) -------------------------------------------------

def chemin_serie(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer(periode: str, ligne: str) -> dict:
    """Une ligne dans le moteur F04 à 271 lignes, rendement total ; série gardée hors git."""
    import pickle
    from . import backtest as B
    from . import controles as K
    from . import f04 as F4
    from . import optimisation as Op
    pred = previsions(periode, ligne)
    prep = B.preparer(pred, "ridge", debut=F4.PERIODES[periode][0])
    pp, options = F4.charger_parametres(F4.SORTIE / "parametres_271.json")
    assert options["famille"] == "equilibre" and options["rendement_total"]
    out = {"periode": periode, "ligne": ligne, "note": ""}
    try:
        res, obj = F4.simuler("equilibre", True, periode, prep, pp=pp, nom=ligne)
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
        return out
    serie = {"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
             "initiales": F4.initiales(res, obj), "annuel": Op.annuel(res).assign(ligne=ligne, periode=periode)}
    f = chemin_serie(periode, ligne)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(serie))
    return out


def lancer(travaux: list[tuple[str, str]]) -> list[dict]:
    """Simulations en parallèle, une par processus."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    with ProcessPoolExecutor(max_workers=min(4, len(travaux)), mp_context=get_context("spawn")) as ex:
        return [fu.result() for fu in [ex.submit(executer, p, n) for p, n in travaux]]


def lire_serie(periode: str, ligne: str) -> dict:
    import pickle
    from . import ridge_moyenne as RM
    if ligne in CONTEXTE:
        return RM.lire_serie(periode, ligne)
    return pickle.loads(chemin_serie(periode, ligne).read_bytes())


def serie_bloc(bloc: str, ligne: str) -> dict:
    """Série d'un bloc ; 2017-2020 joint les deux validations sans compter leurs constructions initiales."""
    if bloc != "2017-2020":
        return lire_serie(bloc, ligne)
    a, b = (lire_serie(p, ligne) for p in VALIDATION)
    assert a["jour"].index.max() < b["jour"].index.min()
    return {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
            "formations": list(a["formations"]) + list(b["formations"]),
            "initiales": list(a["initiales"]) + list(b["initiales"])}


def ecart_vl(a: dict, b: dict) -> float:
    assert a["jour"].index.equals(b["jour"].index)
    return float(np.max(np.abs(a["jour"]["nav"].to_numpy() / b["jour"]["nav"].to_numpy() - 1)))


def mesurer(bloc: str, ligne: str, notes: dict) -> dict:
    """Mesures du moteur, IR contre le cash, t contre f-132 et contre F04."""
    from . import f04 as F4
    from . import lot_construction as LC
    out = {"bloc": bloc, "ligne": ligne, "note": notes.get(ligne, "")}
    if out["note"]:
        return out
    s = serie_bloc(bloc, ligne)
    out.update(LC.mesurer(s, s["initiales"]))
    out["frais_%VL/an"] = out["cout_trading_%VL/an"] + out["emprunt_%VL/an"]
    for ref, suffixe in ((F132, "f132"), ("F04", "F04")):
        if ligne == ref:
            continue
        d = F4.t_contre(s["jour"], serie_bloc(bloc, ref)["jour"])
        out[f"diff_mensuelle_%_{suffixe}"] = d["diff_mensuelle_%"]
        out[f"t_{suffixe}"] = d["t_diff"]
        out[f"mois_{suffixe}"] = d["mois_diff"]
    return out


def ic_scores(periode: str, lignes=CONTEXTE + VARIANTES) -> pd.DataFrame:
    """IC de rang mensuel des scores sur tout l'univers, cibles de la période lue."""
    cles = pd.read_parquet(C.CACHE / "rangs_cles.parquet")[["permno", "eom", "ret_exc_lead1m"]]
    out = []
    for ligne in lignes:
        p = previsions(periode, ligne).merge(cles, on=["permno", "eom"], validate="one_to_one")
        m_ = p.groupby("eom").apply(lambda x: x["ridge"].corr(x["ret_exc_lead1m"], method="spearman"),
                                    include_groups=False).dropna()
        out.append({"periode": periode, "ligne": ligne, "IC": float(m_.mean()),
                    "t_IC": float(m_.mean() / m_.std() * np.sqrt(len(m_))), "mois": len(m_)})
    return pd.DataFrame(out)


def choisir(reg: pd.DataFrame) -> dict:
    """Face à f-132 : t >= 1,5, bêtas dans ±0,10, rotation < 400 %, IR net >= f-132 + 0,10, aucun refus."""
    t = reg.set_index("ligne")
    ref = float(t.loc[F132, "IR_net"])
    cand = {}
    for ligne in VARIANTES:
        r = t.loc[ligne]
        if isinstance(r.get("note"), str) and bool(r.get("note")):
            cand[ligne] = {"eligible": False, "refuse": True}
            continue
        d = {"IR_net": float(r["IR_net"]), "t_f132": float(r["t_f132"]), "beta_quotidien": float(r["beta_quotidien"]),
             "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"]),
             "frais": float(r["frais_%VL/an"]), "refuse": False}
        d["t_suffisant"] = bool(d["t_f132"] >= T_MIN)
        d["betas"] = bool(abs(d["beta_quotidien"]) <= BORNE_BETA and abs(d["beta_mensuel"]) <= BORNE_BETA)
        d["rotation_ok"] = bool(d["rotation"] < ROTATION_MAX)
        d["marge"] = bool(d["IR_net"] >= ref + MARGE_IR)
        d["eligible"] = d["t_suffisant"] and d["betas"] and d["rotation_ok"] and d["marge"]
        cand[ligne] = d
    admis = sorted((x for x in VARIANTES if cand[x]["eligible"]), key=lambda x: (-cand[x]["IR_net"], cand[x]["frais"], x))
    return {"ligne": admis[0] if admis else F132, "IR_net_f132": ref, "candidats": cand}


def controles() -> dict:
    """Avant toute simulation : f-132 refaite = f-132, point dans le temps des signaux et des cibles, décalages."""
    from . import ridge_moyenne as RM
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu")
    noms = retenus()
    assert noms, "l'audit ne retient aucun signal : pas d'étape 2"
    ctx = contexte_etendu("2020-12")
    journaux = {p: produire(p, ctx) for p in VALIDATION}
    reproduction = {p: ecart_previsions(previsions(p, CONTROLE), RM.previsions(p, F132)) for p in VALIDATION}
    # Point dans le temps : valeurs OSAP datées de décembre 2018 et après, et cibles de 2019 et après, remplacées par
    # du bruit ; les prévisions de 2017-2018 (dernière formation 2018-11) ne doivent pas bouger.
    cles = ctx[0]
    signaux = aligner()
    bruite = signaux.copy()
    rng = np.random.default_rng(GRAINE)
    tard = bruite["yyyymm"] >= int(DEBUT_BRUIT_PIT.replace("-", ""))
    for s in noms:
        bruite.loc[tard, s] = rng.normal(size=int(tard.sum())).astype(np.float32)
    V_b = valeurs_decalees(cles, noms, bruite)
    ctx_b = contexte_etendu("2020-12", V=V_b, bruit_cibles="2019-01")
    pb, _ = predire("v1718", ctx_b)
    pit = {ligne: ecart_previsions(pb[ligne], previsions("v1718", ligne)) for ligne in CALCULEES}
    mb = SA_melange_v1718(ctx_b)
    pit["f-282_melange"] = ecart_previsions(mb, previsions("v1718", "f-282_melange"))
    # Décalage : la valeur lue pour la formation eom vient du mois eom - décalage, jamais d'après.
    cat = doc().set_index("signal")["categorie"]
    decalages = {s: decalage(s, cat[s]) for s in noms}
    assert all(v >= 1 for s, v in decalages.items() if cat[s] == "Accounting")
    ok = all(v <= TOL_PREV for v in reproduction.values()) and all(v == 0.0 for v in pit.values())
    out = {"regle": REGLE_ETAPE2, "ecrit_le": datetime.now().isoformat(timespec="seconds"), "ok": bool(ok),
           "signaux": noms, "decalages": decalages, "reproduction_f132_ecart_max": reproduction,
           "point_dans_le_temps_v1718_ecart_max": pit, "journal_v1718": journaux["v1718"],
           "journal_v1920": journaux["v1920"]}
    ecrire_json(SORTIE / "controles.json", out)
    if not ok:
        raise SystemExit(f"contrôles échoués : {reproduction} {pit}")
    return out


def SA_melange_v1718(ctx) -> pd.DataFrame:
    """f-282 sur 2017-2018 avec un contexte donné (contrôle point dans le temps)."""
    return score_melange("v1718", ctx)


REGLE_ETAPE2 = "JOURNAL.md, 25/10 08:22, règle de f-280 à f-282 (commit après 7ff0c06)"


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés à part ; f-132 refaite = f-132 en VL ; choix sur 2017-2020 regroupés."""
    from . import optimisation as Op
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert ctl["ok"], "lancer controles avant les simulations"
    debut = datetime.now().isoformat(timespec="seconds")
    res = lancer([(p, n) for p in VALIDATION for n in (CONTROLE,) + VARIANTES])
    notes = {}
    for r in res:
        if r["note"]:
            notes[r["ligne"]] = (notes.get(r["ligne"], "") + f" {r['periode']} : {r['note']}").strip()
    assert CONTROLE not in notes, notes
    vl = {p: ecart_vl(lire_serie(p, CONTROLE), lire_serie(p, F132)) for p in VALIDATION}
    ecrire_json(SORTIE / "controle_vl_validation.json", {"ecart_relatif_VL_max": vl, "debut": debut})
    assert all(v < 1e-9 for v in vl.values()), vl
    lignes = CONTEXTE + VARIANTES
    for bloc in VALIDATION + ("2017-2020",):
        pd.DataFrame([mesurer(bloc, n, notes) for n in lignes]).to_csv(
            SORTIE / f"{'regroupe' if bloc == '2017-2020' else bloc}.csv", index=False)
    pd.concat([lire_serie(p, n)["annuel"] for p in VALIDATION for n in lignes if n not in notes]).to_csv(
        SORTIE / "annuel_2017_2020.csv", index=False)
    pd.concat([ic_scores(p) for p in VALIDATION]).to_csv(SORTIE / "ic_validation.csv", index=False)
    choix = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    choix.update(regle=REGLE_ETAPE2, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part)",
                 controle_vl_f132=vl, ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=Op.empreinte(SORTIE / "regroupe.csv"), test_lu=False, config_py="inchangé")
    ecrire_json(SORTIE / "choix.json", choix)
    return choix


def choix_committe() -> dict:
    """choix.json existe, est suivi par git et n'a pas changé depuis son commit."""
    import subprocess
    f = SORTIE / "choix.json"
    assert f.exists(), "pas de choix.json"
    assert not subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT,
                              capture_output=True, text=True).stdout.strip(), "choix.json modifié depuis le commit"
    assert subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT,
                          capture_output=True).returncode == 0, "choix.json non committé"
    return json.loads(f.read_text(encoding="utf-8"))


def test(numero: str) -> dict:
    """Lecture unique du test : contrôle f-132 refaite, trois variantes, F04 et f-132 archivées."""
    from . import ridge_moyenne as RM
    choix = choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        raise SystemExit("le test a déjà été lu")
    h = {"lecture": numero, "debut_lecture": datetime.now().isoformat(timespec="seconds"), "choix": choix["ligne"]}
    ecrire_json(f_h, h)
    ctx = contexte_etendu("2026-08")
    h["journal"] = produire("test", ctx)
    h["reproduction_f132_ecart_max"] = ecart_previsions(previsions("test", CONTROLE), RM.previsions("test", F132))
    ecrire_json(f_h, h)
    assert h["reproduction_f132_ecart_max"] <= TOL_PREV, h
    r0 = executer("test", CONTROLE)
    assert not r0["note"], r0
    h["ecart_relatif_VL_max_controle"] = ecart_vl(lire_serie("test", CONTROLE), lire_serie("test", F132))
    ecrire_json(f_h, h)
    assert h["ecart_relatif_VL_max_controle"] < 1e-9, h
    res = lancer([("test", n) for n in VARIANTES])
    notes = {r["ligne"]: r["note"] for r in res if r["note"]}
    lignes = CONTEXTE + VARIANTES
    pd.DataFrame([mesurer("test", n, notes) for n in lignes]).to_csv(SORTIE / "test.csv", index=False)
    pd.concat([lire_serie("test", n)["annuel"] for n in lignes if n not in notes]).to_csv(
        SORTIE / "test_annuel.csv", index=False)
    ic_scores("test").to_csv(SORTIE / "ic_test.csv", index=False)
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=("aligner", "audit", "controles", "valider", "test"))
    ap.add_argument("--lecture", default="")
    a = ap.parse_args()
    if a.etape == "aligner":
        print(aligner(force=True).shape)
    elif a.etape == "audit":
        print(json.dumps(audit(), ensure_ascii=False, indent=2, default=str))
    elif a.etape == "controles":
        print(json.dumps(controles(), ensure_ascii=False, indent=1, default=str)[:4000])
    elif a.etape == "valider":
        print(json.dumps(valider(), ensure_ascii=False, indent=1, default=str))
    else:
        assert a.lecture, "--lecture T.. obligatoire"
        print(json.dumps(test(a.lecture), ensure_ascii=False, indent=1, default=str))
