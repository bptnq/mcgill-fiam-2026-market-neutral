"""Étape 5 : le Ridge de la retenue réentraîné sur une fenêtre étendue avant 2015, contre la fenêtre actuelle.

Règle écrite dans JOURNAL.md (24/10) AVANT tout calcul, validation comprise. Lignes :
- `retenue` : le Ridge du kit tel quel (mois cibles d'entraînement depuis 2015-02), signal de main ;
- `etendue_2014` (candidat) : mêmes réglages, mois cibles d'entraînement depuis 2014-02, lignes de 2014 tirées du
  fichier quotidien officiel seul (tous les titres cotés en 2014, radiés compris) et des comptes XBRL ; aucune donnée
  Yahoo, donc aucune sélection sur la survie ;
- `etendue_2010` (information, ne peut pas remplacer la retenue) : mois cibles depuis 2010-02, lignes de 2010-2013
  tirées de Yahoo, qui ne garde que les titres encore cotés en 2026 : la fenêtre d'entraînement est choisie sur la
  survie jusqu'en 2026, une information postérieure à toutes les dates de décision (AGENTS.md, interdit 1).
Avant 2015, une variable non reconstruite ou refusée par la validation 2015-2016 reste vide ; le kit la traite
comme ses propres trous (médiane du mois, rang 0 quand tout le mois est vide). Construction : la retenue de main
(`secteur_risque.params_retenue`), coûts du kit. Choix sur 2019-2020, test 01/2021-08/2026 lu une seule fois.

    PYTHONPATH=src uv run python -m kit.historique.reentrainement previsions
    PYTHONPATH=src uv run python -m kit.historique.reentrainement validation    # puis choix.json
    PYTHONPATH=src uv run python -m kit.historique.reentrainement test          # refuse sans choix.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from .. import backtest as B
from .. import config as C
from .. import controles as K
from .. import donnees as D
from .. import modele as M
from .. import modele_pistes as MP
from .. import univers_liquide as UL
from ..secteur_risque import params_retenue
from . import construire as CO

SORTIE = C.SORTIES / "historique" / "reentrainement"
CACHE = C.CACHE / "historique"
LIGNES = {"retenue": None, "etendue_2014": "2014-02-01", "etendue_2010": "2010-02-01"}
CANDIDATS = ("etendue_2014",)
SOURCES = {"etendue_2014": "_sans_yahoo", "etendue_2010": ""}
DEBUT_LIGNES = {"etendue_2014": "2014-01-31", "etendue_2010": "2010-01-31"}
BORNE_BETA, MARGE_IR = 0.10, 0.10


def variables_acceptees() -> list[str]:
    """Variables gardées par la validation 2015-2016 (marché et comptes)."""
    out = []
    for f in ("validation_marche.csv", "validation_comptables.csv"):
        v = pd.read_csv(CO.SORTIE / f, index_col=0)
        out += [x for x in v.index if bool(v.loc[x, "acceptee"])]
    return out


def lignes_historiques(variante: str, caracs: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """(clés, matrice brute) des lignes avant 2015 de la variante ; colonnes non acceptées laissées vides."""
    suf = SOURCES[variante]
    mk = pd.read_parquet(CO.TRAVAIL / f"marche_2010_2016{suf}.parquet")
    cp = pd.read_parquet(CO.TRAVAIL / f"comptables_2010_2016{suf}.parquet")
    u = CO.univers_rendements(mk)[["permno", "eom", "date", "ret_exc_lead1m"]]
    u = u[u["eom"] >= pd.Timestamp(DEBUT_LIGNES[variante])]
    t = u.merge(mk, on=["permno", "eom"], how="left", suffixes=("", "_m"))
    t = t.merge(cp.drop(columns=["cik", "datadate", "public"]), on=["permno", "eom"], how="left")
    acc = set(variables_acceptees())
    brut = np.full((len(t), len(caracs)), np.nan, dtype=np.float32)
    for k, c in enumerate(caracs):
        if c in acc and c in t.columns:
            brut[:, k] = t[c].to_numpy(dtype=np.float32)
    cles = t[["permno", "eom", "date", "ret_exc_lead1m"]].reset_index(drop=True)
    return cles, brut


def rangs(cles: pd.DataFrame, brut: np.ndarray) -> np.ndarray:
    return UL.rangs_dans(brut, cles["eom"].to_numpy(), np.ones(len(cles), dtype=bool))


def fenetres(cles: pd.DataFrame, annee: int, debut: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    tr, va, te, d = MP.fenetres(cles, annee)
    mois_cible = cles["eom"] + pd.offsets.MonthEnd(1)
    d = {**d, "train_debut": debut}
    tr = ((mois_cible >= debut) & (mois_cible <= d["train_fin"])).to_numpy()
    return tr, va, te, d


def ridge(cles: pd.DataFrame, X: np.ndarray, y: np.ndarray, debut: str, nom: str):
    """Le Ridge du kit (UL.ridge_walk_forward), avec un début d'entraînement donné."""
    connu = ~np.isnan(y)
    val, tests, journal = None, [], []
    for annee in C.ANNEES_TEST:
        f_tr, f_va, te, d = fenetres(cles, annee, debut)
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
        journal.append({"modele": nom, "annee_test": annee, "train_debut": debut, "alpha": float(MP.ALPHAS_RIDGE[k]),
                        "mse_val": float(mse[k]), "n_train": int(tr.sum()), "n_train_avant_2015": int((tr & (cles["eom"] < "2015-01-01").to_numpy()).sum()),
                        "n_val": int(va.sum()), "n_test": int(te.sum())})
    return val, pd.concat(tests, ignore_index=True), journal


def previsions() -> None:
    """Contrôle (la fenêtre actuelle redonne le Ridge du kit), puis les deux fenêtres étendues."""
    CACHE.mkdir(parents=True, exist_ok=True)
    SORTIE.mkdir(parents=True, exist_ok=True)
    cles_k, X_k, caracs = M.rangs_mensuels()
    y_k = cles_k["ret_exc_lead1m"].to_numpy(dtype=np.float64)
    v, t, jr = ridge(cles_k, X_k, y_k, C.PREMIER_MOIS_CIBLE, "retenue")
    # contrôle : le Ridge d'ici redonne celui du kit, recalculé par modele.walk_forward dans un dossier à part
    sorties_kit, C.SORTIES = C.SORTIES, CACHE / "controle_kit"
    try:
        C.SORTIES.mkdir(parents=True, exist_ok=True)
        M.walk_forward(force=True)
        controle = UL.controle_ridge(v, t)
    finally:
        C.SORTIES = sorties_kit
    MP.trace(f"contrôle : Ridge d'ici = Ridge du kit ({controle})")
    sorties = [v.assign(modele="retenue", periode="validation"), t.assign(modele="retenue", periode="test")]
    journal = list(jr)
    couverture = {}
    for nom in ("etendue_2014", "etendue_2010"):
        ch, bh = lignes_historiques(nom, caracs)
        Xh = rangs(ch, bh)
        couverture[nom] = {"lignes": int(len(ch)), "permnos": int(ch["permno"].nunique()),
                           "variables_non_vides": int((~np.isnan(bh)).any(axis=0).sum()),
                           "part_cases_remplies": float((~np.isnan(bh)).mean())}
        cles = pd.concat([ch, cles_k[["permno", "eom", "date", "ret_exc_lead1m"]]], ignore_index=True)
        X = np.vstack([Xh, X_k]).astype(np.float32)
        y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float64)
        v, t, jr = ridge(cles, X, y, LIGNES[nom], nom)
        sorties += [v.assign(modele=nom, periode="validation"), t.assign(modele=nom, periode="test")]
        journal += jr
        MP.trace(f"Ridge {nom} : {len(ch):,} lignes avant 2015, {couverture[nom]['variables_non_vides']} variables")
    pd.concat(sorties, ignore_index=True).to_parquet(CACHE / "ridge_etendu.parquet", index=False)
    pd.DataFrame(journal).to_csv(SORTIE / "ridge_penalites.csv", index=False, float_format="%.6g")
    (SORTIE / "controles.json").write_text(json.dumps({"ridge": controle, "couverture": couverture}, indent=1),
                                           encoding="utf-8")


def signaux(periode: str) -> pd.DataFrame:
    r = pd.read_parquet(CACHE / "ridge_etendu.parquet")
    r = r[r["periode"] == periode]
    base = r[r["modele"] == "retenue"][["permno", "eom"]].copy()
    base["eom"] = pd.to_datetime(base["eom"]).astype("datetime64[ns]")
    for nom in LIGNES:
        base = MP._a_la_colonne(base, r[r["modele"] == nom][["permno", "eom", "signal"]], nom)
    return base


def ic_table(sig: pd.DataFrame, periode: str) -> pd.DataFrame:
    p = D.panel()[["permno", "eom", "ret_exc_lead1m"]]
    p["eom"] = pd.to_datetime(p["eom"]).astype("datetime64[ns]")
    j = sig.merge(p, on=["permno", "eom"], how="left")
    lignes = []
    for nom in LIGNES:
        ic = MP.ic_mensuel(j["eom"], j[nom], j["ret_exc_lead1m"])
        lignes.append({"ligne": nom, "periode": periode, "ic_moyen": ic.mean(), "ic_t": ic.mean() / ic.std() * np.sqrt(len(ic)),
                       "mois": len(ic)})
    return pd.DataFrame(lignes)


def lancer(periode: str) -> pd.DataFrame:
    sig = signaux(periode)
    chemin = SORTIE / f"{periode}.csv"
    faits = set(pd.read_csv(chemin)["ligne"]) if chemin.exists() else set()
    debut, fin = MP.PERIODES[periode]
    pp = params_retenue()
    prep_kit = None
    for ligne in LIGNES:
        if ligne in faits:
            continue
        s = sig[["permno", "eom", ligne]].rename(columns={ligne: "signal_ligne"})
        prep = B.preparer(s, "signal_ligne", debut=debut)
        prep_kit = prep_kit or prep
        info = {"ligne": ligne, "candidat": ligne in CANDIDATS, "train_debut": LIGNES[ligne] or C.PREMIER_MOIS_CIBLE}
        t0 = time.time()
        try:
            res = B.simuler(prep, pp, C.ParamsCouts(), nom=ligne, fin=fin)
            info.update(UL.mesurer(res, prep, prep_kit), note="")
        except K.Violation as e:
            info["note"] = f"refusé par les contrôles : {e}"
        info["secondes"] = round(time.time() - t0)
        MP.ajouter_ligne(chemin, info)
        MP.trace(f"{periode} {ligne} : IR net {info.get('IR_net', np.nan):.3f}, bêtas {info.get('beta_quotidien', np.nan):.2f} "
                 f"et {info.get('beta_mensuel', np.nan):.2f}, rotation {info.get('rotation_9.3_%/an', np.nan):.0f} %")
    f_ic = SORTIE / f"ic_{periode}.csv"
    if not f_ic.exists():
        ic_table(sig, periode).to_csv(f_ic, index=False, float_format="%.5f")
    return pd.read_csv(chemin)


def passe(ligne: pd.Series) -> bool:
    if pd.isna(ligne.get("IR_net")):
        return False
    return (abs(ligne["beta_quotidien"]) <= BORNE_BETA and abs(ligne["beta_mensuel"]) <= BORNE_BETA
            and ligne["rotation_9.3_%/an"] < 100 * C.ROTATION_MAX_ANNUELLE)


def choisir(v: pd.DataFrame) -> dict:
    ref = float(v.set_index("ligne").loc["retenue", "IR_net"])
    cand = v[v["ligne"].isin(CANDIDATS)]
    ok = cand[cand.apply(passe, axis=1)] if len(cand) else cand
    choix = {"ligne": "retenue", "IR_net_retenue": ref, "candidats_qui_passent": ok["ligne"].tolist()}
    if len(ok):
        m = ok.loc[ok["IR_net"].idxmax()]
        choix.update(meilleur_candidat=str(m["ligne"]), IR_net_meilleur=float(m["IR_net"]))
        if m["IR_net"] >= ref + MARGE_IR:
            choix["ligne"] = str(m["ligne"])
    return choix


def ecrire_choix() -> dict:
    if (SORTIE / "test.json").exists():
        raise RuntimeError("le test a déjà été lu : le choix ne se refait pas")
    v = pd.read_csv(SORTIE / "validation.csv")
    if set(v["ligne"]) != set(LIGNES):
        raise RuntimeError("validation incomplète")
    choix = choisir(v)
    choix.update(regle="candidat etendue_2014 : bêtas quotidien et mensuel de validation 2019-2020 dans ±0,10, rotation "
                       "9.3 sous 400 % par an, et IR net d'au moins 0,10 au-dessus de la retenue ; etendue_2010 en "
                       "information seulement (JOURNAL.md, 24/10)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_validation=MP.empreinte(SORTIE / "validation.csv"))
    (SORTIE / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False), encoding="utf-8")
    return choix


def lancer_test() -> pd.DataFrame:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise RuntimeError("choix.json absent : la règle s'applique sur la validation avant toute simulation de test")
    choix = json.loads(f.read_text(encoding="utf-8"))
    if choix["empreinte_validation"] != MP.empreinte(SORTIE / "validation.csv"):
        raise RuntimeError("validation.csv a changé depuis l'écriture du choix")
    meta = SORTIE / "test.json"
    if not meta.exists():
        meta.write_text(json.dumps({"lu_le": datetime.now().isoformat(timespec="seconds"), "choix_ecrit_le": choix["ecrit_le"],
                                    "ligne_choisie": choix["ligne"]}, indent=1, ensure_ascii=False), encoding="utf-8")
    return lancer("test")


def main() -> int:
    etape = sys.argv[1] if len(sys.argv) > 1 else "previsions"
    if etape == "previsions":
        previsions()
    elif etape == "validation":
        print(lancer("validation").to_string())
        print(json.dumps(ecrire_choix(), indent=1, ensure_ascii=False))
    elif etape == "test":
        print(lancer_test().to_string())
    else:
        raise SystemExit(f"étape inconnue : {etape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
