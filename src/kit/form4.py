"""Transactions Form 4 datées au dépôt, variables mensuelles et essai sur la jambe courte."""
from __future__ import annotations

import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import backtest as B, config as C, portefeuille as PF
from .jambe_short import ic_cellules, resume_ic, vendables
from .secteur_risque import mesurer, params_retenue

SOURCE = C.EXTERNES / "form4"
SORTIE = C.SORTIES / "form4"
DERIVES = SOURCE / "derives"
LIEN = C.EXTERNES / "edgar" / "derives" / "lien_mensuel.parquet"
VARIABLES = ("achats_nets_3m", "achats_nets_6m", "vendeurs_distincts_3m", "part_ventes_opportunistes_3m")
NOMS = ("retenue", "f-001_departage", "f-002_score")
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}


def table(z: zipfile.ZipFile, nom: str, colonnes: list[str]) -> pd.DataFrame:
    """Lit les seules colonnes utiles, en conservant les identifiants avec leurs zéros."""
    with z.open(nom) as f:
        t = pd.read_csv(f, sep="\t", dtype=str, usecols=lambda c: c in colonnes, low_memory=False)
    for c in colonnes:
        if c not in t:
            t[c] = pd.NA
    return t[colonnes]


def extraire_archive(chemin: Path, ciks: set[int]) -> pd.DataFrame:
    """Garde les transactions P/S sur actions ordinaires des dirigeants des CIK liés."""
    with zipfile.ZipFile(chemin) as z:
        s = table(z, "SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK"])
        s = s[s.DOCUMENT_TYPE.eq("4")].copy()
        s["cik"] = pd.to_numeric(s.ISSUERCIK, errors="coerce")
        s = s[s.cik.isin(ciks)]
        o = table(z, "REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
        o = o[o.RPTOWNER_RELATIONSHIP.str.contains("Officer", case=False, na=False)]
        t = table(z, "NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE",
                                             "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE",
                                             "TRANS_ACQUIRED_DISP_CD"])
    t = t[t.TRANS_CODE.isin(["P", "S"])].copy()
    t = t[t.SECURITY_TITLE.str.contains(r"common|ordinary|class [a-z] shares", case=False, na=False)]
    t = t[~t.SECURITY_TITLE.str.contains(r"option|unit|restricted|preferred|warrant|depositary|phantom", case=False, na=False)]
    t = t.merge(s[["ACCESSION_NUMBER", "FILING_DATE", "cik"]], on="ACCESSION_NUMBER", how="inner")
    t = t.merge(o[["ACCESSION_NUMBER", "RPTOWNERCIK"]], on="ACCESSION_NUMBER", how="inner")
    t["depot"] = pd.to_datetime(t.FILING_DATE, format="%d-%b-%Y", errors="coerce")
    t["execution"] = pd.to_datetime(t.TRANS_DATE, format="%d-%b-%Y", errors="coerce")
    t["dollars"] = pd.to_numeric(t.TRANS_SHARES, errors="coerce") * pd.to_numeric(t.TRANS_PRICEPERSHARE, errors="coerce")
    t = t[t.depot.notna() & t.execution.notna() & t.dollars.gt(0) & t.RPTOWNERCIK.notna()]
    t = t[t.execution.le(t.depot) & t.TRANS_ACQUIRED_DISP_CD.eq(t.TRANS_CODE.map({"P": "A", "S": "D"}))]
    return t[["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "cik", "RPTOWNERCIK", "depot", "execution", "TRANS_CODE", "dollars"]]


def transactions(force: bool = False) -> pd.DataFrame:
    """Extrait les archives SEC et lie chaque dépôt au permno du mois du dépôt."""
    sortie = DERIVES / "transactions.parquet"
    if sortie.exists() and not force:
        return pd.read_parquet(sortie)
    lien = pd.read_parquet(LIEN, columns=["permno", "eom", "cik"])
    ciks = set(lien.cik.dropna().astype(int))
    chemins = sorted(SOURCE.glob("20??q?_form345.zip"))
    attendus = {f"{y}q{q}_form345.zip" for y in range(2017, 2027) for q in range(1, 5) if (y, q) <= (2026, 3)}
    if {p.name for p in chemins} != attendus:
        raise FileNotFoundError(f"Archives manquantes : {sorted(attendus - {p.name for p in chemins})}")
    parts = [extraire_archive(p, ciks) for p in chemins]
    t = pd.concat(parts, ignore_index=True).drop_duplicates(["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "RPTOWNERCIK"])
    t["eom"] = t.depot + pd.offsets.MonthEnd(0)
    lien["eom"] = pd.to_datetime(lien.eom)
    t = t.merge(lien, on=["cik", "eom"], how="inner", validate="many_to_many")
    t = t[t.depot.le(pd.Timestamp(C.FIN_OOS))].copy()
    t["routine"] = False
    ventes = t[t.TRANS_CODE.eq("S")].copy()
    ventes["annee"] = ventes.depot.dt.year
    ventes["mois"] = ventes.depot.dt.month
    cles = set(zip(ventes.cik, ventes.RPTOWNERCIK, ventes.annee, ventes.mois))
    t.loc[ventes.index, "routine"] = [(c, o, y - 1, m) in cles and (c, o, y - 2, m) in cles
                                       for c, o, y, m in zip(ventes.cik, ventes.RPTOWNERCIK, ventes.annee, ventes.mois)]
    DERIVES.mkdir(parents=True, exist_ok=True)
    t.to_parquet(sortie, index=False)
    return t


def variables_formation(t: pd.DataFrame, date: pd.Timestamp, me: pd.DataFrame) -> pd.DataFrame:
    """Fenêtres de dépôts strictement antérieurs à la séance de formation."""
    passe = t[t.depot.lt(date)]
    trois = passe[passe.depot.gt(date - pd.DateOffset(months=3))]
    six = passe[passe.depot.gt(date - pd.DateOffset(months=6))]
    a = me[["permno", "me"]].copy().set_index("permno")
    for mois, lignes in ((3, trois), (6, six)):
        signe = lignes.TRANS_CODE.map({"P": 1, "S": -1}).to_numpy()
        achats = pd.Series(lignes.dollars.to_numpy() * signe, index=lignes.permno).groupby(level=0).sum()
        a[f"achats_nets_{mois}m"] = achats / (a.me * 1e6)
    v = trois[trois.TRANS_CODE.eq("S")]
    a["vendeurs_distincts_3m"] = v.groupby("permno").RPTOWNERCIK.nunique()
    total = v.groupby("permno").dollars.sum()
    opportun = v[~v.routine].groupby("permno").dollars.sum()
    a["part_ventes_opportunistes_3m"] = (opportun / total).fillna(0).where(total.notna())
    avec_transaction = set(trois.permno)
    sans_vente = a.index.isin(avec_transaction) & ~a.index.isin(total.index)
    a.loc[sans_vente, "vendeurs_distincts_3m"] = 0
    a.loc[sans_vente, "part_ventes_opportunistes_3m"] = 0
    return a.reset_index()


def annoter(prep: dict, t: pd.DataFrame, pp: C.ParamsPortefeuille) -> pd.DataFrame:
    """Ajoute le signal baissier et conserve les valeurs manquantes pour les diagnostics."""
    dates = prep["dates"]
    rows = []
    for f, ctx in prep["formations"].items():
        date = dates[f]
        eom = (date - pd.offsets.MonthEnd(1)).normalize()
        me = pd.DataFrame({"permno": prep["permnos"], "me": ctx["me_formation"]})
        v = variables_formation(t, date, me)
        s = PF.neutraliser_signal(ctx["signal"], ctx) if pp.neutralite == "facteurs" else ctx["signal"]
        # Le filtre de capacité utilise la VL réelle seulement dans le diagnostic après simulation.
        E = ctx["univers"] & (ctx["me_formation"] >= C.MANDAT.plancher_short_me) & (ctx["me_eom"] >= C.MANDAT.plancher_short_me)
        x = np.column_stack([v[k].to_numpy(dtype=float) for k in VARIABLES])
        x[:, :2] *= -1
        rangs = np.full(x.shape, 0.5)
        for j in range(x.shape[1]):
            ok = E & np.isfinite(x[:, j])
            if ok.sum() > 1:
                rangs[ok, j] = (rankdata(x[ok, j]) - 1) / (ok.sum() - 1)
        signal_baissier = rangs.mean(axis=1) - 0.5
        ctx["form4"] = signal_baissier
        ctx["form4_brut"] = x
        ctx["form4_present"] = np.isfinite(x).any(axis=1)
        rows.append({"date": date, "eom": eom, "n_vendables_avant_capacite": int(E.sum()),
                     "n_avec_depot": int((E & ctx["form4_present"]).sum())})
    return pd.DataFrame(rows)


def choisir_form4(s, elig_long, elig_short, w_actuel, ctx, pp, variante: str):
    """Garde les longs F03 et reclasse les shorts selon la variante figée."""
    longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
    elig_short[longs] = False
    s2 = s.copy()
    if variante == "f-001_departage":
        ids = np.flatnonzero(elig_short)
        groupe = ids[np.argsort(s[ids], kind="stable")[:2 * pp.n_short]]
        if len(groupe) > 1:
            r = (rankdata(s[groupe]) - 1) / (len(groupe) - 1)
            b = (rankdata(-ctx["form4"][groupe]) - 1) / (len(groupe) - 1)
            ordre = np.lexsort((s[groupe], 0.5 * r + 0.5 * b))
            s2[groupe[ordre]] = np.sort(s[groupe])
    else:
        s2[elig_short] = s[elig_short] - ctx["form4"][elig_short]
    shorts = PF.choisir_jambe(s2, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)
    return longs, shorts


def preparer(periode: str) -> tuple[dict, pd.DataFrame]:
    """Prépare le fonds F03 et annote ses formations sans consulter les rendements futurs."""
    debut, _ = PERIODES[periode]
    pred = pd.read_parquet(C.SORTIES / ("predictions_validation.parquet" if periode == "validation" else "predictions.parquet"))
    pp = params_retenue()
    prep = B.preparer(pred, pp.signal, debut=debut)
    couverture = annoter(prep, transactions(), pp)
    return prep, couverture


def simuler(prep: dict, variante: str, fin: str) -> dict:
    """Simule F03 ou la variante avec les contrôles du moteur."""
    if variante == "retenue":
        p = prep
    else:
        from functools import partial
        fn = partial(choisir_form4, variante=variante)
        p = {**prep, "formations": {f: {**ctx, "choix_jambes": fn} for f, ctx in prep["formations"].items()}}
    return B.simuler(p, params_retenue(), C.ParamsCouts(), nom=variante, fin=fin)


def ic_partiel(prep: dict, res: dict, fin: str) -> pd.DataFrame:
    """IC mensuel à secteur et quintile de score comparables parmi les vendables."""
    from .jambe_short import navs_formation
    pp = params_retenue()
    dates, R = prep["dates"], prep["R"]
    navs = navs_formation(res, dates)
    fs = sorted(navs)
    limite = int(np.searchsorted(dates, pd.Timestamp(fin), side="right")) - 1
    out = []
    for i, f in enumerate(fs):
        ctx = prep["formations"][f]
        s = PF.neutraliser_signal(ctx["signal"], ctx) if pp.neutralite == "facteurs" else ctx["signal"]
        E = vendables(ctx, navs[f], pp) & np.isfinite(s)
        fv = fs[i + 1] if i + 1 < len(fs) else limite
        rr = np.clip(R[f + 1:fv + 1][:, E].astype(float), -0.5, 0.5)
        y = -(np.prod(1 + np.nan_to_num(rr), axis=0) - 1)
        sv = s[E]
        q = np.searchsorted(np.quantile(sv, [0.2, 0.4, 0.6, 0.8]), sv, side="right")
        cellule = ctx["secteur"][E].astype(int) * 5 + q
        vals = ctx["form4_brut"][E]
        comps = np.column_stack([-vals[:, 0], -vals[:, 1], vals[:, 2], vals[:, 3], ctx["form4"][E]])
        comps[~ctx["form4_present"][E], -1] = np.nan
        ligne = {"date": dates[f], "n_vendables": int(E.sum()), "n_avec_depot": int(ctx["form4_present"][E].sum())}
        for j, nom in enumerate((*VARIABLES, "composite")):
            ok = np.isfinite(comps[:, j]) & np.isfinite(y)
            ligne[f"ic_{nom}"] = ic_cellules(comps[ok, j], y[ok], cellule[ok]) if ok.sum() > 10 else np.nan
            ligne[f"n_{nom}"] = int(ok.sum())
        out.append(ligne)
    return pd.DataFrame(out)


def validation() -> dict:
    """Calcule l'effet marginal, les trois livres et écrit le choix avant le test."""
    from . import controles as K
    SORTIE.mkdir(parents=True, exist_ok=True)
    prep, couverture = preparer("validation")
    couverture.to_csv(SORTIE / "couverture_validation.csv", index=False)
    fin = PERIODES["validation"][1]
    res0 = simuler(prep, "retenue", fin)
    ic = ic_partiel(prep, res0, fin)
    ic.to_csv(SORTIE / "ic_validation.csv", index=False)
    stats = {n: resume_ic(ic, f"ic_{n}") for n in (*VARIABLES, "composite")}
    (SORTIE / "ic_resume_validation.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    lignes = [mesurer(prep, params_retenue(), fin, "retenue")]
    for nom in NOMS[1:]:
        from functools import partial
        fn = partial(choisir_form4, variante=nom)
        p = {**prep, "formations": {f: {**ctx, "choix_jambes": fn} for f, ctx in prep["formations"].items()}}
        try:
            lignes.append(mesurer(p, params_retenue(), fin, nom))
        except K.Violation as e:
            lignes.append({"variante": nom, "note": str(e)})
    v = pd.DataFrame(lignes)
    v.to_csv(SORTIE / "validation.csv", index=False)
    ref = float(v.set_index("variante").loc["retenue", "IR_net"])
    couv = float(ic.n_avec_depot.sum() / ic.n_vendables.sum())
    ok_ic = stats["composite"]["IC"] > 0 and stats["composite"]["t"] >= 2 and couv >= 0.5
    candidats = v[v.variante.ne("retenue") & v.IR_net.ge(ref + 0.10) & v.beta_quotidien.abs().le(0.10)
                  & v.beta_mensuel.abs().le(0.10) & v["rotation_9.3_%/an"].lt(400)] if ok_ic else v.iloc[0:0]
    choix = str(candidats.sort_values("IR_net", ascending=False).iloc[0].variante) if len(candidats) else "retenue"
    d = {"ligne": choix, "IR_net_retenue": ref, "couverture": couv, "ic_composite": stats["composite"],
         "regle": "JOURNAL.md, Form 4, commit b844770", "ecrit_le": datetime.now().isoformat(timespec="seconds")}
    (SORTIE / "choix.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    return d


def test() -> pd.DataFrame:
    """Lit le test une fois après le choix de validation."""
    if not (SORTIE / "choix.json").exists():
        raise RuntimeError("Choix de validation absent")
    if (SORTIE / "test.csv").exists():
        raise RuntimeError("Test déjà lu")
    (SORTIE / "test_horodatage.json").write_text(json.dumps({"debut": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    prep, couverture = preparer("test")
    couverture.to_csv(SORTIE / "couverture_test.csv", index=False)
    fin = PERIODES["test"][1]
    res0 = simuler(prep, "retenue", fin)
    ic = ic_partiel(prep, res0, fin)
    ic.to_csv(SORTIE / "ic_test.csv", index=False)
    (SORTIE / "ic_resume_test.json").write_text(json.dumps({n: resume_ic(ic, f"ic_{n}") for n in (*VARIABLES, "composite")}, indent=2), encoding="utf-8")
    lignes = [mesurer(prep, params_retenue(), fin, "retenue")]
    for nom in NOMS[1:]:
        from functools import partial
        fn = partial(choisir_form4, variante=nom)
        p = {**prep, "formations": {f: {**ctx, "choix_jambes": fn} for f, ctx in prep["formations"].items()}}
        lignes.append(mesurer(p, params_retenue(), fin, nom))
    v = pd.DataFrame(lignes)
    v.to_csv(SORTIE / "test.csv", index=False)
    return v


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "validation"
    if action == "extraire":
        print(len(transactions()))
    elif action == "validation":
        print(validation())
    elif action == "test":
        print(test().to_string(index=False))
