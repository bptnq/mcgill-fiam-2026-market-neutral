"""Étapes 1 et 2 : univers et rendements mensuels avant 2015, puis variables de marché, validées sur 2015-2016.

    PYTHONPATH=src uv run python -m kit.historique.construire apparier   # symboles Yahoo contre le fichier officiel
    PYTHONPATH=src uv run python -m kit.historique.construire marche     # matrices, variables 2010-01 à 2016-12
    PYTHONPATH=src uv run python -m kit.historique.construire valider    # tableau de validation 2015-2016
    PYTHONPATH=src uv run python -m kit.historique.construire publier    # fichiers de donnees_historique/

Sorties de travail dans `donnees_externes/historique/` (hors git), sorties publiées dans `donnees_historique/`
(versionné, exception écrite dans AGENTS.md) et `sorties/historique/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from . import lien as L
from . import marche as MA
from . import quotidien as Q
from . import telecharger_yahoo as TY

TRAVAIL = C.EXTERNES / "historique"
PUBLIE = C.KIT / "donnees_historique"
SORTIE = C.SORTIES / "historique"
DEBUT = pd.Timestamp("2010-01-31")
FIN_HISTO = pd.Timestamp("2014-12-31")
FIN_VALID = pd.Timestamp("2016-12-31")


def apparier() -> pd.DataFrame:
    cand = pd.read_csv(TY.LISTE)
    cand = cand[cand["groupe"].isin(["vivant_2026", "echantillon_radiees"])]
    app = Q.apparier(cand, Q.dsf())
    app.to_parquet(Q.APPARIEMENT, index=False)
    print(app.groupby(["groupe", "statut"]).size().to_string())
    return app


def _mois_calcul() -> list[pd.Timestamp]:
    return list(pd.date_range(DEBUT, FIN_VALID, freq="ME"))


def marche(sans_yahoo: bool = False) -> pd.DataFrame:
    """Calcule toutes les variables de marché de 2010-01 à 2016-12 (la validation lit 2015-2016).

    `sans_yahoo` : le fichier officiel seul (dès 2014), sans aucune donnée Yahoo ; c'est l'entrée de la variante
    d'entraînement sans biais de survivance (étape 5)."""
    app = pd.read_parquet(Q.APPARIEMENT)
    if sans_yahoo:
        app = app.assign(statut="ignore_sans_yahoo")
    q = Q.assembler(appariement=app)
    print(f"matrices : {len(q.dates)} séances, {len(q.permnos)} permnos", flush=True)
    act = L.matrice_actions(q.dates, q.permnos, q.ajust)
    print(f"actions : {np.isfinite(act).mean():.1%} des cases", flush=True)
    m = MA.mensuel(q, act)
    vm = MA.variables_mensuelles(m)
    mois = _mois_calcul()
    vq = MA.variables_quotidiennes(q, mois, act)
    # assemblage long (permno, eom)
    pos = {e: i for i, e in enumerate(m.mois)}
    rows = [pos[e] for e in mois]
    lignes = []
    for k, e in enumerate(mois):
        r = rows[k]
        d = {"permno": q.permnos, "eom": e, "date": m.date[r], "ret": m.ret[r], "shares": m.shares[r],
             "me": m.me[r], "present": m.present[r]}
        for nom, x in vm.items():
            d[nom] = x[r]
        for nom, x in vq.items():
            d[nom] = x[k]
        lignes.append(pd.DataFrame(d))
    out = pd.concat(lignes, ignore_index=True)
    out = out[out["present"] & out["date"].notna()].drop(columns="present")
    # source du rendement du mois : officiel (CRSP) dès 2014, Yahoo avant
    mo_src = pd.DataFrame({"date": q.dates})
    out["source"] = np.where(out["eom"] >= Q.DEBUT_DSF, "crsp_fichier_officiel", "yahoo")
    # âge : à partir du panel officiel (premier mois et âge de ce mois), mois écoulés depuis la première observation
    pan = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom", "age"]).dropna()
    prem = pan.sort_values("eom").groupby("permno").first()
    first_obs = prem["eom"].dt.to_period("M") - prem["age"].astype(int)
    per = out["eom"].dt.to_period("M")
    fo = out["permno"].map(first_obs)
    age = np.array([(p - f).n if isinstance(f, pd.Period) else np.nan for p, f in zip(per, fo)], dtype=float)
    age[age < 0] = np.nan
    out["age"] = age
    out.to_parquet(TRAVAIL / ("marche_2010_2016_sans_yahoo.parquet" if sans_yahoo else "marche_2010_2016.parquet"), index=False)
    print(f"variables : {len(out):,} lignes (permno, mois)", flush=True)
    return out


def table_me(marche_df: pd.DataFrame) -> pd.DataFrame:
    """(permno, eom, me, me_company) : capitalisation du titre et de la société (somme des titres du même permco)."""
    pan = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom"])
    import pyarrow.parquet as pq
    pc = pq.read_table(C.CHARS, columns=["permno", "eom", "permco"]).to_pandas()
    pc["eom"] = pd.to_datetime(pc["eom"])
    premier = pc.sort_values("eom").groupby("permno")["permco"].first()
    m = marche_df[["permno", "eom", "me"]].merge(pc, on=["permno", "eom"], how="left")
    m["permco"] = m["permco"].fillna(m["permno"].map(premier)).fillna(-m["permno"])
    m["me_company"] = m.groupby(["permco", "eom"])["me"].transform(lambda x: x.sum(min_count=1))
    return m


def lien_cik_mensuel(marche_df: pd.DataFrame) -> pd.DataFrame:
    """CIK de chaque (permno, eom) : celui du mois dans le lien du panel, sinon celui du premier mois du permno."""
    lp = L.lien_permno_cik()
    m = marche_df[["permno", "eom"]].merge(lp[["permno", "eom", "cik"]], on=["permno", "eom"], how="left")
    prem = lp.groupby("permno")["cik_premier"].first()
    m["cik"] = m["cik"].fillna(m["permno"].map(prem))
    return m.dropna(subset=["cik"])


def comptables(sans_yahoo: bool = False) -> pd.DataFrame:
    from . import comptables as K
    from . import xbrl as X
    p = pd.read_parquet(K.TRAVAIL / "postes.parquet") if (K.TRAVAIL / "postes.parquet").exists() else K.postes(X.lire())
    v = K.caracteristiques(p)
    suffixe = "_sans_yahoo" if sans_yahoo else ""
    mk = pd.read_parquet(TRAVAIL / f"marche_2010_2016{suffixe}.parquet", columns=["permno", "eom", "me"])
    out = K.au_mois(v, table_me(mk), lien_cik_mensuel(mk))
    out.to_parquet(TRAVAIL / f"comptables_2010_2016{suffixe}.parquet", index=False)
    print(f"comptables : {len(out):,} lignes (permno, mois)", flush=True)
    return out


def univers_rendements(mk: pd.DataFrame) -> pd.DataFrame:
    """Étape 1 : une ligne par (permno, mois) de 2010-01 à 2014-12, au format du panel officiel."""
    import pyarrow.parquet as pq
    fm = Q.facteurs_mensuels()
    app = pd.read_parquet(Q.APPARIEMENT)
    sym = app[app["statut"] == "apparie"].set_index("permno")["symbole"]
    u = mk[["permno", "eom", "date", "ret", "prc", "shares", "me", "dolvol", "source"]].copy()
    u = u.merge(fm[["rf"]], left_on="eom", right_index=True, how="left")
    u["ret_exc"] = u["ret"] - u["rf"]
    u = u.sort_values(["permno", "eom"])
    # cible : rendement excédentaire du mois suivant, du même permno ; janvier 2015 vient du panel officiel
    suiv = u[["permno", "eom", "ret_exc"]].copy()
    suiv["eom"] = suiv["eom"] - pd.offsets.MonthEnd(1)
    pan = pq.read_table(C.CHARS, columns=["permno", "eom", "ret_exc", "permco", "gvkey", "iid", "gics", "sic", "ff49"]).to_pandas()
    pan["eom"] = pd.to_datetime(pan["eom"])
    j15 = pan[pan["eom"] == pd.Timestamp("2015-01-31")][["permno", "ret_exc"]].assign(eom=pd.Timestamp("2014-12-31"))
    suiv = pd.concat([suiv[suiv["eom"] < pd.Timestamp("2014-12-31")], j15])
    u = u.merge(suiv.rename(columns={"ret_exc": "ret_exc_lead1m"}), on=["permno", "eom"], how="left")
    u = u[(u["eom"] >= DEBUT) & (u["eom"] <= FIN_HISTO)]
    # identifiants du premier mois du panel officiel (permco, gvkey, iid, gics, sic, ff49) : étiquettes d'après,
    # données pour la jointure seulement (le secteur sert à la construction du livre, jamais au modèle)
    prem = pan.sort_values("eom").groupby("permno").first()[["permco", "gvkey", "iid", "gics", "sic", "ff49"]]
    u = u.join(prem, on="permno")
    u["cik"] = u["permno"].map(L.cik_avant_2015())
    u["symbole_yahoo"] = u["permno"].map(sym)
    u["dividendes_inclus"] = u["symbole_yahoo"].notna()
    u["dans_panel_2015"] = u["permno"].isin(prem.index)
    return u.drop(columns=["rf"]).reset_index(drop=True)


def couverture(mk: pd.DataFrame) -> dict:
    """Couverture par année et mesure du biais de survivance (radiées), écrites dans sorties/historique/."""
    u = univers_rendements(mk)
    app = pd.read_parquet(Q.APPARIEMENT)
    an = u.assign(annee=u["eom"].dt.year).groupby("annee").agg(
        permnos=("permno", "nunique"), lignes=("permno", "size"),
        permnos_yahoo=("symbole_yahoo", lambda s: s.dropna().nunique()),
        me_mediane=("me", "median"))
    an.to_csv(SORTIE / "couverture_par_annee.csv")
    dsf14 = Q.dsf(pd.Timestamp("2014-12-31"))
    p14 = set(dsf14["permno"].unique())
    pan = pd.read_parquet(C.CACHE / "panel.parquet", columns=["permno", "eom"])
    p15 = set(pan.loc[pan["eom"] == pd.Timestamp("2015-01-31"), "permno"])
    tous_panel = set(pan["permno"])
    radies_2014 = p14 - tous_panel
    ech = app[app["groupe"] == "echantillon_radiees"]
    # écart de rendement 2014 entre titres appariés à Yahoo (vivants en 2026) et les autres, rendement de prix
    d = dsf14.assign(eom=dsf14["date"] + pd.offsets.MonthEnd(0))
    rm = d.groupby(["permno", "eom"])["ret"].apply(lambda r: float(np.prod(1 + r) - 1)).rename("r").reset_index()
    rm["yahoo"] = rm["permno"].isin(set(app.loc[app["statut"] == "apparie", "permno"]))
    ecart = rm.groupby(["eom", "yahoo"])["r"].mean().unstack()
    diff = (ecart[True] - ecart[False])
    out = {
        "permnos_fichier_officiel_2014": len(p14),
        "permnos_panel_janvier_2015": len(p15),
        "radies_en_2014_hors_panel": len(radies_2014),
        "radies_en_2014_avec_rendements_2014": len(radies_2014),
        "radies_en_2014_avec_historique_avant_2014": int(u[(u["eom"] < pd.Timestamp("2014-01-01")) & u["permno"].isin(radies_2014)]["permno"].nunique()),
        "echantillon_radies_2015_2025": int(len(ech)),
        "echantillon_radies_trouves_et_apparies_yahoo": int((ech["statut"] == "apparie").sum()),
        "permnos_2014_avec_historique_yahoo": int(app.loc[app["statut"] == "apparie", "permno"].isin(p14).sum()),
        "part_permnos_2014_avec_historique_avant_2014": float(app.loc[app["statut"] == "apparie", "permno"].isin(p14).sum() / len(p14)),
        "ecart_rendement_mensuel_2014_apparies_moins_autres": float(diff.mean()),
        "ecart_t": float(diff.mean() / diff.std(ddof=1) * np.sqrt(len(diff))),
    }
    (SORTIE / "couverture_survivance.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(an.to_string())
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def publier_marche() -> None:
    """Écrit les fichiers versionnés des étapes 1 et 2 dans donnees_historique/."""
    from .marche import VARIABLES_MARCHE
    PUBLIE.mkdir(exist_ok=True)
    mk = pd.read_parquet(TRAVAIL / "marche_2010_2016.parquet")
    u = univers_rendements(mk)
    u.to_parquet(PUBLIE / "univers_rendements_2010_2014.parquet", index=False, compression="zstd")
    val = pd.read_csv(SORTIE / "validation_marche.csv", index_col=0)
    gardees = [v for v in VARIABLES_MARCHE if v in val.index and bool(val.loc[v, "acceptee"])]
    m = mk[(mk["eom"] >= DEBUT) & (mk["eom"] <= FIN_HISTO)][["permno", "eom"] + gardees]
    m.to_parquet(PUBLIE / "marche_2010_2014.parquet", index=False, compression="zstd")
    pd.read_parquet(Q.APPARIEMENT).to_csv(PUBLIE / "appariement_yahoo.csv", index=False)
    (PUBLIE / "variables_marche_acceptees.json").write_text(json.dumps(gardees, indent=1))
    print(f"univers : {len(u):,} lignes, {u['permno'].nunique():,} permnos ; marché : {len(gardees)} variables")


def publier_comptables() -> None:
    """Étape 3 : variables comptables acceptées et postes trimestriels tels que déposés, dans donnees_historique/."""
    from .comptables import TRAVAIL as TK, VARIABLES_COMPTABLES
    PUBLIE.mkdir(exist_ok=True)
    val = pd.read_csv(SORTIE / "validation_comptables.csv", index_col=0)
    gardees = [v for v in VARIABLES_COMPTABLES if v in val.index and bool(val.loc[v, "acceptee"])]
    cp = pd.read_parquet(TRAVAIL / "comptables_2010_2016.parquet")
    cp = cp[(cp["eom"] >= DEBUT) & (cp["eom"] <= FIN_HISTO)][["permno", "eom", "cik", "datadate", "public"] + gardees]
    cp.to_parquet(PUBLIE / "comptables_2010_2014.parquet", index=False, compression="zstd")
    po = pd.read_parquet(TK / "postes.parquet")
    po = po[po["datadate"] <= FIN_HISTO]
    po.to_parquet(PUBLIE / "postes_xbrl_2009_2014.parquet", index=False, compression="zstd")
    (PUBLIE / "variables_comptables_acceptees.json").write_text(json.dumps(gardees, indent=1))
    print(f"comptables : {len(cp):,} lignes, {cp['permno'].nunique():,} permnos, {len(gardees)} variables ; "
          f"postes : {len(po):,} clôtures de {po['cik'].nunique():,} CIK")


def main() -> int:
    etape = sys.argv[1] if len(sys.argv) > 1 else "marche"
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    if etape == "apparier":
        apparier()
    elif etape == "marche":
        marche(sans_yahoo="--sans-yahoo" in sys.argv)
    elif etape == "valider":
        from .validation import valider_marche
        valider_marche()
    elif etape == "publier":
        publier_marche()
    elif etape == "couverture":
        couverture(pd.read_parquet(TRAVAIL / "marche_2010_2016.parquet"))
    elif etape == "publier_comptables":
        publier_comptables()
    elif etape == "comptables":
        comptables(sans_yahoo="--sans-yahoo" in sys.argv)
    elif etape == "valider_comptables":
        from .validation import valider_comptables
        valider_comptables()
    else:
        raise SystemExit(f"étape inconnue : {etape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
