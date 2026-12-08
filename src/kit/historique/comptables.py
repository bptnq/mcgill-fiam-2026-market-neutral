"""Étape 3 : variables comptables du panel recalculées depuis XBRL, datées au dépôt.

Recette (JKP, `docs/historique/jkp/accounting_chars.sas`, simplifiée) :
1. pour chaque société (CIK) et chaque fin de période d'un 10-K ou d'un 10-Q (date `datadate`), les postes de
   bilan à la date, et les flux sur douze mois glissants (exercice, ou exercice précédent + cumul de l'année - cumul
   de l'an passé), plus le trimestre seul ; toujours la valeur du premier dépôt qui a publié la période ;
2. les variables « _x » de JKP (sale_x, be_x, debt_x, ope_x...), puis les caractéristiques, les décalages de 3, 12,
   24, 36 et 48 mois se lisant sur les `datadate` de la société ;
3. une `datadate` sert à partir de la fin du mois de son dépôt (10-K ou 10-Q, date EDGAR), pendant 18 mois au
   plus ; à chaque fin de mois, la plus récente. Le code public de JKP attend 4 mois après la clôture, mais le panel
   fourni ne le fait pas : mesuré le 24/10 sur 2015, il passe à un trimestre le mois de son dépôt dans 66 % des cas
   et le mois d'avant dans 25 % (date de l'annonce des résultats, sans doute). La date de dépôt est la règle la plus
   proche qui reste point-in-time sans source d'annonces ; l'historique est donc un peu moins frais que le panel ;
4. les ratios au marché utilisent la capitalisation de la société (somme des permnos du même permco) du mois.

Écarts à JKP : les postes sont des concepts US-GAAP, pas Compustat (les correspondances sont dans `xbrl.py`) ;
les flux trimestriels de JKP viennent de fundq, ici des cumuls XBRL ; pas de devises (sociétés américaines).
Chaque variable est validée contre le panel officiel sur 2015-2016 ; seules les acceptées entrent dans l'historique.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .. import config as C
from . import xbrl as X

warnings.filterwarnings("ignore", category=RuntimeWarning, module=__name__)
TRAVAIL = C.EXTERNES / "historique" / "xbrl"

VARIABLES_COMPTABLES = [
    "at_me", "be_me", "debt_me", "netdebt_me", "sale_me", "ni_me", "ocf_me", "fcf_me", "rd_me", "eqpo_me",
    "eqnpo_me", "ebitda_mev", "bev_mev", "cash_at", "gp_at", "ocf_at", "op_at", "cop_at", "opex_at", "noa_at",
    "tangibility", "at_be", "ni_be", "ope_be", "ope_bel1", "gp_atl1", "op_atl1", "cop_atl1", "ebit_sale", "ebit_bev",
    "sale_bev", "at_turnover", "rd_sale", "pi_nix", "niq_at", "niq_be", "niq_at_chg1", "niq_be_chg1", "ocf_at_chg1",
    "saleq_gr1", "at_gr1", "sale_gr1", "sale_gr3", "capx_gr1", "capx_gr2", "capx_gr3", "inv_gr1", "debt_gr3",
    "be_gr1a", "coa_gr1a", "col_gr1a", "cowc_gr1a", "ncoa_gr1a", "ncol_gr1a", "nncoa_gr1a", "noa_gr1a", "lnoa_gr1a",
    "fnl_gr1a", "nfna_gr1a", "sti_gr1a", "lti_gr1a", "inv_gr1a", "ppeinv_gr1a", "tax_gr1a", "dbnetis_at",
    "eqnetis_at", "netis_at", "oaccruals_at", "oaccruals_ni", "taccruals_at", "taccruals_ni", "rd5_at", "capex_abn",
    "aliq_at", "dsale_dinv", "dsale_drec", "dgp_dsale", "dsale_dsga", "ni_inc8q", "z_score", "kz_index",
]


# --- 1. Postes par date de clôture --------------------------------------------------------------------------

def _mois_de(duree_jours: pd.Series) -> pd.Series:
    return (duree_jours / 30.44).round().astype("Int64")


def postes(faits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une ligne par (cik, datadate) : dépôt, postes de bilan, flux sur 12 mois (`_ttm` implicite) et trimestriels
    (`_q`). Les valeurs sont celles du premier dépôt de chaque période ; `dispo` = dépôt le plus tardif utilisé."""
    f = faits if faits is not None else X.lire()
    f = f.copy()
    f["concept"] = f["concept"].astype(str)
    # dates de clôture : fin de période d'un dépôt périodique, déposé au plus 200 jours après (pas un comparatif)
    f["ecart"] = (f["depose"] - f["fin"]).dt.days
    propre = f[(f["ecart"] >= 0) & (f["ecart"] <= 200) & f["concept"].isin(["Assets", "NetIncomeLoss", "StockholdersEquity"])]
    dd = propre.groupby(["cik", "fin"])["depose"].min().rename("depot").reset_index().rename(columns={"fin": "datadate"})
    # un même dépôt peut porter plusieurs fins (comparatifs à moins de 200 jours) : on garde, par dépôt, la plus récente
    dd = dd.sort_values(["cik", "depot", "datadate"]).drop_duplicates(["cik", "depot"], keep="last")
    dd = dd.drop_duplicates(["cik", "datadate"]).reset_index(drop=True)
    rang = {c: i for v in list(X.FLUX.values()) + list(X.STOCKS.values()) for i, c in enumerate(v)}

    # --- bilan : valeur à la date de clôture, concept le mieux classé
    inst = f[f["debut"].isna()]
    lignes = []
    for poste, concepts in X.STOCKS.items():
        s = inst[inst["concept"].isin(concepts)].copy()
        s["rang"] = s["concept"].map({c: i for i, c in enumerate(concepts)})
        s = s.sort_values(["cik", "fin", "rang"]).drop_duplicates(["cik", "fin"])
        lignes.append(s.assign(poste=poste)[["cik", "fin", "poste", "valeur", "depose"]])
    bil = pd.concat(lignes, ignore_index=True)
    # --- flux : durée en mois (3, 6, 9, 12)
    fl = f[f["debut"].notna()].copy()
    fl["mois"] = _mois_de((fl["fin"] - fl["debut"]).dt.days)
    fl = fl[fl["mois"].isin([3, 6, 9, 12])]
    lignes = []
    for poste, concepts in X.FLUX.items():
        s = fl[fl["concept"].isin(concepts)].copy()
        s["rang"] = s["concept"].map({c: i for i, c in enumerate(concepts)})
        s = s.sort_values(["cik", "fin", "mois", "rang"]).drop_duplicates(["cik", "fin", "mois"])
        lignes.append(s.assign(poste=poste)[["cik", "fin", "mois", "poste", "valeur", "depose"]])
    flx = pd.concat(lignes, ignore_index=True)

    out = dd.copy()
    # bilan à la datadate (à 5 jours près)
    b = bil.rename(columns={"fin": "datadate"})
    for poste in X.STOCKS:
        x = b[b["poste"] == poste][["cik", "datadate", "valeur", "depose"]]
        out = pd.merge_asof(out.sort_values("datadate"), x.sort_values("datadate").rename(
            columns={"valeur": poste, "depose": f"_d_{poste}"}), on="datadate", by="cik", direction="nearest",
            tolerance=pd.Timedelta(days=5))
    # flux : rapprochements vectorisés (merge_asof à 10 jours près) sur les tables (poste, durée)
    out = out.sort_values(["cik", "datadate"]).reset_index(drop=True)
    out["_i"] = np.arange(len(out))
    tables = {(p, k): g[["cik", "fin", "valeur"]].sort_values("fin")
              for (p, k), g in flx.groupby(["poste", "mois"], observed=True)}

    def chercher(p, k, decalage_mois):
        t = tables.get((p, int(k)))
        if t is None:
            return np.full(len(out), np.nan)
        cible = out["datadate"] - pd.DateOffset(months=decalage_mois) if decalage_mois else out["datadate"]
        a = pd.DataFrame({"cik": out["cik"], "cible": cible, "_i": out["_i"]}).sort_values("cible")
        m = pd.merge_asof(a, t, left_on="cible", right_on="fin", by="cik", direction="nearest",
                          tolerance=pd.Timedelta(days=10))
        return m.sort_values("_i")["valeur"].to_numpy()

    for p in X.FLUX:
        fy = chercher(p, 12, 0)
        v3 = chercher(p, 3, 0)
        y9_3 = chercher(p, 9, 3)
        ttm = fy.copy()
        q = np.where(np.isnan(v3) & ~np.isnan(fy), fy - y9_3, v3)
        reste = np.isnan(fy)
        for k in (9, 6, 3):
            yk = chercher(p, k, 0)
            prend = reste & ~np.isnan(yk)
            if not prend.any():
                continue
            fye = chercher(p, 12, k)
            yk1 = chercher(p, k, 12)
            ttm = np.where(prend, fye + yk - yk1, ttm)
            if k > 3:
                ykm = chercher(p, k - 3, 3)
                q = np.where(prend & np.isnan(q), yk - ykm, q)
            reste = reste & ~prend
        out[p] = ttm
        out[f"{p}_q"] = q
    # disponibilité : dépôt de la période, ou plus tard si un poste de bilan n'a été publié qu'ensuite
    dates_d = out[[c for c in out.columns if c.startswith("_d_")]]
    out["dispo"] = pd.concat([out["depot"], dates_d.max(axis=1)], axis=1).max(axis=1)
    out = out[[c for c in out.columns if not c.startswith("_d_") and c != "_i"]]
    return out


# --- 2. Variables de JKP --------------------------------------------------------------------------------------

def _co(*xs):
    """coalesce de SAS : premier non manquant."""
    out = xs[0].copy()
    for x in xs[1:]:
        out = out.where(out.notna(), x)
    return out


def _s(*xs):
    """sum() de SAS : manquants ignorés, manquant si tous manquent."""
    df = pd.concat(xs, axis=1)
    return df.sum(axis=1, min_count=1)


def caracteristiques(p: pd.DataFrame) -> pd.DataFrame:
    """Variables `_x` puis caractéristiques par (cik, datadate) ; décalages lus sur les datadates de la société."""
    d = p.sort_values(["cik", "datadate"]).reset_index(drop=True).copy()
    postes_usd = [c for c in d.columns if c not in ("cik", "datadate", "depot", "dispo")]
    d[postes_usd] = d[postes_usd] / 1e6          # en millions, comme la capitalisation du panel
    for c in ("at", "sale", "dv", "che"):
        d.loc[d[c] < 0, c] = np.nan
    z = lambda c: d[c].fillna(0)
    d["intan"] = _s(d["intan_x"], d["gdwl"])
    d["dlc"] = _s(d["dlc"], d["stb"]) if "stb" in d else d["dlc"]
    d["lt"] = _co(d["lt"], d["lse"] - _co(d["seq_nci"], d["seq"]))
    sale_x = d["sale"]
    gp_x = _co(d["gp"], sale_x - d["cogs"])
    opex_x = d["cogs"] + d["xsga"]
    ebitda_x = _co(d["oiadp"] + d["dp"], sale_x - opex_x, gp_x - d["xsga"])
    ebit_x = _co(d["oiadp"], ebitda_x - d["dp"])
    op_x = ebitda_x + z("xrd")
    ope_x = ebitda_x - d["xint"]
    pi_x = _co(d["pi"], ebit_x - d["xint"])
    ni_x = _co(d["ib"], d["ni"], pi_x - d["txt"])
    nix_x = _co(d["ni"], ni_x)
    div_x = d["dv"]
    eqbb_x = d["prstkc"]
    eqis_x = d["sstk"]
    eqnetis_x = _s(eqis_x, -eqbb_x)
    eqpo_x = div_x + eqbb_x
    eqnpo_x = div_x - eqnetis_x
    # dette : long terme + court terme ; à défaut la dette totale. Remplir par zéro un bilan sans poste de dette
    # a été essayé le 24/10 : la corrélation de debt_me tombe de 0,85 à 0,71 (dettes sous d'autres concepts).
    debt_x = _co(_s(d["dltt"], d["dlc"]), d["dtot"])
    pstk_x = d["pstk"]
    seq_x = _co(d["seq"], d["at"] - d["lt"])
    at_x = d["at"]
    ca_x = d["act"]
    cl_x = d["lct"]
    netdebt_x = debt_x - z("che")
    be_x = seq_x + z("txditc") - z("pstk")
    bev_x = netdebt_x + seq_x + z("mib")
    be_x = be_x.where(be_x > 0)
    bev_x = bev_x.where(bev_x > 0)
    coa_x = ca_x - d["che"]
    col_x = cl_x - z("dlc")
    cowc_x = coa_x - col_x
    ncoa_x = at_x - ca_x - z("ivao")
    ncol_x = d["lt"] - cl_x - d["dltt"]
    nncoa_x = ncoa_x - ncol_x
    fna_x = z("ivst") + z("ivao")
    fnl_x = debt_x + z("pstk")
    nfna_x = fna_x - fnl_x
    noa_x = (coa_x + ncoa_x) - (col_x + ncol_x)
    lnoa_x = d["ppent"] + d["intan"] + d["ao"] - d["lo"] + d["dp"]
    ppeinv_x = d["ppegt"] + d["invt"]
    aliq_x = d["che"] + 0.75 * coa_x + 0.5 * (at_x - ca_x - z("intan"))
    v = pd.DataFrame({"cik": d["cik"], "datadate": d["datadate"], "dispo": d["dispo"]})
    g = d.groupby("cik").cumcount() + 1          # rang de la datadate (approximation du `count` mensuel)

    # décalage de k mois : valeur à la datadate de la société la plus proche de datadate - k mois (à 20 jours près)
    cle = d[["cik", "datadate"]]

    def lag(x: pd.Series, k: int) -> pd.Series:
        cible = d["datadate"] - pd.DateOffset(months=k)
        t = pd.DataFrame({"cik": d["cik"], "datadate": d["datadate"], "x": x.to_numpy()})
        a = pd.DataFrame({"cik": d["cik"], "cible": cible, "i": np.arange(len(d))}).sort_values("cible")
        m = pd.merge_asof(a, t.sort_values("datadate"), left_on="cible", right_on="datadate", by="cik",
                          direction="nearest", tolerance=pd.Timedelta(days=20))
        return pd.Series(m.sort_values("i")["x"].to_numpy(), index=d.index)

    at_l12 = lag(at_x, 12)
    be_l12 = lag(be_x, 12)
    pos = lambda x: x.where(x > 0)

    def gr(x, k):
        l = lag(x, k)
        return (x / l - 1).where(l > 0)

    def gra(x, k=12):
        return ((x - lag(x, k)) / at_x).where(at_x > 0)

    v["at_gr1"], v["sale_gr1"], v["sale_gr3"] = gr(at_x, 12), gr(sale_x, 12), gr(sale_x, 36)
    v["capx_gr1"], v["capx_gr2"], v["capx_gr3"] = gr(d["capx"], 12), gr(d["capx"], 24), gr(d["capx"], 36)
    v["inv_gr1"], v["debt_gr3"] = gr(d["invt"], 12), gr(debt_x, 36)
    for nom, x in [("be", be_x), ("coa", coa_x), ("col", col_x), ("cowc", cowc_x), ("ncoa", ncoa_x), ("ncol", ncol_x),
                   ("nncoa", nncoa_x), ("fnl", fnl_x), ("nfna", nfna_x), ("sti", d["ivst"]), ("lti", d["ivao"]),
                   ("inv", d["invt"]), ("tax", d["txt"])]:
        v[f"{nom}_gr1a"] = gra(x)
    v["noa_gr1a"] = ((noa_x - lag(noa_x, 12)) / at_l12).where(at_l12 > 0)
    v["ppeinv_gr1a"] = ((ppeinv_x - lag(ppeinv_x, 12)) / at_l12).where(at_l12 > 0)
    v["lnoa_gr1a"] = ((lnoa_x - lag(lnoa_x, 12)) / (at_x + at_l12)).where((at_x + at_l12) > 0)
    # émissions (flux de financement)
    dltnetis_x = _co(_s(d["dltis"], -d["dltr"]), d["dltt"] - lag(d["dltt"], 12))
    dstnetis_x = _co(d["dlcch"], d["dlc"] - lag(d["dlc"], 12))
    dbnetis_x = _s(dstnetis_x, dltnetis_x)
    netis_x = eqnetis_x + dbnetis_x
    v["dbnetis_at"], v["eqnetis_at"], v["netis_at"] = dbnetis_x / at_x, eqnetis_x / at_x, netis_x / at_x
    # accruals
    oacc_x = _co(ni_x - d["oancf"], (cowc_x - lag(cowc_x, 12)) + (nncoa_x - lag(nncoa_x, 12)))
    tacc_x = oacc_x + (nfna_x - lag(nfna_x, 12))
    ocf_x = _co(d["oancf"], ni_x - oacc_x)
    fcf_x = ocf_x - d["capx"]
    cop_x = ebitda_x + z("xrd") - oacc_x
    v["oaccruals_at"], v["oaccruals_ni"] = oacc_x / at_x, oacc_x / nix_x.abs()
    v["taccruals_at"], v["taccruals_ni"] = tacc_x / at_x, tacc_x / nix_x.abs()
    v["noa_at"] = (noa_x / at_l12).where(at_l12 > 0)
    # rentabilités
    v["gp_at"], v["cop_at"] = gp_x / at_x, cop_x / at_x
    v["ocf_at"], v["op_at"] = (ocf_x / at_x).where(at_x > 0), (op_x / at_x).where(at_x > 0)
    v["opex_at"], v["cash_at"] = opex_x / at_x, (d["che"] / at_x).where(at_x > 0)
    v["ni_be"], v["ope_be"], v["at_be"] = ni_x / be_x, ope_x / be_x, at_x / be_x
    v["ope_bel1"] = (ope_x / be_l12).where(be_l12 > 0)
    v["gp_atl1"] = (gp_x / at_l12).where(at_l12 > 0)
    v["op_atl1"] = (op_x / at_l12).where(at_l12 > 0)
    v["cop_atl1"] = (cop_x / at_l12).where(at_l12 > 0)
    v["ebit_sale"], v["ebit_bev"], v["sale_bev"] = ebit_x / sale_x, ebit_x / bev_x, sale_x / bev_x
    v["at_turnover"] = sale_x / pd.concat([at_x, at_l12], axis=1).mean(axis=1)
    v["rd_sale"] = d["xrd"] / sale_x
    v["pi_nix"] = (pi_x / nix_x).where((pi_x > 0) & (nix_x > 0))
    v["ocf_at_chg1"] = v["ocf_at"] - lag(v["ocf_at"], 12)
    v["tangibility"] = (d["che"] + 0.715 * d["rect"] + 0.547 * d["invt"] + 0.535 * d["ppegt"]) / at_x
    v["aliq_at"] = (aliq_x / at_l12).where(at_l12 > 0)
    v["rd5_at"] = ((d["xrd"] + 0.8 * lag(d["xrd"], 12) + 0.6 * lag(d["xrd"], 24) + 0.4 * lag(d["xrd"], 36)
                    + 0.2 * lag(d["xrd"], 48)) / at_x).where(at_x > 0)
    # trimestriels
    ni_q, sale_q = _co(d["ib_q"], d["ni_q"]), d["sale_q"]
    at_l3, be_l3 = lag(at_x, 3), lag(be_x, 3)
    v["niq_be"] = (ni_q / be_l3).where(be_l3 >= 0)
    v["niq_at"] = (ni_q / at_l3).where(at_l3 >= 0)
    v["niq_be_chg1"] = v["niq_be"] - lag(v["niq_be"], 12)
    v["niq_at_chg1"] = v["niq_at"] - lag(v["niq_at"], 12)
    sq12 = lag(sale_q, 12)
    v["saleq_gr1"] = (sale_q / sq12 - 1).where(sq12 >= 0)
    # Abarbanell et Bushee : variation en % contre la moyenne des deux années précédentes
    def ce(x):
        l1, l2 = lag(x, 12), lag(x, 24)
        return (x - (l1 + l2) / 2) / ((l1 + l2) / 2)
    v["dsale_dinv"] = ce(sale_x) - ce(d["invt"])
    v["dsale_drec"] = ce(sale_x) - ce(d["rect"])
    v["dgp_dsale"] = ce(gp_x) - ce(sale_x)
    v["dsale_dsga"] = ce(sale_x) - ce(d["xsga"])
    cs = (d["capx"] / sale_x).where(sale_x > 0)
    v["capex_abn"] = cs / ((lag(cs, 12) + lag(cs, 24) + lag(cs, 36)) / 3) - 1
    # hausses consécutives du résultat (8 trimestres)
    inc = (ni_x > lag(ni_x, 12)).astype(float).where(ni_x.notna() & lag(ni_x, 12).notna())
    lags = [inc] + [lag(inc, 3 * k) for k in range(1, 8)]
    n8 = sum(l.notna().astype(int) for l in lags)
    cnt = np.zeros(len(d))
    encore = np.ones(len(d), dtype=bool)
    for l in lags:
        ok = (l.to_numpy() == 1) & encore
        cnt += ok
        encore &= ok
    v["ni_inc8q"] = pd.Series(cnt, index=d.index).where((n8 == 8) & inc.notna())
    # z-score d'Altman et indice de Kaplan-Zingales : la capitalisation à la clôture (me_fiscal) s'ajoute au mois
    atp = at_x.where(at_x > 0)
    v["_z_part"] = 1.2 * (ca_x - cl_x) / atp + 1.4 * d["re"] / atp + 3.3 * ebitda_x / atp + 1.0 * sale_x / atp
    v["_lt"] = d["lt"].where(d["lt"] > 0)
    ppl = pos(lag(d["ppent"], 12))
    v["_kz_part"] = (-1.002 * (ni_x + d["dp"]) / ppl - 39.368 * div_x / ppl - 1.315 * d["che"] / ppl
                     + 3.139 * debt_x / (debt_x + seq_x).replace(0, np.nan))
    v["_be"], v["_at"] = be_x, atp
    # à multiplier par la capitalisation du mois
    for nom, x in [("at", at_x), ("be", be_x), ("debt", debt_x), ("netdebt", netdebt_x), ("sale", sale_x), ("ni", ni_x),
                   ("ocf", ocf_x), ("fcf", fcf_x), ("rd", d["xrd"]), ("eqpo", eqpo_x), ("eqnpo", eqnpo_x),
                   ("ebitda", ebitda_x), ("bev", bev_x), ("_netdebt_mev", netdebt_x)]:
        v[f"_num_{nom}"] = x
    return v


# --- 3. Au mois ----------------------------------------------------------------------------------------------

def au_mois(v: pd.DataFrame, me: pd.DataFrame, lien_cik: pd.DataFrame) -> pd.DataFrame:
    """Rattache à chaque (permno, eom) la datadate la plus récente disponible et calcule les ratios au marché.

    `me` : permno, eom, me (millions) et `me_company` ; `lien_cik` : permno, eom, cik.
    """
    v = v.copy()
    v["public"] = v["dispo"] + pd.offsets.MonthEnd(0)
    v["fin_validite"] = v["datadate"] + pd.DateOffset(months=18) + pd.offsets.MonthEnd(0)
    # plusieurs datadates peuvent devenir publiques le même mois : la plus récente
    v = v.sort_values(["cik", "public", "datadate"]).drop_duplicates(["cik", "public"], keep="last")
    base = me.merge(lien_cik, on=["permno", "eom"], how="inner").dropna(subset=["cik"])
    base["cik"] = base["cik"].astype(np.int64)
    base = base.sort_values("eom")
    v = v.sort_values("public")
    m = pd.merge_asof(base, v, left_on="eom", right_on="public", by="cik", direction="backward")
    m = m[m["eom"] <= m["fin_validite"]]
    mc = m["me_company"]
    for nom in ("at", "be", "debt", "netdebt", "sale", "ni", "ocf", "fcf", "rd", "eqpo", "eqnpo"):
        m[f"{nom}_me"] = m[f"_num_{nom}"] / mc
    mev = (mc + m["_num_netdebt"]).where(lambda x: x > 0)
    m["ebitda_mev"], m["bev_mev"] = m["_num_ebitda"] / mev, m["_num_bev"] / mev
    # capitalisation à la clôture (me_fiscal de JKP) : celle du mois de la datadate
    mf = me[["permno", "eom", "me_company"]].rename(columns={"eom": "_eom_dd", "me_company": "me_fiscal"})
    m["_eom_dd"] = m["datadate"] + pd.offsets.MonthEnd(0)
    m = m.merge(mf, on=["permno", "_eom_dd"], how="left")
    m["z_score"] = m["_z_part"] + 0.6 * m["me_fiscal"] / m["_lt"]
    m["kz_index"] = m["_kz_part"] + 0.283 * (m["_at"] + m["me_fiscal"] - m["_be"]) / m["_at"]
    garde = ["permno", "eom", "cik", "datadate", "public"] + [c for c in VARIABLES_COMPTABLES if c in m.columns]
    return m[garde].reset_index(drop=True)
