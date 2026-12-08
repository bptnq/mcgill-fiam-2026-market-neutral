"""Résumé des données : univers, dates, variables, trous, et quelques pièges mesurés.

Produit sorties/resume_donnees.md et sorties/trous_variables.csv.
Rien ici n'alimente le modèle : c'est un état des lieux.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import donnees as D


def _pct(x):
    return f"{100 * x:.1f} %"


def resume(ecrire: bool = True) -> str:
    p = D.panel()
    caracs = D.liste_caracs()
    dates, permnos, R, derniere = D.matrice_quotidienne()
    lignes = ["# Résumé des données", ""]

    # --- Panel mensuel -----------------------------------------------------
    par_mois = p.groupby("eom").agg(
        n=("permno", "size"),
        n500=("me", lambda s: int((s >= C.MANDAT.plancher_short_me).sum())),
        adv27=("dolvol_126d", lambda s: int((s >= 27e6).sum())),
    )
    lignes += [
        "## Panel mensuel (`chars_final_with_names.parquet`)",
        "",
        f"- {len(p):,} lignes titre-mois, {p['permno'].nunique():,} permno, de {p['eom'].min():%Y-%m} à {p['eom'].max():%Y-%m}.",
        f"- Titres par mois : min {par_mois['n'].min()}, médiane {int(par_mois['n'].median())}, max {par_mois['n'].max()}.",
        f"- Titres vendables à découvert (me ≥ 500 M$) : médiane {int(par_mois['n500'].median())} par mois "
        f"(min {par_mois['n500'].min()}). Le cahier parle de 3 000 à 3 500 sociétés cotées au-dessus de ce seuil : "
        "le panel en contient nettement moins, l'univers vendable est donc plus étroit qu'annoncé.",
        f"- Titres avec un volume moyen ≥ 27 M$/jour (seuil de capacité de la base à l'origine) : médiane "
        f"{int(par_mois['adv27'].median())} par mois.",
        f"- Cible `ret_exc_lead1m` manquante sur {int(p['ret_exc_lead1m'].isna().sum()):,} lignes "
        f"(dont tout le mois {p['eom'].max():%Y-%m}).",
        "",
    ]

    # --- Variables et trous ----------------------------------------------
    oos = p[p["eom"] >= "2020-12-31"]
    trous = pd.DataFrame({
        "manquant_tout": p[caracs].isna().mean(),
        "manquant_oos": oos[caracs].isna().mean(),
    })
    mois_vides = {}
    g = p.groupby("eom")[caracs]
    part = g.apply(lambda d: d.isna().mean())
    for v in caracs:
        n_vides = int((part[v] >= 0.999).sum())
        if n_vides:
            mois_vides[v] = n_vides
    trous["mois_entierement_vides"] = pd.Series(mois_vides).reindex(trous.index).fillna(0).astype(int)
    trous = trous.sort_values("manquant_tout", ascending=False)
    if ecrire:
        C.SORTIES.mkdir(exist_ok=True)
        trous.to_csv(C.SORTIES / "trous_variables.csv", float_format="%.4f")
    lignes += [
        "## Variables",
        "",
        f"- {len(caracs)} caractéristiques (liste `factor_char_list.csv`), toutes présentes.",
        f"- Taux de valeurs manquantes : médiane {_pct(trous['manquant_tout'].median())}, "
        f"{int((trous['manquant_tout'] > 0.3).sum())} variables au-dessus de 30 %.",
        "- Les plus trouées : " + ", ".join(
            f"`{v}` {_pct(r.manquant_tout)}" for v, r in trous.head(8).iterrows()) + ".",
        "- Variables entièrement vides certains mois : " + (", ".join(
            f"`{v}` ({n} mois)" for v, n in sorted(mois_vides.items(), key=lambda x: -x[1])[:10]) or "aucune") + ".",
        "- Détail complet : `sorties/trous_variables.csv`. Le modèle comble un trou par la médiane "
        "du mois, en coupe transversale, comme le script d'exemple.",
        "",
    ]

    # --- Fichier quotidien -------------------------------------------------
    dsf = pd.read_parquet(D.quotidien_parquet(), columns=["permno", "date", "ret"])
    n_apres = int((pd.to_datetime(dsf["date"]) > pd.Timestamp(C.FIN_OOS)).sum())
    lignes += [
        "## Rendements quotidiens (`dsf_mini_from_2014.csv`)",
        "",
        f"- {len(dsf):,} lignes, {dsf['permno'].nunique():,} permno, du {dsf['date'].min()} au {dsf['date'].max()}.",
        f"- {n_apres:,} lignes sont postérieures au 2026-08-31 : le kit les coupe, la fenêtre de test s'arrête là.",
        f"- {int(dsf['ret'].isna().sum()):,} rendements vides. Colonnes : permno, date, prix, rendement ; "
        "pas de volume, donc le volume moyen vient du panel mensuel (`dolvol_126d`, en dollars, alors que `me` "
        "est en millions de dollars).",
    ]
    perm_panel = set(p["permno"].unique())
    perm_dsf = set(permnos.tolist())
    lignes.append(
        f"- {len(perm_panel - perm_dsf)} permno du panel n'ont aucun rendement quotidien ; "
        f"{len(perm_dsf - perm_panel)} permno du quotidien sont absents du panel.")

    # Cohérence : rendement mensuel du panel contre rendements quotidiens composés
    idx_mois = dates.to_period("M")
    df_r = pd.DataFrame(np.log1p(np.nan_to_num(R, nan=0.0)), index=dates, columns=permnos)
    n_jours = pd.DataFrame(~np.isnan(R), index=dates, columns=permnos).groupby(idx_mois).sum()
    comp = np.expm1(df_r.groupby(idx_mois).sum()).where(n_jours > 0)
    comp.index = comp.index.to_timestamp(how="end").normalize()
    pp = p[["permno", "eom", "ret"]].copy()
    pp = pp[pp["eom"] >= "2015-01-31"]
    st = comp.stack()
    st.index.names = ["eom", "permno"]
    st = st.rename("ret_quot").reset_index()
    st["eom"] = st["eom"].dt.normalize()
    m = pp.merge(st, on=["eom", "permno"], how="left")
    ecart = (m["ret"] - m["ret_quot"]).abs()
    lignes.append(
        f"- Rendement mensuel du panel contre rendements quotidiens composés : écart médian "
        f"{ecart.median():.5f}, {_pct((ecart > 0.01).mean())} des titres-mois à plus d'un point d'écart.")

    # Radiations : titres qui sortent du fichier quotidien avant la fin
    fin = len(dates) - 1
    sortis = derniere < fin
    d_sortie = pd.Series(dates[derniere[sortis]], index=permnos[sortis])
    par_an = d_sortie.dt.year.value_counts().sort_index()
    lignes.append(
        "- Titres qui disparaissent du fichier quotidien avant le 2026-08-31 : " +
        ", ".join(f"{a} : {n}" for a, n in par_an.items() if a >= 2015) + ".")
    # le mois de sortie : le rendement mensuel du panel contient-il un rendement de radiation ?
    sorties_oos = d_sortie[d_sortie >= "2021-01-01"]
    ms = pd.DataFrame({"permno": sorties_oos.index, "eom": sorties_oos.dt.to_period("M").dt.to_timestamp(how="end").values})
    ms["eom"] = pd.to_datetime(ms["eom"]).dt.normalize()
    ms = ms.merge(m, on=["permno", "eom"], how="left")
    a_ligne = ms["ret"].notna()
    ecart_sortie = (ms.loc[a_ligne, "ret"] - ms.loc[a_ligne, "ret_quot"]).abs()
    stub = ((1 + ms.loc[a_ligne, "ret"]) / (1 + ms.loc[a_ligne, "ret_quot"].fillna(0)) - 1).to_numpy()
    lignes += [
        f"- Sur {len(ms)} sorties pendant le test, {int(a_ligne.sum())} ont une ligne au panel le mois de la sortie ; "
        f"leur rendement mensuel s'écarte des rendements quotidiens composés de plus d'un point dans "
        f"{_pct((ecart_sortie > 0.01).mean()) if len(ecart_sortie) else 'n/a'} des cas. "
        "Le rendement mensuel du panel contient donc le rendement de radiation, que le fichier quotidien n'a pas "
        f"(rendement de sortie implicite sous -10 % pour {_pct((stub < -0.10).mean())} des sorties, "
        f"exactement -30 %, valeur imputée classique, pour {_pct((np.abs(stub + 0.30) < 0.002).mean())}). "
        "Le moteur l'utilise : une ligne dont le titre disparaît est soldée la séance suivante avec le rendement "
        "(1 + ret mensuel) / (1 + rendements quotidiens composés) - 1 ; sans ligne au panel, -30 % pour un long "
        "et 0 pour un short. À déclarer au jury (section 7, point 6).",
        "",
    ]

    # --- 8-K : couverture et survivance -----------------------------------
    k = D.huitk_meta()
    k["annee"] = pd.to_datetime(k["filing_date"]).dt.year
    perm_k = set(k["permno"].unique())
    derniere_panel = p.groupby("permno")["eom"].max()
    vivants = derniere_panel[derniere_panel == p["eom"].max()].index
    partis = derniere_panel[derniere_panel < p["eom"].max()].index
    cov_v = np.mean([x in perm_k for x in vivants])
    cov_p = np.mean([x in perm_k for x in partis])
    gros = p.groupby("permno")["me"].median()
    partis_gros = [x for x in partis if gros.get(x, 0) >= 500]
    vivants_gros = [x for x in vivants if gros.get(x, 0) >= 500]
    lignes += [
        "## 8-K (`8k_20150101_20260831_identified.parquet`)",
        "",
        f"- {len(k):,} dépôts, {len(perm_k):,} permno ; par an : " +
        ", ".join(f"{a} : {n:,}" for a, n in k["annee"].value_counts().sort_index().items()) + ".",
        f"- Test de survivance (section 6.4) : {_pct(cov_v)} des titres encore présents au dernier mois du panel "
        f"ont au moins un 8-K, contre {_pct(cov_p)} des titres sortis du panel avant. "
        f"Parmi les titres de plus de 500 M$ (médiane) : {_pct(np.mean([x in perm_k for x in vivants_gros]))} "
        f"contre {_pct(np.mean([x in perm_k for x in partis_gros]))}.",
        "- Conséquence : un signal construit sur ce corpus ne voit presque pas les sociétés disparues. "
        "Reconstruire le canal texte depuis EDGAR (Carbon Arc CA0032, par CIK) corrige le défaut.",
        "- Les dates de dépôt n'ont pas d'heure (`filing_time_precision` = placeholder) : un 8-K daté t "
        "n'entre dans un livre qu'à la clôture de t+1.",
        "",
    ]
    texte = "\n".join(lignes)
    if ecrire:
        (C.SORTIES / "resume_donnees.md").write_text(texte, encoding="utf-8")
    return texte


if __name__ == "__main__":
    print(resume())
