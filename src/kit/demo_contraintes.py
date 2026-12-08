"""Démo du mardi : quelle contrainte du mandat mord, et quel remède coûte le moins, pour f-271 (F04 et f-132 en comparaison).

    PYTHONPATH=src uv run python -m kit.demo_contraintes

Description seule, aucune simulation : lit les positions déjà exportées (sorties/jury*/positions_arcana_dollars_*),
la capitalisation du panel au mois précédant chaque formation, et les tableaux déjà écrits par l'équipe (capacité,
balayage de N, sensibilité aux coûts, tableau 9.1). Lectures descriptives du test inscrites au registre (T68, puis T84 pour f-271).
"""
from __future__ import annotations

import io
import subprocess

import pandas as pd

from . import config as C

SORTIE = C.SORTIES / "demo_contraintes"
DOC = C.KIT / "docs" / "demo-contraintes.md"
MODELES = {"f-271": "sorties/jury_f271", "F04": "sorties/jury", "f-132": "sorties/jury_f132"}
ANNEES = range(2021, 2027)
PROCHE = 0.02          # « proche de la limite » : à moins de 2 points de pourcentage du plafond


def _lire(chemin: str) -> pd.DataFrame:
    """Lit un CSV tel qu'il est sur origin/main, sans dépendre de l'état de la copie de travail."""
    texte = subprocess.run(["git", "show", f"origin/main:{chemin}"], capture_output=True, text=True,
                           check=True, cwd=C.KIT).stdout
    return pd.read_csv(io.StringIO(texte))


def positions(dossier: str) -> pd.DataFrame:
    """Livres de fin de cycle, un par formation, avec la VL déduite de poids et montants."""
    p = pd.concat([_lire(f"{dossier}/positions_arcana_dollars_{a}.csv") for a in ANNEES], ignore_index=True)
    p["Date"] = pd.to_datetime(p["Date"])
    p["vl"] = p["Market Value (USD)"] / p["Weight"]
    return p


def capitalisations() -> pd.DataFrame:
    """Capitalisation (M$) et ticker du panel, par fin de mois."""
    d = pd.read_parquet(C.KIT / "donnees" / "chars_final_with_names.parquet", columns=["ticker", "eom", "me"])
    d["eom"] = pd.to_datetime(d["eom"])
    return d.dropna().drop_duplicates(["ticker", "eom"], keep="last")


def par_formation(p: pd.DataFrame, me: pd.DataFrame) -> pd.DataFrame:
    """Marge de chaque contrainte du mandat à chaque formation."""
    p = p.assign(eom=(p["Date"] - pd.offsets.MonthEnd(1)).dt.normalize())
    p = p.merge(me, left_on=["Ticker", "eom"], right_on=["ticker", "eom"], how="left")
    shorts = p[p["Weight"] < 0]
    g = p.groupby("Date")
    s = shorts.groupby("Date")
    return pd.DataFrame({
        "vl_Md$": g["vl"].median() / 1e9,
        "lignes": g.size(),
        "longs": g["Weight"].apply(lambda w: (w > 0).sum()),
        "brut_%": 100 * g["Weight"].apply(lambda w: w.abs().sum()),
        "net_%": 100 * g["Weight"].sum(),
        "poids_max_%": 100 * g["Weight"].apply(lambda w: w.abs().max()),
        "lignes_a_4,5%_ou_plus": g["Weight"].apply(lambda w: (w.abs() >= 0.045).sum()),
        "short_me_min_M$": s["me"].min(),
        "part_short_500_1000_%": 100 * s.apply(
            lambda x: x.loc[x["me"] < 1000, "Weight"].abs().sum() / x["Weight"].abs().sum()),
        "shorts_sans_capitalisation": s["me"].apply(lambda m: m.isna().sum()),
    })


def resumer(f: pd.DataFrame, nom: str) -> dict:
    """Une ligne par modèle : où se situe chaque contrainte par rapport à sa limite."""
    brut_max = 100 * C.MANDAT.brut_max
    return {
        "modele": nom, "formations": len(f),
        "lignes_min": int(f["lignes"].min()), "lignes_max": int(f["lignes"].max()),
        "brut_moyen_%": f["brut_%"].mean(), "brut_max_%": f["brut_%"].max(),
        "formations_brut_proche_200_%": 100 * (f["brut_%"] >= brut_max - 100 * PROCHE).mean(),
        "net_min_%": f["net_%"].min(), "net_max_%": f["net_%"].max(),
        "poids_max_%": f["poids_max_%"].max(), "formations_avec_ligne_a_4,5%": int((f["lignes_a_4,5%_ou_plus"] > 0).sum()),
        "short_me_min_M$": f["short_me_min_M$"].min(),
        "part_short_500_1000_moyenne_%": f["part_short_500_1000_%"].mean(),
        "shorts_sans_capitalisation": int(f["shorts_sans_capitalisation"].sum()),
    }


def volume(dossier: str) -> dict:
    """Part des lignes au plafond de 0,25 jour de volume, d'après le tableau de l'équipe."""
    t = _lire(f"{dossier}/taille_positions_jours_adv.csv")
    lignes = 271
    return {"au_plafond_volume_moyenne_%": 100 * (t["au_plafond_long"] + t["au_plafond_short"]).mean() / lignes,
            "au_plafond_volume_max_%": 100 * (t["au_plafond_long"] + t["au_plafond_short"]).max() / lignes}


def remedes(dossier: str) -> dict:
    """Ce que desserrer chaque contrainte rapporterait, tiré des tableaux déjà écrits (aucune nouvelle simulation)."""
    t = _lire(f"{dossier}/tableau_9_1.csv")
    cap = _lire(f"{dossier}/capacite.csv").set_index("capital_depart_Md$")
    sens = _lire(f"{dossier}/sensibilite_couts.csv").set_index("hypothese")
    return {"capacite": cap[["IR_net", "IR_avant_frais", "lignes_au_plafond_%_moyenne"]],
            "couts": sens[["IR_net", "IR_avant_frais", "trading_%VL_an", "emprunt_%VL_an"]], "tableau": t}


def brut_a_200(ir_cash: float, vol: float, brut: float) -> float:
    """IR contre T-bill + 4 % si le livre passait de son brut moyen à 200 %, rendement et risque proportionnels."""
    s = 200.0 / brut
    return (s * ir_cash * vol - 4.0) / (s * vol)


def main() -> None:
    """Écrit les tableaux et le texte de la démo."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    me = capitalisations()
    lignes, details = [], {}
    for nom, dossier in MODELES.items():
        f = par_formation(positions(dossier), me)
        f.to_csv(SORTIE / f"marges_{nom}.csv")
        lignes.append({**resumer(f, nom), **volume(dossier)})
        details[nom] = remedes(dossier)
    r = pd.DataFrame(lignes).set_index("modele")
    r.to_csv(SORTIE / "resume.csv")
    print(r.T.to_string())
    for nom, d in details.items():
        print(f"\n== {nom}\n", d["capacite"].to_string(), "\n", d["couts"].to_string())
        print(d["tableau"].to_string())


if __name__ == "__main__":
    main()
