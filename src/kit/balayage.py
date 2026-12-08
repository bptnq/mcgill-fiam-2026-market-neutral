"""Balayage du nombre de positions (TODO, tâche 3 bis), sur les prévisions déjà calculées.

    PYTHONPATH=src nice -n 10 uv run python -m kit.balayage            # calcule ce qui manque
    PYTHONPATH=src uv run python -m kit.balayage --choisir             # applique la règle de choix, trace le graphique

Balayage A, symétrique : N total de 200 à 500 de 1 en 1, le long prend la ligne
en plus quand N est impair. Balayage B, asymétrique : longs de 100 à 400 et
shorts de 50 à 250 par pas de 10, total entre 200 et 500. Tout le reste est la
configuration retenue (sorties/retenue.json). Ni le modèle ni portefeuille.py ne
changent : seuls n_long et n_short passent par dataclasses.replace.

Chaque configuration est écrite dans le CSV dès qu'elle est calculée ; relancé,
le script saute celles qui y sont déjà. Les CSV du 23/10 portent sur la retenue
d'alors (poids égaux, tampon 2,5) : après un changement de retenue, les calculer
à neuf dans un autre dossier plutôt que les compléter. Il s'arrête de lui-même quand la
batterie passe sous 8 % en décharge.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

DOSSIER = C.SORTIES / "nombre_positions"
SYMETRIQUE = DOSSIER / "balayage_symetrique.csv"
ASYMETRIQUE = DOSSIER / "balayage_asymetrique.csv"
PERIODES = {"validation": ("2019-01-01", "2020-12-31"), "test": (C.DEBUT_OOS, C.FIN_OOS)}
BATTERIE_MIN = 8
CONTROLE_BATTERIE_S = 600
FENETRE_LISSAGE = 21
EGALITE_IR = 0.01


def configurations_symetriques(n_min: int = 200, n_max: int = 500) -> list[tuple[int, int]]:
    """(n_long, n_short) pour chaque N total ; le long prend la ligne en plus."""
    return [((n + 1) // 2, n // 2) for n in range(n_min, n_max + 1)]


def configurations_asymetriques(longs=range(100, 401, 10), shorts=range(50, 251, 10),
                                n_min: int = 200, n_max: int = 500) -> list[tuple[int, int]]:
    """Grille (n_long, n_short) dont le total reste dans le mandat."""
    return [(l, s) for l in longs for s in shorts if n_min <= l + s <= n_max]


def deja_calcules(chemin: Path) -> set[tuple[str, int, int]]:
    """Clés (période, n_long, n_short) déjà présentes dans le CSV."""
    if not chemin.exists() or chemin.stat().st_size == 0:
        return set()
    d = pd.read_csv(chemin, usecols=["periode", "n_long", "n_short"])
    return set(zip(d["periode"], d["n_long"].astype(int), d["n_short"].astype(int)))


def ajouter_ligne(chemin: Path, ligne: dict) -> None:
    """Ajoute une ligne au CSV, en-tête compris s'il n'existe pas encore."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    neuf = not chemin.exists() or chemin.stat().st_size == 0
    pd.DataFrame([ligne]).to_csv(chemin, mode="a", header=neuf, index=False, float_format="%.6g")


def batterie() -> tuple[int, bool] | None:
    """(pourcentage, en décharge) d'après pmset, ou None si l'information manque."""
    try:
        txt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"(\d+)%;\s*([a-z ]+);", txt)
    return (int(m.group(1)), m.group(2).strip() == "discharging") if m else None


def batterie_trop_basse() -> bool:
    """Vrai sous BATTERIE_MIN % en décharge."""
    b = batterie()
    return b is not None and b[1] and b[0] < BATTERIE_MIN


def params_retenus() -> C.ParamsPortefeuille:
    """Configuration retenue (sorties/retenue.json), tous ses réglages posés explicitement."""
    from .secteur_risque import params_retenue
    return params_retenue()


def mesurer(res: dict) -> dict:
    """Chiffres d'une simulation : IR, rotation 9.3, bêtas, pire baisse, coûts, taille des lignes."""
    from . import rapport as RP
    j, rb = res["jour"], res["rebal"].iloc[1:]          # rotation hors construction initiale depuis le cash
    ans = len(j) / 252
    s_net, s_brut = RP.stats_serie(j["r_net"], j), RP.stats_serie(j["r_brut"], j)
    fs = res["formations"]
    taille = [np.abs(np.array(f["jours_adv_long"] + f["jours_adv_short"])) for f in fs]
    pos = res["positions"]
    montant = np.abs(pos["poids"].to_numpy()) * pos["date"].map({f["date"]: f["nav"] for f in fs}).to_numpy()
    me_short = np.concatenate([np.array(f["me_short"]) for f in fs])
    return {
        "IR_net": s_net["ir"], "IR_avant_couts": s_brut["ir"],
        "rotation_par_rebal_%": 100 * rb.loc[rb["motif"] == "programme", "rotation"].mean(),
        "rotation_annuelle_%": 100 * rb["rotation"].sum() / ans,
        "beta_quotidien": s_net["beta_j"], "beta_mensuel": s_net["beta_m"],
        "pire_baisse_%": 100 * s_net["mdd"], "vol_%": 100 * s_net["vol"],
        "cout_trading_%VL/an": 100 * j["cout_trading"].sum() / ans,
        "cout_emprunt_%VL/an": 100 * j["emprunt"].sum() / ans,
        "ligne_moy_M$": float(np.mean(montant) / 1e6),
        "ligne_moy_%ADV": 100 * float(np.mean(np.concatenate(taille))),
        "me_mediane_short_M$": float(np.median(me_short)) if len(me_short) else np.nan,
        "lignes_tenues_moy": float(j["n"].mean()), "lignes_tenues_min": int(j["n"].min()),
        "longs_tenus_moy": float(j["n_long"].mean()), "shorts_tenus_moy": float(j["n_short"].mean()),
        "brut_moy_%": 100 * float(j["brut"].mean()), "net_moy_%": 100 * float(j["net"].mean()),
    }


def calculer(prep: dict, periode: str, n_long: int, n_short: int, pp: C.ParamsPortefeuille) -> dict:
    """Simule une configuration ; une violation des contrôles du mandat est notée, pas contournée."""
    from . import backtest as B
    from . import controles as K
    ligne = {"periode": periode, "n_long": n_long, "n_short": n_short, "n_total": n_long + n_short}
    try:
        res = B.simuler(prep, replace(pp, n_long=n_long, n_short=n_short), C.ParamsCouts(),
                        nom="balayage", fin=PERIODES[periode][1])
    except K.Violation as e:
        return {**ligne, "note": f"refusé par les contrôles : {e}"}
    return {**ligne, **mesurer(res), "note": ""}


def balayer(chemin: Path, periode: str, configs: list[tuple[int, int]], fabrique, horloge=time.monotonic,
            trop_basse=batterie_trop_basse) -> str:
    """Calcule les configurations absentes du CSV. fabrique(periode, l, s) -> ligne. Rend 'fini' ou 'batterie'."""
    faits = deja_calcules(chemin)
    dernier_controle = horloge()
    for n_long, n_short in configs:
        if (periode, n_long, n_short) in faits:
            continue
        if horloge() - dernier_controle >= CONTROLE_BATTERIE_S:
            dernier_controle = horloge()
            if trop_basse():
                return "batterie"
        ajouter_ligne(chemin, fabrique(periode, n_long, n_short))
    return "fini"


def tout_calculer() -> str:
    """Validation (A puis B) avant le test ; s'arrête proprement sur batterie basse."""
    from . import backtest as B
    pp = params_retenus()
    sources = {"validation": "predictions_validation.parquet", "test": "predictions.parquet"}
    # toute la validation d'abord : le choix est fixé avant qu'une seule configuration de test soit calculée
    ordre = [("validation", SYMETRIQUE, configurations_symetriques()), ("validation", ASYMETRIQUE, configurations_asymetriques()),
             ("test", SYMETRIQUE, configurations_symetriques()), ("test", ASYMETRIQUE, configurations_asymetriques())]
    preps = {}
    for periode, chemin, configs in ordre:
        manque = [c for c in configs if (periode, *c) not in deja_calcules(chemin)]
        if not manque:
            continue
        if batterie_trop_basse():
            return "batterie"
        if periode not in preps:
            pred = pd.read_parquet(C.SORTIES / sources[periode])
            preps[periode] = B.preparer(pred, pp.signal, debut=PERIODES[periode][0])
        print(f"{periode} {chemin.name} : {len(manque)} configurations", flush=True)

        def fabrique(per, l, s, prep=preps[periode]):
            t0 = time.monotonic()
            ligne = calculer(prep, per, l, s, pp)
            print(f"  {per} {l}/{s} IR net {ligne.get('IR_net', float('nan')):.3f} ({time.monotonic() - t0:.0f} s)",
                  flush=True)
            return ligne

        if balayer(chemin, periode, manque, fabrique) == "batterie":
            return "batterie"
    return "fini"


# --- Règle de choix (écrite dans JOURNAL.md avant de lire le test) ---------------------------------
def lisser_symetrique(d: pd.DataFrame, colonne: str) -> pd.Series:
    """Moyenne glissante centrée de 21 valeurs de N (au moins 11 aux bords), configurations refusées exclues."""
    s = d.set_index("n_total")[colonne].sort_index()
    return s.rolling(FENETRE_LISSAGE, center=True, min_periods=FENETRE_LISSAGE // 2 + 1).mean()


def choisir_symetrique(val: pd.DataFrame) -> int:
    """N au maximum de l'IR net lissé ; à 0,01 près, la rotation lissée la plus basse."""
    ir, rot = lisser_symetrique(val, "IR_net"), lisser_symetrique(val, "rotation_annuelle_%")
    proches = ir[ir >= ir.max() - EGALITE_IR].index
    return int(rot.loc[proches].idxmin())


def lisser_grille(d: pd.DataFrame, colonne: str, pas: int = 10, minimum: int = 4) -> pd.Series:
    """Moyenne de chaque case et de ses voisines immédiates (bloc 3 x 3), au moins `minimum` cases valides."""
    v = d.dropna(subset=[colonne]).set_index(["n_long", "n_short"])[colonne]
    out = {}
    for (l, s) in v.index:
        bloc = [v[(l + a, s + b)] for a in (-pas, 0, pas) for b in (-pas, 0, pas) if (l + a, s + b) in v.index]
        out[(l, s)] = np.mean(bloc) if len(bloc) >= minimum else np.nan
    return pd.Series(out, dtype=float).rename_axis(["n_long", "n_short"])


def choisir_asymetrique(val: pd.DataFrame) -> tuple[int, int]:
    """(n_long, n_short) au maximum de l'IR net lissé sur la grille ; à 0,01 près, la rotation lissée la plus basse."""
    ir, rot = lisser_grille(val, "IR_net"), lisser_grille(val, "rotation_annuelle_%")
    proches = ir[ir >= ir.max() - EGALITE_IR].index
    l, s = rot.loc[proches].idxmin()
    return int(l), int(s)


def tracer(sym: pd.DataFrame, n_retenu: int, chemin: Path) -> None:
    """IR net contre N, validation et test, courbe brute et courbe lissée."""
    from . import rapport as RP
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for periode, couleur in [("validation", RP.BLEU), ("test", RP.ORANGE)]:
        d = sym[sym["periode"] == periode].sort_values("n_total")
        if d.empty:
            continue
        ax.plot(d["n_total"], d["IR_net"], color=couleur, lw=0.7, alpha=0.45)
        ax.plot(lisser_symetrique(d, "IR_net"), color=couleur, lw=2.0,
                label=f"{periode} {'2019-2020' if periode == 'validation' else '2021-01 à 2026-08'} (lissé sur 21 N)")
    ax.axvline(n_retenu, color=RP.ENCRE2, lw=0.8, ls="--")
    ax.annotate(f"N retenu = {n_retenu}", (n_retenu, ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", color=RP.ENCRE2, fontsize=8)
    ax.axhline(0, color=RP.GRIS, lw=0.6)
    ax.set_xlabel("nombre total de lignes N (longs + shorts)")
    ax.set_ylabel("ratio d'information net")
    ax.set_title("IR net contre le nombre de positions, neutralité facteurs, tampon retenu")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


def avec_lissage(d: pd.DataFrame, balayage: str) -> pd.DataFrame:
    """Ajoute, période par période, l'IR net et la rotation lissés comme le fait la règle de choix."""
    morceaux = []
    for _, g in d.groupby("periode"):
        g = g.copy()
        if balayage == "A_symetrique":
            cle = g["n_total"]
            ir, rot = lisser_symetrique(g, "IR_net"), lisser_symetrique(g, "rotation_annuelle_%")
        else:
            cle = pd.MultiIndex.from_arrays([g["n_long"], g["n_short"]])
            ir, rot = lisser_grille(g, "IR_net"), lisser_grille(g, "rotation_annuelle_%")
        g["IR_net_lisse"] = ir.reindex(cle).to_numpy()
        g["rotation_lissee_%"] = rot.reindex(cle).to_numpy()
        morceaux.append(g)
    return pd.concat(morceaux, ignore_index=True).assign(balayage=balayage)


def resumer() -> dict:
    """Applique la règle sur la validation seule, puis écrit balayage.csv, choix.json et le graphique."""
    sym = pd.read_csv(SYMETRIQUE)
    out = {"n_symetrique": choisir_symetrique(sym[sym["periode"] == "validation"]),
           "periode_de_choix": "validation 2019-01 à 2020-12", "regle": "JOURNAL.md, nombre de positions, 23/10"}
    tables = [avec_lissage(sym, "A_symetrique")]
    if ASYMETRIQUE.exists():
        asy = pd.read_csv(ASYMETRIQUE)
        out["asymetrique"] = list(choisir_asymetrique(asy[asy["periode"] == "validation"]))
        tables.append(avec_lissage(asy, "B_asymetrique"))
    t = pd.concat(tables, ignore_index=True)
    t = t[["balayage"] + [c for c in t.columns if c != "balayage"]]
    t.to_csv(DOSSIER / "balayage.csv", index=False, float_format="%.6g")
    tracer(sym, out["n_symetrique"], DOSSIER / "ir_contre_n.png")
    (DOSSIER / "choix.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--choisir", action="store_true", help="appliquer la règle de choix et tracer, sans calculer")
    a = ap.parse_args()
    if a.choisir:
        print(resumer())
    else:
        etat = tout_calculer()
        print("arrêt : batterie sous 8 %" if etat == "batterie" else "balayage complet", flush=True)
