"""Bande sans échange sur les poids : ne pas refaire une ligne dont la cible bouge peu (règle du 24/10, JOURNAL.md).

    PYTHONPATH=src uv run python -m kit.bande_poids validation   # retenue et neuf variantes sur 2019-2020, puis choix.json
    PYTHONPATH=src uv run python -m kit.bande_poids test         # le test, lu une fois, après choix.json
    PYTHONPATH=src uv run python -m kit.bande_poids graphique    # rotation 9.3 contre IR net, validation et test

Base : la retenue de sorties/retenue.json sans sa bande (celle d'avant la règle), rééquilibrée chaque mois. La bande
retenue par la règle vit dans config.BANDE_RETENUE. À chaque formation, la cible w* de la retenue est
calculée comme d'habitude (portefeuille.cibles), puis la bande s'applique aux lignes continues, tenues avant et
après la formation du même côté, dont le poids actuel w (dérivé depuis la formation précédente) est sous son plafond :
- relative (x) : la ligne garde w si |w* - w| < x |w*| ;
- partielle (f) : la ligne passe à w + f (w* - w) ;
- absolue (b) : la ligne garde w si |w* - w| < b points de base du capital.
Les entrées prennent leur cible et les sorties tombent à zéro : les noms restent ceux de la retenue.

Correction (corriger). Le livre après bande doit tenir ce que tient la cible : bêta ex ante et quatre styles nuls,
chaque jambe à la taille de la cible (même brut, même net), côté de chaque ligne inchangé, au moins un quart de son
poids après bande (le plancher de portefeuille.ajuster_facteurs) et au plus son plafond. S'il ne les tient pas à
TOLERANCE_CORRECTION près, il est projeté au plus près, en moindres carrés comme la retenue elle-même : d'abord en ne
bougeant que les lignes échangées de toute façon (passe 1), sinon tout le livre (passe 2), sinon la cible (passe 3).
La correction est un ordre comme un autre : le moteur la coûte et la compte dans la rotation.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from . import backtest as B
from . import config as C
from . import controles as K

SORTIE = C.SORTIES / "bande_poids"
MODES = ("relative", "partielle", "absolue")
TOLERANCE_CORRECTION = 1e-4     # écart toléré sur chaque exposition et sur la taille de chaque jambe, avant correction
PLANCHER = 0.25                 # une ligne garde au moins ce multiple de son poids après bande (comme ajuster_facteurs)
POIDS_CONTRAINTE = 1e3          # poids des lignes de contrainte dans les moindres carrés (comme ajuster_facteurs)
VARIANTES = {
    "retenue": ("", 0.0),
    "A_relative_10": ("relative", 0.10),
    "A_relative_25": ("relative", 0.25),
    "A_relative_50": ("relative", 0.50),
    "B_partielle_25": ("partielle", 0.25),
    "B_partielle_50": ("partielle", 0.50),
    "B_partielle_75": ("partielle", 0.75),
    "C_absolue_5pb": ("absolue", 5.0),
    "C_absolue_10pb": ("absolue", 10.0),
    "C_absolue_20pb": ("absolue", 20.0),
}
CANDIDATS = tuple(v for v in VARIANTES if v != "retenue")
CLES = ["periode", "variante"]
# étiquettes du graphique déplacées là où des points voisins se recouvrent : (dx, dy en points, alignement)
DECALAGES = {("validation", "A_relative_10"): (-7, 2, "right"), ("validation", "C_absolue_5pb"): (6, -11, "left"),
             ("validation", "A_relative_50"): (6, -11, "left"), ("validation", "retenue"): (6, 5, "left")}


# --- La bande et sa correction, appelées par portefeuille.cibles ----------------------------------------------

def bander(w_cible: np.ndarray, w_actuel: np.ndarray, plafond: np.ndarray, mode: str,
           valeur: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Livre après la bande, avant correction ; masques des lignes continues et des lignes figées à leur poids actuel."""
    if mode not in MODES:
        raise ValueError(f"bande inconnue : {mode}")
    continues = (w_actuel != 0) & (np.sign(w_actuel) == np.sign(w_cible)) & (np.abs(w_actuel) <= plafond)
    ecart = np.abs(w_cible - w_actuel)
    w_b = w_cible.copy()
    figees = np.zeros(len(w_cible), dtype=bool)
    if mode == "relative":
        figees = continues & (ecart < valeur * np.abs(w_cible))
    elif mode == "absolue":
        figees = continues & (ecart < valeur * 1e-4)
    else:
        if not 0.0 < valeur <= 1.0:
            raise ValueError(f"fraction échangée hors de ]0, 1] : {valeur}")
        w_b[continues] = w_actuel[continues] + valeur * (w_cible[continues] - w_actuel[continues])
    w_b[figees] = w_actuel[figees]
    return w_b, continues, figees


def residu(w: np.ndarray, A: np.ndarray, jambes: np.ndarray, vise: np.ndarray | None = None) -> float:
    """Plus grand écart aux contraintes : expositions A @ w (contre `vise`, zéro par défaut), et taille de chaque jambe
    contre `jambes` (long, short)."""
    e = A @ w if vise is None else A @ w - vise
    ecarts = [np.abs(e).max(initial=0.0), abs(w[w > 0].sum() - jambes[0]), abs(-w[w < 0].sum() - jambes[1])]
    return float(max(ecarts))


def projeter(w0, A, cible_A, sens, cible_jambes, bas, haut) -> tuple[np.ndarray, float]:
    """Poids les plus proches de w0 (moindres carrés) avec A @ w = cible_A et chaque jambe à sa cible, dans les bornes."""
    J = np.vstack([(sens > 0).astype(np.float64), -(sens < 0).astype(np.float64)])
    k = POIDS_CONTRAINTE
    M = np.vstack([np.eye(len(w0)), k * A, k * J])
    d = np.concatenate([w0, k * cible_A, k * cible_jambes])
    x = lsq_linear(M, d, bounds=(bas, haut), method="bvls").x
    ecart = max(np.abs(A @ x - cible_A).max(initial=0.0), np.abs(J @ x - cible_jambes).max())
    return x, float(ecart)


def corriger(w_b: np.ndarray, w_cible: np.ndarray, figees: np.ndarray, A: np.ndarray,
             plafond: np.ndarray, tolerance: float = TOLERANCE_CORRECTION,
             vise: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Correction minimale qui rend au livre après bande les contraintes de la cible ; renvoie (poids, passe).

    Passe 0 : le livre après bande les tient déjà. Passe 1 : seules les lignes non figées bougent. Passe 2 : tout le
    livre bouge. Passe 3 : aucune des deux ne tient, la ligne de la cible est reprise telle quelle.
    `vise` (facultatif, kit.expositions_arcana) : A @ w vaut `vise` au lieu de zéro ; absent, rien ne change.
    """
    jambes = np.array([w_cible[w_cible > 0].sum(), -w_cible[w_cible < 0].sum()])
    if residu(w_b, A, jambes, vise) <= tolerance:
        return w_b.copy(), 0
    S = np.flatnonzero(w_cible)
    sens, wb, fig, A_S = np.sign(w_cible[S]), w_b[S], figees[S], A[:, S]
    bas = np.where(sens > 0, PLANCHER * np.abs(wb), -plafond[S])
    haut = np.where(sens > 0, plafond[S], -PLANCHER * np.abs(wb))
    essais = [(1, ~fig)] + ([(2, np.ones(len(S), dtype=bool))] if fig.any() else [])
    for passe, libres in essais:
        if not libres.any():
            continue
        F = ~libres
        cible_A = -A_S[:, F] @ wb[F] if vise is None else vise - A_S[:, F] @ wb[F]
        cible_j = jambes - np.array([wb[F & (sens > 0)].sum(), -wb[F & (sens < 0)].sum()])
        x, ecart = projeter(wb[libres], A_S[:, libres], cible_A, sens[libres], cible_j, bas[libres], haut[libres])
        if ecart <= tolerance:
            w = np.zeros_like(w_b)
            w[S] = wb
            w[S[libres]] = x
            return w, passe
    return w_cible.copy(), 3


def expositions(ctx: dict, neutralite: str) -> np.ndarray:
    """Lignes de A : bêta ex ante (un bêta inconnu compte 1) et styles en facteurs, bêta seul en bêta, rien en dollar."""
    b = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
    if neutralite == "facteurs":
        return np.vstack([b, np.nan_to_num(ctx["styles"]).T])
    if neutralite == "beta":
        return b[None, :]
    return np.zeros((0, len(b)))


def appliquer(w_cible: np.ndarray, w_actuel: np.ndarray, ctx: dict, plafond: np.ndarray, pp) -> tuple[np.ndarray, dict]:
    """La bande de pp sur la cible de la formation, puis sa correction ; renvoie les poids et le relevé de la formation."""
    if getattr(pp, "neutre_secteur", False):
        raise ValueError("bande et neutralité secteur : combinaison non prévue par la règle du 24/10")
    w_b, continues, figees = bander(w_cible, w_actuel, plafond, pp.bande, pp.bande_valeur)
    w, passe = corriger(w_b, w_cible, figees, expositions(ctx, pp.neutralite), plafond)
    demi = lambda x: 0.5 * float(np.abs(x).sum())
    return w, {"bande_continues": int(continues.sum()), "bande_figees": int(figees.sum()), "bande_passe": passe,
               "rotation_cible": demi(w_cible - w_actuel), "rotation_bande": demi(w_b - w_actuel),
               "rotation_correction": demi(w - w_b), "rotation_finale": demi(w - w_actuel)}


# --- Mesure des variantes ---------------------------------------------------------------------------------

def params(variante: str) -> C.ParamsPortefeuille:
    """La retenue (sorties/retenue.json) avec la bande de la variante à la place de la sienne ; « retenue » : sans bande."""
    from .secteur_risque import params_retenue
    mode, valeur = VARIANTES[variante]
    return replace(params_retenue(), bande=mode, bande_valeur=valeur)


def resume_bande(res: dict) -> dict:
    """Relevé de la bande sur les formations qui suivent la première : lignes figées, correction, passes."""
    f = pd.DataFrame(res["formations"][1:])
    ans = len(res["jour"]) / 252
    if "bande_passe" not in f:
        return {}
    out = {"part_figees_%": 100 * f["bande_figees"].sum() / max(f["bande_continues"].sum(), 1),
           "rotation_cible_%/an": 100 * f["rotation_cible"].sum() / ans,
           "rotation_bande_%/an": 100 * f["rotation_bande"].sum() / ans,
           "rotation_correction_%/an": 100 * f["rotation_correction"].sum() / ans}
    out.update({f"passe_{p}": int((f["bande_passe"] == p).sum()) for p in range(4)})
    return out


def mesurer(prep: dict, variante: str, fin: str) -> tuple[dict, pd.DataFrame]:
    """Une variante : simulation, résumé du tableau (shorts_resultats.resume), relevé de la bande par formation."""
    from .shorts_resultats import resume
    res = B.simuler(prep, params(variante), C.ParamsCouts(), nom=variante, fin=fin)
    cols = ["date", "n_long", "n_short", "net", "brut", "bande_continues", "bande_figees", "bande_passe",
            "rotation_cible", "rotation_bande", "rotation_correction", "rotation_finale"]
    detail = pd.DataFrame(res["formations"]).reindex(columns=cols).assign(variante=variante)
    return {**resume(res), **resume_bande(res)}, detail


def preparer(periode: str) -> tuple[dict, str]:
    """Préparation de la période : 'validation' (2019-2020) ou 'test' (01/2021-08/2026)."""
    from .secteur_risque import params_retenue
    sig = params_retenue().signal
    if periode == "validation":
        return B.preparer(pd.read_parquet(C.SORTIES / "predictions_validation.parquet"), sig,
                          debut="2019-01-01"), "2020-12-31"
    return B.preparer(pd.read_parquet(C.SORTIES / "predictions.parquet"), sig), C.FIN_OOS


def statut(variante: str) -> str:
    return "retenue" if variante == "retenue" else "candidat"


def ecrire_atomique(t: pd.DataFrame, chemin) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_csv(tmp, index=False, float_format="%.6f")
    tmp.replace(chemin)


def lancer(periode: str) -> pd.DataFrame:
    """La retenue et les neuf variantes d'une période ; chaque ligne est écrite dès qu'elle finit, une reprise saute
    ce qui est fait. Un refus des contrôles du mandat est noté, pas contourné."""
    chemin, chemin_d = SORTIE / f"{periode}.csv", SORTIE / f"formations_{periode}.csv"
    t = pd.read_csv(chemin) if chemin.exists() else pd.DataFrame(columns=CLES)
    d = pd.read_csv(chemin_d) if chemin_d.exists() else pd.DataFrame()
    prep, fin = None, None
    for v in VARIANTES:
        if (t["variante"] == v).any():
            continue
        if prep is None:
            prep, fin = preparer(periode)
        try:
            ligne, detail = mesurer(prep, v, fin)
            ligne["note"] = ""
            d = pd.concat([d, detail], ignore_index=True)
        except K.Violation as e:
            ligne = {"note": f"refusé par les contrôles : {e}"}
        t = pd.concat([t, pd.DataFrame([{"periode": periode, "variante": v, "statut": statut(v), **ligne}])],
                      ignore_index=True)
        ecrire_atomique(t, chemin)
        ecrire_atomique(d, chemin_d)
        print(t.iloc[[-1]].reindex(columns=["variante", "IR_net", "IR_avant_couts", "beta_quotidien", "beta_mensuel",
                                            "rotation_9.3_%/an", "cout_trading_%VL/an", "rotation_correction_%/an",
                                            "passe_2", "passe_3", "note"]).round(3).to_string(index=False),
              flush=True)
    return t


# --- Règle de choix (JOURNAL.md, 24/10) ---------------------------------------------------------------------

def choisir(v: pd.DataFrame, borne_beta: float = 0.10, marge_ir: float = 0.10) -> dict:
    """Parmi les candidats aux bêtas quotidien et mensuel dans ±borne et à rotation 9.3 sous le seuil, le meilleur IR
    net ; il ne remplace la retenue que s'il la bat d'au moins `marge_ir`. Un candidat refusé par les contrôles sort."""
    t = v.set_index("variante")
    ref = float(t.loc["retenue", "IR_net"])
    choix = {"variante": "retenue", "IR_net_retenue": ref, "periode_de_choix": "validation 2019-01 à 2020-12",
             "regle": "JOURNAL.md, bande sans échange sur les poids, 24/10", "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index or pd.isna(t.loc[c, "IR_net"]):
            choix["candidats"][c] = {"passe": False, "note": "absent ou refusé par les contrôles"}
            continue
        r = t.loc[c]
        d = {"IR_net": float(r["IR_net"]), "beta_quotidien": float(r["beta_quotidien"]),
             "beta_mensuel": float(r["beta_mensuel"]), "rotation": float(r["rotation_9.3_%/an"])}
        d["passe"] = bool(abs(d["beta_quotidien"]) <= borne_beta and abs(d["beta_mensuel"]) <= borne_beta
                          and d["rotation"] < 100 * C.ROTATION_MAX_ANNUELLE)
        choix["candidats"][c] = d
        if d["passe"] and (meilleur is None or d["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_candidat"] = meilleur
    if meilleur is not None and choix["candidats"][meilleur]["IR_net"] >= ref + marge_ir:
        choix["variante"] = meilleur
        choix["bande"], choix["bande_valeur"] = VARIANTES[meilleur]
    return choix


def validation() -> dict:
    """Validation 2019-2020, puis le choix écrit dans choix.json avant toute simulation de test."""
    t = lancer("validation")
    choix = choisir(t)
    (SORTIE / "choix.json").write_text(json.dumps(choix, ensure_ascii=False, indent=1), encoding="utf-8")
    print("choix sur la validation :", json.dumps(choix, ensure_ascii=False), flush=True)
    return choix


def test(relire: bool = False) -> pd.DataFrame:
    """Le test, lu une fois pour la retenue et les neuf variantes ensemble, après choix.json."""
    if not (SORTIE / "choix.json").exists():
        raise SystemExit("choix.json absent : lancer la validation d'abord")
    t = SORTIE / "test.csv"
    if t.exists() and len(pd.read_csv(t)) == len(VARIANTES) and not relire:
        raise SystemExit("test.csv est complet : le test se lit une fois (--relire pour le recalculer)")
    return lancer("test")


def graphique() -> None:
    """Rotation 9.3 contre IR net, validation et test côte à côte, seuil de rotation en pointillé."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    couleurs = {"retenue": "#0b0b0b", "A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}   # 3 teintes validées en nuage
    fond, encre, encre_2 = "#fcfcfb", "#0b0b0b", "#52514e"
    choix = SORTIE / "choix.json"
    choisie = json.loads(choix.read_text(encoding="utf-8"))["variante"] if choix.exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False, facecolor=fond)
    for ax, periode, titre in zip(axes, ("validation", "test"), ("Validation 2019-2020", "Test 01/2021-08/2026")):
        chemin = SORTIE / f"{periode}.csv"
        if not chemin.exists():
            ax.set_visible(False)
            continue
        t = pd.read_csv(chemin).dropna(subset=["IR_net"])
        for _, r in t.iterrows():
            fam = "retenue" if r["variante"] == "retenue" else r["variante"][0]
            ax.scatter(r["rotation_9.3_%/an"], r["IR_net"], s=80 if fam == "retenue" else 64,
                       color=couleurs[fam], marker="D" if fam == "retenue" else "o", zorder=3,
                       edgecolors=fond, linewidths=1.5)
            nom = r["variante"].replace("_relative_", " ").replace("_partielle_", " ").replace("_absolue_", " ")
            nom = {"retenue": "retenue sans bande"}.get(nom, nom) + (" (choisie)" if r["variante"] == choisie else "")
            dx, dy, ha = DECALAGES.get((periode, r["variante"]), (5, 4, "left"))
            ax.annotate(nom, (r["rotation_9.3_%/an"], r["IR_net"]), textcoords="offset points", xytext=(dx, dy),
                        ha=ha, fontsize=8, color=encre_2)
        ax.axvline(100 * C.ROTATION_MAX_ANNUELLE, color="#9a9994", linestyle="--", linewidth=1)
        ax.annotate("seuil 400 %", (100 * C.ROTATION_MAX_ANNUELLE, 1), xycoords=("data", "axes fraction"),
                    xytext=(-4, -12), textcoords="offset points", ha="right", fontsize=8, color=encre_2)
        ax.set_facecolor(fond)
        ax.set_title(titre, fontsize=11, color=encre)
        ax.set_xlabel("Rotation 9.3, % par an (hors construction initiale)", color=encre_2)
        ax.set_ylabel("IR net de coûts", color=encre_2)
        ax.tick_params(colors=encre_2, labelsize=9)
        ax.grid(color="#e8e7e3", linewidth=0.6)
        ax.set_axisbelow(True)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        for cote in ("left", "bottom"):
            ax.spines[cote].set_color("#c9c8c2")
    legende = [plt.Line2D([], [], marker="D", color=couleurs["retenue"], linestyle="", label="retenue sans bande"),
               plt.Line2D([], [], marker="o", color=couleurs["A"], linestyle="", label="A : bande relative (x %)"),
               plt.Line2D([], [], marker="o", color=couleurs["B"], linestyle="", label="B : échange partiel (f)"),
               plt.Line2D([], [], marker="o", color=couleurs["C"], linestyle="", label="C : bande absolue (pb)")]
    fig.legend(handles=legende, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=encre)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    SORTIE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE / "rotation_contre_ir.png", dpi=150, facecolor=fond)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["validation", "test", "graphique"])
    ap.add_argument("--relire", action="store_true", help="recalculer un test déjà lu")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    {"validation": validation, "test": lambda: test(a.relire), "graphique": graphique}[a.action]()
