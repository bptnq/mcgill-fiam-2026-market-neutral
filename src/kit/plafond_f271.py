"""Plafond sectoriel dur de equipe (kit.contraintes_finale) dans la chaîne normale de f-271 (décision du 28/10).

La cible de formation passe par contraintes_finale.cibles_plafonnees et les tranches par facteurs_f132.EtaleDoux :
quand un secteur GICS dépasse le plafond, il est fixé à +L ou -L et le livre reprojeté avec le bêta et les styles, à la
cible, après la bande et à chaque tranche. Le code de equipe est appelé tel quel.

Un seul ajout. Le moteur met à zéro, après la règle, un titre déjà radié (prep["exclure_radies"], correction du gel
du 25/10) ; le secteur de ce titre pouvait alors dépasser le plafond (balayage du 28/10 : 13 à 16 % et 4 %). Ici la
règle met elle-même ces lignes à zéro, puis reprojette les secteurs qui dépassent, ces lignes tenues à zéro. Quand
aucun secteur ne dépasse, le livre est exactement celui que le moteur aurait tenu.

f-271-SB (equipe, kit.beta_vise, 28/10) : pp.beta_vise fixe le bêta ex ante du livre à b* au lieu de 0, à la cible
(contraintes_finale.cibles_plafonnees, argument b_vise), après la bande et à chaque tranche (contraintes_finale.BetaDoux) ;
la reprojection après radiation vise aussi b*. Avec b* = 0, tout est identique au plafond seul.

Avec pp.plafond_secteur à None, rien de ce module ne sert : pipeline_modeles garde le chemin du gel publié.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from . import config as C
from . import contraintes_finale as CF
from . import controles as K
from . import f04 as F4
from . import facteurs_f132 as FF
from . import lot_construction as LC
from . import rythmes as RY

TOL_LIVRE = 1e-6   # dépassement toléré sur un livre exécuté (fraction de la VL) : écart numérique de la projection


def plafond(pp: C.ParamsPortefeuille) -> float | None:
    """Plafond sectoriel des paramètres, None quand il n'y en a pas."""
    return getattr(pp, "plafond_secteur", None)


def beta_vise(pp: C.ParamsPortefeuille) -> float:
    """Bêta ex ante visé des paramètres, 0 quand il n'y en a pas."""
    return float(getattr(pp, "beta_vise", 0.0) or 0.0)


def avec_plafond(livre: dict, L: float, b_vise: float = 0.0, couche=None) -> dict:
    """Contextes de formation dont la cible est contraintes_finale.cibles_plafonnees au plafond L (fraction de la VL),
    bêta ex ante visé b_vise ; avec `couche` (kit.agent_risque), la cible passe par agent_risque.cibles_couche."""
    if couche is None:
        cib = partial(CF.cibles_plafonnees, L=L, b_vise=b_vise)
    else:
        from . import agent_risque as AR
        cib = partial(AR.cibles_couche, L=L, b_vise=b_vise, couche_=couche)
    return {**livre, "formations": {f: {**ctx, "cibles": cib} for f, ctx in livre["formations"].items()}}


class EtalePlafond(CF.BetaDoux):
    """Tranches de equipe (visée b_vise sur le bêta) ; une ligne déjà radiée est mise à zéro par la règle, puis les
    secteurs reprojetés."""

    def __init__(self, n: int, derniere: np.ndarray, cibler, exclure_radies: bool, b_vise: float = 0.0):
        super().__init__(n, FF.Reglage(), cibler=cibler)
        self.b_vise = float(b_vise)
        self.derniere = np.asarray(derniere)
        self.exclure = bool(exclure_radies)
        self.secteur_de = {}       # séance d'exécution -> codes secteur de sa formation, pour le contrôle des livres
        self.radiees = []          # (séance, lignes mises à zéro, groupes reprojetés, secteur max avant, après)

    def regle(self, ctx, w, nav, pp):
        wn, info = super().regle(ctx, w, nav, pp)
        if not info.get("execution", True):
            return wn, info
        sect = self.ctx_f["secteur"]
        self.secteur_de[ctx["seance"]] = sect
        radie = (ctx["seance"] > self.derniere) & (wn != 0) if self.exclure else np.zeros(len(wn), dtype=bool)
        if not radie.any():
            return wn, info
        wz = wn.copy()
        wz[radie] = 0.0
        avant = FF.max_secteur(wz, sect)
        # lignes immobiles pendant la reprojection : les radiées, et les shorts qu'on ne peut plus vendre ce jour
        fixes = radie | ((wz < 0) & LC.sous_plancher(ctx))
        pl = F4.plafond_lignes(ctx, nav, pp)
        vise = FF.zeros_si_none(self.vise, len(self.A))
        proj = lambda S, bornes: F4.equilibrer(wz, fixes, np.vstack([self.A, S]), pl,
                                               vise=np.concatenate([vise, bornes]))
        wz, actifs = FF.plafonner_secteurs(wz, sect, self.L, proj)
        apres = FF.max_secteur(wz, sect)
        if np.isfinite(self.L) and apres > self.L + FF.TOL_PLAFOND:
            raise K.Violation(f"{pd.Timestamp(ctx['date']):%Y-%m-%d} : après radiation, secteur net {apres:.4f} > "
                              f"plafond {self.L:.4f}")
        self.radiees.append((ctx["seance"], int(radie.sum()), len(actifs), avant, apres))
        return wz, info


def poches(periode: str, livre: dict, pp: C.ParamsPortefeuille, cibler) -> tuple[dict, list[dict], EtalePlafond]:
    """skfolio_f132.poches avec la cible plafonnée et EtalePlafond ; rend aussi les contextes modifiés."""
    L = plafond(pp)
    if L is None:
        raise ValueError("plafond_f271.poches demande pp.plafond_secteur")
    b = beta_vise(pp)
    nom_couche = getattr(pp, "agent_risque", None)
    couche = None
    if nom_couche is not None:
        from . import agent_risque as AR
        couche = AR.couche(nom_couche)
        livre = AR.annoter(livre)
    p = avec_plafond(livre, L, b, couche)
    s0, s1 = F4.bornes(p["dates"], periode)
    mensuel = LC.formations_periode(p)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(p, mensuel, f)
    obj = EtalePlafond(F4.TRANCHES, p["derniere"], cibler, p.get("exclure_radies", False), b)
    obj.couche = couche
    cal = RY.Calendrier(LC.seances_tranches(mensuel, F4.TRANCHES, s1), leger)
    return p, [{"part": 1.0, "calendrier": cal, "regle": obj.regle}], obj


def controler_livres(res: dict, prep: dict, lignes: list, obj: EtalePlafond) -> dict:
    """Plafond et largeur sur chaque livre exécuté (tenu à la clôture, garde-fous du moteur compris). Lève Violation."""
    livres = F4.livres_quotidiens(lignes, len(prep["permnos"]))
    pire, secteurs_min, n = 0.0, None, 0
    for f in res["formations"]:
        t = int(np.searchsorted(prep["dates"], pd.Timestamp(f["date"])))
        w, sect = livres[t], obj.secteur_de[t]
        m = FF.max_secteur(w, sect)
        if m > obj.L + TOL_LIVRE:
            raise K.Violation(f"{pd.Timestamp(f['date']):%Y-%m-%d} : livre exécuté, secteur net {m:.6f} > {obj.L}")
        detenus = int(len(np.unique(sect[(w != 0) & (sect > 0)])))
        pire = max(pire, m)
        secteurs_min = detenus if secteurs_min is None else min(secteurs_min, detenus)
        n += 1
    return {"livres": n, "plafond": float(obj.L), "secteur_max": pire, "secteurs_detenus_min": secteurs_min,
            "radiees_reprojetees": sum(1 for r in obj.radiees if r[2] > 0)}


# --- Série des expositions sectorielles (exigée par le sujet), pour le dossier du jury -------------------------------

NOMS_GICS = {10: "Energy", 15: "Materials", 20: "Industrials", 25: "Consumer Discretionary", 30: "Consumer Staples",
             35: "Health Care", 40: "Financials", 45: "Information Technology", 50: "Communication Services",
             55: "Utilities", 60: "Real Estate", 0: "No GICS code"}


def expositions_secteurs(res: dict, prep: dict, lignes: list, obj: EtalePlafond) -> pd.DataFrame:
    """Long, short, net et brut de chaque groupe sectoriel sur chaque livre exécuté, en fraction de la VL.

    Le groupe est le code GICS à deux chiffres du contexte de la formation, celui que la contrainte borne.
    """
    livres = F4.livres_quotidiens(lignes, len(prep["permnos"]))
    out = []
    for f in res["formations"]:
        date = pd.Timestamp(f["date"])
        t = int(np.searchsorted(prep["dates"], date))
        w, sect = livres[t], obj.secteur_de[t]
        for g, nom in NOMS_GICS.items():
            x = w[sect == g]
            out.append({"date": date, "gics": g, "secteur": nom, "long": float(x[x > 0].sum()),
                        "short": float(x[x < 0].sum()), "net": float(x.sum()), "brut": float(np.abs(x).sum()),
                        "plafond": float(obj.L)})
    return pd.DataFrame(out)


def figure_secteurs(t: pd.DataFrame, chemin, titre_periode: str = "test period, Jan 2021 to Aug 2026") -> None:
    """Petits multiples : exposition nette de chaque secteur dans le temps, bornes ±plafond (anglais, diapositive)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    SURF, INK, INK2, MUTED, GRID, BLEU = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#2a78d6"
    L = float(t["plafond"].iloc[0])
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9})
    fig, axes = plt.subplots(3, 4, figsize=(13.33, 7.5), dpi=200, sharex=True, sharey=True, facecolor=SURF)
    haut = 100 * max(L * 1.25, float(t["net"].abs().max()) * 1.1)
    for ax, (g, nom) in zip(axes.flat, NOMS_GICS.items()):
        d = t[t["gics"] == g].sort_values("date")
        ax.set_facecolor(SURF)
        for y in (100 * L, -100 * L):
            ax.axhline(y, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color="#bdbcb6", lw=0.8, zorder=1)
        ax.plot(d["date"], 100 * d["net"], color=BLEU, lw=1.6, solid_joinstyle="round", zorder=3)
        ax.set_title(nom, loc="left", fontsize=10, color=INK, pad=4)
        pire = 100 * float(d["net"].abs().max())
        ax.text(1.0, 1.0, f"max |net| {pire:.1f}%", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=INK2)
        ax.set_ylim(-haut, haut)
        ax.set_yticks([-100 * L, 0, 100 * L])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(length=0, colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.grid(axis="x", visible=False)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    fig.text(0.04, 0.965, "Net exposure by GICS sector, % of NAV", fontsize=15, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.04, 0.925, f"Hard constraint: |net| ≤ {100 * L:.0f}% of NAV in every GICS sector, enforced at each "
             f"formation and each tranche. f-271, {titre_periode}, {t['date'].nunique()} rebalancing dates. "
             "Dashed lines: the cap.", fontsize=10, color=INK2, ha="left", va="top")
    fig.text(0.04, 0.02, "Executed book after each trade; sector = two-digit GICS code known at formation.",
             fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.85, bottom=0.08, hspace=0.38, wspace=0.12)
    fig.savefig(chemin, facecolor=SURF)
    plt.close(fig)
