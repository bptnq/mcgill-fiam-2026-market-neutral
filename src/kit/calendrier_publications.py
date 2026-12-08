"""Taille des positions autour des publications de résultats PRÉVUES (piste 17 de docs/pistes.md ; règle dans
JOURNAL.md, 24/10, écrite et committée avant tout calcul de rendement).

    PYTHONPATH=src uv run python -m kit.calendrier_publications calendrier   # 2.02 d'EDGAR, couverture, dates prévues
    PYTHONPATH=src uv run python -m kit.calendrier_publications mesures      # faits d'avant la règle, sans rendement de variante
    PYTHONPATH=src uv run python -m kit.calendrier_publications controles    # moteur, point dans le temps (avant tout calcul)
    PYTHONPATH=src uv run python -m kit.calendrier_publications valider      # 2017-2018, 2019-2020, regroupement, choix.json
    PYTHONPATH=src uv run python -m kit.calendrier_publications test         # refuse sans choix.json committé ; une seule lecture

Calendrier. Les 8-K (formulaires originaux) d'EDGAR dont les items portent 2.02, rattachés au permno par le lien CIK du
mois de leur date publique D = max(date de dépôt, date brute d'acceptation), comme kit.evenements_8k ; un 2.02 à moins
de 30 jours du précédent du même titre est un complément et sort (evenements.dedoublonner). Un dépôt daté D n'est connu
qu'à la clôture d'une séance de date strictement postérieure à D (section 6.5).

Date prévue. Chaque publication connue d donne une date prévue p = d + 364 jours (même jour de la semaine), et un jour 0
prévu P, première séance à la date p ou après. Une date prévue est passée dès qu'une publication datée d' >= p - 30 jours
est connue. La date réalisée d'une publication future n'entre jamais dans une décision.

Fenêtre. Pour une exécution à la clôture de la séance e (décision à la clôture de e - 1), un titre est « en fenêtre »
s'il a une date prévue P encore valable en e - 1 (aucune publication du trimestre connue) et P - K - 1 <= e <= P + 5 :
le livre formé en e gagne alors une séance de [P - K, P + 6], et il sort de fenêtre à la première exécution qui suit la
publication connue. Publication à l'heure (datée P) : séances gagnées P - K à P + 2. Version à mi-mois : décisions aux
seules formations de F03 et premières séances après le 15 ; un titre est en fenêtre pour toute la demi-période
[e, e' - 1] (e' : décision suivante) si elle croise [P - K - 1, P + 5] et que la date prévue vaut encore en e - 1.

Ajustement, appliqué au livre F03 (base) : un short en fenêtre est multiplié par 1 - r, les autres shorts par un
facteur commun qui garde la somme |w| x bêta de la jambe courte ; un long en fenêtre par 1 + g, les autres longs par
un facteur commun qui garde la somme w x bêta de la jambe longue. Bêta ex ante de la dernière formation. Le livre de base
suit F03 (formation mensuelle, tampon, échange partiel) ; le multiplicateur de chaque ligne est gardé, si bien que la
base se relit chaque jour comme poids tenu / multiplicateur.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import controles as K
from . import donnees as D
from . import edgar as ED
from . import evenements as E
from . import evenements_8k as E8
from . import lot_construction as LC
from . import moteur_rythmes as MR
from . import optimisation as O
from . import portefeuille as PF
from . import rythmes as RY

SORTIE = C.SORTIES / "calendrier"
CACHE = C.CACHE / "calendrier"
REFERENCE = O.REFERENCE                      # "F03"
PERIODES = RY.PERIODES
VALIDATION = RY.VALIDATION
REGLE = ("JOURNAL.md, calendrier des publications (piste 17), 24/10 (règle committée avant tout calcul de rendement), "
         "règles de 14:35, 14:38 et 15:32")
T_MIN = 1.5
MARGE_IR = 0.10
BORNE_BETA = 0.10
ROTATION_MAX = 100 * C.ROTATION_MAX_ANNUELLE      # 400 %/an

FORMES = ("8-K",)                 # originaux seulement, comme kit.evenements_8k
ITEM = "2.02"
DECALAGE_JOURS = 364              # date prévue = publication d'il y a un an + 364 jours
ECART_JOURS = E.ECART_MIN_JOURS   # 30 : complément, et date prévue déjà passée
K_AVANT = 5                       # la fenêtre commence K séances gagnées avant le jour 0 prévu P
PROLONGATION = 5                  # elle court jusqu'à ce que la publication soit connue, au plus jusqu'à l'exécution P + 5
BETA_MIN = 0.1                    # bêta ex ante plancher dans les sommes de compensation
PLANCHER_MULT = 0.25              # une ligne garde au moins ce multiple de son poids de base (comme ajuster_facteurs)
MULT_MAX = 2.0                    # un facteur de compensation ne dépasse pas 2

# Tailles : fixées dans la règle (JOURNAL.md) avant tout calcul de rendement, au budget de rotation de la règle durcie
# (mesures_avant_regle.csv : à pleine taille, 570 à 620 %/an de plus par jambe, pour 226 et 253 %/an pour F03).
TAILLE_UNE_JAMBE = 0.25
TAILLE_DEUX_JAMBES = 0.125
# ligne -> (réduction des shorts, renfort des longs, rythme)
LIGNES = {REFERENCE: (0.0, 0.0, "f03"),
          "f-070_shorts": (TAILLE_UNE_JAMBE, 0.0, "quotidien"),
          "f-071_longs": (0.0, TAILLE_UNE_JAMBE, "quotidien"),
          "f-072_deux": (TAILLE_DEUX_JAMBES, TAILLE_DEUX_JAMBES, "quotidien"),
          "f-073_deux_mimois": (TAILLE_DEUX_JAMBES, TAILLE_DEUX_JAMBES, "mimois")}
CANDIDATS = [n for n in LIGNES if n != REFERENCE]


def trace(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


ecrire_json, ecrire_pickle, lire_pickle = RY.ecrire_json, RY.ecrire_pickle, RY.lire_pickle


def ecrire_parquet(t: pd.DataFrame, chemin) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    t.to_parquet(tmp, index=False)
    os.replace(tmp, chemin)


# --- 1. Publications 2.02 d'EDGAR -------------------------------------------------------------------------------------

def depots_202(depots: pd.DataFrame | None = None) -> pd.DataFrame:
    """8-K originaux d'EDGAR qui portent l'item 2.02 : CIK, date de dépôt, acceptation, date publique D."""
    if depots is None:
        depots = pd.read_parquet(ED.DERIVES / "depots.parquet", columns=["cik", "accession", "form", "date_depot",
                                                                          "acceptation", "items"])
    d = depots[depots["form"].isin(FORMES)].copy()
    items = d["items"].fillna("").str.split(",")
    d = d[items.map(lambda x: ITEM in [i.strip() for i in x])].copy()
    acc = pd.to_datetime(d["acceptation"]).dt.normalize()
    dep = pd.to_datetime(d["date_depot"]).dt.normalize()
    d["D"] = np.maximum(dep.values, acc.fillna(dep).values)
    return d[["cik", "accession", "date_depot", "acceptation", "D"]].reset_index(drop=True)


def publications(depots: pd.DataFrame | None = None, lm: pd.DataFrame | None = None) -> pd.DataFrame:
    """Publications 2.02 rattachées aux permnos (lien CIK du mois de D), compléments à moins de 30 jours retirés."""
    lm = ED.lien() if lm is None else lm
    ev = E8.rattacher(depots_202(depots), lm)
    p = ev[["permno", "D", "cik"]].rename(columns={"D": "filing_date"}).copy()
    p["filing_date"] = pd.to_datetime(p["filing_date"])
    p = E.dedoublonner(p.assign(permno=p["permno"].astype(np.int64)))
    return p[["permno", "filing_date", "cik"]].sort_values(["permno", "filing_date"]).reset_index(drop=True)


def publications_cache(force: bool = False) -> pd.DataFrame:
    f = CACHE / "publications_202.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)
    p = publications()
    ecrire_parquet(p, f)
    return p


# --- 2. Dates prévues et fenêtres ---------------------------------------------------------------------------------------

def table_prevue(pub: pd.DataFrame, dates: pd.DatetimeIndex, j_de: dict) -> pd.DataFrame:
    """Une ligne par date prévue : titre j, séance où sa source est connue, jour 0 prévu P, séance d'annulation.

    connue_src : première séance t telle que la publication source d < date(t) (connue à la clôture de t).
    P : première séance à la date d + 364 jours ou après.
    annule : première séance t où une publication d' >= p - 30 jours est connue ; la date prévue ne compte plus pour
    une exécution e > annule (décision e - 1 >= annule). Sans telle publication : len(dates) + 10.
    """
    p = pub[pub["permno"].isin(list(j_de))].copy()
    p["j"] = p["permno"].map(j_de).astype(np.int64)
    p = p.sort_values(["j", "filing_date"]).reset_index(drop=True)
    d = p["filing_date"].to_numpy("datetime64[ns]")
    dv = dates.values
    connue = np.searchsorted(dv, d, side="right")          # première séance de date > d
    prevue = d + np.timedelta64(DECALAGE_JOURS, "D")
    P = np.searchsorted(dv, prevue, side="left")
    P = np.where(P >= len(dates), len(dates) + 100, P)    # date prévue après la dernière séance : hors fenêtre
    annule = np.full(len(p), len(dates) + 10, dtype=np.int64)
    jj = p["j"].to_numpy()
    for j, idx in pd.Series(np.arange(len(p))).groupby(jj):
        ix = idx.to_numpy()
        dj, cj = d[ix], connue[ix]
        # pour chaque date prévue, première publication du titre datée >= p - 30 jours
        k = np.searchsorted(dj, prevue[ix] - np.timedelta64(ECART_JOURS, "D"), side="left")
        ok = k < len(dj)
        annule[ix[ok]] = cj[k[ok]]
    return pd.DataFrame({"j": jj, "permno": p["permno"].to_numpy(), "source": d, "connue_src": connue,
                         "prevue": prevue, "P": P, "annule": annule})


def fenetres_quotidiennes(tp: pd.DataFrame, s0: int, s1: int, nJ: int, k: int = K_AVANT) -> np.ndarray:
    """F[e - s0, j] vrai si le titre j est en fenêtre pour une exécution en e (s0 <= e <= s1)."""
    F = np.zeros((s1 - s0 + 1, nJ), dtype=bool)
    lo = np.maximum(tp["P"].to_numpy() - k - 1, tp["connue_src"].to_numpy() + 1)
    hi = np.minimum(tp["P"].to_numpy() + PROLONGATION, tp["annule"].to_numpy())   # e <= annule : décision e - 1 < annule
    j = tp["j"].to_numpy()
    for o in range(k + 2 + PROLONGATION):
        e = lo + o
        ok = (e <= hi) & (e >= s0) & (e <= s1)
        F[e[ok] - s0, j[ok]] = True
    return F


def fenetres_decisions(tp: pd.DataFrame, decisions: list[int], s1: int, nJ: int, k: int = K_AVANT) -> dict:
    """{e: masque} : en fenêtre pour la demi-période [e, e' - 1] si elle croise [P - K - 1, P + 5] (version à mi-mois)."""
    ds = sorted(decisions)
    P, src, ann, j = (tp[c].to_numpy() for c in ("P", "connue_src", "annule", "j"))
    out = {}
    for i, e in enumerate(ds):
        fin = (ds[i + 1] - 1) if i + 1 < len(ds) else s1
        ok = (P + PROLONGATION >= e) & (P - k - 1 <= fin) & (src + 1 <= e) & (e <= ann)
        m = np.zeros(nJ, dtype=bool)
        m[j[ok]] = True
        out[e] = m
    return out


def decisions_mimois(dates: pd.DatetimeIndex, s0: int, s1: int, mensuel: dict) -> list[int]:
    """Formations de F03 et premières séances après le 15 de chaque mois."""
    return sorted(set(mensuel) | set(RY.calendrier(dates, s0, s1, "mimois")))


# --- 3. Règle : F03 et ajustement autour des publications ---------------------------------------------------------------

def multiplicateurs(base: np.ndarray, fen: np.ndarray, beta: np.ndarray, plafond: np.ndarray, gel: np.ndarray,
                    prec: np.ndarray, r: float, g: float) -> np.ndarray:
    """Multiplicateur de chaque ligne de la base ; 1 hors des lignes tenues.

    Shorts : en fenêtre 1 - r ; gelés (sous le plancher ce jour) : multiplicateur précédent ; les autres un facteur
    commun c qui garde sum |base| m bêta de la jambe. Longs : en fenêtre 1 + g (sans dépasser le plafond) ; les autres un
    facteur commun qui garde sum base m bêta. Facteurs bornés à [PLANCHER_MULT, MULT_MAX] et au plafond de chaque ligne.
    """
    m = np.ones(len(base))
    b = np.maximum(np.nan_to_num(beta, nan=1.0), BETA_MIN)
    a = np.abs(base)
    cap = np.divide(plafond, a, out=np.full(len(a), np.inf), where=a > 0)
    S, L = base < 0, base > 0
    if r > 0:
        ws, fz = S & fen & ~gel, S & gel
        os_ = S & ~fen & ~gel
        m[ws] = 1.0 - r
        m[fz] = prec[fz]
        m[os_] = compenser(a, b, cap, ws | fz, os_, m, (a[S] * b[S]).sum())
    if g > 0:
        wl = L & fen
        m[wl] = np.minimum(1.0 + g, np.maximum(1.0, cap[wl]))
        ol = L & ~fen
        m[ol] = compenser(a, b, cap, wl, ol, m, (a[L] * b[L]).sum())
    return m


def compenser(a, b, cap, fixes, libres, m, total) -> np.ndarray:
    """Facteur commun des lignes libres pour que sum a m b sur la jambe vaille `total`, plafonds compris."""
    if not libres.any():
        return np.ones(0)
    reste = total - (a[fixes] * m[fixes] * b[fixes]).sum()
    x = np.ones(libres.sum())
    al, bl, cl = a[libres], b[libres], np.maximum(cap[libres], 1.0)   # le plafond n'oblige jamais à réduire
    sat = np.zeros(len(x), dtype=bool)
    for _ in range(20):
        libre = ~sat
        den = (al[libre] * bl[libre]).sum()
        if den <= 0:
            break
        c = (reste - (al[sat] * x[sat] * bl[sat]).sum()) / den
        c = float(np.clip(c, PLANCHER_MULT, MULT_MAX))
        x[libre] = c
        trop = libre & (x > cl)
        if not trop.any():
            break
        x[trop] = np.maximum(cl[trop], PLANCHER_MULT)
        sat |= trop
    return x


class Publications:
    """Une poche : la base suit F03 ; à chaque exécution, multiplicateurs autour des publications prévues."""

    def __init__(self, r: float, g: float, fenetre, cibler=PF.cibles):
        self.r, self.g, self.fenetre, self.cibler = r, g, fenetre, cibler
        self.mult = None
        self.cle = None              # lignes tenues en fenêtre et shorts gelés de la dernière exécution
        self.ctx_f = None
        self.cibles = []             # (séance de formation, cible de F03) : la décision de base, pour les contrôles
        self.journal = []            # (séance, lignes en fenêtre longs, shorts, exposition maximale du livre)

    def regle(self, ctx, w, nav, pp):
        if self.mult is None:
            self.mult = np.ones(len(w))
        base = np.divide(w, self.mult, out=np.zeros(len(w)), where=w != 0)
        if ctx["formation"]:
            base, info = self.cibler(ctx, base, nav, pp)
            K.verifier_neutralite(base, ctx, pp.neutralite, ctx["date"])
            self.ctx_f = ctx
            self.cibles.append((ctx["seance"], base.copy()))
        fen = self.fenetre(ctx["seance"])
        plafond = np.minimum(C.MANDAT.poids_max, pp.max_jours_adv * ctx["adv"] / nav)
        plafond = np.where(np.isnan(plafond), 0.0, plafond)
        gel = LC.sous_plancher(ctx) & (base < 0) & (not ctx["formation"])
        tenu = base != 0
        cle = (fen & tenu, gel)
        if not ctx["formation"] and self.cle is not None and all(np.array_equal(a, b) for a, b in zip(cle, self.cle)):
            return w, {"execution": False}          # rien n'entre ni ne sort de fenêtre : le livre dérive
        m = multiplicateurs(base, fen, self.ctx_f["beta_ex_ante"], plafond, gel, self.mult, self.r, self.g)
        self.cle = cle
        if not ctx["formation"] and np.allclose(m[tenu], self.mult[tenu], rtol=0, atol=1e-12):
            return w, {"execution": False}
        cible = base * m
        self.mult = np.where(tenu, m, 1.0)
        e = K.expositions_livre(cible, self.ctx_f)
        expo = max(abs(v) for c, v in e.items() if c != "net")
        self.journal.append((ctx["seance"], int((fen & (base > 0)).sum()), int((fen & (base < 0)).sum()), expo))
        return cible, {"execution": True, "partielle": True, "complete": bool(ctx["formation"]),
                       "controle_neutralite": False, "expo_max": expo}


# --- 4. Une ligne -------------------------------------------------------------------------------------------------------

def predictions(periode: str) -> pd.DataFrame:
    """Prévisions mensuelles de F03 : kit (2019-2026), Ridge de 14:38 recalculé pour 2017-2018 (cache de ce module)."""
    if periode != "v1718":
        return RY.predictions_kit(periode)
    f = CACHE / "predictions_2017_2018.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from . import modele as M
    from . import validation_2017_2018 as V
    cles, X, _ = M.rangs_mensuels()
    alpha = V.penalite()
    p = pd.concat([V.ridge_annee(cles, X, a, alpha)[0] for a in (2017, 2018)], ignore_index=True)
    p = p[["permno", "eom", "ridge"]]
    ecrire_parquet(p, f)
    return p


def preparer_periode(periode: str) -> dict:
    return B.preparer(predictions(periode), "ridge", debut=PERIODES[periode][0])


def table_prevue_periode(prep: dict, pub: pd.DataFrame | None = None) -> pd.DataFrame:
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    return table_prevue(publications_cache() if pub is None else pub, prep["dates"], j_de)


def poches_ligne(ligne: str, periode: str, prep: dict, tp: pd.DataFrame) -> tuple[list[dict], object]:
    r, g, rythme = LIGNES[ligne]
    dates = prep["dates"]
    s0, s1 = RY.bornes(dates, periode)
    mensuel = LC.formations_periode(prep)
    assert min(mensuel) == s0, (min(mensuel), s0)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    nJ = len(prep["permnos"])
    if rythme == "f03":
        return [{"part": 1.0, "calendrier": mensuel, "regle": RY.regle_f03}], None
    if rythme == "quotidien":
        F = fenetres_quotidiennes(tp, s0, s1, nJ)
        obj = Publications(r, g, lambda e: F[e - s0])
        return [{"part": 1.0, "calendrier": RY.Calendrier(range(s0, s1 + 1), leger), "regle": obj.regle}], obj
    if rythme == "mimois":
        ds = decisions_mimois(dates, s0, s1, mensuel)
        Fd = fenetres_decisions(tp, ds, s1, nJ)
        obj = Publications(r, g, lambda e: Fd[e])
        return [{"part": 1.0, "calendrier": RY.Calendrier(ds, leger), "regle": obj.regle}], obj
    raise ValueError(ligne)


def simuler_ligne(periode: str, ligne: str, prep: dict | None = None, tp: pd.DataFrame | None = None,
                  fin: str | None = None) -> tuple[dict, object]:
    prep = prep or preparer_periode(periode)
    tp = table_prevue_periode(prep) if tp is None else tp
    poches, obj = poches_ligne(ligne, periode, prep, tp)
    lignes = []
    res = MR.simuler(prep, poches, O.params_f03(), C.ParamsCouts(), nom=ligne, fin=fin or PERIODES[periode][1],
                     lignes=lignes)
    res["dates"], res["lignes"] = prep["dates"], lignes
    return res, obj


# --- 5. Mesures ---------------------------------------------------------------------------------------------------------

def jour0_realise(pub: pd.DataFrame, dates: pd.DatetimeIndex, j_de: dict) -> pd.DataFrame:
    """Jour 0 réalisé (première séance à la date publique ou après), pour mesurer après coup seulement."""
    p = pub[pub["permno"].isin(list(j_de))]
    return pd.DataFrame({"j": p["permno"].map(j_de).to_numpy(np.int64),
                         "i0": np.searchsorted(dates.values, p["filing_date"].to_numpy("datetime64[ns]"), "left")})


def matrice_realisee(z: pd.DataFrame, s0: int, s1: int, nJ: int, avant: int = K_AVANT, apres: int = 1) -> np.ndarray:
    """M[t - s0, j] vrai si la séance t est dans [jour 0 réalisé - avant, + apres] d'une publication du titre."""
    M = np.zeros((s1 - s0 + 1, nJ), dtype=bool)
    for o in range(-avant, apres + 1):
        t = z["i0"].to_numpy() + o
        ok = (t >= s0) & (t <= s1)
        M[t[ok] - s0, z["j"].to_numpy()[ok]] = True
    return M


def par_jambe(res: dict, s0: int, prevue: np.ndarray, realisee: np.ndarray) -> dict:
    """Rendement avant frais de chaque jambe (w x (r - rf), % de la VL par an) et exposition, en et hors fenêtre.

    `prevue[t - s0]` : fenêtre prévue du livre qui gagne la séance t (titre en fenêtre à l'exécution t - 1) ;
    `realisee[t - s0]` : séance t dans [jour 0 réalisé - 5, + 1].
    """
    rf = res["jour"]["rf"].to_numpy()
    acc = {}
    n = 0
    for (t, idx, w, r), rft in zip(res["lignes"], rf):
        n += 1
        if not len(idx):
            continue
        x = w * (r - rft)
        pv = prevue[t - s0, idx] if 0 <= t - s0 < len(prevue) else np.zeros(len(idx), dtype=bool)
        rv = realisee[t - s0, idx]
        for jambe, sg in (("long", w > 0), ("short", w < 0)):
            for nom, msk in (("tout", sg), ("prevue", sg & pv), ("realisee", sg & rv)):
                a = acc.setdefault(f"{jambe}_{nom}", [0.0, 0.0])
                a[0] += float(x[msk].sum())
                a[1] += float(np.abs(w[msk]).sum())
        for jambe, sg in (("long", w > 0), ("short", w < 0)):
            a = acc.setdefault(f"{jambe}_realisee_et_prevue", [0.0, 0.0])
            a[1] += float(np.abs(w[sg & pv & rv]).sum())
    ans = n / 252
    out = {}
    for c, (ret, ex) in acc.items():
        if c.endswith("_realisee_et_prevue"):
            continue
        out[f"{c}_avant_frais_%/an"] = 100 * ret / ans
        out[f"{c}_expo_%VL"] = 100 * ex / n
    for jambe in ("long", "short"):
        tot = acc.get(f"{jambe}_realisee", [0, 0])[1]
        out[f"{jambe}_realisee_couverte_par_prevue"] = acc.get(f"{jambe}_realisee_et_prevue", [0, 0])[1] / tot if tot else np.nan
    return out


def mesurer(res: dict, obj, s0: int, prevue: np.ndarray, realisee: np.ndarray) -> dict:
    out = LC.mesurer(res, LC.seances_initiales("x", res, None))
    out.update(par_jambe(res, s0, prevue, realisee))
    if isinstance(obj, Publications) and obj.journal:
        jr = pd.DataFrame(obj.journal, columns=["seance", "longs_fen", "shorts_fen", "expo"])
        out.update({"executions": len(jr), "longs_en_fenetre_moyenne": float(jr["longs_fen"].mean()),
                    "shorts_en_fenetre_moyenne": float(jr["shorts_fen"].mean()),
                    "expo_max_livre": float(jr["expo"].max())})
    return out


def prevue_du_livre(F: np.ndarray) -> np.ndarray:
    """Fenêtre prévue lue par séance gagnée : la séance t est gagnée par le livre exécuté en t - 1."""
    out = np.zeros_like(F)
    out[1:] = F[:-1]
    return out


def chemin_series(periode: str, ligne: str):
    return CACHE / "series" / f"{periode}_{ligne}.pkl"


def executer_ligne(periode: str, ligne: str) -> dict:
    """Une ligne d'une période dans un processus à part : simulation, mesures, séries gardées."""
    t0 = time.time()
    out = {"periode": periode, "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    try:
        prep = preparer_periode(periode)
        tp = table_prevue_periode(prep)
        s0, s1 = RY.bornes(prep["dates"], periode)
        nJ = len(prep["permnos"])
        Fq = fenetres_quotidiennes(tp, s0, s1, nJ)
        j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
        Mr = matrice_realisee(jour0_realise(publications_cache(), prep["dates"], j_de), s0, s1, nJ)
        res, obj = simuler_ligne(periode, ligne, prep, tp)
        out.update(mesurer(res, obj, s0, prevue_du_livre(Fq), Mr), note="")
        ecrire_pickle({"jour": res["jour"], "rebal": res["rebal"], "formations": res["formations"],
                       "initiales": LC.seances_initiales("x", res, None),
                       "annuel": O.annuel(res).assign(ligne=ligne, periode=periode)}, chemin_series(periode, ligne))
    except K.Violation as e:
        out["note"] = f"refusé par les contrôles : {e}"
    out["secondes"] = round(time.time() - t0, 1)
    return out


def lancer(travaux: list[tuple[str, str]], ouvriers: int = 5) -> dict:
    """Travaux [(période, ligne)] en parallèle ; une ligne finie est ajoutée à sorties/calendrier/<période>.csv."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pers = sorted({p for p, _ in travaux})
    tables = {p: (pd.read_csv(SORTIE / f"{p}.csv") if (SORTIE / f"{p}.csv").exists()
                  else pd.DataFrame(columns=["periode", "ligne"])) for p in pers}
    a_faire = [(p, n) for p, n in travaux if not (tables[p]["ligne"] == n).any()]
    publications_cache()
    for p in sorted({p for p, _ in a_faire}):
        if p == "v1718":
            predictions(p)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "2"
    if a_faire:
        with ProcessPoolExecutor(max_workers=min(ouvriers, len(a_faire)), mp_context=get_context("spawn")) as ex:
            futurs = {ex.submit(executer_ligne, p, n): (p, n) for p, n in a_faire}
            for fu in as_completed(futurs):
                r = fu.result()
                p = r["periode"]
                tables[p] = pd.concat([tables[p], pd.DataFrame([r])], ignore_index=True)
                O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
                trace(f"{p} {r['ligne']} : rotation {r.get('rotation_9.3_%/an', np.nan):.0f} %, {r['note']} "
                      f"({r['secondes']} s)")
    return tables


# --- 6. Faits d'avant la règle, sans aucun rendement de variante ---------------------------------------------------------

def couverture(pub: pd.DataFrame) -> dict:
    """Couverture du calendrier EDGAR : par année dans le vendable, survivance des grandes sorties, comparée au corpus."""
    panel = D.panel()[["permno", "eom", "me"]]
    lm = ED.lien()
    sorties, annuel = E8.survivance(pub.rename(columns={"filing_date": "D"}), panel, lm)
    ecrire_parquet(sorties, CACHE / "survivance_sorties.parquet")
    O.ecrire_atomique(sorties, SORTIE / "survivance_grandes_sorties.csv")
    O.ecrire_atomique(annuel, SORTIE / "survivance_couverture.csv")
    # part du vendable (me >= 500 M$ au mois t) qui a au moins une publication datée dans le trimestre civil du mois t
    p = panel[panel["me"] >= C.MANDAT.plancher_short_me].copy()
    p["q"] = p["eom"].dt.to_period("Q")
    pq_ = pub.assign(q=pub["filing_date"].dt.to_period("Q"))[["permno", "q"]].drop_duplicates().assign(a=True)
    p = p.merge(pq_, on=["permno", "q"], how="left")
    p["a"] = p["a"].fillna(False).astype(bool)
    cour = p.groupby(p["eom"].dt.year)["a"].mean().rename("part_vendable_avec_202_dans_le_trimestre").reset_index()
    cour["corpus_fourni"] = np.nan
    try:
        cf = pd.read_csv(C.SORTIES / "evenements" / "couverture_annees.csv")
        col = [c for c in cf.columns if "vendable" in c.lower()]
        if col:
            cour["corpus_fourni"] = cour["eom"].map(cf.set_index(cf.columns[0])[col[0]])
    except FileNotFoundError:
        pass
    cour = cour.rename(columns={"eom": "annee"})
    O.ecrire_atomique(cour, SORTIE / "couverture_annees.csv")
    return {"publications": int(len(pub)), "titres": int(pub["permno"].nunique()),
            "premiere": str(pub["filing_date"].min().date()), "derniere": str(pub["filing_date"].max().date()),
            "grandes_sorties": sorties.to_dict(orient="records"),
            "couverture_vendable": cour.to_dict(orient="records")}


def precision_prevue(pub: pd.DataFrame) -> pd.DataFrame:
    """Par année : part des publications qui ont une date prévue, et écart en séances entre jour 0 prévu et réalisé."""
    dates = D.matrice_quotidienne()[0]
    j_de = {int(p): i for i, p in enumerate(pub["permno"].unique())}
    tp = table_prevue(pub, dates, j_de)
    z = pub.assign(j=pub["permno"].map(j_de), i0=np.searchsorted(dates.values,
                                                                  pub["filing_date"].to_numpy("datetime64[ns]"), "left"))
    # pour chaque publication réalisée, la date prévue la plus proche du même titre parmi celles connues 30 jours avant
    out = []
    for j, g in z.groupby("j"):
        t = tp[tp["j"] == j]
        if t.empty:
            continue
        for _, x in g.iterrows():
            c = t[(t["prevue"] >= x["filing_date"] - pd.Timedelta(days=45)) &
                  (t["prevue"] <= x["filing_date"] + pd.Timedelta(days=45))]
            ecart = np.nan if c.empty else int((x["i0"] - c["P"]).abs().min() * np.sign(
                (x["i0"] - c["P"]).iloc[(x["i0"] - c["P"]).abs().argmin()]))
            out.append({"annee": x["filing_date"].year, "ecart_seances": ecart})
    e = pd.DataFrame(out)
    e["a_une_prevue"] = e["ecart_seances"].notna()
    a = e[e["a_une_prevue"]]
    r = e.groupby("annee").agg(publications=("a_une_prevue", "size"), part_prevue=("a_une_prevue", "mean")).join(
        a.groupby("annee")["ecart_seances"].agg(
            mediane_abs=lambda s: float(s.abs().median()), a_1_seance=lambda s: float((s.abs() <= 1).mean()),
            a_3_seances=lambda s: float((s.abs() <= 3).mean()), a_7_seances=lambda s: float((s.abs() <= 7).mean()),
            en_avance=lambda s: float((s < 0).mean())))
    return r.reset_index()


def etape_calendrier() -> dict:
    """Publications 2.02 d'EDGAR, couverture et précision des dates prévues (aucun rendement)."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    pub = publications_cache(force=True)
    cv = couverture(pub)
    pr = precision_prevue(pub)
    O.ecrire_atomique(pr, SORTIE / "precision_dates_prevues.csv")
    cv["precision"] = pr.to_dict(orient="records")
    cv["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "calendrier.json", cv)
    trace(f"{cv['publications']:,} publications 2.02 de {cv['titres']:,} titres")
    return cv


def mesures_f03(periode: str) -> dict:
    """Sur le livre de F03 (déjà publié) : exposition en fenêtre prévue, entrées par an, rotation estimée par taille.

    Aucune variante n'est simulée : l'estimation prend le livre quotidien de F03 et compte, pour une taille s, les
    échanges des lignes qui entrent et sortent de fenêtre (s |w| chacune) et la compensation (variation de la somme
    s |w| des lignes en fenêtre, jambe par jambe).
    """
    prep = preparer_periode(periode)
    tp = table_prevue_periode(prep)
    s0, s1 = RY.bornes(prep["dates"], periode)
    nJ = len(prep["permnos"])
    F = fenetres_quotidiennes(tp, s0, s1, nJ)
    res, _ = simuler_ligne(periode, REFERENCE, prep, tp)
    ans = len(res["jour"]) / 252
    W = np.zeros(nJ)
    acc = {"long": {"entrees": 0, "fenetre": 0.0, "expo": 0.0, "bord": 0.0, "agg": [], "avec_date": 0.0},
           "short": {"entrees": 0, "fenetre": 0.0, "expo": 0.0, "bord": 0.0, "agg": [], "avec_date": 0.0}}
    a_date = np.zeros(nJ, dtype=bool)
    a_date[tp["j"].to_numpy()] = True
    prec = np.zeros(nJ, dtype=bool)
    for t, idx, w, _ in res["lignes"]:
        e = t - 1                                   # le livre qui gagne t a été exécuté en t - 1
        if e < s0:
            continue
        W[:] = 0.0
        W[idx] = w
        f = F[e - s0]
        for jambe, sg in (("long", W > 0), ("short", W < 0)):
            a = acc[jambe]
            a["expo"] += np.abs(W[sg]).sum()
            a["fenetre"] += np.abs(W[sg & f]).sum()
            a["avec_date"] += np.abs(W[sg & a_date]).sum()
            flip = sg & (f != prec)
            a["bord"] += np.abs(W[flip]).sum()
            a["entrees"] += int((sg & f & ~prec).sum())
            a["agg"].append(np.abs(W[sg & f]).sum())
        prec = f.copy()
    out = {"periode": periode, "annees": ans}
    for jambe, a in acc.items():
        agg = np.array(a["agg"])
        tv = np.abs(np.diff(agg)).sum()
        out[f"{jambe}_part_expo_en_fenetre"] = a["fenetre"] / a["expo"]
        out[f"{jambe}_part_expo_avec_date_prevue"] = a["avec_date"] / a["expo"]
        out[f"{jambe}_entrees_par_an"] = a["entrees"] / ans
        for s in (1.0, 0.5, 1 / 3, 0.25):
            out[f"{jambe}_rotation_ajoutee_s{s:.2f}_%/an"] = 100 * 0.5 * s * (a["bord"] + tv) / ans
    out["rotation_F03_%/an"] = LC.mesurer(res, LC.seances_initiales("x", res, None))["rotation_9.3_%/an"]
    return out


def etape_mesures() -> pd.DataFrame:
    t = pd.DataFrame([mesures_f03(p) for p in VALIDATION])
    O.ecrire_atomique(t, SORTIE / "mesures_avant_regle.csv")
    return t


# --- 7. Contrôles avant la validation -------------------------------------------------------------------------------------

def controle_moteur(periode: str) -> dict:
    """Moteur = backtest.simuler sur F03 ; IR net de F03 contre 14:43 ; ajustement de taille nulle = F03."""
    prep = preparer_periode(periode)
    tp = table_prevue_periode(prep)
    pp, pc = O.params_f03(), C.ParamsCouts()
    fin = PERIODES[periode][1]
    ref = B.simuler(prep, pp, pc, fin=fin)
    res, _ = simuler_ligne(periode, REFERENCE, prep, tp)
    ecart = float(np.max(np.abs(res["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    ir = RY.mesurer(res)["IR_net"]
    ir_1443 = float(pd.read_csv(C.SORTIES / "validation_2017_2018" / f"{periode}.csv").set_index("ligne")
                    .loc[REFERENCE, "IR_net"])
    s0, s1 = RY.bornes(prep["dates"], periode)
    F = fenetres_quotidiennes(tp, s0, s1, len(prep["permnos"]))
    obj = Publications(0.0, 0.0, lambda e: F[e - s0])
    mensuel = LC.formations_periode(prep)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    r0 = MR.simuler(prep, [{"part": 1.0, "calendrier": RY.Calendrier(range(s0, s1 + 1), leger), "regle": obj.regle}],
                    pp, pc, fin=fin)
    ecart0 = float(np.max(np.abs(r0["jour"]["nav"].to_numpy() / ref["jour"]["nav"].to_numpy() - 1)))
    return {"periode": periode, "ecart_relatif_VL_max": ecart, "IR_net": ir, "IR_net_1443": ir_1443,
            "taille_nulle_ecart_relatif_VL_max": ecart0,
            "ok": bool(ecart <= 1e-9 and abs(ir - ir_1443) <= 0.005 and ecart0 <= 1e-9)}


def controle_point_dans_le_temps(prep: dict, pub: pd.DataFrame, dates_coupe: list[str]) -> dict:
    """Vraies données : fenêtres des exécutions jusqu'à t + 1 inchangées sans les publications datées à partir de t.

    Aussi : toute date prévue en fenêtre à l'exécution e a sa source connue en e - 1 (date < date(e - 1)), et aucune
    publication connue en e - 1 ne l'a déjà annulée.
    """
    dates = prep["dates"]
    j_de = {int(p): i for i, p in enumerate(prep["permnos"])}
    nJ = len(prep["permnos"])
    tp = table_prevue(pub, dates, j_de)
    out = []
    for d in dates_coupe:
        t = int(np.searchsorted(dates, pd.Timestamp(d)))
        s0, s1 = t - 150, min(t + 60, len(dates) - 1)
        F = fenetres_quotidiennes(tp, s0, s1, nJ)
        tp2 = table_prevue(pub[pub["filing_date"] < dates[t]], dates, j_de)
        F2 = fenetres_quotidiennes(tp2, s0, s1, nJ)
        assert np.array_equal(F[:t + 2 - s0], F2[:t + 2 - s0]), d
        # publications futures déplacées : rien ne change jusqu'à t + 1
        pub3 = pub.copy()
        fut = pub3["filing_date"] >= dates[t]
        pub3.loc[fut, "filing_date"] = pub3.loc[fut, "filing_date"] + pd.Timedelta(days=9)
        F3 = fenetres_quotidiennes(table_prevue(pub3, dates, j_de), s0, s1, nJ)
        assert np.array_equal(F[:t + 2 - s0], F3[:t + 2 - s0]), d
        ds = decisions_mimois(dates, s0, s1, {f: None for f in prep["formations"] if s0 <= f <= s1} or {s0: None})
        Fd = fenetres_decisions(tp, ds, s1, nJ)
        Fd2 = fenetres_decisions(tp2, ds, s1, nJ)
        assert all(np.array_equal(Fd[e], Fd2[e]) for e in ds if e <= t + 1), d
        out.append({"coupe": d, "executions_comparees": int(t + 2 - s0),
                    "lignes_en_fenetre_jusqu_a_t_plus_1": int(F[:t + 2 - s0].sum()),
                    "differences_apres": int((F[t + 2 - s0:] != F2[t + 2 - s0:]).sum())})
    # sources connues avant la décision, dates prévues non annulées
    lo = np.maximum(tp["P"].to_numpy() - K_AVANT - 1, tp["connue_src"].to_numpy() + 1)
    assert (lo - 1 >= tp["connue_src"].to_numpy()).all()
    return {"coupes": out, "ok": True}


def controles() -> dict:
    SORTIE.mkdir(parents=True, exist_ok=True)
    res = {}
    for p in VALIDATION:
        res[f"moteur_{p}"] = controle_moteur(p)
        trace(f"moteur {p} : {res[f'moteur_{p}']}")
    prep = preparer_periode("v1718")
    res["point_dans_le_temps"] = controle_point_dans_le_temps(prep, publications_cache(), ["2017-04-20", "2018-07-16"])
    trace(f"point dans le temps : {res['point_dans_le_temps']}")
    res["ecrit_le"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(SORTIE / "controles.json", res)
    echecs = [k for k, x in res.items() if isinstance(x, dict) and x.get("ok") is False]
    if echecs:
        raise SystemExit(f"contrôles échoués : {echecs}")
    return res


# --- 8. Regroupement, différence mensuelle, choix -------------------------------------------------------------------------

def regrouper(ligne: str, notes: dict) -> tuple[dict, dict | None]:
    out = {"periode": "2017-2020", "ligne": ligne, "statut": "référence" if ligne == REFERENCE else "candidat"}
    refus = [n for n in notes.values() if isinstance(n, str) and n]
    if refus:
        out["note"] = " ; ".join(refus)
        return out, None
    a, b = (lire_pickle(chemin_series(p, ligne)) for p in VALIDATION)
    if a["jour"].index.max() >= b["jour"].index.min():
        raise ValueError("les deux périodes se chevauchent")
    res = {"jour": pd.concat([a["jour"], b["jour"]]), "rebal": pd.concat([a["rebal"], b["rebal"]], ignore_index=True),
           "formations": list(a["formations"]) + list(b["formations"])}
    out.update(LC.mesurer(res, list(a["initiales"]) + list(b["initiales"])), note="")
    # mesures par jambe : moyennes des deux périodes pondérées par leur durée
    ta = {p: pd.read_csv(SORTIE / f"{p}.csv").set_index("ligne").loc[ligne] for p in VALIDATION}
    na = {p: len(lire_pickle(chemin_series(p, ligne))["jour"]) for p in VALIDATION}
    for c in [c for c in ta["v1718"].index if c.startswith(("long_", "short_"))]:
        out[c] = sum(float(ta[p][c]) * na[p] for p in VALIDATION) / sum(na.values())
    return out, res


def choisir(reg: pd.DataFrame) -> dict:
    """Règle : aucun refus, bêtas dans ±0,10, rotation < 400 %, marge de 0,10, t >= 1,5 ; meilleur IR net."""
    t = reg.set_index("ligne")
    ref = float(t.loc[REFERENCE, "IR_net"])
    choix = {"ligne": REFERENCE, "IR_net_reference": ref, "candidats": {}}
    meilleur = None
    for c in CANDIDATS:
        if c not in t.index:
            continue
        r = t.loc[c]
        refuse = isinstance(r.get("note"), str) and bool(r.get("note"))
        dc = {k: float(r.get(k, np.nan)) for k in ("IR_net", "beta_quotidien", "beta_mensuel", "rotation_9.3_%/an",
                                                     "t_diff", "diff_mensuelle_%", "supplement_frais_%/an",
                                                     "supplement_avant_frais_%/an")}
        dc["refuse"] = refuse
        dc["betas"] = bool(abs(dc["beta_quotidien"]) <= BORNE_BETA and abs(dc["beta_mensuel"]) <= BORNE_BETA)
        dc["rotation"] = bool(dc["rotation_9.3_%/an"] < ROTATION_MAX)
        dc["marge"] = bool(dc["IR_net"] >= ref + MARGE_IR)
        dc["t_suffisant"] = bool(dc["t_diff"] >= T_MIN)
        dc["eligible"] = (not refuse) and dc["betas"] and dc["rotation"] and dc["marge"] and dc["t_suffisant"]
        choix["candidats"][c] = dc
        if dc["eligible"] and (meilleur is None or dc["IR_net"] > choix["candidats"][meilleur]["IR_net"]):
            meilleur = c
    choix["meilleur_eligible"] = meilleur
    if meilleur is not None:
        choix["ligne"] = meilleur
    return choix


def valider() -> dict:
    """2017-2018 et 2019-2020 simulés, regroupés, différence mensuelle, choix sur 2017-2020 (choix.json)."""
    ctl = json.loads((SORTIE / "controles.json").read_text(encoding="utf-8"))
    assert all(ctl[k]["ok"] for k in ("moteur_v1718", "moteur_v1920", "point_dans_le_temps"))
    if (SORTIE / "test_horodatage.json").exists():
        raise SystemExit("le test a déjà été lu : le choix ne se refait pas")
    lancer([(p, n) for p in VALIDATION for n in LIGNES])
    tables = {p: pd.read_csv(SORTIE / f"{p}.csv") for p in VALIDATION}
    notes = {n: {p: tables[p].set_index("ligne").loc[n].get("note", "") for p in VALIDATION} for n in LIGNES}
    notes = {n: {p: ("" if pd.isna(x) else x) for p, x in d.items()} for n, d in notes.items()}
    lignes, jours = [], {}
    for n in LIGNES:
        d, res = regrouper(n, notes[n])
        lignes.append(d)
        jours[n] = None if res is None else res["jour"]
    reg = RY.ajouter_t(pd.DataFrame(lignes), jours)
    for p in VALIDATION:
        jp = {n: lire_pickle(chemin_series(p, n))["jour"] if chemin_series(p, n).exists() else None for n in LIGNES}
        tables[p] = RY.ajouter_t(tables[p], jp)
        O.ecrire_atomique(tables[p], SORTIE / f"{p}.csv")
    O.ecrire_atomique(reg, SORTIE / "regroupe.csv")
    an = [lire_pickle(chemin_series(p, n))["annuel"] for p in VALIDATION for n in LIGNES if chemin_series(p, n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "annuel_2017_2020.csv")
    choix = choisir(reg)
    choix.update(regle=REGLE, periode_de_choix="2017-01 à 2020-12 regroupés (2017-2018 et 2019-2020 simulés à part, "
                                               "séries jointes)",
                 ecrit_le=datetime.now().isoformat(timespec="seconds"),
                 empreinte_regroupe=O.empreinte(SORTIE / "regroupe.csv"),
                 test_2021_2026="ni décision ni simulation avant le commit de ce fichier",
                 config_py="inchangé ; si une ligne est désignée, seul ce fichier la nomme")
    ecrire_json(SORTIE / "choix.json", choix)
    trace(f"choix : {choix['ligne']} (meilleur éligible : {choix['meilleur_eligible']})")
    return choix


def verifier_choix() -> dict:
    """Le choix recalculé sur regroupe.csv redonne choix.json, écrit avant la lecture du test."""
    ch = json.loads((SORTIE / "choix.json").read_text(encoding="utf-8"))
    ref = choisir(pd.read_csv(SORTIE / "regroupe.csv"))
    assert ref["ligne"] == ch["ligne"] and ref["meilleur_eligible"] == ch["meilleur_eligible"], (ref, ch)
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        debut = json.loads(f_h.read_text(encoding="utf-8"))["debut_lecture"]
        assert ch["ecrit_le"] < debut, (ch["ecrit_le"], debut)
    return ch


def choix_committe() -> dict:
    f = SORTIE / "choix.json"
    if not f.exists():
        raise SystemExit("pas de choix.json : le test est refusé")
    r = subprocess.run(["git", "status", "--porcelain", "--", str(f)], cwd=C.KIT, capture_output=True, text=True)
    suivi = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], cwd=C.KIT, capture_output=True, text=True)
    if r.stdout.strip() or suivi.returncode != 0:
        raise SystemExit("choix.json n'est pas committé : le test est refusé")
    return json.loads(f.read_text(encoding="utf-8"))


def test() -> pd.DataFrame:
    """Une seule lecture du test pour toutes les lignes : simulations, t, année par année."""
    choix_committe()
    f_h = SORTIE / "test_horodatage.json"
    if f_h.exists():
        h = json.loads(f_h.read_text(encoding="utf-8"))
    else:
        h = {"debut_lecture": datetime.now().isoformat(timespec="seconds")}
        ecrire_json(f_h, h)
    lancer([("test", n) for n in LIGNES])
    jours = {n: lire_pickle(chemin_series("test", n))["jour"] if chemin_series("test", n).exists() else None
             for n in LIGNES}
    t = RY.ajouter_t(pd.read_csv(SORTIE / "test.csv"), jours)
    O.ecrire_atomique(t, SORTIE / "test.csv")
    an = [lire_pickle(chemin_series("test", n))["annuel"] for n in LIGNES if chemin_series("test", n).exists()]
    O.ecrire_atomique(pd.concat(an, ignore_index=True), SORTIE / "test_annuel.csv")
    h["fin_lecture"] = datetime.now().isoformat(timespec="seconds")
    ecrire_json(f_h, h)
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("etape", choices=["calendrier", "mesures", "controles", "valider", "test"])
    e = a.parse_args().etape
    {"calendrier": etape_calendrier, "mesures": etape_mesures, "controles": controles, "valider": valider,
     "test": test}[e]()
