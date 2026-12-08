"""Calendrier des publications (piste 17, règle du 24/10) : point dans le temps sur données synthétiques.

(a) Fenêtres : celles des exécutions jusqu'à t + 1 ne changent pas quand on retire ou qu'on déplace les publications
    datées à partir de t ; la date réalisée d'une publication future n'entre jamais dans une décision.
(b) Bornes de la fenêtre : à l'heure, en avance, en retard, sans publication.
(c) Multiplicateurs : sommes |w| x bêta de chaque jambe gardées, plafonds, shorts gelés sous le plancher.
(d) Dans le moteur : des rendements changés après t laissent identiques les cibles de F03 et les multiplicateurs
    jusqu'à t, et les lignes en fenêtre jusqu'à t + 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kit import calendrier_publications as CP
from kit import config as C
from kit import lot_construction as LC
from kit import moteur_rythmes as MR
from kit import rythmes as RY

NJ = 240
PP = C.ParamsPortefeuille(neutralite="dollar")


def _dates():
    return pd.bdate_range("2016-01-04", "2018-12-31")


def _publications(dates, n=NJ, graine=1):
    """Quatre publications par an et par titre, autour de 30 jours après chaque fin de trimestre, avec du bruit."""
    rng = np.random.default_rng(graine)
    lignes = []
    for j in range(n):
        decal = int(rng.integers(20, 45))
        for q in pd.date_range("2015-12-31", "2018-12-31", freq="QE"):
            d = q + pd.Timedelta(days=decal + int(rng.integers(-4, 5)))
            lignes.append((j + 10000, d))
    return pd.DataFrame(lignes, columns=["permno", "filing_date"]).sort_values(["permno", "filing_date"])


def _j_de(n=NJ):
    return {j + 10000: j for j in range(n)}


# --- (a) fenêtres sans le futur ----------------------------------------------------------------------------------------

def test_fenetres_inchangees_sans_les_publications_futures():
    dates = _dates()
    pub = _publications(dates)
    tp = CP.table_prevue(pub, dates, _j_de())
    s0, s1 = 300, len(dates) - 1
    F = CP.fenetres_quotidiennes(tp, s0, s1, NJ)
    assert F.any()
    for t in (420, 500, 610):
        F2 = CP.fenetres_quotidiennes(CP.table_prevue(pub[pub["filing_date"] < dates[t]], dates, _j_de()), s0, s1, NJ)
        assert np.array_equal(F[:t + 2 - s0], F2[:t + 2 - s0])
        pub3 = pub.copy()
        fut = pub3["filing_date"] >= dates[t]
        pub3.loc[fut, "filing_date"] += pd.Timedelta(days=11)
        F3 = CP.fenetres_quotidiennes(CP.table_prevue(pub3, dates, _j_de()), s0, s1, NJ)
        assert np.array_equal(F[:t + 2 - s0], F3[:t + 2 - s0])
        assert not np.array_equal(F, F3)          # le futur compte bien plus tard : le test mord
        ds = sorted(set(RY.calendrier(dates, s0, s1, "mimois")) | set(RY.calendrier(dates, s0, s1, "mensuel")))
        a, b = CP.fenetres_decisions(tp, ds, s1, NJ), CP.fenetres_decisions(
            CP.table_prevue(pub[pub["filing_date"] < dates[t]], dates, _j_de()), ds, s1, NJ)
        assert all(np.array_equal(a[e], b[e]) for e in ds if e <= t + 1)


# --- (b) bornes -----------------------------------------------------------------------------------------------------------

def _une_publication(decalage_jours):
    """Un titre : une publication il y a un an, puis la suivante décalée de `decalage_jours` par rapport à la prévue."""
    dates = pd.bdate_range("2017-01-02", "2018-12-31")
    d0 = pd.Timestamp("2017-04-26")                         # un mercredi
    prevue = d0 + pd.Timedelta(days=CP.DECALAGE_JOURS)
    lignes = [(10000, d0)]
    if decalage_jours is not None:
        lignes.append((10000, prevue + pd.Timedelta(days=decalage_jours)))
    pub = pd.DataFrame(lignes, columns=["permno", "filing_date"])
    tp = CP.table_prevue(pub, dates, {10000: 0})
    P = int(np.searchsorted(dates.values, prevue.to_datetime64()))
    F = CP.fenetres_quotidiennes(tp, 0, len(dates) - 1, 1)[:, 0]
    return P, np.flatnonzero(F)


def test_bornes_de_la_fenetre():
    P, e = _une_publication(0)                          # à l'heure : connue à la clôture de P + 1
    assert e.min() == P - CP.K_AVANT - 1 and e.max() == P + 1
    P, e = _une_publication(-5)                         # une semaine en avance (jour 0 réel en P - 3 séances)
    assert e.min() == P - CP.K_AVANT - 1 and e.max() == P - 2
    P, e = _une_publication(None)                       # pas encore publiée : au plus jusqu'à P + 5
    assert e.min() == P - CP.K_AVANT - 1 and e.max() == P + CP.PROLONGATION
    P, e = _une_publication(14)                         # deux semaines de retard : la fenêtre s'arrête en P + 5
    assert e.max() == P + CP.PROLONGATION


# --- (c) multiplicateurs ----------------------------------------------------------------------------------------------------

def test_multiplicateurs_gardent_le_beta_de_chaque_jambe():
    rng = np.random.default_rng(4)
    base = np.r_[rng.uniform(0.003, 0.009, 100), -rng.uniform(0.003, 0.009, 100), np.zeros(40)]
    beta = rng.uniform(0.6, 1.6, NJ)
    fen = rng.random(NJ) < 0.15
    plafond = np.full(NJ, 0.05)
    plafond[5] = base[5] * 1.1                         # un long en fenêtre près de son plafond
    gel = np.zeros(NJ, dtype=bool)
    gel[150] = True
    prec = np.ones(NJ)
    prec[150] = 0.8
    for r, g in ((0.25, 0.0), (0.0, 0.25), (0.125, 0.125), (0.5, 0.5)):
        fen[5] = True
        m = CP.multiplicateurs(base, fen, beta, plafond, gel, prec, r, g)
        L, S = base > 0, base < 0
        if r > 0:
            assert np.isclose((np.abs(base[S]) * m[S] * beta[S]).sum(), (np.abs(base[S]) * beta[S]).sum())
            assert np.allclose(m[S & fen & ~gel], 1 - r) and m[150] == 0.8
            assert (m[S & ~fen & ~gel] >= 1).all()
        else:
            assert np.allclose(m[S], 1.0)
        if g > 0:
            assert np.isclose((base[L] * m[L] * beta[L]).sum(), (base[L] * beta[L]).sum())
            assert m[5] <= 1.1 + 1e-12 and np.allclose(m[L & fen & (np.arange(NJ) != 5)], 1 + g)
            assert (m[L & ~fen] <= 1).all()
        else:
            assert np.allclose(m[L], 1.0)
        assert np.all(np.abs(base * m) <= np.maximum(plafond, np.abs(base)) + 1e-12)


# --- (d) dans le moteur ----------------------------------------------------------------------------------------------------

def _prep(R: np.ndarray, dates: pd.DatetimeIndex, graine: int = 3) -> dict:
    """Préparation synthétique : formations aux premières séances de mois, contextes lus jusqu'à f inclus."""
    rng = np.random.default_rng(graine)
    me0 = rng.uniform(1e5, 1e6, NJ)
    per = dates.to_period("M")
    premieres = [0] + [int(i) for i in np.flatnonzero(per[1:] != per[:-1]) + 1]
    beta = rng.uniform(0.7, 1.4, NJ)
    formations = {}
    for f in premieres:
        me = me0 * np.prod(1.0 + np.nan_to_num(R[:f + 1].astype(np.float64)), axis=0)
        formations[f] = {"signal": me.copy(), "me_eom": me / (1.0 + np.nan_to_num(R[f])), "me_formation": me,
                         "adv": np.full(NJ, 1e9), "vol": np.full(NJ, 0.02), "groupe": np.zeros(NJ, dtype=np.int8),
                         "beta_ex_ante": beta, "styles": np.zeros((NJ, 4)), "cote": ~np.isnan(R[f]),
                         "secteur": np.full(NJ, 45, dtype=np.int16)}
    bm = pd.DataFrame({"rf": 0.0001, "bench": 0.0002, "spx": rng.normal(0, 0.01, len(dates))}, index=dates)
    return {"dates": dates, "R": R, "derniere": np.full(NJ, len(dates) - 1), "bm": bm, "debut": str(dates[0].date()),
            "sortie": np.full(NJ, np.nan), "formations": formations, "permnos": np.arange(10000, 10000 + NJ)}


def _cibler(ctx, w, nav, pp):
    """F03 factice : 120 longs et 120 shorts à poids égaux, rangés sur une donnée lue en f."""
    o = np.argsort(ctx["me_formation"])
    c = np.zeros(NJ)
    c[o[NJ // 2:]] = 0.95 / (NJ // 2)
    c[o[:NJ // 2]] = -0.95 / (NJ // 2)
    return c, {}


def test_point_dans_le_temps_dans_le_moteur():
    dates = pd.bdate_range("2018-01-02", "2018-09-28")
    rng = np.random.default_rng(5)
    R = rng.normal(0.0003, 0.02, size=(len(dates), NJ)).astype(np.float32)
    pub = _publications(pd.bdate_range("2016-01-04", "2018-12-31"))
    t = int(np.flatnonzero(dates.to_period("M") == pd.Period("2018-05", "M"))[10])
    sorties = []
    for RR in (R, LC.perturber_R(R, t, 9)):
        prep = _prep(RR, dates)
        mensuel = LC.formations_periode(prep)
        s0, s1 = 0, len(dates) - 1
        tp = CP.table_prevue(pub, dates, _j_de())
        F = CP.fenetres_quotidiennes(tp, s0, s1, NJ)
        multis = {}
        obj = CP.Publications(0.25, 0.25, lambda e: F[e - s0], cibler=_cibler)
        regle = obj.regle

        def suivre(ctx, w, nav, pp, _r=regle, _o=obj, _m=multis):
            out = _r(ctx, w, nav, pp)
            _m[ctx["seance"]] = _o.mult.copy()
            return out

        leger = lambda f, p=prep, m=mensuel: m[f] if f in m else LC.contexte_leger(p, m, f)
        MR.simuler(prep, [{"part": 1.0, "calendrier": RY.Calendrier(range(s0, s1 + 1), leger), "regle": suivre}], PP,
                   C.ParamsCouts(), fin=str(dates[-1].date()))
        sorties.append((obj, multis, F))
    (oa, ma, Fa), (ob, mb, Fb) = sorties
    assert np.array_equal(Fa, Fb)
    ca = [(f, c) for f, c in oa.cibles if f <= t]
    cb = [(f, c) for f, c in ob.cibles if f <= t]
    assert len(ca) == 5 and all(x == y and np.array_equal(u, v) for (x, u), (y, v) in zip(ca, cb))
    assert all(np.array_equal(ma[e], mb[e]) for e in ma if e <= t)
    ja = [x[:3] for x in oa.journal if x[0] <= t + 1]
    jb = [x[:3] for x in ob.journal if x[0] <= t + 1]
    assert ja == jb and len(ja) > 5
    assert any(x[1] > 0 for x in ja) and any(x[2] > 0 for x in ja)


def test_taille_nulle_redonne_le_livre_de_base():
    dates = pd.bdate_range("2018-01-02", "2018-06-29")
    rng = np.random.default_rng(6)
    R = rng.normal(0.0003, 0.02, size=(len(dates), NJ)).astype(np.float32)
    prep = _prep(R, dates)
    mensuel = LC.formations_periode(prep)
    pub = _publications(pd.bdate_range("2016-01-04", "2018-12-31"))
    F = CP.fenetres_quotidiennes(CP.table_prevue(pub, dates, _j_de()), 0, len(dates) - 1, NJ)
    leger = lambda f: mensuel[f] if f in mensuel else LC.contexte_leger(prep, mensuel, f)
    fin = str(dates[-1].date())
    a = MR.simuler(prep, [{"part": 1.0, "calendrier": mensuel, "regle": lambda c, w, n, p: (_cibler(c, w, n, p)[0],
                                                                                          {"complete": True})}],
                   PP, C.ParamsCouts(), fin=fin)
    obj = CP.Publications(0.0, 0.0, lambda e: F[e], cibler=_cibler)
    b = MR.simuler(prep, [{"part": 1.0, "calendrier": RY.Calendrier(range(len(dates)), leger), "regle": obj.regle}],
                   PP, C.ParamsCouts(), fin=fin)
    assert np.allclose(a["jour"]["nav"].to_numpy(), b["jour"]["nav"].to_numpy(), rtol=1e-12)
