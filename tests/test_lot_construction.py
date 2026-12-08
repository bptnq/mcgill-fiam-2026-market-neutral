"""Trois pistes de construction autour de F03 (règle du 24/10, 16:32) : point dans le temps sur données synthétiques.

(a) Tranches : la cible et le calendrier des tranches ne changent pas quand tout ce qui suit f change ; sans dérive,
    chaque tranche fait 1/N de l'ordre et la dernière atteint la cible.
(b) Paires : sélection, z et décisions prises en t ne changent pas quand les rendements d'après t changent ; chaque
    décision s'exécute en t+1 ; une ouverture vend le titre qui a fait mieux.
(c) Pertes : l'échelle appliquée en t+1 ne dépend que des VL jusqu'à t ; dans le moteur, des rendements changés
    après t laissent les échelles identiques jusqu'à t+1.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from kit import config as C
from kit import lot_construction as LC
from kit import moteur_rythmes as MR

NJ = 240
PP = C.ParamsPortefeuille(neutralite="dollar")


def _prep(R: np.ndarray, dates: pd.DatetimeIndex, graine: int = 3) -> dict:
    """Préparation synthétique : formations aux premières séances de mois, contextes lus jusqu'à f inclus."""
    rng = np.random.default_rng(graine)
    me0 = rng.uniform(1e5, 1e6, NJ)                         # loin du plancher de 500 M$
    per = dates.to_period("M")
    premieres = [0] + [int(i) for i in np.flatnonzero(per[1:] != per[:-1]) + 1]
    formations = {}
    for f in premieres:
        me = me0 * np.prod(1.0 + np.nan_to_num(R[:f + 1].astype(np.float64)), axis=0)
        formations[f] = {"signal": me.copy(), "me_eom": me / (1.0 + np.nan_to_num(R[f])), "me_formation": me,
                         "adv": np.full(NJ, 1e9), "vol": np.full(NJ, 0.02), "groupe": np.zeros(NJ, dtype=np.int8),
                         "beta_ex_ante": np.ones(NJ), "styles": np.zeros((NJ, 4)), "cote": ~np.isnan(R[f]),
                         "secteur": np.full(NJ, 45, dtype=np.int16)}
    bm = pd.DataFrame({"rf": 0.0001, "bench": 0.0002, "spx": rng.normal(0, 0.01, len(dates))}, index=dates)
    return {"dates": dates, "R": R, "derniere": np.full(NJ, len(dates) - 1), "bm": bm, "debut": str(dates[0].date()),
            "sortie": np.full(NJ, np.nan), "formations": formations}


def _cibler(ctx, w, nav, pp):
    """F03 factice : 120 longs et 120 shorts à poids égaux, rangés sur une donnée lue en f (capitalisation du jour)."""
    o = np.argsort(ctx["me_formation"])
    c = np.zeros(NJ)
    c[o[NJ // 2:]] = 0.95 / (NJ // 2)
    c[o[:NJ // 2]] = -0.95 / (NJ // 2)
    return c, {}


def _R(dates, graine=5):
    rng = np.random.default_rng(graine)
    return rng.normal(0.0003, 0.02, size=(len(dates), NJ)).astype(np.float32)


def _perturber(R, t, graine=11):
    rng = np.random.default_rng(graine)
    R2 = R.copy()
    R2[t + 1:] = -R2[t + 1:] + rng.normal(0, 0.03, size=R2[t + 1:].shape).astype(np.float32)
    return R2


# --- (a) tranches ---------------------------------------------------------------------------------------------------------

def test_tranches_sans_derive_font_un_n_ieme_et_atteignent_la_cible():
    rng = np.random.default_rng(0)
    w0 = rng.normal(0, 0.01, NJ)
    cible = rng.normal(0, 0.01, NJ)
    cible -= cible.mean()
    base = {"me_formation": np.full(NJ, 1e4), "me_eom": np.full(NJ, 1e4), "beta_ex_ante": np.zeros(NJ),
            "styles": np.zeros((NJ, 4)), "date": pd.Timestamp("2020-01-02")}
    for n in (3, 5):
        e = LC.Etale(n, cibler=lambda ctx, w, nav, pp: (cible.copy(), {}))
        w = w0.copy()
        for k in range(1, n + 1):
            ctx = {**base, "formation": k == 1, "seance": 10 + k}
            w, info = e.regle(ctx, w, 1e9, PP)
            assert np.allclose(w, w0 + k / n * (cible - w0))
            assert info["partielle"] == (k < n) and info["controle_neutralite"] is False
        assert np.allclose(w, cible)
        assert e.regle({**base, "formation": False, "seance": 99}, w, 1e9, PP)[1] == {"execution": False}


def test_tranche_ne_vend_pas_un_titre_sous_le_plancher():
    cible = np.zeros(NJ)
    cible[:2] = [-0.01, 0.0]
    w0 = np.zeros(NJ)
    w0[1] = -0.01
    ctx = {"formation": False, "seance": 3, "me_formation": np.full(NJ, 400.0), "me_eom": np.full(NJ, 400.0),
           "beta_ex_ante": np.zeros(NJ), "styles": np.zeros((NJ, 4))}
    e = LC.Etale(5)
    e.cible, e.k, e.ctx_f = cible, 1, ctx
    w, _ = e.regle(ctx, w0.copy(), 1e9, PP)
    assert w[0] == 0.0          # short à ouvrir sous 500 M$ : pas ouvert ce jour
    assert w[1] == 0.0          # short tenu dont la cible est nulle : racheté en entier


def test_tranches_point_dans_le_temps_dans_le_moteur():
    dates = pd.bdate_range("2020-01-02", "2020-06-30")
    R = _R(dates)
    f_mid = int(np.flatnonzero(dates.to_period("M") == pd.Period("2020-04", "M"))[0])
    sorties = []
    for RR in (R, _perturber(R, f_mid)):
        prep = _prep(RR, dates)
        mensuel = LC.formations_periode(prep)
        s1 = len(dates) - 1
        seances = LC.seances_tranches(mensuel, 5, s1)
        e = LC.Etale(5, cibler=_cibler)
        leger = lambda f, p=prep, m=mensuel: m[f] if f in m else LC.contexte_leger(p, m, f)
        MR.simuler(prep, [{"part": 1.0, "calendrier": LC.RY.Calendrier(seances, leger), "regle": e.regle}], PP,
                   C.ParamsCouts(), fin=str(dates[-1].date()))
        sorties.append((seances, e))
    (sa, ea), (sb, eb) = sorties
    assert sa == sb
    ca = [(f, c) for f, c in ea.cibles if f <= f_mid]
    cb = [(f, c) for f, c in eb.cibles if f <= f_mid]
    assert len(ca) == 4 and [f for f, _ in ca] == [f for f, _ in cb]
    assert all(np.array_equal(x, y) for (_, x), (_, y) in zip(ca, cb))
    assert [t for t, _, _ in ea.tranches if t <= f_mid] == [t for t, _, _ in eb.tranches if t <= f_mid]
    # le contexte d'une tranche ne lit rien d'après sa séance
    p1, p2 = _prep(R, dates), _prep(_perturber(R, f_mid + 2), dates)
    m1, m2 = LC.formations_periode(p1), LC.formations_periode(p2)
    c1, c2 = LC.contexte_leger(p1, m1, f_mid + 2), LC.contexte_leger(p2, m2, f_mid + 2)
    assert c1["fin_info"] == f_mid + 1
    assert np.array_equal(c1["me_formation"], c2["me_formation"]) and np.array_equal(c1["cote"], c2["cote"])


# --- (b) paires -----------------------------------------------------------------------------------------------------------

def _paires_synthetiques(graine=2):
    """3 secteurs de 12 titres ; dans chaque secteur, 6 couples partagent une composante propre forte."""
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range("2015-01-02", "2017-06-30")
    T, n = len(dates), 36
    m = rng.normal(0.0003, 0.01, T)
    commun = rng.normal(0, 0.012, size=(T, n // 2))
    R = np.empty((T, n))
    for j in range(n):
        R[:, j] = 0.9 * m + commun[:, j // 2] + rng.normal(0, 0.005, T)
    R = R.astype(np.float32)
    secteur = np.repeat([10, 20, 30], 12)
    per = dates.to_period("M")
    fins = [int(i) for i in np.flatnonzero(np.r_[per[1:] != per[:-1], True])]
    panels = {t: (np.full(n, 5000.0), np.full(n, 1e8), secteur) for t in fins if t >= 300}
    return dates, R, m, panels


def test_paires_decisions_point_dans_le_temps():
    dates, R, m, panels = _paires_synthetiques()
    t0, t1 = min(panels), len(dates) - 2
    q = 0.0038
    base, st = LC.decisions_paires(R, m, panels, t0, t1, q)
    assert st["ouvertures"] > 5 and max(st["selections"].values()) > 0
    assert all(k == v["decision"] + 1 for k, v in base.items())
    for t in (t0 + 40, (t0 + t1) // 2, t1 - 30):
        R2 = _perturber(R, t, graine=t)
        m2 = m.copy()
        m2[t + 1:] = -m2[t + 1:]
        d2, _ = LC.decisions_paires(R2, m2, panels, t0, t1, q)
        assert {k: v for k, v in base.items() if v["decision"] <= t} == {k: v for k, v in d2.items() if v["decision"] <= t}
        # la sélection d'un mois ne lit que sa fenêtre
        tm = max(x for x in panels if x <= t)
        assert LC.selection_paires(R, m, tm, *panels[tm]) == LC.selection_paires(R2, m2, tm, *panels[tm])


def test_paires_sens_duree_et_places():
    dates, R, m, panels = _paires_synthetiques(graine=4)
    t0, t1 = min(panels), len(dates) - 2
    q = 0.0038
    dec, st = LC.decisions_paires(R, m, panels, t0, t1, q)
    LG = np.cumsum(np.log1p(np.clip(np.nan_to_num(R.astype(np.float64)), -0.3, 0.3)), axis=0)
    ouvertes = {}
    for e in sorted(dec):
        d = dec[e]
        for A, B, motif in d["fermer"]:
            pos = ouvertes.pop((A, B))
            assert e - pos <= LC.DUREE_MAX
            if motif == "duree":
                assert e - pos == LC.DUREE_MAX
        for A, B, wa, wb in d["ouvrir"]:
            assert abs(wa) == abs(wb) == q and wa == -wb
            # le titre vendu est celui qui a fait mieux : écart du jour au-dessus de sa moyenne sur la fenêtre de sélection
            t = d["decision"]
            tm = max(x for x in panels if x <= t)
            a = tm - LC.FENETRE + 1
            s = (LG[a:t + 1, A] - LG[a - 1, A]) - (LG[a:t + 1, B] - LG[a - 1, B])
            assert (wa < 0) == (s[-1] > s[:tm - a + 1].mean())
            ouvertes[(A, B)] = e
        assert len(ouvertes) <= LC.MAX_OUVERTES
        titres = [x for k in ouvertes for x in k]
        assert len(titres) == len(set(titres))
    assert max(st["ouvertes_par_seance"]) <= LC.MAX_OUVERTES


# --- (c) pertes -----------------------------------------------------------------------------------------------------------

def _ctx_leger(seance, n=4, me=1e4):
    return {"formation": False, "seance": seance, "me_formation": np.full(n, me), "me_eom": np.full(n, me)}


def test_pertes_declenchement_et_remise():
    dates = pd.bdate_range("2020-01-01", periods=300)
    vl = np.r_[np.linspace(1e9, 1.05e9, 51), np.full(9, 1.03e9), [0.99e9], np.full(239, 0.995e9)]
    p = LC.Pertes("perte", 0.05, dates, np.zeros(300))
    for t in range(300):
        p.observer(t, vl[t])
        if t == 59:
            assert p.prochaine == 1.0
        if t == 60:
            assert p.prochaine == 0.5 and p.declenchements == [60]
        if 60 <= t < 60 + LC.SANS_CREUX:
            assert p.prochaine == 0.5
    assert p.remises == [60 + LC.SANS_CREUX]
    # mise à l'échelle le lendemain, short sous le plancher inchangé
    q = LC.Pertes("perte", 0.05, dates, np.zeros(300))
    q.prochaine = 0.5
    w = np.array([0.02, -0.02, 0.01, -0.01])
    ctx = _ctx_leger(61)
    ctx["me_formation"][3] = 300.0
    wn, info = q.regle(ctx, w, 1e9, PP)
    assert np.allclose(wn, [0.01, -0.01, 0.005, -0.01]) and info["partielle"] and q.echelle == 0.5
    assert q.regle(_ctx_leger(62), wn, 1e9, PP)[1] == {"execution": False}


def test_pertes_ne_lisent_que_le_passe():
    dates = pd.bdate_range("2020-01-01", periods=200)
    rng = np.random.default_rng(1)
    vl = 1e9 * np.cumprod(1 + rng.normal(0, 0.01, 200))
    for t in (40, 90, 150):
        vl2 = vl.copy()
        vl2[t + 1:] *= 0.5                                  # effondrement juste après t
        a, b = LC.Pertes("perte", 0.05, dates, np.zeros(200)), LC.Pertes("perte", 0.05, dates, np.zeros(200))
        for u in range(200):
            a.observer(u, vl[u])
            b.observer(u, vl2[u])
        assert [x for x in a.journal if x[0] <= t] == [x for x in b.journal if x[0] <= t]
        assert b.journal[t + 1][2] == 0.5                   # l'effondrement de t+1 ne compte qu'à la clôture de t+1


def test_sous_reference_trois_mois():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    bench = np.full(len(dates), 0.0004)
    vl = np.full(len(dates), 1e9)                           # fonds plat, sous T-bill + 4 % chaque mois
    p = LC.Pertes("sous_ref", 3, dates, bench)
    per = dates.to_period("M")
    fin_mars = int(np.flatnonzero(per == pd.Period("2020-03", "M"))[-1])
    for t in range(len(dates)):
        p.observer(t, vl[t])
        if t == fin_mars - 1:
            assert p.prochaine == 1.0
    assert p.declenchements[0] == fin_mars


def test_pertes_point_dans_le_temps_dans_le_moteur():
    dates = pd.bdate_range("2020-01-02", "2020-09-30")
    R = _R(dates, graine=8)
    t = 90
    journaux = []
    for RR in (R, _perturber(R, t)):
        prep = _prep(RR, dates)
        mensuel = LC.formations_periode(prep)
        p = LC.Pertes("perte", 0.005, dates, prep["bm"]["bench"].to_numpy(), cibler=_cibler)
        leger = lambda f, pr=prep, m=mensuel: m[f] if f in m else LC.contexte_leger(pr, m, f)
        MR.simuler(prep, [{"part": 1.0, "calendrier": LC.RY.Calendrier(range(len(dates)), leger), "regle": p.regle,
                           "observer": p.observer}], PP, C.ParamsCouts(), fin=str(dates[-1].date()),
                   mandat=replace(C.MANDAT, n_min=0))
        journaux.append(p)
    a, b = journaux
    assert a.declenchements, "aucun déclenchement : le test ne mesure rien"
    assert [x for x in a.journal if x[0] <= t] == [x for x in b.journal if x[0] <= t]
    assert a.journal[t + 1][1] == b.journal[t + 1][1]
    assert a.journal != b.journal
