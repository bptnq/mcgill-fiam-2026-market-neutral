"""Jambe courte (règle du 24/10) : rotation, repère comparable, appariement, départage, conservation à trois mois."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import config as C
from kit import jambe_short as JS
from kit import portefeuille as PF

N = 600


def contexte(graine=0, secteurs=4):
    """Univers synthétique : gros volumes, capitalisations au-dessus du plancher, quatre secteurs."""
    g = np.random.default_rng(graine)
    return {
        "signal": g.normal(size=N), "me_eom": g.uniform(600, 9e4, N), "adv": np.full(N, 1e9),
        "beta_ex_ante": g.uniform(0.6, 1.4, N), "cote": np.ones(N, dtype=bool), "univers": np.ones(N, dtype=bool),
        "styles": g.uniform(-1, 1, size=(N, 4)), "vol": g.uniform(0.01, 0.05, N),
        "secteur": (np.arange(N) % secteurs * 10 + 10).astype(np.int16),
        "ret_mois": g.normal(0, 0.1, N), "rotation": g.lognormal(-5, 1, N), "prev3": g.normal(size=N),
    }


def ctx_complet(graine=0):
    """Contexte synthétique, capitalisation à la formation égale à celle de fin de mois."""
    ctx = contexte(graine)
    ctx["me_formation"] = ctx["me_eom"].copy()
    return ctx


PP = replace(C.ParamsPortefeuille(), neutralite="facteurs", tampon=3.0, n_long=100, n_short=100, taille_risque=True)


def test_rotation_ramene_au_prix_moyen():
    # 1 000 actions en circulation à 10 $ en fin de mois (me = 0,01 M$), 200 actions échangées à 20 $ de moyenne sur 20 séances
    r = JS.rotation(dolvol=200 * 20.0, me=0.01, dernier_prix=10.0, prix_moyen=20.0, seances=20)
    assert r == pytest.approx(200 / 1000 / 20)
    assert np.isnan(JS.rotation(1.0, 0.0, 10.0, 10.0, 20))


def test_rang_centre_et_stm():
    x = np.array([3.0, 1.0, 2.0, np.nan])
    np.testing.assert_allclose(JS.rang_centre(x), [1.0, -1.0, 0.0, 0.0])
    ctx = {"ret_mois": np.array([-0.2, -0.2, 0.2, 0.2]), "rotation": np.array([0.05, 0.001, 0.05, 0.001])}
    stm = JS.stm_formation(ctx, np.ones(4, dtype=bool))
    # perdant à forte rotation et gagnant à faible rotation : STM négatif ; perdant à faible rotation : positif
    assert stm[0] < 0 and stm[3] < 0 and stm[1] > 0 and stm[2] > 0


def test_crochet_absent_ou_neutre_ne_change_rien():
    ctx = ctx_complet()
    w0, _ = PF.cibles(ctx, np.zeros(N), 1e9, PP)

    def defaut(s, elig_long, elig_short, w_actuel, ctx, pp):
        longs = PF.choisir_jambe(s, elig_long, w_actuel > 0, pp.n_long, pp.tampon, +1)
        elig_short[longs] = False
        return longs, PF.choisir_jambe(s, elig_short, w_actuel < 0, pp.n_short, pp.tampon, -1)

    w1, _ = PF.cibles({**ctx, "choix_jambes": defaut}, np.zeros(N), 1e9, PP)
    np.testing.assert_array_equal(w0, w1)


def test_jambe_double_redonne_la_retenue_quand_les_deux_prevision_concordent():
    g = np.random.default_rng(3)
    s = g.normal(size=N)
    elig = np.ones(N, dtype=bool)
    deja = np.zeros(N, dtype=bool)
    deja[g.choice(N, 100, replace=False)] = True
    for sens in (1, -1):
        attendu = PF.choisir_jambe(s, elig, deja, 100, 2.0, sens)
        np.testing.assert_array_equal(JS.choisir_jambe_double(s, s, elig, deja, 100, 2.0, sens), attendu)


def test_jambe_double_garde_une_ligne_que_seul_le_trois_mois_soutient():
    s1 = np.arange(N, dtype=float)[::-1].copy()      # titre 0 = meilleur à un mois
    s3 = s1.copy()
    deja = np.zeros(N, dtype=bool)
    deja[500] = True                                 # hors de la bande à un mois (rang 500 > 2 x 100)
    s3[500] = 1e6                                    # premier à trois mois
    garde = JS.choisir_jambe_double(s1, s3, np.ones(N, dtype=bool), deja, 100, 2.0, +1)
    assert 500 in garde and len(garde) == 100
    s3[500] = -1e6                                   # les deux la sortent
    assert 500 not in JS.choisir_jambe_double(s1, s3, np.ones(N, dtype=bool), deja, 100, 2.0, +1)


def test_appariement_dans_le_secteur_et_le_voisinage():
    ctx = ctx_complet(1)
    s = ctx["signal"]
    elig_long, elig_short = np.ones(N, dtype=bool), np.ones(N, dtype=bool)
    longs, shorts = JS.choisir_apparie(s, elig_long, elig_short, np.zeros(N), ctx, PP, k=5)
    assert len(shorts) == PP.n_short and not set(longs) & set(shorts)
    V = JS.voisinages(longs, elig_short, ctx["beta_ex_ante"], ctx["vol"], ctx["secteur"], 5)
    voisins = set().union(*[set(v.tolist()) for v in V.values()])
    assert set(shorts.tolist()) <= voisins
    # le plus fort long prend le plus faible signal de son voisinage
    fort = longs[np.argmax(s[longs])]
    assert V[fort][np.argmin(s[V[fort]])] in set(shorts.tolist())
    assert (ctx["secteur"][V[fort]] == ctx["secteur"][fort]).all()


def test_appariement_garde_un_short_encore_voisin():
    ctx = ctx_complet(2)
    s = ctx["signal"]
    longs0, shorts0 = JS.choisir_apparie(s, np.ones(N, dtype=bool), np.ones(N, dtype=bool), np.zeros(N), ctx, PP, k=10)
    w = np.zeros(N)
    w[longs0], w[shorts0] = 0.01, -0.01
    s2 = s + 0.05 * np.random.default_rng(4).normal(size=N)
    _, shorts1 = JS.choisir_apparie(s2, np.ones(N, dtype=bool), np.ones(N, dtype=bool), w, ctx, PP, k=10)
    assert len(set(shorts0) & set(shorts1)) >= 0.9 * PP.n_short


def test_departage_permute_seulement_le_groupe():
    g = np.random.default_rng(5)
    s = g.normal(size=N)
    E = np.ones(N, dtype=bool)
    E[:50] = False
    stm = g.normal(size=N)
    s2 = JS.departager(s, E, stm, 200)
    groupe = np.flatnonzero(E)[np.argsort(s[E])][:200]
    hors = np.setdiff1d(np.arange(N), groupe)
    np.testing.assert_array_equal(s2[hors], s[hors])
    np.testing.assert_allclose(np.sort(s2[groupe]), np.sort(s[groupe]))
    # STM constant : l'ordre du signal ne change pas
    np.testing.assert_array_equal(JS.departager(s, E, np.zeros(N), 200), s)
    # dans le groupe, le plus faible STM descend vers les plus faibles signaux
    j = groupe[np.argmax(s[groupe])]
    stm_bas = stm.copy()
    stm_bas[j] = -1e9
    assert JS.departager(s, E, stm_bas, 200)[j] < s[j]


def test_groupes_repere_et_repli():
    me = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 6)
    sect = np.repeat([10, 20, 30, 40, 50, 60], 10).astype(np.int16)
    V = np.ones(60, dtype=bool)
    q, cle, niveau = JS.groupes_repere(me, sect, V, min_cellule=2)
    assert set(q.tolist()) == {0, 1, 2, 3, 4}
    assert (niveau == 0).all()                       # chaque cellule secteur x quintile a 2 titres
    q, cle, niveau = JS.groupes_repere(me, sect, V, min_cellule=3)
    assert (niveau == 1).all()                       # cellules trop petites : le secteur entier (10 titres)


def test_repere_sans_la_ligne_elle_meme():
    sect = np.array([10, 10, 10, 20, 20, 20], dtype=np.int64)
    q = np.zeros(6, dtype=np.int64)
    cle = sect * JS.QUINTILES + q
    niveau = np.zeros(6, dtype=np.int64)
    V = np.ones(6, dtype=bool)
    r = np.array([0.01, 0.02, 0.03, -0.01, np.nan, 0.05])
    p, moyenne = JS.repere_du_jour(r, V, cle, sect, q, niveau, np.array([0, 3, 4]))
    assert p[0] == pytest.approx((0.02 + 0.03) / 2)
    assert p[1] == pytest.approx(0.05)               # le titre 4 ne cote pas, il ne compte pas
    assert p[2] == pytest.approx((-0.01 + 0.05) / 2)
    assert moyenne == pytest.approx(np.nanmean(r))


def test_decomposition_exacte():
    g = np.random.default_rng(6)
    w = np.concatenate([g.uniform(0.002, 0.01, 30), -g.uniform(0.002, 0.01, 30)])
    r, p = g.normal(0, 0.02, 60), g.normal(0, 0.01, 60)
    d = JS.decomposer(w, r, p, r_vend=0.001, r_kit=-0.002)
    for jambe, m, sens in [("long", w > 0, 1), ("short", w < 0, -1)]:
        total = sum(d[f"{c}_{jambe}"] for c in JS.COMPOSANTES)
        attendu = float(w[m] @ r[m]) - sens * np.abs(w[m]).sum() * (-0.002)
        assert total == pytest.approx(attendu, abs=1e-14)


def test_fenetres_a_trois_mois_ne_lisent_rien_apres_la_fenetre():
    eoms = pd.date_range("2014-12-31", "2026-07-31", freq="ME")
    cles = pd.DataFrame({"permno": 1, "eom": eoms, "ret_exc_lead1m": 0.0})
    for annee in C.ANNEES_TEST:
        tr, va, va_tous, te, d, der = JS.fenetres(cles, annee, 3)
        assert der[tr].max() <= pd.Timestamp(d["train_fin"])
        assert der[va].max() <= pd.Timestamp(d["val_fin"])
        assert (cles["eom"][va_tous] + pd.offsets.MonthEnd(1)).min() == pd.Timestamp(d["val_debut"]) + pd.offsets.MonthEnd(0)
        tr1, va1, _, _, _, _ = JS.fenetres(cles, annee, 1)
        assert tr1.sum() == tr.sum() + 2 and va1.sum() == va.sum() + 2


def test_cible_trois_mois():
    cles = pd.DataFrame({"permno": [1, 1, 1, 1, 2, 2, 2],
                         "eom": pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30",
                                                "2020-01-31", "2020-02-29", "2020-04-30"]),
                         "ret_exc_lead1m": [0.01, 0.02, 0.03, 0.04, 0.1, 0.2, 0.3]})
    y = JS.cible_trois_mois(cles)
    assert y[0] == pytest.approx(0.06) and y[1] == pytest.approx(0.09)
    assert np.isnan(y[2]) and np.isnan(y[4])         # fin de série, et mois manquant (mars pour le titre 2)


def test_regle_de_choix():
    base = {"beta_quotidien": 0.0, "beta_mensuel": 0.0, "rotation_9.3_%/an": 300.0}
    v = pd.DataFrame([{"ligne": n, "IR_net": -1.0, **base} for n in JS.LIGNES])
    ic_ok, ic_faible = {"IC": 0.03, "t": 2.5}, {"IC": 0.03, "t": 1.5}
    assert JS.choisir(v, ic_ok)["ligne"] == "retenue"
    v.loc[v["ligne"] == "B_score", "IR_net"] = -0.85
    assert JS.choisir(v, ic_ok)["ligne"] == "B_score"
    assert JS.choisir(v, ic_faible)["ligne"] == "retenue"                  # effet marginal non établi
    v.loc[v["ligne"] == "B_score", "IR_net"] = -0.95                       # sous la marge
    assert JS.choisir(v, ic_ok)["ligne"] == "retenue"
    v.loc[v["ligne"] == "C_3mois_t2_5", "IR_net"] = -0.5
    v.loc[v["ligne"] == "retenue_t2_5", "IR_net"] = -0.55                  # le gain vient du tampon
    assert JS.choisir(v, ic_faible)["ligne"] == "retenue"
    v.loc[v["ligne"] == "retenue_t2_5", "IR_net"] = -0.7
    assert JS.choisir(v, ic_faible)["ligne"] == "C_3mois_t2_5"
    v.loc[v["ligne"] == "C_3mois_t2_5", "beta_mensuel"] = -0.2              # bêta hors bornes
    assert JS.choisir(v, ic_faible)["ligne"] == "retenue"
