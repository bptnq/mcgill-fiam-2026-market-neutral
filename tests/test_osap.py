"""Audit OSAP : calendrier des décalages, corrélation de rang par paires, table des auteurs, correspondances."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from kit import donnees as D
from kit import osap as O


def test_decaler_traverse_les_annees():
    """AAAAMM moins k mois, y compris au passage de l'année, et dans l'autre sens."""
    assert O.decaler(np.array([202601]), 1).tolist() == [202512]
    assert O.decaler(np.array([202603]), 2).tolist() == [202601]
    assert O.decaler(np.array([202502]), 14).tolist() == [202312]
    assert O.decaler(np.array([202412]), -1).tolist() == [202501]
    assert O.decaler(np.array([202607]), 0).tolist() == [202607]


def test_decalage_au_moins_un_mois_pour_le_comptable():
    """Consigne : au moins un mois pour le comptable ; 13F et intérêt vendeur décalés en plus."""
    assert O.decalage("AbnormalAccruals", "Accounting") >= 1
    assert O.decalage("ShortInterest", "Trading") == 1
    assert O.decalage("IO_ShortInterest", "13F") == 2
    assert O.decalage("Mom12m", "Price") == 0
    assert O.decalage("inconnu", "categorie_inconnue") == 1


def test_pearson_paires_egale_corrcoef_sur_paires_completes():
    """La corrélation vectorisée redonne np.corrcoef sur les lignes où les deux valeurs existent."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(200, 3))
    B = rng.normal(size=(200, 2))
    B[:, 1] = A[:, 0] * 0.7 + rng.normal(size=200) * 0.3
    A[rng.random(200) < 0.2, 0] = np.nan
    B[rng.random(200) < 0.3, 1] = np.nan
    r, n = O._pearson_paires(A, B)
    for i in range(3):
        for j in range(2):
            ok = ~np.isnan(A[:, i]) & ~np.isnan(B[:, j])
            assert n[i, j] == ok.sum()
            assert abs(r[i, j] - np.corrcoef(A[ok, i], B[ok, j])[0, 1]) < 1e-10


def test_rangs_gardent_les_trous():
    """Rangs moyens par colonne, les trous restent des trous."""
    M = np.array([[3.0, np.nan], [1.0, 2.0], [2.0, 1.0], [np.nan, 5.0]])
    R = O._rangs(M)
    assert np.isnan(R[3, 0]) and np.isnan(R[0, 1])
    assert R[:3, 0].tolist() == rankdata([3.0, 1.0, 2.0]).tolist()
    assert R[1:, 1].tolist() == rankdata([2.0, 1.0, 5.0]).tolist()


def test_correspondances_vers_nos_colonnes():
    """Chaque correspondance par nom pointe vers une de nos 147 colonnes."""
    caracs = set(D.liste_caracs())
    assert all(v in caracs for v in O.CORRESPONDANCES.values())
    assert O.SIGNAUX_CRSP == {"Price": "prc", "Size": "market_equity", "STreversal": "ret_1_0"}


def test_table_des_auteurs():
    """Le tableau de disponibilité des auteurs se lit en entier : 209 signaux, fin au plus tard en 2026."""
    if not (O.DOSSIER / "storage_checks.txt").exists():
        return
    t = O.disponibilite_auteurs()
    assert len(t) == 209 and t["signal"].is_unique
    assert t["fin_auteurs"].max() <= 202612 and t["debut_auteurs"].min() >= 192501
    assert int(t.set_index("signal").loc["AbnormalAccruals", "fin_auteurs"]) == 202611


def test_couverture_sur_un_petit_panel(monkeypatch):
    """La couverture compte les vendables dont la valeur existe au mois de formation moins le décalage."""
    cles = pd.DataFrame({"permno": [1, 2, 3, 1, 2, 3], "eom": pd.to_datetime(["2021-01-31"] * 3 + ["2021-02-28"] * 3),
                         "me": [600.0, 700.0, 100.0, 600.0, 700.0, 100.0]})
    cles["yyyymm"] = O.mois_int(cles["eom"])
    cles["vendable"] = cles["me"] >= 500
    monkeypatch.setattr(O, "cles_panel", lambda: cles)
    monkeypatch.setattr(O, "fichiers", lambda: ["X"])
    signaux = pd.DataFrame({"permno": [1, 2, 1], "yyyymm": [202012, 202012, 202101], "X": [1.0, np.nan, 2.0]})
    info = pd.DataFrame({"decalage": [1]}, index=["X"])
    c = O.couverture(signaux, info).set_index("signal")
    # janvier 2021 lit décembre 2020 : titre 1 oui, titre 2 non ; février lit janvier : titre 1 oui, titre 2 non.
    assert c.loc["X", "couv_2021"] == 0.5
    assert c.loc["X", "couv_2020"] == 0.0


def test_fin_ic_jamais_apres_decembre_y_moins_3():
    """La sélection de f-281 ne lit aucune cible après la fin d'entraînement, ni après décembre Y-3."""
    from kit import ridge_moyenne as RM
    from kit import variantes_ridge as VR
    for annee in range(2017, 2027):
        fin = O.fin_ic(annee)
        assert fin <= VR.m(f"{annee - 3}-12") and fin <= RM.calendrier(annee)[0]
    assert O.fin_ic(2021) == VR.m("2018-12") and O.fin_ic(2026) == VR.m("2023-12")


def test_ic_entrainement_retient_le_signal_predictif():
    """Un signal qui prédit la cible passe le seuil de t ; du bruit pur ne passe pas ; rien n'est lu après la fin."""
    from kit import variantes_ridge as VR
    rng = np.random.default_rng(0)
    mois = np.arange(np.datetime64("2015-02"), np.datetime64("2019-01"))
    mc = np.repeat(mois, 200)
    y = rng.normal(size=len(mc))
    V = np.column_stack([y * 0.3 + rng.normal(size=len(mc)), rng.normal(size=len(mc))])
    apres = mc > O.fin_ic(2021)
    V2 = V.copy()
    V2[apres] = rng.normal(size=(int(apres.sum()), 2))
    t1, t2 = O.ic_entrainement(V, y, mc, 2021), O.ic_entrainement(V2, y, mc, 2021)
    assert t1["retenu"].tolist() == [True, False]
    assert t1[["IC", "t", "mois"]].equals(t2[["IC", "t", "mois"]])
    assert int(t1["mois"].iloc[0]) == len(np.unique(mc[mc <= VR.m("2018-12")]))


def test_colonnes_des_lignes():
    """f-132 refaite : 147 colonnes ; f-280 : toutes ; f-281 : les 147 plus les signaux retenus de l'année."""
    sel = {2021: pd.DataFrame({"retenu": [True, False, True]})}
    assert O.colonnes(O.CONTROLE, 2021, 3, sel).tolist() == list(range(147))
    assert O.colonnes("f-280_bloc", 2021, 3, sel).tolist() == list(range(150))
    assert O.colonnes("f-281_ic", 2021, 3, sel).tolist() == list(range(147)) + [147, 149]


def test_composite_signe_et_trous(monkeypatch):
    """f-282 : rangs centrés signés, moyenne des signaux présents, mois par mois."""
    monkeypatch.setattr(O, "signes", lambda noms: np.array([1.0, -1.0]))
    cles = pd.DataFrame({"permno": [1, 2, 3], "eom": pd.to_datetime(["2021-01-31"] * 3)})
    V = np.array([[1.0, 3.0], [2.0, np.nan], [3.0, 1.0]])
    c = O.composite(cles, V, ["a", "b"])["osap"].to_numpy()
    # rangs centrés : a -> -1, 0, 1 ; b (signe -) -> -1, nan, 1 ; moyenne -> -1, 0, 1
    assert np.allclose(c, [-1.0, 0.0, 1.0])
