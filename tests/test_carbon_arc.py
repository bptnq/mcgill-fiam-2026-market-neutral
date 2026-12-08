"""Tests de src/kit/carbon_arc.py et carbon_arc_signal.py, sur données factices (aucun accès réseau)."""
import numpy as np
import pandas as pd
import pytest

from kit import carbon_arc as ca
from kit import carbon_arc_signal as sg


# --- jeux factices ----------------------------------------------------------
def depenses_factices(n_entites=30, debut="2019-01-01", fin="2021-12-31", delai=3):
    """Dépenses quotidiennes : l'entité i croît de i % par an ; les 3 premières décrochent en 2021."""
    jours = pd.date_range(debut, fin, freq="D")
    lignes = []
    for i in range(n_entites):
        an = (jours - jours[0]).days / 365.0
        m = 100.0 * (1 + i) * (1 + 0.01 * i) ** an
        lignes.append(pd.DataFrame({"entite": f"E{i:02d}", "date": jours, "montant": m}))
    dep = pd.concat(lignes, ignore_index=True)
    dep["date_dispo"] = dep["date"] + pd.Timedelta(days=delai)
    total = dep.groupby("date", as_index=False)["montant"].sum()
    total["date_dispo"] = total["date"] + pd.Timedelta(days=delai)
    return dep, total


class FauxTransport:
    """Transport en mémoire : réponses programmées par (méthode, chemin)."""

    def __init__(self, reponses):
        self.reponses = reponses
        self.appels = []

    def __call__(self, methode, url, params, corps, entetes):
        chemin = url.split("api.carbonarc.co")[-1]
        self.appels.append((methode, chemin, params, corps, entetes))
        rep = self.reponses[(methode, chemin)]
        return rep.pop(0) if isinstance(rep, list) else rep


# --- client -----------------------------------------------------------------
def test_jeton_absent_leve_une_erreur(monkeypatch):
    monkeypatch.delenv(ca.VAR_JETON, raising=False)
    with pytest.raises(ca.ErreurCarbonArc):
        ca.ClientCarbonArc()


def test_jeton_lu_dans_l_environnement_et_envoye_en_bearer(monkeypatch):
    monkeypatch.setenv(ca.VAR_JETON, "secret-factice")
    t = FauxTransport({("GET", "/v2/library/data"): {"ok": 1}})
    ClientAvecFaux = ca.ClientCarbonArc(transport=t)
    ClientAvecFaux.catalogue()
    assert t.appels[0][4]["Authorization"] == "Bearer secret-factice"
    assert "secret-factice" not in t.appels[0][1]


def test_achat_refuse_si_devis_depasse_le_plafond():
    t = FauxTransport({("POST", "/v2/framework/order"): {"price": 12.5, "valid": True}})
    c = ca.ClientCarbonArc(jeton="x", transport=t)
    with pytest.raises(ca.ErreurCarbonArc):
        c.acheter({"entities": []})
    assert all(a[1] != "/v2/framework/buy" for a in t.appels)


def test_achat_refuse_si_devis_inconnu():
    t = FauxTransport({("POST", "/v2/framework/order"): {"price": None}})
    c = ca.ClientCarbonArc(jeton="x", transport=t)
    with pytest.raises(ca.ErreurCarbonArc):
        c.acheter({"entities": []}, prix_max=100)


def test_achat_gratuit_passe_et_suit_l_enveloppe_de_tache():
    t = FauxTransport({
        ("POST", "/v2/framework/order"): {"price": 0.0, "valid": True},
        ("POST", "/v2/framework/buy"): [{"job_id": "j1", "state": "queued", "poll_after_ms": 0},
                                         {"framework_ids": ["f1"]}],
        ("GET", "/v2/query-jobs/j1"): {"job_id": "j1", "state": "done"},
    })
    c = ca.ClientCarbonArc(jeton="x", transport=t, pause=lambda s: None)
    rep = c.acheter({"entities": []})
    assert rep == {"framework_ids": ["f1"]}


def test_donnees_en_dataframe():
    t = FauxTransport({("GET", "/v2/framework/f1/data"): {"data": {"date": ["2020-01-01"], "value": [3]}}})
    c = ca.ClientCarbonArc(jeton="x", transport=t)
    assert c.donnees("f1")["value"].tolist() == [3]


def test_agregat_inconnu_refuse():
    with pytest.raises(ValueError):
        ca.ClientCarbonArc.construire_framework([], 1, {}, agregat="median")


# --- stockage ---------------------------------------------------------------
def test_stockage_aller_retour_et_provenance(tmp_path):
    df = pd.DataFrame({"date": ["2020-01-01"], "montant": [1.0]})
    ca.enregistrer(df, "CA0056", source="test", racine=tmp_path)
    assert ca.charger("CA0056", racine=tmp_path).equals(df)
    assert (tmp_path / "CA0056" / "donnees.provenance.json").exists()
    with pytest.raises(FileNotFoundError):
        ca.charger("CA0031", racine=tmp_path)


def test_import_csv(tmp_path):
    f = tmp_path / "export.csv"
    f.write_text("date,montant\n2020-01-01,5\n")
    ca.importer_fichier(f, "CA0056", racine=tmp_path / "stock")
    assert ca.charger("CA0056", racine=tmp_path / "stock")["montant"].tolist() == [5]


def test_donnees_dans_le_depot_sont_ignorees_par_git():
    ignore = (ca.C.KIT / ".gitignore").read_text()
    assert "donnees_externes/carbon_arc/" in ignore


# --- disponibilité et millésimes -------------------------------------------
def test_disponibilite_ajoute_le_delai_documente():
    df = pd.DataFrame({"date": ["2020-03-31"]})
    out = ca.ajouter_disponibilite(df, "CA0056")
    assert out["date_dispo"].iloc[0] == pd.Timestamp("2020-04-03")


def test_disponibilite_par_metrique():
    fiche = ca.Actif("CAX", "x", "x", "ticker", "2020", "hebdo", 9, "CORE", ca.CROSSWALK,
                     delais_par_metrique={"marque_hebdo": 9, "categorie_hebdo": 16, "mensuel": 12})
    df = pd.DataFrame({"date": ["2020-01-01"] * 3, "m": ["marque_hebdo", "categorie_hebdo", "mensuel"]})
    out = ca.ajouter_disponibilite(df, fiche, col_metrique="m")
    assert (out["date_dispo"] - pd.Timestamp("2020-01-01")).dt.days.tolist() == [9, 16, 12]
    with pytest.raises(ValueError):
        ca.ajouter_disponibilite(df.assign(m="inconnue"), fiche, col_metrique="m")


def test_delai_inconnu_leve_une_erreur():
    with pytest.raises(ValueError):
        ca.ajouter_disponibilite(pd.DataFrame({"date": ["2020-01-01"]}), "CA0043A")


def test_publication_reelle_plus_tardive_l_emporte_mais_pas_la_plus_precoce():
    df = pd.DataFrame({"date": ["2020-01-01", "2020-01-01"], "pub": ["2020-01-02", "2020-01-20"]})
    out = ca.ajouter_disponibilite(df, "CA0056", col_publication="pub")
    assert out["date_dispo"].tolist() == [pd.Timestamp("2020-01-04"), pd.Timestamp("2020-01-20")]


def test_connu_a_ne_rend_que_le_publie():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-02"]), "v": [1, 2]})
    df = ca.ajouter_disponibilite(df, "CA0056")
    assert ca.connu_a(df, "2020-01-03")["v"].tolist() == []
    assert ca.connu_a(df, "2020-01-04")["v"].tolist() == [1]
    assert ca.connu_a(df, "2020-01-05")["v"].tolist() == [1, 2]


def test_connu_a_reconstruit_la_version_visible():
    df = pd.DataFrame({
        "cle": ["a", "a", "a"], "date_dispo": pd.to_datetime(["2020-01-04"] * 3),
        "v": [10, 11, 12], "version": pd.to_datetime(["2020-01-04", "2020-02-10", "2020-06-01"]),
    })
    assert ca.connu_a(df, "2020-02-01", col_cle="cle", col_version="version")["v"].tolist() == [10]
    assert ca.connu_a(df, "2020-03-01", col_cle="cle", col_version="version")["v"].tolist() == [11]
    assert ca.connu_a(df, "2020-12-31", col_cle="cle", col_version="version")["v"].tolist() == [12]


def test_connu_a_derniere_version_seule_la_valeur_revisee_est_exclue():
    df = pd.DataFrame({"date_dispo": pd.to_datetime(["2020-01-04", "2020-01-04"]), "v": [1, 2],
                       "maj": pd.to_datetime(["2020-01-04", "2021-01-01"])})
    assert ca.connu_a(df, "2020-06-01", col_maj="maj")["v"].tolist() == [1]
    assert ca.connu_a(df, "2020-06-01", col_maj="maj", revisions="ignorer")["v"].tolist() == [1, 2]
    with pytest.raises(ValueError):
        ca.connu_a(df, "2020-06-01", col_maj="maj", revisions="refuser")


# --- calendrier -------------------------------------------------------------
SEANCES = pd.bdate_range("2020-01-01", "2020-12-31")


def test_formation_t_plus_1_et_rendement_t_plus_1_a_t_plus_2():
    f, debut, fin = sg.date_formation("2020-04-03", SEANCES)       # vendredi
    assert f == pd.Timestamp("2020-04-06") and debut == f and fin == pd.Timestamp("2020-04-07")
    f2, _, _ = sg.date_formation("2020-04-04", SEANCES)           # samedi
    assert f2 == pd.Timestamp("2020-04-06")


def test_calendrier_de_decision_du_trimestre():
    cal = sg.calendrier_decision("2020-03-31", 3, pd.Timestamp("2020-04-30"), SEANCES)
    assert cal["date_info"] == pd.Timestamp("2020-04-03")
    assert cal["formation"] == pd.Timestamp("2020-04-06")
    assert cal["sortie"] == pd.Timestamp("2020-05-04")           # deux séances après le jeudi 30
    assert cal["jours_de_detention"] > 15 and not cal["fenetre_vide"]
    vide = sg.calendrier_decision("2020-03-31", 3, pd.Timestamp("2020-04-03"), SEANCES)
    assert vide["jours_de_detention"] > 0                        # annonce le jour même : on tient quand même 2 séances


def test_annonce_attendue_n_utilise_que_le_passe():
    h = pd.to_datetime(["2019-04-30", "2019-07-30", "2020-04-28", "2021-01-01"])
    # à la date de décision 2020-04-10, l'annonce du 2021-01-01 n'existe pas encore
    assert sg.prochaine_annonce_attendue(h, "2020-04-10") == pd.Timestamp("2020-04-28")
    assert sg.prochaine_annonce_attendue(h, "2020-04-29") == pd.Timestamp("2020-07-28")


# --- signal -----------------------------------------------------------------
def test_dérive_de_composition_neutralisee():
    dep, total = depenses_factices(n_entites=25)
    dep = dep.assign(montant=dep["montant"] * (1 + 0.5 * ((dep["date"] - dep["date"].min()).dt.days / 1095)))
    total = dep.groupby("date", as_index=False)["montant"].sum().assign(date_dispo=lambda d: d["date"] + pd.Timedelta(days=3))
    g = sg.croissance_normalisee(dep, total, "2021-01-01", "2021-03-31")
    # une croissance commune à tout le panel s'efface : la part ne bouge que par l'écart relatif à la moyenne
    assert abs(g.mean()) < 0.05
    assert g["E24"] > g["E00"]


def test_signal_ordre_et_rang():
    dep, total = depenses_factices(n_entites=30)
    s = sg.signal_carte(dep, total, "2021-04-10", ("2021-01-01", "2021-03-31"))
    s = s.set_index("entite")
    assert s["signal"].between(-0.5, 0.5).all()
    assert s.loc["E29", "signal"] > s.loc["E00", "signal"]
    assert s.loc["E29", "fin_effective"] == pd.Timestamp("2021-03-31")


def test_signal_point_in_time_insensible_au_futur():
    dep, total = depenses_factices(n_entites=30)
    d = pd.Timestamp("2021-02-14")
    complet = sg.signal_carte(dep, total, d, ("2021-01-01", "2021-03-31"))
    coupe = sg.signal_carte(dep[dep["date_dispo"] <= d], total[total["date_dispo"] <= d], d, ("2021-01-01", "2021-03-31"))
    # saboter tout ce qui est publié après d ne doit rien changer
    dep_saboté = dep.assign(montant=np.where(dep["date_dispo"] > d, 1e9, dep["montant"]))
    total_saboté = dep_saboté.groupby("date", as_index=False)["montant"].sum().assign(
        date_dispo=lambda x: x["date"] + pd.Timedelta(days=3))
    sabote = sg.signal_carte(dep_saboté, total_saboté, d, ("2021-01-01", "2021-03-31"))
    pd.testing.assert_frame_equal(complet.reset_index(drop=True), coupe.reset_index(drop=True))
    pd.testing.assert_frame_equal(complet.reset_index(drop=True), sabote.reset_index(drop=True))
    assert complet["fin_effective"].iloc[0] == pd.Timestamp("2021-02-11")   # 14 février - 3 jours de délai


def test_trimestres_fiscaux_differents():
    dep, total = depenses_factices(n_entites=30)
    fen = pd.DataFrame({"entite": [f"E{i:02d}" for i in range(30)],
                        "debut": pd.Timestamp("2021-01-01"), "fin": pd.Timestamp("2021-03-31")})
    fen.loc[:14, ["debut", "fin"]] = [pd.Timestamp("2020-11-01"), pd.Timestamp("2021-01-31")]
    s = sg.signal_carte(dep, total, "2021-05-01", fen, min_n=10)
    assert s["fin_effective"].nunique() == 2


def test_couverture_insuffisante_donne_nan():
    dep, total = depenses_factices(n_entites=25)
    dep = dep[~((dep["entite"] == "E05") & (dep["date"].between("2021-01-01", "2021-03-15")))]
    g = sg.croissance_normalisee(dep, total, "2021-01-01", "2021-03-31")
    assert "E05" not in g.index and "E06" in g.index


def test_rang_coupe_min_n_et_groupes():
    s = pd.Series(np.arange(30, dtype=float))
    assert sg.rang_coupe(s).iloc[0] < 0 < sg.rang_coupe(s).iloc[-1]
    assert sg.rang_coupe(s.iloc[:10], min_n=20).isna().all()
    grp = pd.Series(["a"] * 15 + ["b"] * 15)
    r = sg.rang_coupe(s, min_n=10, groupes=grp)
    assert r.iloc[0] == r.iloc[15]                              # même rang en tête de chaque groupe


# --- surprise ---------------------------------------------------------------
def test_rendement_annonce_deux_seances_en_exces_de_la_mediane():
    jours = pd.bdate_range("2020-04-01", "2020-04-30")
    lignes = []
    for e, mu in {"A": 0.0, "B": 0.0, "C": 0.0}.items():
        r = np.zeros(len(jours))
        lignes.append(pd.DataFrame({"entite": e, "date": jours, "ret": r}))
    r = pd.concat(lignes)
    r.loc[(r["entite"] == "A") & (r["date"].isin(pd.to_datetime(["2020-04-14", "2020-04-15"]))), "ret"] = [0.03, 0.02]
    ann = pd.DataFrame({"entite": ["A", "B"], "date_annonce": pd.to_datetime(["2020-04-14", "2020-04-14"])})
    out = sg.rendement_annonce(r, ann)
    assert out.loc[0, "surprise"] == pytest.approx(0.05) and out.loc[1, "surprise"] == pytest.approx(0.0)


def test_rendement_annonce_nan_si_seance_manquante():
    jours = pd.bdate_range("2020-04-01", "2020-04-30")
    r = pd.concat([pd.DataFrame({"entite": "A", "date": jours, "ret": 0.0}),
                   pd.DataFrame({"entite": "B", "date": jours[jours <= "2020-04-14"], "ret": 0.0})])
    ann = pd.DataFrame({"entite": ["B"], "date_annonce": pd.to_datetime(["2020-04-14"])})
    assert sg.rendement_annonce(r, ann)["surprise"].isna().all()    # B disparaît le lendemain : pas de rendement inventé


# --- survivance -------------------------------------------------------------
def test_liste_radiees_sans_doublon_de_permno():
    permnos = [r.permno for r in sg.LISTE_RADIEES]
    assert len(permnos) == len(set(permnos)) >= 20


def test_normaliser_nom():
    assert sg.normaliser_nom("SEARS HOLDINGS CORP") == sg.normaliser_nom("Sears Holdings") == "SEARS"
    assert sg.normaliser_nom("Bon-Ton Stores, Inc.") == "BON TON"


def test_resolution_par_permno_nom_ou_ticker_faible():
    carte = pd.DataFrame({"nom": ["Sears Holdings Corporation", "Apple Inc", "Pier 1"],
                          "ticker": ["SHLD", "AAPL", "PIR"], "permno": [None, 14593, 51692]})
    res = sg.resolution_radiees(carte).set_index("nom")
    assert res.loc["Sears Holdings", "via"] == "nom"
    assert res.loc["Pier 1 Imports", "via"] == "permno"
    assert not res.loc["GNC Holdings", "resolu"]
    seul_ticker = sg.resolution_radiees(pd.DataFrame({"ticker": ["GNC"]})).set_index("nom")
    assert seul_ticker.loc["GNC Holdings", "via"] == "ticker (faible)"


def test_ecart_de_rendement_couverts_detecte_un_biais():
    mois = pd.date_range("2017-01-31", periods=36, freq="ME")
    rng = np.random.default_rng(0)
    lignes = []
    for p in range(200):
        couvert = p < 100
        lignes.append(pd.DataFrame({"permno": p, "eom": mois, "ret_exc": rng.normal(0.01 if couvert else 0.0, 0.05, len(mois))}))
    r = pd.concat(lignes)
    res = sg.ecart_rendement_couverts(r, set(range(100)), "2017-01-01", "2019-12-31")
    assert res["ecart_moyen"] > 0.005 and res["t"] > 2 and res["mois"] == 36
    neutre = sg.ecart_rendement_couverts(r, set(range(0, 200, 2)), "2017-01-01", "2019-12-31")
    assert abs(neutre["t"]) < 3


def test_couverture_par_secteur():
    panel = pd.DataFrame({"permno": [1, 2, 3, 4], "eom": pd.Timestamp("2021-06-30"),
                          "gics": ["25101010", "25101010", "40101010", "10101010"], "me": [900, 1000, 800, 100]})
    t = sg.couverture_par_secteur(panel, {1}, "2021-06-30")
    assert t.loc["25", "univers"] == 2 and t.loc["25", "part"] == 0.5
    assert "10" not in t.index                                   # sous 500 M$ : hors univers
    assert t.loc["total", "univers"] == 3


def test_donnees_hebdomadaires_avec_pas_de_sept_jours():
    dep, total = depenses_factices(n_entites=25)
    sem = dep[dep["date"].dt.dayofweek == 4]
    tot = total[total["date"].dt.dayofweek == 4]
    g = sg.croissance_normalisee(sem, tot, "2021-01-01", "2021-03-31", pas_jours=7)
    assert len(g) == 25 and g["E24"] > g["E00"]
    assert sg.croissance_normalisee(sem, tot, "2021-01-01", "2021-03-31", pas_jours=1).empty   # couverture jugée insuffisante en quotidien
