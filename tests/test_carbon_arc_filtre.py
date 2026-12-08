"""Tests de src/kit/carbon_arc_filtre.py, sur données factices (aucun accès réseau, aucune donnée officielle)."""
import numpy as np
import pandas as pd
import pytest

from kit import carbon_arc_filtre as F

# Panier de 40 tickers : la mesure est une part du total apparié, un panier trop petit propage un choc aux autres.
TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"] + [f"Z{i:02d}" for i in range(32)]
D = "2022-06-08"


def indicateurs_factices(chute=("AAA",), hausse=("BBB",)):
    """Dépense hebdomadaire bruitée ; `chute` perd 70 % et `hausse` triple sur les 6 semaines connues avant D."""
    rng = np.random.default_rng(0)
    semaines = pd.date_range("2019-01-04", "2022-07-29", freq="W-FRI")
    lignes = []
    for i, t in enumerate(TICKERS):
        x = 1000.0 * (i + 1) * np.exp(rng.normal(0, 0.05, len(semaines)))
        recent = (semaines > pd.Timestamp(D) - pd.Timedelta(days=45)) & (semaines <= pd.Timestamp(D))
        x[recent] *= 0.3 if t in chute else (3.0 if t in hausse else 1.0)
        lignes.append(pd.DataFrame({"date": semaines, "ticker": t, "depense": x}))
    long = pd.concat(lignes, ignore_index=True)
    corr = pd.DataFrame({"T": TICKERS, "ticker_multi_permno": False, "permno_multi_ticker": False,
                         "debut": pd.Timestamp("2015-01-31"), "fin": pd.Timestamp("2026-08-31")})
    return F.Indicateurs({"carte": long}, {"carte": corr})


def book_factice():
    """Deux dates : la première tient GGG long et HHH short (le banc), la seconde AAA, BBB, CCC, DDD."""
    lignes = [("2022-05-04", "GGG", 30e6), ("2022-05-04", "HHH", -30e6), ("2022-05-04", "CCC", 20e6),
              ("2022-05-04", "DDD", -20e6),
              (D, "AAA", 40e6), (D, "BBB", -40e6), (D, "CCC", 20e6), (D, "DDD", -20e6)]
    b = pd.DataFrame(lignes, columns=["date", "ticker", "montant"])
    b["montant"] = b["montant"].astype("int64")
    b["poids"] = b["montant"] / 1e9
    b["nom"] = b["ticker"] + " INC"
    b["cote"] = np.where(b["montant"] > 0, "long", "short")
    return b[["date", "ticker", "nom", "montant", "poids", "cote"]]


SECTEURS = {t: "25" for t in TICKERS}


def test_drapeau_contre_la_position_seulement():
    ind = indicateurs_factices()
    lignes = pd.DataFrame({"ticker": ["AAA", "AAA", "BBB", "BBB", "CCC"],
                           "cote": ["long", "short", "short", "long", "long"]})
    d = ind.drapeaux(D, lignes)
    assert d["signale"].tolist() == [True, False, True, False, False]
    assert (d.loc[d["signale"], "source_signal"] == "carte").all()


def test_donnees_inconnues_avant_le_delai():
    """La semaine du vendredi f ne sert qu'à partir de f + 3 jours + 1 : une chute la veille n'est pas vue."""
    ind = indicateurs_factices()
    z = ind.zscores("carte", D)
    assert z["semaine"].max() + pd.Timedelta(days=F.DELAIS["carte"]) <= pd.Timestamp(D) - pd.Timedelta(days=1)


def test_remplacement_meme_cote_meme_secteur_memes_dollars():
    ind = indicateurs_factices()
    b = book_factice()
    filtre, journal = F.filtrer(b, ind, SECTEURS)
    f = filtre[filtre["date"] == D].set_index("ticker")
    assert set(f.index) == {"GGG", "HHH", "CCC", "DDD"}
    assert f.loc["GGG", "montant"] == 40e6 and f.loc["GGG", "remplace"] == "AAA"
    assert f.loc["HHH", "montant"] == -40e6 and f.loc["HHH", "remplace"] == "BBB"
    assert (journal["raison"] == "remplacé").all() and len(journal) == 2
    gel = filtre.groupby("date")["montant"]
    assert gel.sum().equals(b.groupby("date")["montant"].sum())


def test_sans_candidat_la_ligne_reste():
    ind = indicateurs_factices()
    b = book_factice()
    secteur = dict(SECTEURS, GGG="45")                    # GGG n'est plus du secteur de AAA
    filtre, journal = F.filtrer(b, ind, secteur)
    assert "AAA" in set(filtre.loc[filtre["date"] == D, "ticker"])
    assert journal.set_index("retire").loc["AAA", "raison"] == "aucun candidat éligible"


def test_candidat_signale_refuse():
    ind = indicateurs_factices(chute=("AAA", "GGG"))
    filtre, journal = F.filtrer(book_factice(), ind, SECTEURS)
    assert journal.set_index("retire").loc["AAA", "raison"] == "aucun candidat éligible"


def test_date_sans_drapeau_inchangee():
    """Régression : une date sans ligne signalée ne doit rien retirer (bug d'alignement de assign)."""
    ind = indicateurs_factices(chute=(), hausse=())
    b = book_factice()
    filtre, journal = F.filtrer(b, ind, SECTEURS)
    assert journal.empty
    assert filtre[["date", "ticker", "montant"]].equals(b[["date", "ticker", "montant"]])


def test_banc_recent_puis_gros_poids():
    b = pd.DataFrame({"date": ["d1", "d1", "d2", "d3"], "ticker": ["X", "Y", "Z", "W"], "nom": "",
                      "montant": [1, 3, 2, 5], "poids": [0.01, 0.03, 0.02, 0.05], "cote": "long"})
    c = F.banc(b, ["d1", "d2", "d3"], 2)
    assert c["ticker"].tolist() == ["Z", "Y", "X"]
    s = pd.DataFrame({"date": "d3", "ticker": ["X", "Y", "Z"], "score": [0.1, 0.9, -0.5]})
    c = F.banc(b, ["d1", "d2", "d3"], 2, s)
    assert c[c["cote"] == "long"]["ticker"].tolist() == ["Y", "X", "Z"]
    assert c[c["cote"] == "short"]["ticker"].tolist() == ["Z", "X", "Y"]


def test_format_arcana():
    b = book_factice()
    up = F.upload_arcana(b)
    assert list(up.columns) == ["Date", "Ticker", "Net Invested", "Asset Class"]
    assert up["Ticker"].str.endswith(" US").all() and up["Net Invested"].dtype == np.int64


def test_simulation_par_difference():
    jours = pd.bdate_range("2022-01-03", periods=6)
    serie = pd.DataFrame({"r_net": 0.0, "rf": 0.0, "bench": 0.0, "spx": 0.0}, index=jours)
    dates = [jours[0].strftime("%Y-%m-%d"), jours[3].strftime("%Y-%m-%d")]
    journal = pd.DataFrame([{"date": dates[0], "retire": "OUT", "remplacant": "IN", "poids": 0.02, "raison": "remplacé"}])
    prix = {"OUT": pd.Series(100.0 * 0.99 ** np.arange(6), index=jours),
            "IN": pd.Series(100.0 * 1.01 ** np.arange(6), index=jours)}
    s, e = F.simuler(journal, serie, dates, prix, cout_pb=25.0)
    fen = jours[1:4]
    attendu = 0.02 * (1.01 ** np.arange(3) * 0.01 + 0.99 ** np.arange(3) * 0.01)
    assert np.allclose(s.loc[fen, "ecart_echanges"], attendu)
    assert s.loc[jours[4:], "ecart_echanges"].abs().max() == 0
    assert s.loc[jours[1], "cout_echanges"] == pytest.approx(0.04 * 25e-4)   # ouverture : 2 x 2 %
    assert s.loc[jours[4], "cout_echanges"] == pytest.approx(0.04 * 25e-4)   # fermeture à la date suivante
    assert bool(e["simule"].iloc[0]) and e["ecart_signe"].iloc[0] == pytest.approx(1.01 ** 3 - 0.99 ** 3)


def test_echange_sans_cours_non_simule():
    jours = pd.bdate_range("2022-01-03", periods=4)
    serie = pd.DataFrame({"r_net": 0.001, "rf": 0.0, "bench": 0.0, "spx": 0.0}, index=jours)
    journal = pd.DataFrame([{"date": jours[0].strftime("%Y-%m-%d"), "retire": "OUT", "remplacant": "IN",
                             "poids": 0.02, "raison": "remplacé"}])
    s, e = F.simuler(journal, serie, [jours[0].strftime("%Y-%m-%d")], {"OUT": pd.Series(1.0, index=jours)})
    assert not e["simule"].iloc[0]
    assert np.allclose(s["r_net"], serie["r_net"])
