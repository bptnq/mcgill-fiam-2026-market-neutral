"""Tests du moniteur quotidien Carbon Arc, sans réseau : garde-fous de dépense, archive, lecture, alerte."""
import gzip
import json
import math

import numpy as np
import pandas as pd
import pytest

from kit import carbon_arc_quotidien as Q

TABLE_LONGUE = """### Detailed Results
| DATE       | ENTITY REPRESENTATION   |   ENTITY ID | ENTITY NAME   | TRANSACTION METHOD   |   CREDIT CARD SPEND |
|:-----------|:------------------------|------------:|:--------------|:---------------------|--------------------:|
| 2026-10-24 | ticker                  |          44 | AAPL          | Online               |         3.33839e+06 |
| 2026-10-24 | ticker                  |          44 | AAPL          | Physical             |         1.32336e+06 |
| 2026-10-24 | ticker                  |          45 | MSFT          | Online               |         1,000.50 |
"""

TABLE_LARGE = """| DATE                | CAG        | KDP          |
|:--------------------|:-----------|:-------------|
| 2025-09-19 00:00:00 | 177,171.61 | 1,037,875.43 |
| 2025-09-20 00:00:00 | 154,257.49 | 947,354.38   |
"""


def test_verifier_budget_bornes():
    assert Q.verifier_budget(10.0, 20_000.0, 0.0) == pytest.approx(15.0)
    assert Q.verifier_budget(1.0, 20_000.0, 0.0) == pytest.approx(Q.PRIX_PLANCHER)
    with pytest.raises(Q.BudgetDepasse, match="sous"):
        Q.verifier_budget(10.0, Q.SOLDE_PLANCHER + 14.0, 0.0)          # 3 014 - 15 < 3 000
    with pytest.raises(Q.BudgetDepasse, match="budget du jour"):
        Q.verifier_budget(10.0, 20_000.0, Q.BUDGET_JOUR - 10.0)
    with pytest.raises(Q.BudgetDepasse, match="plafond"):
        Q.verifier_budget(80.0, 20_000.0, 0.0)                         # 120 > 100 par appel
    with pytest.raises(Q.BudgetDepasse, match="inconnu"):
        Q.verifier_budget(10.0, None, 0.0)
    with pytest.raises(Q.BudgetDepasse, match="devis absent"):
        Q.verifier_budget(None, 20_000.0, 0.0)


def test_solde_connu_prend_le_plus_bas(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps({"solde_pot": 13_000.5}) + "\n" + json.dumps({"solde_pot": None}) + "\n")
    b.write_text(json.dumps({"solde_pot": 11_055.5}) + "\n")
    assert Q.solde_connu([a, b]) == (11_055.5, str(b))
    assert Q.solde_connu([]) == (None, "")


def test_normaliser_formats_long_et_large():
    from kit.carbon_arc_mcp import tableau_markdown
    longue = Q.normaliser(tableau_markdown(TABLE_LONGUE))
    assert set(longue["ticker"]) == {"AAPL", "MSFT"}
    assert longue.loc[longue["ticker"] == "AAPL", "depense"].iloc[0] == pytest.approx(3.33839e6 + 1.32336e6)
    assert longue.loc[longue["ticker"] == "MSFT", "depense"].iloc[0] == pytest.approx(1000.5)
    large = Q.normaliser(tableau_markdown(TABLE_LARGE))
    assert len(large) == 4 and set(large["ticker"]) == {"CAG", "KDP"}
    assert large.loc[(large["ticker"] == "KDP") & (large["date"] == "2025-09-20"), "depense"].iloc[0] == pytest.approx(947354.38)


def test_fenetres_pos_couvrent_le_jour_et_son_annee_precedente():
    (a0, a1), (r0, r1) = Q.fenetres(Q.SOURCES["pos"], "2026-10-28")
    jour, avant = pd.Timestamp("2026-10-28"), pd.Timestamp("2026-10-28") - pd.Timedelta(days=364)
    assert pd.Timestamp(r0) <= jour - pd.Timedelta(days=27) and r1 == "2026-10-28"
    assert pd.Timestamp(a0) <= avant - pd.Timedelta(days=27) and pd.Timestamp(a1) >= avant
    assert len(Q.fenetres(Q.SOURCES["carte"], "2026-10-28")) == 1


def test_sens_alerte_contre_la_position():
    poids = pd.Series([0.01, -0.01, 0.01, -0.01])
    z28 = pd.Series([-2.5, 2.5, 2.5, -2.5])
    z7 = pd.Series([0.0, 0.0, -3.0, 0.0])
    a = Q.sens_alerte(poids, z28, z7)
    assert a["contre"].tolist() == [True, True, False, False]
    assert a["contre_7j"].tolist() == [False, False, True, False]
    assert a["score_contre"].tolist() == [2.5, 2.5, -2.5, -2.5]


def test_croissance_apparie_retire_le_panel():
    a = pd.Series({"A": 200.0, "B": 400.0, "C": np.nan})
    b = pd.Series({"A": 100.0, "B": 200.0, "C": 50.0})
    g = Q.croissance_apparie(a, b)
    assert g["A"] == pytest.approx(0.0) and g["B"] == pytest.approx(0.0) and math.isnan(g["C"])
    g = Q.croissance_apparie(pd.Series({"A": 50.0, "B": 200.0}), pd.Series({"A": 100.0, "B": 200.0}))
    assert g["A"] == pytest.approx(math.log(0.5) - math.log(250 / 300))


def test_z_negatif_quand_la_depense_s_effondre():
    jours = pd.date_range("2022-01-01", "2026-10-25", freq="D")
    rng = np.random.default_rng(0)
    # 40 titres : avec le total apparié (méthode demand_surprise), l'effondrement de A pèse 1/40 sur la part des autres
    base = {t: 1000 * (1 + 0.05 * rng.standard_normal(len(jours))) for t in ["A", "B"] + [f"T{i}" for i in range(38)]}
    base["A"] = np.where(jours > pd.Timestamp("2026-09-27"), base["A"] * 0.4, base["A"])
    quot = pd.concat([pd.DataFrame({"date": jours, "ticker": t, "depense": v}) for t, v in base.items()])
    fin = Q.dernier_jour_complet(quot)
    assert fin == pd.Timestamp("2026-10-25")
    g = Q.croissances_recentes(quot, fin)
    q = quot.copy()
    q["semaine"] = q["date"] + pd.to_timedelta((4 - q["date"].dt.day_of_week) % 7, unit="D")
    X = q.groupby(["semaine", "ticker"])["depense"].sum().unstack()
    X = X.reindex(pd.date_range(X.index.min(), X.index.max(), freq="W-FRI"))
    hist = {k: Q.croissances_hebdo(X, k) for k in (1, 4)}
    z = Q.zscores(g, hist, fin)
    assert z.loc["A", "z28"] < -5 and z.loc["A", "z7"] < -5
    assert abs(z.loc["B", "z28"]) < 3


class FauxDevis:
    def __init__(self, prix=10.0):
        self.prix = prix

    def construire_framework(self, entites, insight_id, filtres, agregat):
        return {"entities": entites, "insight": insight_id}

    def devis(self, fw):
        return {"price": self.prix, "used_rows_count": 100, "valid": True, "last_reinstated_timestamp": "2026-10-13",
                "reinstatement_reason": "Vendor Reinstatement", "table_max_date": "2026-10-25"}


class FauxMCP:
    def __init__(self, prix=6.0, solde=11_000.0):
        self.appels, self.prix, self.solde, self._session = [], prix, solde, "s"

    def framework(self, *args, **kw):
        self.appels.append((args, kw))
        return json.dumps({"data": TABLE_LONGUE, "metadata": {"price": self.prix, "balance": self.solde}})


@pytest.fixture
def isole(tmp_path, monkeypatch):
    monkeypatch.setattr(Q, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(Q, "MANIFESTE", tmp_path / "manifeste.jsonl")
    monkeypatch.setattr(Q, "CONSOMMATION", tmp_path / "consommation.jsonl")
    monkeypatch.setattr(Q, "REGISTRE", tmp_path / "registre.jsonl")
    livre = pd.DataFrame({"date": ["2026-08-05"] * 2, "ticker": ["AAPL", "MSFT"], "nom": ["Apple", "Microsoft"],
                          "poids": [0.01, -0.02], "valeur": [1.0, -2.0], "permno": [np.nan, np.nan]})
    monkeypatch.setattr(Q, "book", lambda *a, **k: livre)
    corr = pd.DataFrame({"ticker": ["AAPL", "MSFT"], "carc_id": [44, 45]})
    monkeypatch.setattr(Q, "couverture", lambda b, s: b.merge(corr, on="ticker"))
    return tmp_path


def test_rien_n_est_achete_sous_le_plancher(isole, monkeypatch):
    monkeypatch.setattr(Q, "solde_connu", lambda: (Q.SOLDE_PLANCHER + 5.0, "journal"))
    mcp = FauxMCP()
    bilan = Q.telecharger(["carte"], "e1", client=FauxDevis(10.0), mcp=mcp)
    assert mcp.appels == [] and bilan["appels"] == []
    assert "sous" in bilan["refus"][0]["raison"]
    assert not Q.MANIFESTE.exists() and not Q.CONSOMMATION.exists()


def test_budget_du_jour_arrete_les_appels(isole, monkeypatch):
    monkeypatch.setattr(Q, "solde_connu", lambda: (20_000.0, "journal"))
    Q.ajouter_ligne(Q.CONSOMMATION, {"jour": Q.jour_montreal(), "prix_reel": Q.BUDGET_JOUR - 5.0})
    mcp = FauxMCP()
    bilan = Q.telecharger(["carte", "pos"], "e1", client=FauxDevis(10.0), mcp=mcp)
    assert mcp.appels == [] and len(bilan["refus"]) == 3        # carte, puis les deux fenêtres du POS


def test_archive_manifeste_et_relecture(isole, monkeypatch):
    monkeypatch.setattr(Q, "solde_connu", lambda: (20_000.0, "journal"))
    mcp = FauxMCP(prix=6.0, solde=11_000.0)
    bilan = Q.telecharger(["carte"], "e1", client=FauxDevis(10.0), mcp=mcp)
    assert len(mcp.appels) == 1 and bilan["solde_apres"] == 11_000.0 and bilan["depense_jour_apres"] == 6.0
    man = Q.lire_jsonl(Q.MANIFESTE)[0]
    f = Q.ARCHIVE / man["fichier"]
    assert Q.sha256_fichier(f) == man["sha256_fichier"] and man["version"]["last_reinstated_timestamp"] == "2026-10-13"
    env = json.load(gzip.open(f, "rt", encoding="utf-8"))
    assert env["quand"] == man["quand_telechargement"] and "reponse_brute" in env
    conso = Q.lire_jsonl(Q.CONSOMMATION)[0]
    assert conso["prix_reel"] == 6.0 and conso["solde_pot"] == 11_000.0 and conso["lignes_tableau"] == 2
    lu = Q.reponses_archivees(Q.MANIFESTE, Q.ARCHIVE)
    assert set(lu) == {"carte"} and len(lu["carte"][1]) == 2
    f.write_bytes(f.read_bytes() + b"x")                      # une archive modifiée est refusée
    with pytest.raises(ValueError, match="empreinte"):
        Q.reponses_archivees(Q.MANIFESTE, Q.ARCHIVE)


def test_prix_reel_au_dessus_du_devis_arrete_la_suite(isole, monkeypatch):
    monkeypatch.setattr(Q, "solde_connu", lambda: (20_000.0, "journal"))
    mcp = FauxMCP(prix=40.0)                                  # devis majoré : 15
    bilan = Q.telecharger(["carte", "pos"], "e1", client=FauxDevis(10.0), mcp=mcp)
    assert len(mcp.appels) == 1 and bilan["refus"][-1]["source"] == "suite"


def test_question_carte_du_copilote_et_ses_huit_questions():
    from kit import copilote as CP
    assert CP.question_carte(CP.QUESTION_CARTE)
    assert CP.question_carte("what does carbon arc say on our longs")
    assert not any(CP.question_carte(q) for q in CP.DEMO)
