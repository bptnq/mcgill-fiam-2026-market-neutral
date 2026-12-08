"""Agent analyste : sélection des lignes, XBRL au point dans le temps, contrat de réponse, politiques (sans données)."""
import json

import numpy as np
import pandas as pd

from kit import agent_analyste as A


def test_examinees_gros_puis_nouvelles():
    cible = np.zeros(200)
    cible[:100] = np.linspace(0.02, 0.001, 100)
    cible[100:150] = -np.linspace(0.015, 0.002, 50)
    w = cible.copy()
    w[[3, 60, 61, 120, 140]] = 0.0          # 3 est parmi les 40 plus grosses ; les autres sont de nouvelles entrées
    idx = A.examinees(cible, w)
    assert len(idx) == 40 + 4
    gros = set(np.argsort(-np.abs(cible), kind="stable")[:40])
    assert set(idx[:40]) == gros
    assert set(idx[40:]) == {60, 61, 120, 140}


def test_premiere_formation_soixante_plus_grosses():
    cible = np.r_[np.linspace(0.02, 0.001, 150), -np.linspace(0.02, 0.001, 150)]
    idx = A.examinees(cible, np.zeros_like(cible))
    assert len(idx) == 60
    assert set(idx) == set(np.argsort(-np.abs(cible), kind="stable")[:60])


def faits_synthetiques():
    """Ventes trimestrielles de 100 (2019), puis 110 (2020) ; le T4 2020 seulement par l'exercice ; un fait tardif."""
    L = []
    for an, v in ((2019, 100.0), (2020, 110.0)):
        for q, (deb, fin) in enumerate((("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"))):
            L.append((1, "ventes", 0, f"{an}-{deb}", f"{an}-{fin}", v, "10-Q", f"{an}-{['05-10', '08-10', '11-10'][q]}", None))
        L.append((1, "ventes", 0, f"{an}-01-01", f"{an}-12-31", 4 * v + (20.0 if an == 2020 else 0.0), "10-K",
                  f"{an + 1}-02-20", None))
    # révision déposée après la date de la requête : ne doit pas servir
    L.append((1, "ventes", 0, "2020-07-01", "2020-09-30", 120.0, "10-Q/A", "2021-06-01", None))
    f = pd.DataFrame(L, columns=["cik", "famille", "rang", "debut", "fin", "valeur", "form", "depose", "fp"])
    for c in ("debut", "fin", "depose"):
        f[c] = pd.to_datetime(f[c])
    f["famille"] = f["famille"].astype("category")
    return f


def test_t4_par_difference_et_point_dans_le_temps():
    xb = A.Xbrl(faits=faits_synthetiques())
    e = xb.etat(1, pd.Timestamp("2021-03-01"))
    # T4 2020 = 460 - 330 = 130 contre T4 2019 = 400 - 300 = 100 : +30 % sur un an, contre T3 2020 = 110 : +18,2 %
    assert e["sales_growth_yoy_pct"] == 30.0
    assert e["sales_growth_qoq_pct"] == 18.2
    avant = xb.etat(1, pd.Timestamp("2021-01-15"))   # exercice 2020 pas encore déposé : dernier trimestre T3 2020
    assert avant["sales_growth_yoy_pct"] == 10.0
    assert avant["quarter_age_days"] == float((pd.Timestamp("2021-01-15") - pd.Timestamp("2020-09-30")).days)


def test_revision_tardive_ignoree_puis_lue():
    xb = A.Xbrl(faits=faits_synthetiques())
    assert xb.etat(1, pd.Timestamp("2021-01-15"))["sales_growth_yoy_pct"] == 10.0
    # T3 2020 révisé à 120 (connu le 2021-06-01) : T4 2020 = 460 - 340 = 120, soit +20 % sur un an
    assert xb.etat(1, pd.Timestamp("2021-07-01"))["sales_growth_yoy_pct"] == 20.0


def test_depots_retard_amendement_cloture():
    d = pd.DataFrame({"cik": [7] * 6, "accession": list("abcdef"),
                      "form": ["10-Q", "10-Q", "10-Q", "10-K", "10-Q/A", "10-Q"],
                      "date_depot": pd.to_datetime(["2020-05-10", "2020-08-10", "2020-11-10", "2021-03-01",
                                                    "2021-04-01", "2021-07-20"]),
                      "acceptation": None,
                      "date_rapport": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31",
                                                      "2020-09-30", "2021-03-31"]), "items": ""})
    m = A.Depots(d).meta(7, pd.Timestamp("2021-08-01"))
    assert m["last_periodic_report"] == "quarterly"
    assert m["days_period_end_to_filing"] == 111
    assert m["beyond_deadline"] is True
    assert m["amended_report_last_365d"] is True
    assert m["lag_vs_own_median_days"] == 111 - 41
    assert A.Depots(d).meta(7, pd.Timestamp("2020-05-01"))["last_periodic_report"] is None


def test_contrat_de_reponse():
    ids = ["L01", "L02"]
    bon = {"lines": [{"id": "L01", "thesis": "x", "questions": ["a", "b", "c"], "status": "CONFIRMED"},
                     {"id": "L02", "thesis": "y", "questions": ["a", "b", "c"], "status": "CONTRADICTED"}]}
    assert A.valider_reponse("```json\n" + json.dumps(bon) + "\n```", ids)["L02"]["status"] == "CONTRADICTED"
    for mauvais in ({**bon, "lines": bon["lines"][:1]},
                    {"lines": [bon["lines"][0], {**bon["lines"][1], "status": "SELL"}]},
                    {"lines": [bon["lines"][0], {**bon["lines"][1], "questions": ["a", "b"]}]},
                    {"lines": [bon["lines"][0], bon["lines"][0]]}):
        assert A.valider_reponse(json.dumps(mauvais), ids) is None
    assert A.valider_reponse("pas de JSON", ids) is None


def test_prompt_aveugle_et_vides():
    d = {"position": "long", "model_score_percentile": 91, "score_drivers": [],
         "fundamentals_last_quarter": {"sales_growth_yoy_pct": None}, "filings": {"beyond_deadline": False},
         "alt_data": {"card_spend_13w_vs_year_ago": "not covered"}}
    p = A.prompt_lot(["L01"], [d])
    assert '"n/a"' in p and "null" not in p
    import re
    assert not re.search(r"(19|20)\d\d-\d\d", p)


def test_placebo_deterministe_et_meme_nombre():
    perm = np.arange(1000, 1300)
    w0 = np.r_[np.linspace(0.02, 0.001, 150), -np.linspace(0.02, 0.001, 150)]
    ctx = {"seance": 812, "date": pd.Timestamp("2017-03-01")}
    a = A.Politique("placebo:0", perm, comptes={812: 7}).choisir(ctx, w0, w0.copy())
    b = A.Politique("placebo:0", perm, comptes={812: 7}).choisir(ctx, w0, w0.copy())
    c = A.Politique("placebo:3", perm, comptes={812: 7}).choisir(ctx, w0, w0.copy())
    assert len(a) == 7 and np.array_equal(a, b) and not np.array_equal(a, c)
    assert set(a) <= set(A.examinees(w0, w0))


def test_agent_ne_plafonne_que_contradicted_du_meme_cote():
    perm = np.arange(1000, 1300)
    w0 = np.r_[np.linspace(0.02, 0.001, 150), -np.linspace(0.02, 0.001, 150)]
    st = {(5, 1000): (1, "CONTRADICTED"), (5, 1001): (1, "CONFIRMED"), (5, 1150): (1, "CONTRADICTED"),
          (5, 1151): (-1, "CONTRADICTED")}
    pol = A.Politique("agent", perm, statuts=st)
    caps = pol.choisir({"seance": 5, "date": pd.Timestamp("2018-01-02")}, w0, w0.copy())
    assert list(caps) == [0, 151]     # 1150 est short dans le livre : le statut d'un long ne s'applique pas
    assert pol.journal[5]["couvertes"] == 3
