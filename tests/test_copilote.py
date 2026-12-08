"""Tests du copilote du gérant : liste blanche, refus, reconstruction et contrôle du commentaire.

Aucun appel au modèle. Les tests qui reconstruisent le livre lisent la formation précalculée
(cache/copilote/formation_2026-08.pkl, hors git) et sont sautés quand elle manque.
"""
from __future__ import annotations

import numpy as np
import pytest

from kit import controles as K
from kit import copilote as CP


def accepte(c):
    a, r = CP.valider([c])
    assert not r, r
    return a[0]


def refuse(c) -> str:
    a, r = CP.valider([c])
    assert not a, a
    return r[0]["reason"]


# --- liste blanche ------------------------------------------------------------------------------------------------

def test_plafond_secteur_accepte_et_normalise():
    c = accepte({"param": "sector_cap", "sector": "Utilities", "value": 0.05})
    assert c == {"param": "sector_cap", "value": 0.05, "sector": 55}
    assert accepte({"param": "Sector_Cap", "sector": "tech", "value": 0.08})["sector"] == 45
    assert accepte({"param": "sector_cap", "sector": "all", "value": 0.07})["sector"] == "all"


def test_chaque_parametre_dans_ses_bornes():
    for c in ({"param": "beta_target", "value": 0}, {"param": "beta_target", "value": -0.1},
              {"param": "names", "value": 200}, {"param": "names", "value": 500}, {"param": "gross", "value": 2.0},
              {"param": "style_bound", "style": "quality", "value": 0.2},
              {"param": "style_scale", "style": "earnings yield", "value": 0.5},
              {"param": "shock_sector", "sector": "most_net_short", "value": 0.2},
              {"param": "shock_style", "style": "momentum", "value": -0.15},
              {"param": "shock_market", "value": -0.1}):
        accepte(c)


@pytest.mark.parametrize("c, mot", [
    ({"param": "sector_cap", "sector": "Utilities", "value": 0.25}, "20%"),
    ({"param": "sector_cap", "sector": "Utilities", "value": 5}, "20%"),          # 5 au lieu de 0.05 : refusé, pas deviné
    ({"param": "sector_cap", "sector": "Utilities", "value": -0.01}, "between 0% and 20%"),
    ({"param": "beta_target", "value": 0.3}, "-0.10 and +0.10"),
    ({"param": "names", "value": 600}, "200 to 500"),
    ({"param": "names", "value": 150}, "200 to 500"),
    ({"param": "names", "value": 250.5}, "whole number"),
    ({"param": "gross", "value": 3.8}, "200%"),
    ({"param": "style_scale", "style": "quality", "value": 1.5}, "between 0"),
    ({"param": "shock_sector", "sector": "Energy", "value": -0.9}, "-50%"),
])
def test_refus_hors_bornes(c, mot):
    assert mot in refuse(c)


def test_refus_hors_liste_blanche_avec_la_regle_du_mandat():
    assert "5% of NAV" in refuse({"param": "single_name_weight", "ticker": "NVDA", "value": 0.30})
    assert "US$500m" in refuse({"param": "short_market_cap_floor", "value": 0})
    assert "-50% and +50%" in refuse({"param": "net_exposure", "value": 1.0})
    assert "not removed" in refuse({"param": "remove_sector_cap", "sector": "all", "value": None})
    r = refuse({"param": "rebalance_horizon_days", "value": 1})
    assert "not on the whitelist" in r and "sector_cap" in r


def test_refus_des_champs_invalides():
    assert "no usable number" in refuse({"param": "gross", "value": None})
    assert "no usable number" in refuse({"param": "gross", "value": True})
    assert "no usable number" in refuse({"param": "gross", "value": float("nan")})
    assert "unknown sector" in refuse({"param": "sector_cap", "sector": "Crypto", "value": 0.05})
    assert "unknown sector" in refuse({"param": "sector_cap", "sector": "most_net_short", "value": 0.05})
    assert "unknown sector" in refuse({"param": "shock_sector", "sector": "all", "value": 0.2})
    assert "neutrality rule" in refuse({"param": "style_bound", "style": "momentum", "value": 0.2})
    assert "unknown style" in refuse({"param": "style_scale", "style": "esg", "value": 0.5})


def test_un_refus_n_empeche_pas_les_autres_changements():
    a, r = CP.valider([{"param": "single_name_weight", "ticker": "NVDA", "value": 0.3},
                       {"param": "beta_target", "value": 0.0}, "texte libre"])
    assert [c["param"] for c in a] == ["beta_target"] and len(r) == 2


def test_parametres_du_gel_inchanges_sans_changement():
    f = {"pp": CP.C.ParamsPortefeuille(n_long=136, n_short=135), "L": 0.10, "b_vise": 0.04,
         "Z": np.zeros((3, 5)), "cible": np.zeros(3)}
    p = CP.parametres(f, [])
    assert p["pp"] == f["pp"] and p["L"] == 0.10 and p["b_vise"] == 0.04 and not p["caps"] and not p["tols"]
    p = CP.parametres(f, [{"param": "names", "value": 250}, {"param": "sector_cap", "sector": 55, "value": 0.05},
                          {"param": "gross", "value": 1.6}])
    assert p["pp"].n_long + p["pp"].n_short == 250 and p["pp"].n_long == 125 and p["pp"].brut_cible == 1.6
    assert p["caps"] == {55: 0.05} and p["L"] == 0.10


# --- commentaire : chaque nombre vérifié par le code -----------------------------------------------------------------

def dossier_factice():
    return {"question": "q", "applied_changes": ["Utilities net exposure capped at 5% of NAV"], "refused_by_code": [],
            "before": {"expected_alpha_bp_per_month": 121.25, "names": 271, "gross_pct": 190.0, "ex_ante_beta": 0.04},
            "after": {"expected_alpha_bp_per_month": 119.54, "names": 271, "gross_pct": 190.0, "ex_ante_beta": 0.04},
            "change": {"expected_alpha_bp_per_month": -1.71, "expected_alpha_change_pct_of_book": -1.4,
                       "extra_one_off_trading_cost_bp_after_minus_before": 0.5},
            "constraints_binding_after": ["Utilities at its 5% sector cap (-5.0%)"], "all_code_checks_passed": True}


def test_commentaire_au_nombre_invente_remplace_par_le_code(monkeypatch):
    rep = {"reponse": {"commentary": "Utilities is capped at 5%. Alpha falls 9.99 bp per month. Nothing else binds."},
           "modele": CP.MODELE}
    monkeypatch.setattr(CP, "demander", lambda *a, **k: rep)
    c = CP.commenter(dossier_factice())
    assert c["source"] == "code" and c["rates"] == ["9.99"]
    assert "-1.71" in c["texte"]


def test_commentaire_juste_garde(monkeypatch):
    texte = ("The code capped Utilities at 5% of NAV. Expected alpha moves by -1.71 bp per month, -1.4% of the "
             "book's, for 0.5 bp of extra trading. Utilities now binds at its 5% cap.")
    monkeypatch.setattr(CP, "demander", lambda *a, **k: {"reponse": {"commentary": texte}, "modele": CP.MODELE})
    c = CP.commenter(dossier_factice())
    assert c["source"] == CP.MODELE and c["texte"] == texte


def test_commentaire_qui_n_a_pas_trois_phrases_remplace(monkeypatch):
    texte = "The code capped Utilities at 5% of NAV. Expected alpha moves by -1.71 bp per month."
    monkeypatch.setattr(CP, "demander", lambda *a, **k: {"reponse": {"commentary": texte}, "modele": CP.MODELE})
    assert CP.commenter(dossier_factice())["source"] == "code"


def test_refus_sans_appel_au_modele(monkeypatch):
    monkeypatch.setattr(CP, "demander", lambda *a, **k: pytest.fail("aucun appel attendu"))
    d = {"question": "Put 30% in Nvidia", "applied_changes": [], "before": {"names": 271, "gross_pct": 190.0,
         "ex_ante_beta": 0.04, "expected_alpha_bp_per_month": 121.25},
         "refused_by_code": ["Single-name weights are not a copilot parameter."]}
    assert CP.commenter(d)["texte"].startswith("The code refused this request. Single-name")


# --- reconstruction sur la formation d'août 2026 -------------------------------------------------------------------

formation = pytest.mark.skipif(not CP.FORMATION.exists(), reason="formation précalculée absente (copilote preparer)")


@pytest.fixture(scope="module")
def f():
    return CP.charger()


@formation
def test_sans_changement_la_cible_du_gel_au_bit_pres(f):
    w, _ = CP.construire(f, {})
    assert np.array_equal(w, f["cible"])
    w2, _ = CP.construire(f, CP.parametres(f, []))
    assert np.array_equal(w2, f["cible"])


@formation
def test_plafond_utilities_tenu_et_mandat_verifie(f):
    prm = CP.parametres(f, [{"param": "sector_cap", "sector": 55, "value": 0.05}])
    w, _ = CP.construire(f, prm)
    assert abs(w[f["ctx"]["secteur"] == 55].sum()) <= 0.05 + 1e-3
    K.verifier_livre(w, np.where(w < 0, f["ctx"]["me_formation"], np.inf), f["ctx"]["date"])
    assert all(c["ok"] for c in CP.controler(f, w, prm))
    b = np.nan_to_num(f["ctx"]["beta_ex_ante"], nan=1.0) @ w
    assert abs(b - f["b_vise"]) < 1e-3


@formation
def test_borne_de_style_tenue(f):
    prm = CP.parametres(f, [{"param": "style_scale", "style": "quality", "value": 0.5}])
    w, _ = CP.construire(f, prm)
    q0 = f["Z"][:, 0] @ f["cible"]
    assert abs(f["Z"][:, 0] @ w) <= 0.5 * abs(q0) + CP.MARGE_PROXY


@formation
def test_choc_secteur_egal_au_net_fois_le_choc(f):
    c = {"param": "shock_sector", "sector": "most_net_short", "value": 0.2}
    m = CP.mesurer(f, f["cible"])
    s = CP.resoudre_secteur("most_net_short", m)
    assert m["secteurs"][s]["net"] == min(v["net"] for v in m["secteurs"].values())
    assert CP.choc(f, f["cible"], c, s) == pytest.approx(0.2 * m["secteurs"][s]["net"])


@formation
def test_demande_infaisable_refusee_apres_construction(f, tmp_path, monkeypatch):
    monkeypatch.setattr(CP, "CACHE_RES", tmp_path / "res.jsonl")
    r = CP.calculer([{"param": "sector_cap", "sector": "all", "value": 0.0}])
    assert r["erreur"] and "apres" not in r
    r2 = CP.calculer([{"param": "sector_cap", "sector": "all", "value": 0.0}])
    assert r2["depuis_cache"] and r2["erreur"] == r["erreur"]
