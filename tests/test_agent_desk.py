"""Tests du desk agentique : cache et contrôles (agent_desk), dossier du Constraint Reviewer, règle de l'Explainer.

Aucun appel au modèle : la route CLI est remplacée par une fonction qui échoue si on l'appelle.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kit import agent_contraintes as AC
from kit import agent_desk as AD
from kit import agent_explainer as AE
from kit import config as C


# --- agent_desk --------------------------------------------------------------------------------------------------------

def test_empreinte_ne_depend_pas_de_l_ordre_des_cles():
    a = {"modele": "m", "message": "x", "schema": {"b": 1, "a": 2}}
    b = {"schema": {"a": 2, "b": 1}, "message": "x", "modele": "m"}
    assert AD.empreinte(a) == AD.empreinte(b)
    assert AD.empreinte(a) != AD.empreinte({**a, "message": "y"})


def test_chiffres_non_verifies():
    dossier = {"cost_bp": 0.28, "net": -14.4, "texte": "Utilities -20.0%", "tc": 1084.2, "rank_among_68_months": 3}
    assert AD.chiffres_non_verifies("costs 0.28 bp, from -14.4% (-20.0% in full), 1,084.2 bp, 68 months", dossier) == []
    assert AD.chiffres_non_verifies("costs 0.31 bp", dossier) == ["0.31"]
    assert AD.chiffres_non_verifies("three sectors, 5 names, in 2024", dossier) == []      # petits entiers, années
    assert AD.chiffres_non_verifies("3.36 bp a year", {"c": 0.28}) == []                    # ×12 : coût annualisé


def test_lire_nombre():
    assert AD.lire_nombre("1,084.2") == (1084.2, 1)
    assert AD.lire_nombre("0,04") == (0.04, 2)
    assert AD.lire_nombre("−3.86") == (-3.86, 2)


def test_phrases():
    assert AD.phrases("One. Two? Three! ") == 3
    assert AD.phrases("Beta moved from 0.058 to 0.04. Done.") == 2


def requete_test():
    return {"consignes": "c", "message": "m", "schema": {"type": "object"}}


def test_appeler_relit_le_cache_sans_appel(tmp_path, monkeypatch):
    def interdit(*a, **k):
        raise AssertionError("le modèle ne doit pas être appelé")
    monkeypatch.setattr(AD, "appel_cli", interdit)
    monkeypatch.setattr(AD, "appel_api", interdit)
    cache = tmp_path / "cache" / "reponses.jsonl"
    r = requete_test()
    cle = AD.empreinte({"modele": AD.MODELE, "effort": AD.EFFORT, "consignes": r["consignes"], "message": r["message"],
                        "schema": r["schema"]})
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"cle": cle, "reponse": {"ok": 1}, "cout_usd": 0.02}) + "\n", encoding="utf-8")
    e = AD.appeler(r["consignes"], r["message"], r["schema"], cache, budget_usd=1.0)
    assert e["depuis_cache"] and e["reponse"] == {"ok": 1}


def test_appeler_ajoute_au_cache_et_respecte_le_budget(tmp_path, monkeypatch):
    appels = []

    def faux_cli(requete, dossier, delai=300.0):
        appels.append(requete["message"])
        return {"ok": len(appels)}, {"route": "cli", "cout_usd": 0.5, "usage": {}}
    monkeypatch.setattr(AD, "appel_cli", faux_cli)
    cache = tmp_path / "reponses.jsonl"
    r = requete_test()
    e1 = AD.appeler(r["consignes"], "a", r["schema"], cache, budget_usd=2.0)
    e2 = AD.appeler(r["consignes"], "a", r["schema"], cache, budget_usd=2.0)
    assert not e1["depuis_cache"] and e2["depuis_cache"] and len(appels) == 1
    assert AD.depense(cache) == pytest.approx(0.5)
    AD.appeler(r["consignes"], "b", r["schema"], cache, budget_usd=2.0)          # 1,00 $ dépensé
    with pytest.raises(AD.BudgetDepasse):
        AD.appeler(r["consignes"], "c", r["schema"], cache, budget_usd=1.2)


def test_appeler_lot_n_arrete_pas_sur_un_echec(tmp_path, monkeypatch):
    def faux_cli(requete, dossier, delai=300.0):
        if requete["message"] == "panne":
            raise RuntimeError("CLI code 1")
        return {"ok": 1}, {"route": "cli", "cout_usd": 0.01, "usage": {}}
    monkeypatch.setattr(AD, "appel_cli", faux_cli)
    cache = tmp_path / "reponses.jsonl"
    taches = [{"consignes": "c", "message": m, "schema": {}, "cache": cache, "budget_usd": 5.0, "meta": {"date": m}}
              for m in ("a", "panne", "b")]
    out = AD.appeler_lot(taches)
    assert [("erreur" in e) for e in out] == [False, True, False]
    assert out[1]["date"] == "panne"


# --- Constraint Reviewer -------------------------------------------------------------------------------------------------

def contexte_synthetique(n=60, graine=1):
    rng = np.random.default_rng(graine)
    return {"date": pd.Timestamp("2025-11-03"), "seance": 10, "signal": rng.normal(0, 0.01, n),
            "univers": np.ones(n, dtype=bool), "beta_ex_ante": rng.normal(1, 0.2, n),
            "styles": rng.normal(0, 1, (n, 4)), "secteur": np.repeat([10, 20, 55], n // 3).astype(np.int16),
            "adv": np.full(n, 5e8), "vol": np.full(n, 0.02), "groupe": np.zeros(n, dtype=np.int8),
            "me_formation": np.full(n, 5e3), "me_eom": np.full(n, 5e3)}


def fausse_cible(ctx, w0, nav, pp, m=C.MANDAT, L=np.inf, b_vise=0.0):
    """Livre jouet : longs et shorts fixes ; le plafond rabote le secteur 55, le bêta visé décale un long."""
    n = len(ctx["signal"])
    w = np.zeros(n)
    w[:10], w[-10:] = 0.08, -0.08
    w[40:45] = -0.03                                    # secteur 55 à -0,95 avant plafond
    if np.isfinite(L):
        w[40:45] = -0.01
    if b_vise:
        w[0] += 0.01
    return w, {"secteur_max_avant": 0.95}


def test_dossier_shapley_somme_a_l_ecart(monkeypatch):
    ctx = contexte_synthetique()
    pp = replace(C.ParamsPortefeuille(), max_jours_adv=0.25)
    w0 = np.zeros(len(ctx["signal"]))
    final, info = fausse_cible(ctx, w0, 1e9, pp, L=0.10, b_vise=0.04)
    r = {"ctx": ctx, "w_actuel": w0, "nav": 1e9, "pp": pp, "m": C.MANDAT, "L": 0.10, "b_vise": 0.04,
         "cible": final, "info": info}
    jour = pd.DataFrame({"r_net": [0.0] * 30, "spx": np.linspace(-0.01, 0.01, 30)},
                        index=pd.bdate_range("2025-09-01", periods=30))
    lv = AC.livres(r, cible=fausse_cible)
    assert set(lv) >= {"final", "propose", "plafond_seul", "beta_seul", "libre_5pc", "libre_adv", "cible_pleine"}
    monkeypatch.setattr(AD, "cibles_origine", lambda: fausse_cible)
    d = AC.dossier(r, jour, "test", 1, 1)
    a, c = d["agent"], d["code"]
    assert c["cout_secteur_bp"] + c["cout_beta_bp"] == pytest.approx(c["er"]["propose"] - c["er"]["final"])
    sect = a["constraints"][0]
    assert sect["binds"] and sect["sectors_over_cap_in_proposed_book"][0]["sector"] == "Utilities"
    assert "2025" not in json.dumps(a)                   # l'agent ne voit pas la date
    assert a["constraints"][1]["binds"]                  # bêta visé non nul


# --- Explainer -----------------------------------------------------------------------------------------------------------

def test_selection_suit_la_regle():
    mois = pd.period_range("2021-01", periods=68, freq="M")
    r = pd.Series(np.linspace(-0.04, 0.06, 68), index=mois)
    t = pd.DataFrame({"r_net": r, "bench": 0.003, "cout_trading": 0.0, "emprunt": 0.0, "nav_fin": 1e9})
    sect = np.array([10, 20, 55])
    cibles = {}
    for i, m in enumerate(mois):
        w = np.array([0.02, -0.02, 0.0])
        if i in (20, 30, 40, 50, 60):                   # cinq mouvements de 6 à 10 points dans le secteur 55
            w[2] = -(0.06 + 0.01 * (i // 10 - 2))
        cibles[m] = {"cible": w, "ctx": {"secteur": sect}}
    s = AE.selection(t, cibles)
    assert set(s[s["raison"] == "best month"].index) == set(mois[-6:])
    assert set(s[s["raison"] == "worst month"].index) == set(mois[:6])
    swing = s[s["raison"] == "largest sector swing"]
    assert len(swing) == 4 and (swing["plus_grand_mouvement_secteur"].abs() >= AE.SEUIL_SECTEUR).all()
    assert s["retenu"].sum() == 16


def test_contributions_par_mois():
    dates = pd.bdate_range("2024-01-30", periods=6)              # deux séances de janvier, quatre de février
    permnos = np.array([101, 102, 103])
    lignes = [(t, np.array([0, 2]), np.array([0.05, -0.03]), np.array([0.01, 0.02])) for t in range(6)]
    c = AE.contributions(lignes, dates, permnos, pd.Period("2024-02", "M"))
    assert list(c["permno"]) == [101, 103]
    assert c["contrib"].to_numpy() == pytest.approx([4 * 0.0005, 4 * -0.0006])
    assert list(c["jours"]) == [4, 4]
