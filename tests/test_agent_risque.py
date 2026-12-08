"""Couche de risque agentique de f-271-SB (kit.agent_risque, docs/agent-risque.md) : contrôles sans appel au modèle.

(a) Désactivée par défaut : config.AGENT_RISQUE_F271 et params_f271() à None, le gel ne bouge pas.
(b) Multiplicateurs : tous à 1, la cible est celle de f-271-SB ; un zéro retire la ligne et la jambe garde sa taille.
(c) Dossier anonyme : champs fixés, rangs de 0 à 100, ni année, ni $, ni ticker ; chaque prompt gardé en cache passe
    le même contrôle, ainsi que le prompt système.
(d) Règle fixe, placebo reproductible, largeur protégée par le code, lecture des réponses.
(e) Agent : cache rejoué sans appel, dégradation propre (échec, mauvais modèle, sortie illisible -> 1), budget.
(f) Point dans le temps : une source datée du jour de formation ou après est refusée.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kit import agent_risque as AR
from kit import config as C
from kit import contraintes_finale as CF
from kit import controles as K
from kit import pipeline_modeles as PM

NJ = 600


def _contexte(graine: int = 0) -> dict:
    rng = np.random.default_rng(graine)
    sect = np.array([10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60], dtype=np.int16)[rng.integers(0, 11, NJ)]
    me = np.where(rng.uniform(size=NJ) < 0.85, 5e4, 100.0)
    return {"formation": True, "seance": 300, "date": pd.Timestamp("2019-03-01"), "fin_info": 299,
            "signal": rng.normal(0, 1, NJ), "beta_ex_ante": rng.uniform(0.5, 1.5, NJ), "styles": rng.normal(0, 1, (NJ, 4)),
            "me_formation": me, "me_eom": me, "adv": np.full(NJ, 1e10), "vol": rng.uniform(0.01, 0.04, NJ),
            "groupe": np.zeros(NJ, dtype=np.int8), "cote": np.ones(NJ, dtype=bool), "univers": np.ones(NJ, dtype=bool),
            "secteur": sect}


def _annoter(ctx: dict, graine: int = 1) -> dict:
    rng = np.random.default_rng(graine)
    ar = {"rotation": rng.uniform(0, 1, NJ), "momentum": rng.normal(0, 0.3, NJ), "hausse_rotation": rng.uniform(0.5, 2, NJ),
          "vol_21": rng.uniform(0.1, 0.6, NJ), "vol_252": rng.uniform(0.2, 0.4, NJ), "ret_21": rng.normal(0, 0.1, NJ),
          "ret_63": rng.normal(0, 0.2, NJ), "seances_publication": rng.integers(0, 60, NJ).astype(float),
          "dates_max": {"panel": pd.Timestamp("2019-02-15")}}
    return {**ctx, "ar": ar}


def _pp():
    return PM.params_f271()


# (a) ---------------------------------------------------------------------------------------------------------------

def test_desactivee_par_defaut():
    assert C.AGENT_RISQUE_F271 is None
    assert C.ParamsPortefeuille().agent_risque is None
    assert PM.params_f271().agent_risque is None
    with pytest.raises(ValueError):
        PM.params_f271(None, agent_risque="regle")         # la couche demande le plafond sectoriel


# (b) ---------------------------------------------------------------------------------------------------------------

def test_multiplicateurs_a_un_redonnent_la_cible():
    ctx, pp = _contexte(), _pp()
    w0, _ = CF.cibles_plafonnees(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04)
    w1, _ = CF.cibles_plafonnees(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04, mult=np.ones(NJ))
    np.testing.assert_array_equal(w0, w1)


def test_zero_retire_la_ligne_et_jambe_gardee():
    ctx, pp = _contexte(), _pp()
    w0, _ = CF.cibles_plafonnees(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04)
    longs, shorts = np.flatnonzero(w0 > 0), np.flatnonzero(w0 < 0)
    m = np.ones(NJ)
    m[longs[:3]] = 0.0
    m[shorts[:2]] = 0.5
    w1, _ = CF.cibles_plafonnees(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04, mult=m)
    assert (w1[longs[:3]] == 0).all()
    assert (w1 != 0).sum() == (w0 != 0).sum() - 3
    assert abs(np.abs(w1).sum() - np.abs(w0).sum()) < 1e-6        # brut gardé ; la visée du bêta répartit les jambes
    assert abs(w1[w1 > 0].sum() - w0[w0 > 0].sum()) < 0.01
    assert np.abs(w1).max() <= C.MANDAT.poids_max + 1e-12


def test_table_et_cible_de_la_couche():
    ctx, pp = _annoter(_contexte()), _pp()
    w0, _ = CF.cibles_plafonnees(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04)
    t = AR.table_lignes(ctx, w0, np.zeros(NJ), 1e9, pp)
    assert len(t) == (w0 != 0).sum()
    assert set(AR.COLONNE.values()) <= set(t.columns)
    assert (t.loc[t["cote"] == "long", ["encombre", "train", "squeeze"]].sum() == 0).all()   # gardes des shorts
    assert (t["n_declencheurs"] == t[list(AR.COLONNE.values())].sum(axis=1)).all()
    pub = t["seances_publication"].between(0, AR.SEUILS["resultats_seances"])
    assert (t["resultats"] == pub).all()
    c = AR.Regle("regle")
    w1, info = AR.cibles_couche(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04, couche_=c)
    d = t[t["n_declencheurs"] > 0]
    assert len(c.journal) == len(d) and c.formations[0]["declenchees"] == len(d)
    if len(d):
        assert not np.array_equal(w0, w1)
    n = AR.Neutre("neutre")
    w2, _ = AR.cibles_couche(ctx, np.zeros(NJ), 1e9, pp, L=0.10, b_vise=0.04, couche_=n)
    np.testing.assert_array_equal(w0, w2)


# (c) ---------------------------------------------------------------------------------------------------------------

def _ligne() -> pd.Series:
    return pd.Series({"cote": "short", "secteur": 55, "declencheurs": "train+squeeze", "signal_centile": 2.6,
                      "rang_jambe": 12, "n_jambe": 135, "taille_centile": 88.2, "poids": -0.0071,
                      "jours_volume": 0.11, "poids_actuel": -0.006, "vol_21_centile": 91.0, "vol_252_centile": 70.4,
                      "vol_ratio_centile": 95.3, "ret_21_centile": 99.1, "ret_63_centile": 99.6,
                      "momentum_centile": 97.0, "rotation_centile": 96.2, "hausse_rotation_centile": 93.0,
                      "beta_centile": 60.0, "seances_publication": 15.0})


def test_dossier_anonyme_relatif():
    d = AR.dossier(_ligne())
    assert tuple(d) == AR.CHAMPS_DOSSIER
    assert d["conviction_percentile"] == 97 and d["flags"] == ["short_after_rally", "squeeze_risk"]
    for k, v in d.items():
        if k.endswith("_percentile"):
            assert 0 <= v <= 100
    assert AR.controler_texte(AR.texte_dossier(d), {"VST", "NRG", "A", "GME"}) == []


def test_controle_texte_trouve_annee_dollar_ticker():
    pb = AR.controler_texte('{"note": "VST rose in 2024 by $5"}', {"VST"})
    assert "ticker VST" in pb and "année 2024" in pb and "symbole $" in pb
    assert AR.controler_texte('{"x": "of 135", "y": 252}', {"OF"}) == []


def _tickers() -> set[str] | None:
    try:
        from kit import donnees as D
        return set(D.panel()["ticker"].dropna().astype(str).unique())
    except Exception:
        return None


def test_prompts_envoyes_sans_date_ni_identifiant():
    tickers = _tickers()
    if tickers is None:
        pytest.skip("panel absent : tickers inconnus")
    assert AR.controler_texte(AR.SYSTEME, tickers) == []
    n = 0
    for f in sorted(AR.CACHE_AGENT.glob("claude-*.jsonl")):
        for ligne in f.read_text(encoding="utf-8").splitlines():
            e = json.loads(ligne)
            assert set(e["dossier"]) == set(AR.CHAMPS_DOSSIER), e["cle"]          # le cache trie les clés
            assert AR.controler_texte(AR.texte_dossier(e["dossier"]), tickers) == [], e["cle"]
            n += 1
    for f in sorted(AR.CACHE_AGENT.glob("prompt_systeme_*.txt")):
        assert AR.controler_texte(f.read_text(encoding="utf-8"), tickers) == [], f.name


# (d) ---------------------------------------------------------------------------------------------------------------

def _table(n: int = 6) -> pd.DataFrame:
    return pd.DataFrame({"j": np.arange(n), "cote": ["long", "short"] * (n // 2), "n_declencheurs": [1, 2, 2, 1, 1, 3][:n],
                         "rang_jambe": np.arange(1, n + 1)})


def test_regles_fixes():
    t = _table()
    m, *_ = AR.Regle("regle").multiplicateurs(t, {"seance": 5})
    assert (m == 0.75).all()
    m, *_ = AR.RegleForte("regle_forte").multiplicateurs(t, {"seance": 5})
    np.testing.assert_array_equal(m, [0.5, 0.0, 0.5, 0.5, 0.5, 0.0])


def test_placebo_reproductible():
    t = _table()
    p = np.array([0.1, 0.1, 0.2, 0.2, 0.4])
    a, *_ = AR.Placebo("placebo:x:3", p, 3).multiplicateurs(t, {"seance": 7})
    b, *_ = AR.Placebo("placebo:x:3", p, 3).multiplicateurs(t.iloc[::-1].reset_index(drop=True), {"seance": 7})
    np.testing.assert_array_equal(a, b[::-1])                 # tirage fixé par (graine, séance, titre), pas par l'ordre
    grand = pd.DataFrame({"j": np.arange(4000), "cote": "long", "n_declencheurs": 1, "rang_jambe": 1})
    m, *_ = AR.Placebo("p", p, 1).multiplicateurs(grand, {"seance": 1})
    assert abs((m == 1.0).mean() - 0.4) < 0.03 and set(np.unique(m)) <= set(AR.GRILLE)


def test_largeur_protegee_par_le_code():
    t = pd.DataFrame({"rang_jambe": [5, 1, 9, 2, 7, 3, 8]})
    m = np.array([0, 0, 0, 0, 1, 0, 0], dtype=float)
    out = AR.proteger_largeur(t, m, n_lignes=C.MANDAT.n_min + AR.MARGE_LIGNES + 2)
    assert (out == 0).sum() == 2                              # deux zéros admis, quatre remontent à 0,25
    np.testing.assert_array_equal(out[[1, 3, 5, 0]], [0.25, 0.25, 0.25, 0.25])


def test_lecture_des_reponses():
    r = AR.lire_reponse('{"decision": "REDUCE_0.50", "reason_code": "earnings_soon", "confidence": "high", "reason": "x"}')
    assert r["multiplicateur"] == 0.5 and r["statut"] == "ok" and r["confiance"] == "high"
    r = AR.lire_reponse('```json\n{"decision": "ABSTAIN", "reason_code": "none", "confidence": "low", "reason": "y"}\n```')
    assert r["multiplicateur"] == 1.0 and r["statut"] == "abstention"
    for texte in ('{"decision": "INCREASE_1.5"}', "pas de JSON", '{"multiplier": "0.5"}'):
        r = AR.lire_reponse(texte)
        assert r["multiplicateur"] == 1.0 and r["statut"] == "invalide"


# (e) ---------------------------------------------------------------------------------------------------------------

def _sortie_cli(decision: str, modele: str = "claude-haiku-4-5-20251001") -> dict:
    return {"result": json.dumps({"decision": decision, "reason_code": "vol_spike", "confidence": "medium",
                                  "reason": "test"}), "total_cost_usd": 0.0025, "session_id": "s",
            "modelUsage": {modele: {"inputTokens": 10}}, "usage": {"input_tokens": 10, "output_tokens": 5}}


def test_agent_cache_et_degradation(tmp_path: Path):
    appels = []

    def appel(d):
        appels.append(d)
        if d["rank_in_leg"].startswith("2 "):
            raise TimeoutError("délai")
        if d["rank_in_leg"].startswith("3 "):
            return _sortie_cli("REDUCE_0.50", modele="claude-haiku-5-5")
        return _sortie_cli("REDUCE_0.75")

    base = AR.dossier(_ligne())
    ds = [dict(base, rank_in_leg=f"{i} of 135") for i in (1, 2, 3)]
    a = AR.Agent("haiku45", dossier_cache=tmp_path, appel=appel)
    r = a.decider(ds)
    assert [e["multiplicateur"] for e in r] == [0.75, 1.0, 1.0]
    assert [e["statut"] for e in r] == ["ok", "erreur_appel", "mauvais_modele"]
    assert (tmp_path / "erreurs.jsonl").exists() and len(appels) == 3
    b = AR.Agent("haiku45", dossier_cache=tmp_path, appels=False)
    assert [e["multiplicateur"] for e in b.decider(ds)] == [0.75, 1.0, 1.0] and b.n_cache == 3   # rejeu identique
    with pytest.raises(AR.CacheAbsent):
        b.decider([dict(base, rank_in_leg="9 of 135")])
    c = AR.Agent("haiku45", dossier_cache=tmp_path, appel=appel, budget=0.0)
    with pytest.raises(AR.BudgetDepasse):
        c.decider([dict(base, rank_in_leg="8 of 135")])


def test_commande_cli_neutre():
    cmd = AR.commande_cli("claude-haiku-4-5-20251001")
    for opt in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert opt in cmd
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--model") + 1] == "claude-haiku-4-5-20251001"
    env = AR.environnement_neutre()
    assert not any(k.startswith("CLAUDE") for k in env) and env["NILA_SANS_VEILLE"] == "1"
    assert "mcgill" not in str(AR.DOSSIER_NEUTRE) and "Nextcloud/brain" not in str(AR.DOSSIER_NEUTRE)


# (f) ---------------------------------------------------------------------------------------------------------------

def test_fuites_refusees():
    dates = pd.DatetimeIndex(["2019-02-28", "2019-03-01"])
    ok = {"dates": dates, "formations": {1: {"ar": {"dates_max": {"panel": pd.Timestamp("2019-02-15"),
                                                                    "rendements_quotidiens": dates[0]}}}}}
    assert AR.verifier_fuites(ok) == 2
    mauvais = {"dates": dates, "formations": {1: {"ar": {"dates_max": {"depots_8k_202": pd.Timestamp("2019-03-01")}}}}}
    with pytest.raises(K.Violation):
        AR.verifier_fuites(mauvais)


def test_fenetre_de_rendements_sans_la_seance_de_formation():
    R = np.zeros((40, 2), dtype=np.float32)
    R[30, :] = 0.5                                             # séance de formation f = 30 : jamais lue
    vol, comp, obs = AR.rendements_fenetre(R, 30, 21)
    assert (comp == 0).all() and (obs == 21).all()
