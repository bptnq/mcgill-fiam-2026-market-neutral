"""Poche POS : F1 POS de T135 (croissance sur un an des ventes en supérettes, CA0029) en poche de 12 à 30 noms.

Règle dans `sorties/poche_pos/REGLE.md`, committée avant tout calcul. La variable a été repérée après la lecture T135 :
tout résultat 2021-2026 est dans l'échantillon au sens de la sélection, et le millésime n'est pas point dans le temps.
Rien n'entre dans le book. Statistique pure, aucun modèle de langage. Étapes :

    PYTHONPATH=src uv run python -m kit.poche_pos validation   # 2020 (déjà lu par T135) et blocs de validation de P3
    PYTHONPATH=src uv run python -m kit.poche_pos choix        # écrit choix.json, à committer avant le test
    PYTHONPATH=src uv run python -m kit.poche_pos test         # lecture unique 2021-2026, refuse une seconde fois
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import couts as CO
from . import demand_surprise as DS

SORTIE = C.SORTIES / "poche_pos"
CACHE = C.CACHE / "poche_pos"
VARIABLE = "F1_pos"
N_MIN = 12                 # titres couverts au moins pour tenir une poche
SEUIL_P1 = 45              # à partir de 45 couverts, P1 prend les 15 premiers ; sinon le tiers supérieur
N_P1 = 15
PART_POCHE = 0.05          # P3 : part de la VL confiée à P2
CAPITAL_POCHE = PART_POCHE * C.MANDAT.capital_initial
PLANCHER = C.MANDAT.plancher_short_me
SORTIE_SANS_PANEL_LONG = -0.30   # hypothèse prudente du moteur quand le rendement de sortie manque
TIRAGES = 10_000
BLOC = 3
GRAINE = 20261028
DEBUT_2020 = pd.Timestamp("2020-01-31")
DERNIERE_DECISION_2020 = pd.Timestamp("2020-11-30")
FIN_2020 = pd.Timestamp("2020-12-31")
DERNIERE_DECISION_TEST = pd.Timestamp("2026-07-31")
FIN_TEST = pd.Timestamp(C.FIN_OOS)
SERIES_GEL = {p: C.SORTIES / "rendu_f271" / f"serie_{p}.csv" for p in ("v1718", "v1920", "test")}
POSITIONS_GEL = C.SORTIES / "rendu_f271" / "positions.csv"


# --------------------------------------------------------------------------- sélection

def selection(f1: np.ndarray, masque: np.ndarray, permnos: np.ndarray) -> dict:
    """Indices des couverts, de P1, des longs et des shorts de P2 ; vide si moins de N_MIN couverts.

    Classement décroissant de F1 POS brut, égalités départagées par PERMNO croissant."""
    idx = np.where(masque & ~np.isnan(f1))[0]
    N = len(idx)
    vide = np.array([], dtype=np.int64)
    if N < N_MIN:
        return {"N": N, "couverts": idx, "p1": vide, "longs": vide, "courts": vide}
    ordre = idx[np.lexsort((permnos[idx], -f1[idx]))]
    n3 = N // 3
    p1 = ordre[:N_P1] if N >= SEUIL_P1 else ordre[:n3]
    return {"N": N, "couverts": idx, "p1": p1, "longs": ordre[:n3], "courts": ordre[N - n3:]}


def poids(sel: dict, nJ: int, ctx: dict) -> dict[str, np.ndarray]:
    """Poids en fraction du capital de chaque poche : P1, B (référence équipondérée des couverts), P2."""
    w = {k: np.zeros(nJ) for k in ("P1", "B", "P2")}
    if len(sel["p1"]):
        w["P1"][sel["p1"]] = 1.0 / len(sel["p1"])
        w["B"][sel["couverts"]] = 1.0 / len(sel["couverts"])
        c = sel["courts"]
        trop_petit = (ctx["me_formation"][c] < PLANCHER) | (ctx["me_eom"][c] < PLANCHER) | ~np.isfinite(ctx["me_eom"][c])
        if trop_petit.any():
            raise ValueError("short sous le plancher de 500 M$ : la règle l'interdit")
        w["P2"][sel["longs"]] = 1.0 / len(sel["longs"])
        w["P2"][c] = -1.0 / len(c)
    return w


# --------------------------------------------------------------------------- simulation d'une poche

class Poche:
    """Poche en dollars, positions qui dérivent entre deux formations, comptabilité du moteur."""

    def __init__(self, prep: dict, capital: float, frais: bool = True):
        self.prep = prep
        self.R = prep.get("R_total", prep["R"])
        self.rf = prep["bm"]["rf"].to_numpy()
        self.der = prep["derniere"]
        self.sortie = prep["sortie"]
        nJ = self.R.shape[1]
        self.h = np.zeros(nJ)
        self.nav = float(capital)
        self.frais = frais
        self.pc = C.ParamsCouts()
        self.adv_c = np.full(nJ, np.nan)
        self.vol_c = np.full(nJ, np.nan)
        self.grp_c = np.full(nJ, 4, dtype=np.int8)
        self.groupe = np.full(nJ, 4, dtype=np.int8)

    def former(self, w: np.ndarray, ctx: dict, capital: float | None = None) -> dict:
        """Échange vers les poids w (fraction du capital) à la clôture de la formation ; coût déduit de la VL."""
        if capital is not None:
            self.nav = float(capital)
        cible = w * self.nav
        dw = np.abs(cible - self.h)
        adv_ok = np.isfinite(ctx["adv"]) & (ctx["adv"] > 0)
        med = float(np.nanmedian(ctx["adv"][adv_ok])) if adv_ok.any() else 1.0
        adv = np.where(adv_ok, ctx["adv"], np.where(np.isfinite(self.adv_c), self.adv_c, med))
        vol = np.where(adv_ok, ctx["vol"], np.where(np.isfinite(self.vol_c), self.vol_c, ctx["vol"]))
        grp = np.where(adv_ok, ctx["groupe"], self.grp_c).astype(np.int8)
        cout = float(CO.cout_ordres(dw, adv, vol, grp, self.pc).sum()) if self.frais else 0.0
        rotation = 0.5 * float(dw.sum()) / self.nav if self.nav > 0 else 0.0
        tenus = cible != 0
        self.adv_c = np.where(tenus, adv, np.nan)
        self.vol_c = np.where(tenus, vol, np.nan)
        self.grp_c = np.where(tenus, grp, 4).astype(np.int8)
        self.groupe = grp
        self.h = cible.copy()
        self.nav -= cout
        return {"cout": cout, "rotation": rotation}

    def seance(self, t: int) -> dict:
        """Une séance : rendement total, sortie des radiées, cash au taux sans risque, emprunt sur les shorts."""
        r = self.R[t].astype(np.float64)
        sort = (self.der + 1 == t) & (self.h != 0)
        if sort.any():
            rs = self.sortie[sort]
            r[sort] = np.where(np.isfinite(rs), rs, np.where(self.h[sort] > 0, SORTIE_SANS_PANEL_LONG, 0.0))
        r = np.where(np.isfinite(r), r, 0.0)
        cash = self.nav - self.h.sum()
        brut = float(self.h @ r) + cash * self.rf[t]
        emprunt = 0.0
        if self.frais and (self.h < 0).any():
            taux = CO.taux_par_groupe(self.pc.emprunt)[self.groupe]
            emprunt = float(np.sum(np.where(self.h < 0, -self.h, 0.0) * taux) / 252.0)
        avant = self.nav
        self.nav = self.nav + brut - emprunt
        self.h = self.h * (1.0 + r)
        self.h[sort | (self.der < t)] = 0.0
        return {"nav_avant": avant, "brut": brut, "emprunt": emprunt}


def fins(ctxs: dict, coupe: pd.Timestamp) -> dict[int, int]:
    """Dernière séance de détention de chaque formation : la formation suivante, coupée à `coupe`."""
    f_de = DS.fins_fenetres(ctxs, coupe)
    return {fo["f"]: fi[DS.HORIZON_REF] for fo, fi in zip(ctxs["formations"], f_de)}


def simuler(ctxs: dict, var: pd.DataFrame, eoms: list, coupe: pd.Timestamp, frais: bool = True,
            capital: float = CAPITAL_POCHE, part_de=None) -> dict:
    """P1, B et P2 sur les formations `eoms` ; `part_de(f, nav_poche, a_un_livre)` fixe le capital de P2 (P3).

    Séance de formation f : rendement de la séance pour l'ancien livre, puis échange à la clôture et coût déduit."""
    prep = ctxs["prep"]
    dates = prep["dates"]
    perm = ctxs["permnos"]
    nJ = len(perm)
    fin_de = fins(ctxs, coupe)
    forms = [fo for fo in ctxs["formations"] if fo["eom"] in eoms and fin_de[fo["f"]] > fo["f"]]
    noms = ("P1", "B", "P2")
    poches = {k: Poche(prep, 0.0 if (part_de is not None and k == "P2") else capital, frais=frais and k != "B")
              for k in noms}
    depart = {k: p.nav for k, p in poches.items()}
    jours: dict[int, dict] = {}
    mois = []
    for i, fo in enumerate(forms):
        f, ctx = fo["f"], fo["ctx"]
        f1 = DS.vecteur(ctxs, var, fo["eom"], VARIABLE)
        sel = selection(f1, fo["tradable"], perm)
        w = poids(sel, nJ, ctx)
        livre = len(sel["p1"]) > 0
        debut, info = {}, {}
        for k, p in poches.items():
            cap = part_de(f, p.nav, livre) if (part_de is not None and k == "P2") else None
            debut[k] = cap if cap is not None else p.nav
            info[k] = p.former(w[k], ctx, cap)
        rec = jours.setdefault(f, {"t": f, "date": dates[f]})
        for k, p in poches.items():
            rec[f"cout_{k}"] = rec.get(f"cout_{k}", 0.0) + info[k]["cout"]
            rec.setdefault(f"emprunt_{k}", 0.0)
            rec[f"fin_{k}"] = p.nav
        rec["abs_P2"] = float(np.abs(poches["P2"].h).sum())
        rec["som_P2"] = float(poches["P2"].h.sum())
        e = fin_de[f]
        for t in range(f + 1, e + 1):
            rec = {"t": t, "date": dates[t]}
            for k, p in poches.items():
                s = p.seance(t)
                rec[f"cout_{k}"] = 0.0
                rec[f"emprunt_{k}"] = s["emprunt"]
                rec[f"fin_{k}"] = p.nav
            rec["abs_P2"] = float(np.abs(poches["P2"].h).sum())
            rec["som_P2"] = float(poches["P2"].h.sum())
            jours[t] = rec
        ic = ic_rang(f1, DS.rendements_fenetre(prep, f, e), sel["couverts"])
        b_ea = np.nan_to_num(ctx["beta_ex_ante"], nan=1.0)
        sect = ctx["secteur"]
        mois.append({"eom": fo["eom"], "formation": dates[f], "fin": dates[e], "N": sel["N"],
                     "n_p1": len(sel["p1"]), "n_long": len(sel["longs"]), "n_short": len(sel["courts"]),
                     "livre": livre, "ic_rang_brut": ic,
                     **{f"debut_{k}": debut[k] for k in noms}, **{f"fin_{k}": poches[k].nav for k in noms},
                     **{f"cout_{k}": info[k]["cout"] for k in noms}, **{f"rotation_{k}": info[k]["rotation"] for k in noms},
                     "beta_ea_P2": float(w["P2"] @ b_ea), "beta_ea_P1": float(w["P1"] @ b_ea),
                     "secteur_max_P2": float(max([abs(w["P2"][sect == c].sum()) for c in np.unique(sect)] or [0.0])),
                     "premiere": i == 0})
    j = pd.DataFrame([jours[t] for t in sorted(jours)])
    m = pd.DataFrame(mois)
    for k in noms:
        prec = j[f"fin_{k}"].shift(1).fillna(depart[k])
        with np.errstate(divide="ignore", invalid="ignore"):
            j[f"r_{k}"] = np.where(prec > 0, j[f"fin_{k}"] / prec - 1.0, 0.0)
            if len(m):
                m[f"r_{k}"] = np.where(m[f"debut_{k}"] > 0, m[f"fin_{k}"] / m[f"debut_{k}"] - 1.0, 0.0)
    return {"jours": j, "mois": m}


def ic_rang(f1: np.ndarray, r: np.ndarray, couverts: np.ndarray) -> float:
    a, b = f1[couverts], r[couverts]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < N_MIN:
        return np.nan
    return float(np.corrcoef(pd.Series(a[ok]).rank(), pd.Series(b[ok]).rank())[0, 1])


# --------------------------------------------------------------------------- statistiques

def bootstrap_moyenne(x: np.ndarray, tirages: int = TIRAGES, bloc: int = BLOC, graine: int = GRAINE) -> tuple[float, float]:
    """Intervalle à 95 % de la moyenne, bootstrap circulaire par blocs."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * bloc:
        return np.nan, np.nan
    rng = np.random.default_rng(graine)
    k = math.ceil(n / bloc)
    debuts = rng.integers(0, n, size=(tirages, k))
    idx = (debuts[:, :, None] + np.arange(bloc)[None, None, :]).reshape(tirages, -1)[:, :n] % n
    moy = x[idx].mean(axis=1)
    return float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def pire_baisse(r: np.ndarray) -> float:
    v = np.cumprod(1.0 + np.asarray(r, dtype=float))
    return float((v / np.maximum.accumulate(v) - 1.0).min()) if len(v) else np.nan


def betas(r: pd.Series, bm: pd.DataFrame) -> dict:
    """Bêtas quotidien et mensuel de r - rf contre le S&P 500 (rapport.stats_serie)."""
    from . import rapport as RP
    j = bm.reindex(r.index)
    s = RP.stats_serie(r, j)
    return {"beta_j": s["beta_j"], "beta_j_se": s["beta_j_se"], "beta_m": s["beta_m"], "beta_m_se": s["beta_m_se"]}


def stats_poche(sim: dict, nom: str, bm: pd.DataFrame) -> dict:
    """Écart mensuel (P1 - B ou P2 - rf), t de Newey-West, bootstrap, Sharpe ou IR, rotation, bêtas."""
    m, j = sim["mois"], sim["jours"]
    m = m[m["livre"]]
    if m.empty:
        return {"poche": nom, "mois": 0}
    jd = j.set_index("date")
    dans = np.zeros(len(jd), dtype=bool)
    for a, b in zip(m["formation"], m["fin"]):
        dans |= (jd.index >= a) & (jd.index <= b)
    jd = jd[dans]
    rf_m = np.array([float(np.prod(1 + bm["rf"].loc[(bm.index > a) & (bm.index <= b)].to_numpy()) - 1)
                     for a, b in zip(m["formation"], m["fin"])])
    if nom == "P1":
        ecart = m["r_P1"].to_numpy() - m["r_B"].to_numpy()
        r_jour = jd["r_P1"] - jd["r_B"] + bm["rf"].reindex(jd.index)
        abs_ = m["r_P1"].to_numpy()
    else:
        ecart = m["r_P2"].to_numpy() - rf_m
        r_jour = jd["r_P2"]
        abs_ = m["r_P2"].to_numpy()
    lo, hi = bootstrap_moyenne(ecart)
    ans = len(m) / 12
    rot = m.loc[~m["premiere"], f"rotation_{nom}"].sum() / ans if ans > 0 else np.nan
    sortie = {"poche": nom, "mois": int(len(m)), "N_moyen": float(m["N"].mean()),
              "noms_moyens": float(m["n_p1"].mean()) if nom == "P1" else float((m["n_long"] + m["n_short"]).mean()),
              "ecart_mois": float(np.mean(ecart)), "ecart_an": float(np.mean(ecart) * 12),
              "t_nw": DS.t_nw(ecart), "bootstrap_bas": lo, "bootstrap_haut": hi,
              "ratio": float(np.mean(ecart) / np.std(ecart, ddof=1) * math.sqrt(12)) if len(ecart) > 2 else np.nan,
              "vol_ecart_an": float(np.std(ecart, ddof=1) * math.sqrt(12)) if len(ecart) > 2 else np.nan,
              "part_mois_positifs": float((ecart > 0).mean()), "pire_baisse_ecart": pire_baisse(ecart),
              "rendement_abs_an": float(np.mean(abs_) * 12),
              "rotation_an": float(rot),
              "couts_an": float((m[f"cout_{nom}"] / m[f"debut_{nom}"]).sum() / ans),
              "emprunt_an": float(jd[f"emprunt_{nom}"].sum() / jd[f"fin_{nom}"].mean() / ans) if nom == "P2" else 0.0,
              "ic_rang_brut": float(m["ic_rang_brut"].mean()), "t_ic": DS.t_nw(m["ic_rang_brut"].to_numpy())}
    sortie.update(betas(r_jour.dropna(), bm))
    if nom == "P1":
        sortie.update({f"{k}_abs": v for k, v in betas(jd["r_P1"].dropna(), bm).items() if k in ("beta_j", "beta_m")})
        sortie["beta_ea_moyen"] = float(m["beta_ea_P1"].mean())
    else:
        sortie["beta_ea_moyen"] = float(m["beta_ea_P2"].mean())
        sortie["secteur_max_moyen"] = float(m["secteur_max_P2"].mean())
    return sortie


def par_annee(sim: dict, bm: pd.DataFrame) -> pd.DataFrame:
    """Écarts mensuels moyens et t par année de formation (P1 - B et P2 - rf, nets et avant coûts)."""
    m = sim["mois"][sim["mois"]["livre"]].copy()
    m["rf_m"] = [float(np.prod(1 + bm["rf"].loc[(bm.index > a) & (bm.index <= b)].to_numpy()) - 1)
                 for a, b in zip(m["formation"], m["fin"])]
    m["P1_B"] = m["r_P1"] - m["r_B"]
    m["P2_rf"] = m["r_P2"] - m["rf_m"]
    m["annee"] = m["formation"].dt.year
    out = []
    for a, g in m.groupby("annee"):
        out.append({"annee": int(a), "mois": len(g), "N_moyen": g["N"].mean(),
                    "P1_moins_B_mois": g["P1_B"].mean(), "t_P1": DS.t_nw(g["P1_B"].to_numpy()),
                    "P2_mois": g["P2_rf"].mean(), "t_P2": DS.t_nw(g["P2_rf"].to_numpy()),
                    "ic_rang_brut": g["ic_rang_brut"].mean()})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- P3 : f-271-SB + 5 % de P2

def serie_gel(periode: str) -> pd.DataFrame:
    s = pd.read_csv(SERIES_GEL[periode], parse_dates=["date"]).set_index("date")
    return s


class Combine:
    """Part f-271-SB (série nette publiée du gel) et part P2, remises à 95 / 5 % à chaque formation de P2."""

    def __init__(self, gel: pd.DataFrame):
        self.gel = gel
        self.r = gel["r_net"]
        self.v271 = 1.0 * C.MANDAT.capital_initial
        self.jour = None          # dernière date intégrée dans v271
        self.reprises = []

    def avancer(self, date: pd.Timestamp) -> None:
        r = self.r[(self.r.index > (self.jour if self.jour is not None else pd.Timestamp("1900-01-01")))
                   & (self.r.index <= date)]
        self.v271 *= float(np.prod(1.0 + r.to_numpy()))
        self.jour = date

    def part(self, dates: pd.DatetimeIndex):
        def _part(f: int, nav_poche: float, livre: bool) -> float:
            d = dates[f]
            self.avancer(d)
            avant = self.v271
            total = self.v271 + nav_poche
            cap = PART_POCHE * total if livre else 0.0
            self.v271 = total - cap
            self.reprises.append({"date": d, "total": total, "v271_avant": avant, "v271": self.v271, "poche": cap})
            return cap
        return _part


def serie_combinee(gel: pd.DataFrame, sim: dict, reprises: list, col: str = "r_net") -> pd.DataFrame:
    """Série quotidienne du fonds combiné : VL, rendement net, brut et net d'exposition, part de la poche."""
    j = sim["jours"].set_index("date")
    rep = {r["date"]: r for r in reprises}
    v271 = C.MANDAT.capital_initial
    vp, abs_p, som_p = 0.0, 0.0, 0.0
    avant = v271
    lignes = []
    for d, g in gel.iterrows():
        v_prec = v271
        v271 *= 1.0 + g[col]
        if d in rep:
            if abs(rep[d]["v271_avant"] - v271) > 1e-6 * v271:
                raise AssertionError(f"{d:%Y-%m-%d} : reprise incohérente")
            v271 = rep[d]["v271"]
        cout_p, emp_p = 0.0, 0.0
        if d in j.index:
            vp, abs_p, som_p = float(j.at[d, "fin_P2"]), float(j.at[d, "abs_P2"]), float(j.at[d, "som_P2"])
            cout_p, emp_p = float(j.at[d, "cout_P2"]), float(j.at[d, "emprunt_P2"])
        total = v271 + vp
        lignes.append({"date": d, "nav": total, "r_net": total / avant - 1.0, "part_poche": vp / total,
                       "cout": (v_prec * g["cout_trading"] + cout_p) / avant,
                       "emprunt": (v_prec * g["emprunt"] + emp_p) / avant,
                       "brut": (v271 * g["brut"] + abs_p) / total, "net": (v271 * g["net"] + som_p) / total, "n_min": int(g["n"])})
        avant = total
    return pd.DataFrame(lignes).set_index("date").join(gel[["rf", "bench", "spx"]])


def stats_fonds(r: pd.Series, bm: pd.DataFrame) -> dict:
    from . import rapport as RP
    s = RP.stats_serie(r, bm.reindex(r.index))
    return {"IR_net": s["ir"], "vol": s["vol"], "pire_baisse": s["mdd"], "beta_j": s["beta_j"], "beta_m": s["beta_m"],
            "rendement_an": s["moy_arith"], "multiple_VL": float(np.prod(1 + r.to_numpy()))}


def stats_bloc(s: pd.DataFrame, s_avant: pd.DataFrame, bm: pd.DataFrame) -> dict:
    """IR net et avant coûts, risque, bêtas, coûts et emprunt en % de la VL par an."""
    out = stats_fonds(s["r_net"], bm)
    out["IR_avant_couts"] = stats_fonds(s_avant["r_net"], bm)["IR_net"]
    ans = len(s) / 252
    out["couts_an"] = float(s["cout"].sum() / ans)
    out["emprunt_an"] = float(s["emprunt"].sum() / ans)
    out["brut_max"] = float(s["brut"].max())
    out["part_poche_moy"] = float(s["part_poche"].mean())
    return out


def p3_bloc(periode: str, ctxs: dict | None, var: pd.DataFrame | None, eoms: list, coupe: pd.Timestamp,
            frais: bool = True) -> dict:
    """P3 sur un bloc : simule P2 à 5 % de la VL combinée et rejoint la série du gel (nette, ou avant coûts)."""
    gel = serie_gel(periode)
    col = "r_net" if frais else "r_brut"
    if ctxs is None or not eoms:
        s = pd.DataFrame({"r_net": gel[col], "brut": gel["brut"], "net": gel["net"], "n_min": gel["n"],
                          "part_poche": 0.0, "cout": gel["cout_trading"] if frais else 0.0,
                          "emprunt": gel["emprunt"] if frais else 0.0}, index=gel.index)
        return {"serie": s.join(gel[["rf", "bench", "spx"]]), "sim": None, "reprises": []}
    g = gel.copy()
    if not frais:
        g["r_net"], g["cout_trading"], g["emprunt"] = g["r_brut"], 0.0, 0.0
    comb = Combine(g)
    sim = simuler(ctxs, var, eoms, coupe, frais=frais, part_de=comb.part(ctxs["prep"]["dates"]))
    s = serie_combinee(g, sim, comb.reprises)
    return {"serie": s, "sim": sim, "reprises": comb.reprises}


def controles_p3(s: pd.DataFrame) -> dict:
    """Brut ≤ 200 %, net dans ±50 %, au moins 200 lignes (borne : celles du gel)."""
    m = C.MANDAT
    out = {"brut_max": float(s["brut"].max()), "net_min": float(s["net"].min()), "net_max": float(s["net"].max()),
           "lignes_min_gel": int(s["n_min"].min()), "part_poche_max": float(s["part_poche"].max())}
    out["ok"] = bool(out["brut_max"] <= m.brut_max + 1e-9 and out["net_min"] >= m.net_min - 1e-9
                     and out["net_max"] <= m.net_max + 1e-9 and out["lignes_min_gel"] >= m.n_min)
    return out


def poids_max_p3(sim: dict, ctxs: dict, var: pd.DataFrame, eoms: list) -> dict:
    """Poids par titre du fonds combiné à chaque formation : 0,95 x gel + 0,05 x P2, sur les positions du gel."""
    if not POSITIONS_GEL.exists():
        return {"positions_gel": False}
    pos = pd.read_csv(POSITIONS_GEL, parse_dates=["date"])
    perm = ctxs["permnos"]
    pire, sect_pire, sect_gel = 0.0, 0.0, 0.0
    n = 0
    dates = ctxs["prep"]["dates"]
    fin_de = fins(ctxs, dates[-1])
    for fo in ctxs["formations"]:
        if fo["eom"] not in eoms:
            continue
        sel = selection(DS.vecteur(ctxs, var, fo["eom"], VARIABLE), fo["tradable"], perm)
        w = poids(sel, len(perm), fo["ctx"])["P2"]
        wp = pd.Series(w[w != 0], index=perm[w != 0].astype(np.int64))
        # livres du gel exécutés pendant la détention (les trois tranches), chacun combiné à la poche de la formation
        for d, g in pos[(pos["date"] >= dates[fo["f"]]) & (pos["date"] < dates[fin_de[fo["f"]]])].groupby("date"):
            w271 = pd.Series(g["weight"].to_numpy(), index=g["identifier"].astype(np.int64))
            tot = (1 - PART_POCHE) * w271.reindex(w271.index.union(wp.index)).fillna(0) + PART_POCHE * wp.reindex(
                w271.index.union(wp.index)).fillna(0)
            pire = max(pire, float(tot.abs().max()))
            j_de = pd.Series(np.arange(len(perm)), index=perm.astype(np.int64))
            idx = j_de.reindex(tot.index)
            sect = pd.Series(fo["ctx"]["secteur"][idx.fillna(0).astype(int).to_numpy()], index=tot.index)
            sect[idx.isna()] = -1
            par_s = tot.groupby(sect).sum().abs()
            par_s = par_s[par_s.index > 0]
            sect_pire = max(sect_pire, float(par_s.max()) if len(par_s) else 0.0)
            g271 = (1 - PART_POCHE) * w271.groupby(sect.reindex(w271.index)).sum().abs()
            sect_gel = max(sect_gel, float(g271[g271.index > 0].max()) if len(g271) else 0.0)
            n += 1
    return {"positions_gel": True, "livres": n, "poids_max": pire, "poids_ok": pire <= C.MANDAT.poids_max + 1e-9,
            "secteur_net_max_P3": sect_pire, "secteur_net_max_part_gel": sect_gel,
            "plafond_secteur_f271": C.PLAFOND_SECTEUR_F271}


# --------------------------------------------------------------------------- étapes

def variables(ctxs: dict, nom: str) -> pd.DataFrame:
    """F1 POS par décision, calculé par le code de T135 (aucune variante)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    dec = pd.DataFrame([{"eom": fo["eom"], "L": fo["L"]} for fo in ctxs["formations"]])
    var = DS.variables_par_decision(dec)[["eom", "permno", "ticker", VARIABLE, "semaine_pos"]]
    var.to_parquet(CACHE / f"variables_{nom}.parquet", index=False)
    return var


def bm_de(ctxs: dict) -> pd.DataFrame:
    return ctxs["prep"]["bm"][["rf", "bench", "spx"]]


def resume_poches(ctxs: dict, var: pd.DataFrame, eoms: list, coupe: pd.Timestamp) -> tuple[pd.DataFrame, dict, dict]:
    bm = bm_de(ctxs)
    net = simuler(ctxs, var, eoms, coupe, frais=True)
    brut = simuler(ctxs, var, eoms, coupe, frais=False)
    lignes = []
    for nom in ("P1", "P2"):
        a = stats_poche(net, nom, bm)
        b = stats_poche(brut, nom, bm)
        a.update({"ecart_an_avant_couts": b.get("ecart_an", np.nan), "t_nw_avant_couts": b.get("t_nw", np.nan),
                  "ratio_avant_couts": b.get("ratio", np.nan)})
        lignes.append(a)
    return pd.DataFrame(lignes), net, brut


def blocs_p3(lignes: list, nom: str, gel: pd.DataFrame, p3: dict, p3_avant: dict, bm: pd.DataFrame,
             masque=None) -> None:
    """Ajoute f-271-SB et P3 sur un bloc (lignes du tableau)."""
    g0 = p3_bloc_gel(gel)
    if masque is not None:
        g0 = {k: v[masque] for k, v in g0.items()}
        p3 = {"serie": p3["serie"][masque]}
        p3_avant = {"serie": p3_avant["serie"][masque]}
    lignes.append({"periode": nom, "livre": "f-271-SB", **stats_bloc(g0["net"], g0["avant"], bm)})
    lignes.append({"periode": nom, "livre": "P3 (95 % f-271-SB + 5 % P2)", **stats_bloc(p3["serie"], p3_avant["serie"], bm)})


def p3_bloc_gel(gel: pd.DataFrame) -> dict:
    net = pd.DataFrame({"r_net": gel["r_net"], "brut": gel["brut"], "part_poche": 0.0, "cout": gel["cout_trading"],
                        "emprunt": gel["emprunt"]}, index=gel.index)
    avant = net.assign(r_net=gel["r_brut"], cout=0.0, emprunt=0.0)
    return {"net": net, "avant": avant}


def etape_validation() -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    ctxs = DS.contextes("v1920")
    var = variables(ctxs, "v1920")
    eoms = [fo["eom"] for fo in ctxs["formations"] if DEBUT_2020 <= fo["eom"] <= DERNIERE_DECISION_2020]
    t, net, brut = resume_poches(ctxs, var, eoms, FIN_2020)
    t.insert(0, "periode", "2020")
    t.to_csv(SORTIE / "poches_2020.csv", index=False, float_format="%.5f")
    net["mois"].to_csv(SORTIE / "mois_2020.csv", index=False, float_format="%.6f")
    p3 = p3_bloc("v1920", ctxs, var, eoms, FIN_2020)
    p3a = p3_bloc("v1920", ctxs, var, eoms, FIN_2020, frais=False)
    p3["serie"].to_csv(CACHE / "p3_v1920.csv", float_format="%.8f")
    gel18, gel20 = serie_gel("v1718"), serie_gel("v1920")
    bm = pd.concat([gel18[["rf", "bench", "spx"]], gel20[["rf", "bench", "spx"]]])
    p18 = p3_bloc_gel(gel18)
    lignes: list = []
    lignes.append({"periode": "2017-2018", "livre": "f-271-SB", **stats_bloc(p18["net"], p18["avant"], bm)})
    lignes.append({"periode": "2017-2018", "livre": "P3 (95 % f-271-SB + 5 % P2)", **stats_bloc(p18["net"], p18["avant"], bm)})
    blocs_p3(lignes, "2019-2020", gel20, p3, p3a, bm)
    p20 = p3_bloc_gel(gel20)
    lignes.append({"periode": "2017-2020", "livre": "f-271-SB",
                   **stats_bloc(pd.concat([p18["net"], p20["net"]]), pd.concat([p18["avant"], p20["avant"]]), bm)})
    lignes.append({"periode": "2017-2020", "livre": "P3 (95 % f-271-SB + 5 % P2)",
                   **stats_bloc(pd.concat([p18["net"], p3["serie"]]), pd.concat([p18["avant"], p3a["serie"]]), bm)})
    blocs_p3(lignes, "2020", gel20, p3, p3a, bm, masque=gel20.index.year == 2020)
    pd.DataFrame(lignes).to_csv(SORTIE / "p3_validation.csv", index=False, float_format="%.5f")
    ctl = {"controles_2019_2020": controles_p3(p3["serie"]),
           "secteur_borne_2020": float((1 - PART_POCHE) * C.PLAFOND_SECTEUR_F271
                                       + PART_POCHE * net["mois"].loc[net["mois"]["livre"], "secteur_max_P2"].max()),
           "poids": poids_max_p3(p3["sim"], ctxs, var, eoms)}
    (SORTIE / "controles_validation.json").write_text(json.dumps(ctl, indent=1, default=float))
    print(t.T.to_string())
    print(pd.DataFrame(lignes).to_string())
    print(json.dumps(ctl, indent=1, default=float))


def etape_choix() -> None:
    choix = {"ecrit": datetime.now(timezone.utc).isoformat(timespec="seconds"), "regle": "sorties/poche_pos/REGLE.md",
             "gel_vrai_test": "sorties/poche_pos/GEL_AVANT.md",
             "variable": "F1 POS de T135 (CA0029, croissance sur 13 semaines contre un an plus tôt, relative au total "
                         "apparié), brute, sans variante",
             "variable_choisie_apres_T135": True,
             "adoption": "aucune : rien n'entre dans le book, la variable a été vue sur le test",
             "validation_2020": "déjà lue par T135 (IC +0,160) : rapportée, ne choisit rien",
             "grille_test": ["P2 : écart net mensuel > 0 avec t NW >= 2, bootstrap 95 % > 0, positif dans >= 4 années "
                             "sur 6 => « écart présent dans le millésime courant, sélectionné après coup »",
                             "sinon « l'IC de T135 ne survit pas aux coûts ou à la concentration »",
                             "P1 contre B : même grille, information", "P3 : écart d'IR à f-271-SB rapporté sans seuil"],
             "lecture_test": "unique, P1, P2, P3 ensemble", "rien_d_autre_choisi": True}
    (SORTIE / "choix.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False))
    print(json.dumps(choix, indent=1, ensure_ascii=False))


def etape_test() -> None:
    temoin = SORTIE / "temoin_test.json"
    if temoin.exists():
        raise SystemExit("le test a déjà été lu : seconde lecture refusée")
    choix = SORTIE / "choix.json"
    suivi = subprocess.run(["git", "-C", str(C.KIT), "log", "-1", "--format=%H %cI", "--", str(choix)],
                           capture_output=True, text=True).stdout.strip()
    sale = subprocess.run(["git", "-C", str(C.KIT), "status", "--porcelain", "--", str(choix)],
                          capture_output=True, text=True).stdout.strip()
    if not choix.exists() or not suivi or sale:
        raise SystemExit("choix.json absent, non committé ou modifié depuis le commit : lecture refusée")
    debut = datetime.now(timezone.utc).isoformat(timespec="seconds")
    temoin.write_text(json.dumps({"debut": debut, "commit_choix": suivi}, indent=1))
    ctxs = DS.contextes("test")
    var = variables(ctxs, "test")
    eoms = [fo["eom"] for fo in ctxs["formations"] if fo["eom"] <= DERNIERE_DECISION_TEST]
    t, net, brut = resume_poches(ctxs, var, eoms, FIN_TEST)
    t.insert(0, "periode", "2021-2026")
    t.to_csv(SORTIE / "poches_test.csv", index=False, float_format="%.5f")
    net["mois"].to_csv(SORTIE / "mois_test.csv", index=False, float_format="%.6f")
    net["jours"].to_csv(CACHE / "jours_test.csv", index=False, float_format="%.8f")
    an = par_annee(net, bm_de(ctxs))
    an.to_csv(SORTIE / "poches_test_annuel.csv", index=False, float_format="%.5f")
    p3 = p3_bloc("test", ctxs, var, eoms, FIN_TEST)
    p3a = p3_bloc("test", ctxs, var, eoms, FIN_TEST, frais=False)
    p3["serie"].to_csv(CACHE / "p3_test.csv", float_format="%.8f")
    gel = serie_gel("test")
    bm = gel[["rf", "bench", "spx"]]
    lignes: list = []
    blocs_p3(lignes, "2021-2026", gel, p3, p3a, bm)
    for a in range(2021, 2027):
        blocs_p3(lignes, str(a), gel, p3, p3a, bm, masque=gel.index.year == a)
    pd.DataFrame(lignes).to_csv(SORTIE / "p3_test.csv", index=False, float_format="%.5f")
    ctl = {"controles_test": controles_p3(p3["serie"]), "poids": poids_max_p3(p3["sim"], ctxs, var, eoms)}
    (SORTIE / "controles_test.json").write_text(json.dumps(ctl, indent=1, default=float))
    fin = datetime.now(timezone.utc).isoformat(timespec="seconds")
    temoin.write_text(json.dumps({"debut": debut, "fin": fin, "commit_choix": suivi}, indent=1))
    print(t.T.to_string())
    print(an.to_string())
    print(pd.DataFrame(lignes).to_string())
    print(json.dumps(ctl, indent=1, default=float))


def main() -> int:
    etape = sys.argv[1] if len(sys.argv) > 1 else ""
    SORTIE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if etape == "validation":
        etape_validation()
    elif etape == "choix":
        etape_choix()
    elif etape == "test":
        etape_test()
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
