"""Filtre Carbon Arc après f-271-SB : retirer les lignes que la dépense carte ou POS donne contre la position.

Post-traitement du book gelé, règle écrite et committée avant tout calcul : sorties/carbon_arc_filtre/REGLE.md.
Le modèle f-271-SB, ses 147 caractéristiques, config.py et le gel sorties/rendu_f271/ ne sont ni modifiés ni relancés.

À chaque date Arcana d, sur le book gelé de d :
- drapeau du moniteur quotidien (kit.carbon_arc_quotidien) sur les archives hebdomadaires CA0056 et CA0029 connues
  à d - 1 : long avec z4 <= -2 ou z1 <= -2,5, short avec z4 >= +2 ou z1 >= +2,5 ;
- chaque ligne signalée est remplacée, au même montant en dollars, par le premier titre du banc du modèle du même côté
  et du même secteur GICS qui n'est pas lui-même signalé ; sans remplaçant, la ligne reste.

Banc du modèle : sans les données officielles, les titres tenus du même côté aux 3 dates Arcana précédentes et sortis
du book (les noms juste derrière la frontière du classement) ; avec une table de scores f-271 (--scores), le
classement du modèle lui-même.

    PYTHONPATH=src uv run python -m kit.carbon_arc_filtre export     # book filtré et fichier Arcana, sans cours
    PYTHONPATH=src uv run python -m kit.carbon_arc_filtre test       # + cours Yahoo, backtest contre le gel (lecture du test)
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import carbon_arc_quotidien as CQ
from . import demand_surprise as DS
from .historique.yahoo import symbole_yahoo

SORTIE = C.SORTIES / "carbon_arc_filtre"
GEL = C.SORTIES / "rendu_f271"
UPLOAD_GEL = GEL / "arcana_upload_f271.csv"
SERIE_GEL = GEL / "serie_test.csv"
UPLOAD_FILTRE = SORTIE / "arcana_upload_f271_carbon_arc.csv"
DEPOT_CA = C.KIT / "donnees_carbon_arc"
YAHOO = C.CACHE / "carbon_arc_filtre" / "yahoo"           # réponses brutes gzip, hors git
COLONNES_ARCANA = ["Date", "Ticker", "Net Invested", "Asset Class"]

# Seuils du moniteur, committés le 28/10 avant son premier téléchargement.
SEUIL_Z4 = CQ.SEUIL_Z28
SEUIL_Z1 = CQ.SEUIL_Z7
OBS_MIN = CQ.OBS_MIN
ANS_HISTOIRE = CQ.ANS_HISTOIRE
DELAIS = {"carte": 3, "pos": 1}                           # jours entre le vendredi de la semaine et sa disponibilité
CORRESPONDANCES = {"carte": DEPOT_CA / "CA0056" / "correspondance_ticker_permno.parquet",
                   "pos": DEPOT_CA / "CA0029" / "ca0029_pos_depense" / "correspondance.parquet"}
DATES_BANC = 3
COUT_PB = 25.0                                            # par dollar échangé en plus du gel
COUT_PB_PRUDENT = 50.0
JOURS_TOLERES = 5                                         # un cours manquant au plus 5 jours avant la date voulue


# --------------------------------------------------------------------------- book gelé

def book_gel(upload: Path = UPLOAD_GEL) -> pd.DataFrame:
    """Book f-271-SB de chaque date Arcana : date, ticker, nom, montant (dollars entiers), poids (fraction de la VL)."""
    u = pd.read_csv(upload)
    u["ticker"] = u["Ticker"].str.removesuffix(" US")
    p = pd.concat([pd.read_csv(f) for f in sorted(upload.parent.glob("positions_arcana_dollars_20*.csv"))])
    p = p.rename(columns={"Ticker": "ticker", "Name": "nom", "Weight": "poids"})
    b = u.merge(p[["Date", "ticker", "nom", "poids"]], on=["Date", "ticker"], how="left", validate="1:1")
    if b["poids"].isna().any():
        raise ValueError("lignes du fichier Arcana sans poids dans positions_arcana_dollars")
    b = b.rename(columns={"Date": "date", "Net Invested": "montant"})
    b["cote"] = np.where(b["montant"] > 0, "long", "short")
    return b[["date", "ticker", "nom", "montant", "poids", "cote"]].reset_index(drop=True)


def secteurs() -> dict[str, str]:
    """GICS à deux chiffres par ticker : tables de correspondance Carbon Arc, sinon PERMNO du panel 2010-2014."""
    vus = {}
    for f in sorted(DEPOT_CA.glob("**/correspondance*.parquet")):
        c = pd.read_parquet(f, columns=["T", "gics", "fin"]).dropna(subset=["gics"]).sort_values("fin")
        for t, g in zip(c["T"], c["gics"]):
            vus[str(t).upper()] = str(int(g))[:2]
    lien = pd.read_csv(C.SORTIES / "rendu" / "positions_arcana.csv", usecols=["date", "ticker", "permno"])
    lien = lien.sort_values("date").drop_duplicates("ticker", keep="last")
    univ = pd.read_parquet(C.KIT / "donnees_historique" / "univers_rendements_2010_2014.parquet",
                           columns=["permno", "eom", "gics"]).dropna(subset=["gics"]).sort_values("eom")
    gics = univ.drop_duplicates("permno", keep="last").set_index("permno")["gics"]
    for t, p in zip(lien["ticker"], lien["permno"]):
        if str(t).upper() not in vus and p in gics.index:
            vus[str(t).upper()] = str(int(gics[p]))[:2]
    return vus


# --------------------------------------------------------------------------- indicateurs Carbon Arc

class Indicateurs:
    """Croissances hebdomadaires de part (g1, g4) de chaque source et leurs z-scores à une date Arcana."""

    def __init__(self, longs: dict[str, pd.DataFrame] | None = None,
                 correspondances: dict[str, pd.DataFrame] | None = None):
        longs = longs if longs is not None else DS.series_longues()
        self.g = {}
        for nom, long in longs.items():
            semaines = pd.date_range(long["date"].min(), long["date"].max(), freq="W-FRI")
            X, tickers = DS.matrice(long, semaines)
            self.g[nom] = {k: pd.DataFrame(DS.croissance(X, k), index=semaines, columns=tickers) for k in (1, 4)}
        if correspondances is None:
            correspondances = {n: pd.read_parquet(f) for n, f in CORRESPONDANCES.items()}
        self.corr = {n: self._correspondance(c) for n, c in correspondances.items()}
        self._z: dict[tuple[str, str], pd.DataFrame] = {}

    @staticmethod
    def _correspondance(c: pd.DataFrame) -> pd.DataFrame:
        """Tickers rattachés à un seul PERMNO et inversement, avec leurs dates de présence."""
        c = c[~c["ticker_multi_permno"] & ~c["permno_multi_ticker"]].drop_duplicates("T")
        c = c.assign(T=c["T"].astype(str).str.upper(), debut=pd.to_datetime(c["debut"]), fin=pd.to_datetime(c["fin"]))
        return c.set_index("T")[["debut", "fin"]]

    def zscores(self, nom: str, d: str) -> pd.DataFrame:
        """z1, z4 de chaque ticker de la source, données connues à d - 1 jour, histoire de (d - 3 ans, d - 28 j]."""
        if (nom, d) in self._z:
            return self._z[(nom, d)]
        jour = pd.Timestamp(d)
        sem = self.g[nom][1].index
        connues = sem[sem + pd.Timedelta(days=DELAIS[nom]) <= jour - pd.Timedelta(days=1)]
        out = pd.DataFrame(index=self.g[nom][1].columns)
        if len(connues) == 0:
            out[["g1", "z1", "g4", "z4"]] = np.nan
        else:
            f = connues.max()
            out["semaine"] = f
            for k, g in self.g[nom].items():
                h = g[(g.index > jour - pd.Timedelta(days=365 * ANS_HISTOIRE)) & (g.index <= jour - pd.Timedelta(days=28))]
                moy, ect, n = h.mean(), h.std(ddof=1), h.notna().sum()
                out[f"g{k}"] = g.loc[f]
                out[f"z{k}"] = ((g.loc[f] - moy) / ect).where(n >= OBS_MIN)
        couvert = self.corr[nom]
        out = out.reindex(out.index.union(couvert.index))
        ok = couvert.reindex(out.index)
        present = (ok["debut"] <= jour) & (jour <= ok["fin"] + pd.offsets.MonthEnd(1))
        out.loc[~present.fillna(False).to_numpy(bool), ["z1", "z4"]] = np.nan
        self._z[(nom, d)] = out
        return out

    def drapeaux(self, d: str, lignes: pd.DataFrame) -> pd.DataFrame:
        """Pour chaque (ticker, cote) : z de chaque source, drapeau et source qui signale."""
        t = lignes[["ticker", "cote"]].copy()
        s = np.where(t["cote"] == "long", 1.0, -1.0)
        t["signale"] = False
        t["source_signal"] = ""
        for nom in self.g:
            z = self.zscores(nom, d).reindex(t["ticker"])
            z1, z4 = z["z1"].to_numpy(float), z["z4"].to_numpy(float)
            t[f"z1_{nom}"], t[f"z4_{nom}"] = z1, z4
            with np.errstate(invalid="ignore"):
                contre = (-s * z4 >= SEUIL_Z4) | (-s * z1 >= SEUIL_Z1)
            nouveau = contre & ~t["signale"].to_numpy()
            t.loc[nouveau, "source_signal"] = nom
            t["signale"] = t["signale"].to_numpy() | contre
        return t

    def signale(self, d: str, ticker: str, cote: str) -> bool:
        return bool(self.drapeaux(d, pd.DataFrame({"ticker": [ticker], "cote": [cote]}))["signale"].iloc[0])


# --------------------------------------------------------------------------- banc du modèle et filtre

def banc(book: pd.DataFrame, dates: list[str], k: int, scores: pd.DataFrame | None = None) -> pd.DataFrame:
    """Candidats au remplacement à la date dates[k], dans l'ordre du classement (approché sans scores)."""
    d = dates[k]
    tenus = set(book.loc[book["date"] == d, "ticker"])
    if scores is not None:
        s = scores[(scores["date"] == d) & ~scores["ticker"].isin(tenus)].dropna(subset=["score"])
        longs = s.sort_values("score", ascending=False).assign(cote="long")
        shorts = s.sort_values("score", ascending=True).assign(cote="short")
        b = pd.concat([longs, shorts], ignore_index=True)
        b["nom"] = b["nom"] if "nom" in b else ""
        b["date_banc"] = d
        return b[["ticker", "cote", "nom", "date_banc"]]
    prec = dates[max(0, k - DATES_BANC):k]
    b = book[book["date"].isin(prec) & ~book["ticker"].isin(tenus)].copy()
    b["abs_poids"] = b["poids"].abs()
    b = b.sort_values(["date", "abs_poids"], ascending=[False, False]).drop_duplicates("ticker", keep="first")
    return b.rename(columns={"date": "date_banc"})[["ticker", "cote", "nom", "date_banc"]].reset_index(drop=True)


def filtrer(book: pd.DataFrame, ind: Indicateurs, secteur: dict[str, str],
            scores: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Book filtré (mêmes montants, tickers remplacés) et journal des lignes signalées."""
    dates = sorted(book["date"].unique())
    livres, journal = [], []
    for k, d in enumerate(dates):
        b = book[book["date"] == d].reset_index(drop=True)
        dr = ind.drapeaux(d, b)
        b = pd.concat([b, dr.drop(columns=["ticker", "cote"])], axis=1)
        b["remplace"] = ""
        candidats = banc(book, dates, k, scores)
        pris = set(b["ticker"])
        ordre = b.loc[b["signale"], "montant"].abs().sort_values(ascending=False).index
        for i in ordre:
            l = b.loc[i]
            sec = secteur.get(l["ticker"])
            choix, rang = None, 0
            for c in candidats[candidats["cote"] == l["cote"]].itertuples():
                rang += 1
                if c.ticker in pris or sec is None or secteur.get(c.ticker) != sec:
                    continue
                if ind.signale(d, c.ticker, l["cote"]):
                    continue
                choix = c
                break
            ligne = {"date": d, "retire": l["ticker"], "nom_retire": l["nom"], "cote": l["cote"],
                     "secteur": sec, "montant": int(l["montant"]), "poids": float(l["poids"]),
                     "source_signal": l["source_signal"],
                     **{c: l[c] for c in b.columns if c.startswith(("z1_", "z4_"))},
                     "remplacant": None, "nom_remplacant": None, "rang_banc": None, "date_banc": None,
                     "raison": "sans secteur connu" if sec is None else "aucun candidat éligible"}
            if choix is not None:
                pris.add(choix.ticker)
                b.loc[i, ["ticker", "nom", "remplace"]] = [choix.ticker, choix.nom, l["ticker"]]
                ligne.update(remplacant=choix.ticker, nom_remplacant=choix.nom, rang_banc=rang,
                             date_banc=choix.date_banc, raison="remplacé")
            journal.append(ligne)
        livres.append(b[["date", "ticker", "nom", "montant", "poids", "cote", "remplace"]])
    return pd.concat(livres, ignore_index=True), pd.DataFrame(journal)


# --------------------------------------------------------------------------- export Arcana et contrôles

def upload_arcana(filtre: pd.DataFrame) -> pd.DataFrame:
    """Format du testeur Arcana : Date, Ticker « XXX US », Net Invested en dollars entiers, Asset Class Equity."""
    t = pd.DataFrame({"Date": filtre["date"], "Ticker": filtre["ticker"].astype(str) + " US",
                      "Net Invested": filtre["montant"].astype("int64"), "Asset Class": "Equity"})
    return t[COLONNES_ARCANA]


def controler(upload: pd.DataFrame, gel: pd.DataFrame, secteur: dict[str, str]) -> dict:
    """Format Arcana du dépôt, puis lignes, brut, net, poids max et net par secteur identiques au gel à chaque date."""
    assert list(upload.columns) == COLONNES_ARCANA
    assert upload["Date"].nunique() == gel["Date"].nunique() == 68 and set(upload["Date"]) == set(gel["Date"])
    assert not upload.duplicated(["Date", "Ticker"]).any()
    assert upload["Ticker"].str.endswith(" US").all() and upload["Asset Class"].eq("Equity").all()
    assert upload["Net Invested"].dtype == np.int64 and (upload["Net Invested"] != 0).all()
    ecarts = {"lignes": 0, "brut": 0.0, "net": 0.0, "max": 0.0, "secteur": 0.0}
    for d, g in gel.groupby("Date"):
        f = upload[upload["Date"] == d]
        a, b = f["Net Invested"], g["Net Invested"]
        ecarts["lignes"] = max(ecarts["lignes"], abs(len(a) - len(b)))
        ecarts["brut"] = max(ecarts["brut"], abs(a.abs().sum() - b.abs().sum()))
        ecarts["net"] = max(ecarts["net"], abs(a.sum() - b.sum()))
        ecarts["max"] = max(ecarts["max"], abs(a.abs().max() - b.abs().max()))
        sec = lambda x: x.groupby(x["Ticker"].str.removesuffix(" US").map(secteur).fillna("?"))["Net Invested"].sum()
        ecarts["secteur"] = max(ecarts["secteur"], float((sec(f) - sec(g)).abs().max()) if len(f) else 0.0)
    assert ecarts["lignes"] == 0 and ecarts["brut"] == 0 and ecarts["net"] == 0 and ecarts["max"] == 0, ecarts
    assert ecarts["secteur"] == 0, ecarts
    return {"dates": int(upload["Date"].nunique()), "lignes": int(len(upload)),
            "titres_min": int(upload.groupby("Date").size().min()), "titres_max": int(upload.groupby("Date").size().max()),
            "ecarts_au_gel": ecarts}


# --------------------------------------------------------------------------- cours Yahoo

def _brut(symbole: str) -> Path:
    return YAHOO / f"{symbole.replace('/', '_')}.json.gz"


def telecharger_yahoo(symbole: str, debut: str, fin: str) -> Path:
    """Réponse brute de l'API de graphiques (gzip), écrite avant lecture, jamais relancée si présente."""
    f = _brut(symbole)
    if f.exists():
        return f
    YAHOO.mkdir(parents=True, exist_ok=True)
    params = {"period1": int(pd.Timestamp(debut, tz="UTC").timestamp()),
              "period2": int(pd.Timestamp(fin, tz="UTC").timestamp()),
              "interval": "1d", "events": "div,split", "includeAdjustedClose": "true"}
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbole)}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 kit-finale-mcgill/carbon_arc_filtre"})
    texte = json.dumps({"erreur": "aucune réponse"})
    for essai in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                texte = r.read().decode()
            break
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                texte = e.read().decode() or json.dumps({"erreur_http": e.code})
                break
            time.sleep(10 * (essai + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (essai + 1))
    env = {"symbole": symbole, "url": url, "quand": pd.Timestamp.now(tz="UTC").isoformat(), "reponse": texte}
    tmp = f.with_name(f.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as g:
        g.write(json.dumps(env))
    tmp.replace(f)
    time.sleep(0.5)
    return f


def cours_ajuste(symbole: str) -> pd.Series | None:
    """Cours ajusté des dividendes et des splits, indexé par séance (heure de New York)."""
    with gzip.open(_brut(symbole), "rt", encoding="utf-8") as g:
        env = json.loads(g.read())
    try:
        res = (json.loads(env["reponse"]).get("chart") or {}).get("result")
    except json.JSONDecodeError:
        return None
    if not res or not res[0].get("timestamp"):
        return None
    r = res[0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose") or r["indicators"]["quote"][0].get("close")
    jours = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    s = pd.Series(adj, index=jours, dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def cours(tickers: list[str], debut: str, fin: str) -> dict[str, pd.Series]:
    """Cours ajusté de chaque ticker (premier symbole Yahoo qui répond), absent si aucun."""
    out = {}
    for t in sorted(set(tickers)):
        for s in symbole_yahoo(t):
            telecharger_yahoo(s, debut, fin)
            c = cours_ajuste(s)
            if c is not None and len(c):
                out[t] = c
                break
    return out


# --------------------------------------------------------------------------- backtest par différence

def rendements_fenetre(c: pd.Series | None, d: str, fenetre: pd.DatetimeIndex) -> np.ndarray | None:
    """Rendements quotidiens de la clôture de d à chaque séance de la fenêtre ; None si un cours manque."""
    if c is None or len(fenetre) == 0:
        return None
    jours = pd.DatetimeIndex([pd.Timestamp(d)]).append(fenetre)
    p = c.reindex(c.index.union(jours)).ffill(limit=JOURS_TOLERES).reindex(jours)
    if p.isna().any():
        return None
    return p.pct_change().to_numpy()[1:]


def simuler(journal: pd.DataFrame, serie: pd.DataFrame, dates: list[str], prix: dict[str, pd.Series],
            cout_pb: float = COUT_PB) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Série filtrée = gel + écart des échanges simulés - coûts des échanges ; et l'écart signé de chaque échange."""
    jours = serie.index
    delta = pd.Series(0.0, index=jours)
    cout = pd.Series(0.0, index=jours)
    echanges = journal[journal["raison"] == "remplacé"].copy()
    echanges["simule"] = False
    echanges["r_retire"] = np.nan
    echanges["r_remplacant"] = np.nan
    ecart_prec: dict[str, float] = {}
    for k, d in enumerate(dates):
        fin = pd.Timestamp(dates[k + 1]) if k + 1 < len(dates) else jours[-1]
        fen = jours[(jours > pd.Timestamp(d)) & (jours <= fin)]
        ecart: dict[str, float] = {}
        for i, e in echanges[echanges["date"] == d].iterrows():
            ri = rendements_fenetre(prix.get(e["retire"]), d, fen)
            rj = rendements_fenetre(prix.get(e["remplacant"]), d, fen)
            if ri is None or rj is None:
                continue
            gi = np.concatenate([[1.0], np.cumprod(1 + ri)[:-1]])
            gj = np.concatenate([[1.0], np.cumprod(1 + rj)[:-1]])
            delta.loc[fen] += e["poids"] * (gj * rj - gi * ri)
            echanges.loc[i, ["simule", "r_retire", "r_remplacant"]] = [True, np.prod(1 + ri) - 1, np.prod(1 + rj) - 1]
            ecart[e["remplacant"]] = ecart.get(e["remplacant"], 0.0) + e["poids"]
            ecart[e["retire"]] = ecart.get(e["retire"], 0.0) - e["poids"]
        tours = sum(abs(ecart.get(t, 0.0) - ecart_prec.get(t, 0.0)) for t in set(ecart) | set(ecart_prec))
        if len(fen):
            cout.loc[fen[0]] += tours * cout_pb / 1e4
        ecart_prec = ecart
    echanges["ecart_signe"] = np.sign(echanges["poids"]) * (echanges["r_remplacant"] - echanges["r_retire"])
    s = serie.copy()
    s["r_net_gel"] = serie["r_net"]
    s["ecart_echanges"] = delta
    s["cout_echanges"] = cout
    s["r_net"] = serie["r_net"] + delta - cout
    s["nav"] = C.MANDAT.capital_initial * (1 + s["r_net"]).cumprod()
    return s, echanges


def ir_par_annee(r: pd.Series, j: pd.DataFrame) -> pd.Series:
    act = r - j["bench"]
    return act.groupby(act.index.year).apply(lambda a: a.mean() / a.std() * np.sqrt(252))


def comparer(serie: pd.DataFrame, filtree: pd.DataFrame, prudente: pd.DataFrame) -> pd.DataFrame:
    """Mesures de kit.rapport sur le gel et la version filtrée, mêmes séances."""
    from . import rapport as RP
    lignes = {"f-271-SB (gel)": RP.stats_serie(serie["r_net"], serie),
              f"f-271-SB + filtre Carbon Arc ({COUT_PB:.0f} pb)": RP.stats_serie(filtree["r_net"], serie),
              f"f-271-SB + filtre Carbon Arc ({COUT_PB_PRUDENT:.0f} pb)": RP.stats_serie(prudente["r_net"], serie)}
    return pd.DataFrame(lignes).T


# --------------------------------------------------------------------------- commandes

def lire_scores(chemin: str | None) -> pd.DataFrame | None:
    if not chemin:
        return None
    s = pd.read_parquet(chemin) if chemin.endswith(".parquet") else pd.read_csv(chemin)
    s["date"] = pd.to_datetime(s["date"]).dt.strftime("%Y-%m-%d")
    s["ticker"] = s["ticker"].astype(str).str.upper()
    return s


def exporter(scores: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Book filtré, journal et fichier Arcana contrôlé ; n'a besoin d'aucun cours."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    gel, secteur = book_gel(), secteurs()
    filtre, journal = filtrer(gel, Indicateurs(), secteur, scores)
    up = upload_arcana(filtre)
    ctl = controler(up, pd.read_csv(UPLOAD_GEL), secteur)
    ctl.update({"lignes_signalees": int(len(journal)), "remplacees": int((journal["raison"] == "remplacé").sum()),
                "banc": "scores du modèle" if scores is not None else f"book f-271-SB des {DATES_BANC} dates précédentes"})
    up.to_csv(UPLOAD_FILTRE, index=False)
    filtre.drop(columns="nom").to_csv(SORTIE / "positions_filtrees.csv", index=False)   # moins de 1 Mo
    journal.to_csv(SORTIE / "lignes_signalees.csv", index=False)
    (SORTIE / "controles.json").write_text(json.dumps(ctl, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{ctl['lignes_signalees']} lignes signalées, {ctl['remplacees']} remplacées ; {UPLOAD_FILTRE} contrôlé "
          f"({ctl['dates']} dates, {ctl['titres_min']} à {ctl['titres_max']} titres)")
    return gel, filtre, journal


def tester(scores: pd.DataFrame | None = None) -> dict:
    """Lecture du test : cours des titres échangés, série filtrée, comparaison avec le gel, verdict de REGLE.md."""
    gel, _, journal = exporter(scores)
    dates = sorted(gel["date"].unique())
    serie = pd.read_csv(SERIE_GEL, parse_dates=["date"]).set_index("date")
    rem = journal[journal["raison"] == "remplacé"]
    prix = cours(list(rem["retire"]) + list(rem["remplacant"]), "2020-11-01", "2026-09-10")
    quand = pd.Timestamp.now(tz="America/Montreal").isoformat(timespec="seconds")
    CQ.ajouter_ligne(SORTIE / "lectures_test.jsonl", {"quand": quand, "echanges": int(len(rem))})
    filtree, echanges = simuler(journal, serie, dates, prix, COUT_PB)
    prudente, _ = simuler(journal, serie, dates, prix, COUT_PB_PRUDENT)
    t = comparer(serie, filtree, prudente)
    annees = pd.DataFrame({"gel": ir_par_annee(serie["r_net"], serie),
                           "filtre": ir_par_annee(filtree["r_net"], serie)})
    sim = echanges[echanges["simule"]]
    e = sim["ecart_signe"]
    t_ecart = float(e.mean() / e.std(ddof=1) * np.sqrt(len(e))) if len(e) > 1 else float("nan")
    ir_gel, ir_filtre = float(t.iloc[0]["ir"]), float(t.iloc[1]["ir"])
    verdict = ("le filtre améliore f-271-SB" if ir_filtre > ir_gel and e.mean() > 0 and t_ecart >= 2
               else "non démontré")
    res = {"lecture": quand, "lignes_signalees": int(len(journal)), "remplacees": int(len(rem)),
           "simulees": int(len(sim)), "non_simulees_sans_cours": int(len(rem) - len(sim)),
           "ecart_signe_moyen_%": float(100 * e.mean()), "ecart_signe_t": t_ecart,
           "part_echanges_gagnants": float((e > 0).mean()) if len(e) else float("nan"),
           "IR_net_gel": ir_gel, "IR_net_filtre": ir_filtre, "IR_net_filtre_50pb": float(t.iloc[2]["ir"]),
           "VL_finale_gel_Md$": float(t.iloc[0]["fin"]), "VL_finale_filtre_Md$": float(t.iloc[1]["fin"]),
           "cout_echanges_%VL_par_an": float(100 * filtree["cout_echanges"].sum() / (len(filtree) / 252)),
           "verdict": verdict}
    t.to_csv(SORTIE / "comparaison.csv")
    annees.to_csv(SORTIE / "ir_par_annee.csv")
    echanges.to_csv(SORTIE / "echanges.csv", index=False)
    filtree.to_csv(SORTIE / "serie_test_filtre.csv", date_format="%Y-%m-%d", float_format="%.17g")
    (SORTIE / "resultats.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("commande", choices=["export", "test"])
    a.add_argument("--scores", help="table date, ticker, score du modèle f-271 (parquet ou csv), si disponible")
    x = a.parse_args()
    scores = lire_scores(x.scores)
    exporter(scores) if x.commande == "export" else tester(scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
