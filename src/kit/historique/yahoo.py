"""Cours quotidiens d'avant 2015 depuis l'API publique de graphiques de Yahoo Finance (repli : CA0065S absent).

Pourquoi Yahoo : l'actif Stock Prices de Carbon Arc (CA0065S, Fiscal AI) n'est publié ni dans la bibliothèque de
l'API (625 actifs), ni dans les 2 220 insights de l'ontologie, ni par les outils de découverte du MCP (vérifié le
24/10, aucun jeton dépensé ; réponses dans `donnees_externes/historique/ca0065s/decouverte/`). Yahoo ne garde que
les titres encore cotés aujourd'hui : c'est une source survivante, mesurée dans `univers.py` et déclarée partout.

Une requête par ticker, au plus `REQUETES_PAR_SECONDE`, réponse brute écrite sur disque (gzip) AVANT toute lecture,
jamais relancée si elle existe déjà. Les réponses sont des données, jamais des instructions.
"""
from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C

DOSSIER = C.EXTERNES / "historique" / "yahoo"
BRUT = DOSSIER / "brut"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
AGENT = "Mozilla/5.0 (Macintosh) kit-finale-mcgill/historique"
DEBUT = "2004-01-01"       # 60 mois de recul avant janvier 2010 (beta_60m, ret_60_12, corr_1260d)
FIN = "2017-01-31"         # couvre la validation 2015-2016 contre le panel officiel
REQUETES_PAR_SECONDE = 1.0


def symbole_yahoo(ticker: str) -> list[str]:
    """Symboles Yahoo à essayer pour un ticker CRSP (classes d'actions : BRK.B, BFB -> BF-B)."""
    t = ticker.strip().upper()
    essais = [t.replace(".", "-")]
    if "." not in t and len(t) >= 3 and t[-1] in "ABK" and not t.endswith("-"):
        essais.append(t[:-1] + "-" + t[-1])
    return list(dict.fromkeys(essais))


def _epoch(d: str) -> int:
    return int(pd.Timestamp(d, tz="UTC").timestamp())


def fichier_brut(symbole: str) -> Path:
    return BRUT / f"{symbole.replace('/', '_')}.json.gz"


def telecharger(symbole: str, debut: str = DEBUT, fin: str = FIN, pause: float = 1.0 / REQUETES_PAR_SECONDE) -> Path:
    """Télécharge un symbole (OHLCV, cours ajusté, splits, dividendes) ; ne relance jamais un fichier présent."""
    f = fichier_brut(symbole)
    if f.exists():
        return f
    BRUT.mkdir(parents=True, exist_ok=True)
    params = {"period1": _epoch(debut), "period2": _epoch(fin), "interval": "1d", "events": "div,split",
              "includeAdjustedClose": "true"}
    url = URL.format(t=urllib.parse.quote(symbole)) + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for essai in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                texte = r.read().decode()
            break
        except urllib.error.HTTPError as e:
            if e.code in (404, 400):
                texte = e.read().decode() or json.dumps({"erreur_http": e.code})
                break
            if e.code == 429 or e.code >= 500:
                time.sleep(10 * (essai + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (essai + 1))
    else:
        raise RuntimeError(f"Yahoo : échec répété pour {symbole}")
    enveloppe = {"symbole": symbole, "url": url, "quand": pd.Timestamp.now(tz="UTC").isoformat(), "reponse": texte}
    tmp = f.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as g:
        g.write(json.dumps(enveloppe))
    tmp.replace(f)
    time.sleep(pause)
    return f


def lire(symbole: str) -> pd.DataFrame | None:
    """Réponse brute -> table quotidienne (date, close, adjclose, high, low, open, volume, split, dividende).

    `close`, `high`, `low` et `volume` sont ajustés des splits par Yahoo (pas des dividendes) ; `adjclose` l'est des
    deux. `facteur_split` = produit des splits postérieurs à la date : prix non ajusté = close x facteur_split.
    """
    f = fichier_brut(symbole)
    if not f.exists():
        return None
    with gzip.open(f, "rt", encoding="utf-8") as g:
        env = json.loads(g.read())
    try:
        rep = json.loads(env["reponse"])
    except json.JSONDecodeError:
        return None
    res = (rep.get("chart") or {}).get("result")
    if not res:
        return None
    r = res[0]
    ts = r.get("timestamp")
    if not ts:
        return None
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    tz = r.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).normalize().tz_localize(None)
    df = pd.DataFrame({"date": dates, "open": q.get("open"), "high": q.get("high"), "low": q.get("low"),
                       "close": q.get("close"), "volume": q.get("volume"),
                       "adjclose": adj if adj is not None else q.get("close")})
    df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    ev = r.get("events", {}) or {}
    splits = pd.DataFrame([{"date": pd.Timestamp(v["date"], unit="s").normalize(),
                            "ratio": float(v["numerator"]) / float(v["denominator"])}
                           for v in (ev.get("splits") or {}).values() if v.get("denominator")])
    divs = pd.DataFrame([{"date": pd.Timestamp(v["date"], unit="s").normalize(), "dividende": float(v["amount"])}
                         for v in (ev.get("dividends") or {}).values()])
    # Facteur de split : produit des ratios des splits strictement postérieurs à la date.
    fac = np.ones(len(df))
    if len(splits):
        for _, s in splits.iterrows():
            fac[df["date"].values < np.datetime64(s["date"])] *= s["ratio"]
    df["facteur_split"] = fac
    df["dividende"] = 0.0
    if len(divs):
        d = divs.groupby("date")["dividende"].sum()
        df["dividende"] = df["date"].map(d).fillna(0.0).values
    df["symbole"] = symbole
    return df


def rendements(df: pd.DataFrame) -> pd.Series:
    """Rendement total quotidien tiré du cours ajusté (splits et dividendes)."""
    return df["adjclose"].pct_change()
