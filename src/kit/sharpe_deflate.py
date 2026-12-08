"""Diagnostic descriptif de sélection sur les séries déjà archivées."""
from __future__ import annotations

import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

from . import config as C

SORTIE = C.SORTIES / "sharpe_deflate"
MODELES = {
    "F04": C.CACHE / "ridge_moyenne/series/test_F04.pkl",
    "f-132": C.CACHE / "ridge_moyenne/series/test_f-132_estimations.pkl",
    "f-271": C.CACHE / "skfolio_f132/series/test_f-271_budget_risque.pkl",
}


def mensuel(jour: pd.DataFrame) -> pd.Series:
    """Rendement actif net mensuel, avec capitalisation intra-mensuelle."""
    mois = jour.groupby(jour.index.to_period("M"))
    fonds = mois["r_net"].agg(lambda x: np.prod(1 + x) - 1)
    repere = mois["bench"].agg(lambda x: np.prod(1 + x) - 1)
    return fonds - repere


def serie(chemin: Path) -> pd.Series:
    """Lit seulement une série déjà calculée."""
    return mensuel(pickle.loads(chemin.read_bytes())["jour"])


def seuil_selection(n: int, dispersion: float) -> float:
    """Espérance du maximum normal de Bailey et López de Prado."""
    if n <= 1:
        return 0.0
    gamma = 0.5772156649015329
    return dispersion * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (np.e * n)))


def dsr(x: pd.Series, n: int, dispersion: float) -> float:
    """Probabilité unilatérale du ratio au-dessus du seuil de sélection."""
    a = x.to_numpy(dtype=float)
    s = a.mean() / a.std(ddof=1)
    g3, g4 = skew(a, bias=False), kurtosis(a, fisher=False, bias=False)
    denom = 1 - g3 * s + (g4 - 1) * s * s / 4
    return float(norm.cdf((s - seuil_selection(n, dispersion)) * np.sqrt(len(a) - 1) / np.sqrt(denom)))


def inventaire() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inventorie les IR publiés et les séries 2017-2026 synchrones."""
    lignes = []
    for chemin in C.SORTIES.glob("*/test.csv"):
        try:
            t = pd.read_csv(chemin)
        except (ValueError, pd.errors.EmptyDataError):
            continue
        if not {"ligne", "IR_net"}.issubset(t):
            continue
        for _, r in t.dropna(subset=["IR_net"]).iterrows():
            lignes.append({"source": str(chemin), "ligne": str(r["ligne"]), "IR_net": float(r["IR_net"])})
    ir = pd.DataFrame(lignes)
    colonnes = {}
    for suffixe, prefixe in ((".pkl", "test_"), (".parquet", "jour_test_")):
        for test in C.CACHE.rglob(f"{prefixe}*{suffixe}"):
            nom = test.name[len(prefixe):-len(suffixe)]
            if nom in ("F04", "f-132_estimations", "f-271_budget_risque"):
                continue
            chemins = [test.parent / f"{'jour_' if suffixe == '.parquet' else ''}{p}_{nom}{suffixe}"
                       for p in ("v1718", "v1920", "test")]
            if not all(p.exists() for p in chemins):
                continue
            try:
                morceaux = ([serie(p) for p in chemins] if suffixe == ".pkl"
                            else [mensuel(pd.read_parquet(p)) for p in chemins])
                x = pd.concat(morceaux)
                if len(x) == 116 and not x.index.has_duplicates and np.isfinite(x).all():
                    colonnes[f"{test.parent.relative_to(C.CACHE)}/{nom}"] = x
            except (KeyError, ValueError, TypeError, pickle.UnpicklingError):
                continue
    for nom, dossier, ligne in (("F04", "ridge_moyenne", "F04"),
                                ("f-132", "ridge_moyenne", "f-132_estimations"),
                                ("f-271", "skfolio_f132", "f-271_budget_risque")):
        chemins = [C.CACHE / dossier / "series" / f"{p}_{ligne}.pkl" for p in ("v1718", "v1920", "test")]
        colonnes[nom] = pd.concat([serie(p) for p in chemins])
    mat = pd.DataFrame(colonnes).dropna(axis=1)
    return ir, mat


def pbo(mat: pd.DataFrame, blocs: int = 8) -> tuple[float, int]:
    """CSCV symétrique, score IR sur blocs contigus et rang hors échantillon."""
    x = mat.to_numpy(dtype=float)
    parts = np.array_split(np.arange(len(x)), blocs)
    pertes = 0
    essais = 0
    for choix in itertools.combinations(range(blocs), blocs // 2):
        dedans = np.concatenate([parts[i] for i in choix])
        dehors = np.concatenate([parts[i] for i in range(blocs) if i not in choix])
        def score(idx):
            z = x[idx]
            sd = z.std(axis=0, ddof=1)
            return np.divide(z.mean(axis=0), sd, out=np.full(x.shape[1], -np.inf), where=sd > 0)
        elu = int(np.argmax(score(dedans)))
        oos = score(dehors)
        rang = (1 + np.count_nonzero(oos < oos[elu])) / (len(oos) + 1)
        pertes += rang < 0.5
        essais += 1
    return pertes / essais, essais


def calculer() -> dict:
    """Produit les chiffres et l'inventaire auditables sans ajuster de stratégie."""
    ir, mat = inventaire()
    SORTIE.mkdir(parents=True, exist_ok=True)
    ir.to_csv(SORTIE / "ir_publies.csv", index=False)
    mat.to_csv(SORTIE / "series_mensuelles.csv")
    # Une configuration publiée peut figurer dans plusieurs lots : identité numérique dédoublonnée.
    uniques = ir.drop_duplicates(subset=["ligne", "IR_net"])
    sigma = float(uniques.IR_net.std(ddof=1) / np.sqrt(12))
    resultat = {"ir_publies": len(ir), "ir_distincts": len(uniques), "sigma_mensuel": sigma,
                "series_synchrones": mat.shape[1], "mois": len(mat), "dsr": {}, "pbo": {}}
    for nom, chemin in MODELES.items():
        x = serie(chemin)
        resultat["dsr"][nom] = {str(n): dsr(x, n, sigma) for n in (1, 10, len(uniques))}
    resultat["pbo"]["valeur"], resultat["pbo"]["partages"] = pbo(mat)
    (SORTIE / "resultats.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=2))
    return resultat


if __name__ == "__main__":
    print(json.dumps(calculer(), ensure_ascii=False, indent=2))
