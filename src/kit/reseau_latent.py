"""Prévisions V1/V2 sur les entrées et millésimes de f-132, sans changer le kit gelé."""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from . import modele as M
from . import ridge_moyenne as RM
from . import variantes_ridge as VR

SORTIE = C.SORTIES / "reseau_latent"
CACHE = C.CACHE / "reseau_latent"
GRAINES = tuple(range(2710, 2715))
EPOQUES, PATIENCE, LOT = 40, 5, 2048
PAS, L2 = 0.001, 1e-4


def torch_cpu():
    """Charge PyTorch sur CPU, à quatre fils au plus."""
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch


def entrees(fin_cibles: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Même ordre, mêmes 147 rangs et même cible que ridge_moyenne.contexte."""
    cles, X, noms = M.rangs_mensuels()
    if len(noms) != 147 or X.shape[1] != 147:
        raise ValueError(f"147 caractéristiques attendues, reçu {X.shape[1]}")
    mc = VR.mois(cles["eom"]) + np.timedelta64(1, "M")
    y = cles["ret_exc_lead1m"].to_numpy(dtype=np.float32).copy()
    y[mc > VR.m(fin_cibles)] = np.nan
    return cles, X, mc, y


def masques(mc: np.ndarray, y: np.ndarray, annee: int) -> tuple[np.ndarray, np.ndarray]:
    """Découpage par mois cible de ridge_moyenne.calendrier."""
    fin, dv, fv = RM.calendrier(annee)
    connu = np.isfinite(y)
    tr = connu & (mc >= VR.DEBUT_TRAIN) & (mc <= fin)
    va = connu & (mc >= dv) & (mc <= fv)
    if not tr.any() or not va.any() or fv >= VR.m(f"{annee}-01"):
        raise ValueError(f"calendrier invalide {annee}")
    return np.flatnonzero(tr), np.flatnonzero(va)


def standardiser(X: np.ndarray, tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Statistiques apprises sur les seules lignes d'entraînement."""
    mu = X[tr].mean(0, dtype=np.float64)
    sd = X[tr].std(0, dtype=np.float64)
    sd[sd < 1e-12] = 1.0
    return ((X - mu) / sd).astype(np.float32), mu, sd


def couches(torch, latent: bool):
    """Construit le réseau des bêtas ou NN3 avec normalisation par lot."""
    nn = torch.nn
    tailles = (147, 32, 16, 5) if latent else (147, 32, 16, 8, 1)
    blocs = []
    for a, b in zip(tailles[:-2], tailles[1:-1]):
        blocs += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    blocs.append(nn.Linear(tailles[-2], tailles[-1]))
    return nn.Sequential(*blocs)


def groupes(mc: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
    """Indices des mois cibles, gardés ensemble pour les facteurs gérés."""
    return [indices[mc[indices] == m] for m in np.unique(mc[indices])]


def apprendre(annee: int, variante: str, graine: int, X: np.ndarray, mc: np.ndarray, y: np.ndarray) -> dict:
    """Apprentissage avec validation interne antérieure au millésime prédit."""
    torch = torch_cpu()
    tr, va = masques(mc, y, annee)
    Z, mu, sd = standardiser(X, tr)
    ym = float(y[tr].mean())
    torch.manual_seed(graine)
    latent = variante == "V1"
    net = couches(torch, latent)
    poids = torch.nn.Linear(147, 5, bias=False) if latent else None
    param = list(net.parameters()) + (list(poids.parameters()) if latent else [])
    opt = torch.optim.Adam(param, lr=PAS, weight_decay=L2)
    val_groupes = groupes(mc, va) if latent else None
    train_groupes = groupes(mc, tr) if latent else None
    meilleur, attente, historique = float("inf"), 0, []

    def perte(indices: np.ndarray, former: bool) -> float:
        net.train(former)
        if poids is not None:
            poids.train(former)
        blocs = (train_groupes if former else val_groupes) if latent else [indices[i:i + LOT] for i in range(0, len(indices), LOT)]
        cumul, n = 0.0, 0
        ordre = np.random.default_rng(graine + len(historique)).permutation(len(blocs)) if former else np.arange(len(blocs))
        with torch.set_grad_enabled(former):
            for j in ordre:
                ix = blocs[j]
                z = torch.from_numpy(Z[ix])
                yy = torch.from_numpy(y[ix] - ym).reshape(-1, 1)
                if former:
                    opt.zero_grad()
                if latent:
                    f = (poids(z) * yy).mean(0)
                    pred = (net(z) * f).sum(1, keepdim=True)
                else:
                    pred = net(z)
                err = ((pred - yy) ** 2).mean()
                if former:
                    err.backward()
                    opt.step()
                cumul += float(err.detach()) * len(ix)
                n += len(ix)
        return cumul / n

    debut = time.monotonic()
    for e in range(EPOQUES):
        train = perte(tr, True)
        val = perte(va, False)
        historique.append({"epoque": e + 1, "train": train, "validation": val})
        if val < meilleur - 1e-8:
            meilleur, attente = val, 0
            etat = {k: v.detach().clone() for k, v in net.state_dict().items()}
            etat_poids = {k: v.detach().clone() for k, v in poids.state_dict().items()} if latent else None
        else:
            attente += 1
            if attente >= PATIENCE:
                break
    net.load_state_dict(etat)
    if latent:
        poids.load_state_dict(etat_poids)
    modele = {"annee": annee, "variante": variante, "graine": graine, "mu": mu, "sd": sd, "ym": ym,
              "net": etat, "poids": etat_poids, "historique": historique, "secondes": time.monotonic() - debut,
              "train_fin": str(RM.calendrier(annee)[0]), "val_fin": str(RM.calendrier(annee)[2])}
    return modele


def chemin_modele(annee: int, variante: str, graine: int) -> Path:
    return CACHE / "modeles" / f"{variante}_{annee}_{graine}.pkl"


def modele(annee: int, variante: str, graine: int, X: np.ndarray, mc: np.ndarray, y: np.ndarray) -> dict:
    """Réutilise le modèle entraîné de ce millésime."""
    chemin = chemin_modele(annee, variante, graine)
    if chemin.exists():
        return pickle.loads(chemin.read_bytes())
    mod = apprendre(annee, variante, graine, X, mc, y)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(pickle.dumps(mod))
    print(f"{variante} {annee} graine {graine}: {len(mod['historique'])} époques, {mod['secondes']:.1f} s", flush=True)
    return mod


def predire_mod(mod: dict, X: np.ndarray, mc: np.ndarray, y: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Prédit en n'utilisant pour V1 que les facteurs réalisés avant le mois cible."""
    torch = torch_cpu()
    latent = mod["variante"] == "V1"
    net = couches(torch, latent)
    net.load_state_dict(mod["net"])
    net.eval()
    poids = torch.nn.Linear(147, 5, bias=False) if latent else None
    if latent:
        poids.load_state_dict(mod["poids"])
        poids.eval()
    Z = ((X - mod["mu"]) / mod["sd"]).astype(np.float32)
    out = np.empty(len(indices), dtype=np.float32)
    with torch.no_grad():
        if not latent:
            for a in range(0, len(indices), LOT):
                b = indices[a:a + LOT]
                out[a:a + LOT] = net(torch.from_numpy(Z[b])).numpy().ravel() + mod["ym"]
        else:
            for m in np.unique(mc[indices]):
                cible = np.flatnonzero(mc[indices] == m)
                anciens = np.flatnonzero((mc < m) & (mc >= m - np.timedelta64(12, "M")) & np.isfinite(y))
                facteurs = []
                for g in groupes(mc, anciens):
                    z = torch.from_numpy(Z[g])
                    yy = torch.from_numpy(y[g] - mod["ym"]).reshape(-1, 1)
                    facteurs.append((poids(z) * yy).mean(0).numpy())
                f = np.mean(facteurs, axis=0) if facteurs else np.zeros(5)
                for a in range(0, len(cible), LOT):
                    ix = cible[a:a + LOT]
                    out[ix] = net(torch.from_numpy(Z[indices[ix]])).numpy() @ f + mod["ym"]
    return out


def previsions(periode: str, variante: str, graines: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Moyenne des mêmes trois millésimes que f-132 et des graines de NN3."""
    graines = (GRAINES[0],) if variante == "V1" else (graines or GRAINES)
    chemin = CACHE / "previsions" / f"{periode}_{variante}_{len(graines)}.parquet"
    if chemin.exists():
        return pd.read_parquet(chemin)
    cles, X, mc, y = entrees("2020-12" if periode != "test" else "2026-08")
    eom = VR.mois(cles["eom"])
    morceaux = []
    for annee in RM.ANNEES[periode]:
        ix = np.flatnonzero((mc >= VR.m(f"{annee}-01")) & (mc <= VR.m(f"{annee}-12")))
        if periode == "test":
            ix = ix[eom[ix] <= VR.m("2026-07")]
        estimations = []
        for a in range(max(2017, annee - 2), annee + 1):
            for g in graines:
                mod = modele(a, variante, g, X, mc, y)
                assert RM.calendrier(a)[2] < mc[ix].min()
                estimations.append(predire_mod(mod, X, mc, y, ix))
        d = cles.loc[ix, ["permno", "eom"]].copy()
        d["ridge"] = np.mean(estimations, axis=0)
        morceaux.append(d)
    out = pd.concat(morceaux, ignore_index=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(chemin, index=False)
    return out


def rangs(scores: pd.DataFrame) -> pd.Series:
    """Rangs centrés par mois, clés inchangées."""
    return scores.groupby("eom")["ridge"].transform(lambda s: 2 * (rankdata(s) - 1) / max(len(s) - 1, 1) - 1)


def combinaison(periode: str, gagnant: str, graines: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Moyenne des rangs de f-271 et du réseau retenu en validation."""
    base = RM.previsions(periode, "f-132_estimations")[["permno", "eom", "ridge"]]
    autre = previsions(periode, gagnant, graines)
    if not base[["permno", "eom"]].equals(autre[["permno", "eom"]]):
        raise ValueError("prévisions désalignées")
    out = base.copy()
    out["ridge"] = (rangs(base).to_numpy() + rangs(autre).to_numpy()) / 2
    return out
