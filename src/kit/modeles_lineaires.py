"""Trois modèles linéaires dans le calendrier f-132 et le portefeuille f-271."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import enet_path

from . import backtest as B
from . import config as C
from . import f04 as F4
from . import modele as M
from . import optimisation as O
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK
from . import variantes_ridge as VR

SOURCE_CACHE = C.CACHE
SORTIE = C.SORTIES / 'f330'
CACHE = C.CACHE / 'f330'
BASE = SK.BUDGET
F330, F331, F332 = 'f-330_elasticnet', 'f-331_ridge_rang', 'f-332_pls'
VARIANTES = (F330, F331, F332)
ALPHAS = VR.ALPHAS
COMPOSANTES = (1, 3, 5, 10)


def configurer_sources() -> None:
    """Lit les caches archivés par leurs chemins absolus, sans effet à l'import."""
    C.CACHE = SOURCE_CACHE
    RM.CACHE = SOURCE_CACHE / 'ridge_moyenne'
    SK.CACHE = SOURCE_CACHE / 'skfolio_f132'


def statistiques(tr: dict, va: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardise avec l'entraînement et prépare la perte de validation."""
    n = tr['n']
    mu = tr['sx'] / n
    sd = np.sqrt(np.maximum(np.diag(tr['sxx']) / n - mu * mu, 0))
    sd[sd < 1e-12] = 1
    ym = tr['sy'] / n
    G = (tr['sxx'] - n * np.outer(mu, mu)) / np.outer(sd, sd)
    xy = (tr['sxy'] - n * mu * ym) / sd
    nv = va['n']
    gv = (va['sxx'] - np.outer(va['sx'], mu) - np.outer(mu, va['sx']) + nv * np.outer(mu, mu)) / np.outer(sd, sd)
    xyv = (va['sxy'] - ym * va['sx'] - mu * va['sy'] + nv * mu * ym) / sd
    yyv = va['syy'] - 2 * ym * va['sy'] + nv * ym * ym
    return mu, sd, G, xy, ym, gv, np.array([*xyv, yyv, nv])


def matrice_equivalente(G: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construit des lignes centrées ayant exactement les mêmes produits croisés."""
    vp, V = np.linalg.eigh(G)
    vp = np.maximum(vp, 1e-10)
    X = np.sqrt(vp)[:, None] * V.T
    y = np.linalg.lstsq(X.T, xy, rcond=1e-10)[0]
    return np.vstack([X, -X]) / np.sqrt(2), np.r_[y, -y] / np.sqrt(2)


def erreur(b: np.ndarray, gv: np.ndarray, termes: np.ndarray) -> float:
    """Erreur quadratique sur la validation, sans relire ses lignes."""
    xyv, yyv, nv = termes[:-2], termes[-2], termes[-1]
    return float((yyv - 2 * b @ xyv + b @ gv @ b) / nv)


def ajuster(tr: dict, va: dict, nom: str) -> dict:
    """Choisit la pénalité ou le nombre de composantes sur la validation antérieure."""
    if nom == F331:
        return VR.ajuster(tr, va)
    mu, sd, G, xy, ym, gv, termes = statistiques(tr, va)
    X, y = matrice_equivalente(G, xy)
    if nom == F330:
        # alpha de sklearn multiplie 1/(2n) ; la grille a les unités de la pénalité Ridge ||y-Xb||².
        grille = ALPHAS[::-1]
        _, coefs, _ = enet_path(X, y, l1_ratio=0.5, alphas=grille / len(X),
                                precompute=X.T @ X, Xy=X.T @ y, max_iter=10000, tol=1e-5)
        candidats = coefs.T
        valeurs = grille
    elif nom == F332:
        candidats = [PLSRegression(n_components=k, scale=False).fit(X, y).coef_.reshape(-1)
                      for k in COMPOSANTES]
        valeurs = COMPOSANTES
    else:
        raise ValueError(nom)
    pertes = [erreur(b, gv, termes) for b in candidats]
    choix = int(np.argmin(pertes))
    return {'mu': mu, 'sd': sd, 'ym': ym, 'b': np.asarray(candidats[choix]),
            'parametre': float(valeurs[choix]), 'mse_val': pertes[choix]}


def contexte(nom: str, fin_cibles: str):
    """Masque les cibles futures avant les sommes mensuelles."""
    cles, Z, noms = M.rangs_mensuels()
    assert len(noms) == 147
    mc = VR.mois(cles['eom']) + np.timedelta64(1, 'M')
    y = cles['ret_exc_lead1m'].to_numpy(dtype=np.float64).copy()
    y[mc > VR.m(fin_cibles)] = np.nan
    if nom == F331:
        y = VR.cible_rang(y, mc)
    return cles, Z, mc, VR.Sommes(Z, y, np.ones(len(y)), mc)


def previsions(periode: str, nom: str) -> pd.DataFrame:
    """Applique la moyenne des trois derniers millésimes aux caractéristiques courantes."""
    fichier = CACHE / 'previsions' / f'{periode}_{nom}.parquet'
    if fichier.exists():
        return pd.read_parquet(fichier)
    cles, Z, mc, S = contexte(nom, '2020-12' if periode != 'test' else '2026-08')
    eom = VR.mois(cles['eom'])
    anciens, morceaux = {}, []
    for annee in RM.ANNEES[periode]:
        idx = np.flatnonzero((mc >= VR.m(f'{annee}-01')) & (mc <= VR.m(f'{annee}-12')))
        if periode == 'test':
            idx = idx[eom[idx] <= VR.m('2026-07')]
        millesimes = range(max(2017, annee - 2), annee + 1)
        for a in millesimes:
            if a not in anciens:
                fin, dv, fv = RM.calendrier(a)
                assert fv < mc[idx].min()
                anciens[a] = ajuster(S.total(VR.DEBUT_TRAIN, fin), S.total(dv, fv), nom)
        out = cles.loc[idx, ['permno', 'eom']].copy()
        out['ridge'] = RM.moyenne_previsions(Z, idx, [anciens[a] for a in millesimes])
        morceaux.append(out)
    pred = pd.concat(morceaux, ignore_index=True)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(fichier, index=False)
    return pred


def serie(periode: str, nom: str) -> dict:
    """Lit la référence ou une simulation locale."""
    if nom == BASE:
        return SK.serie(periode, BASE)
    return pickle.loads((CACHE / 'series' / f'{periode}_{nom}.pkl').read_bytes())


def simuler(periode: str, nom: str) -> dict:
    """Remplace seulement le score avant la construction f-271."""
    debut = time.monotonic()
    pred = previsions(periode, nom)
    prep = B.preparer(pred, 'ridge', debut=F4.PERIODES[periode][0])
    res, obj, jambes, formations = SK.simuler(BASE, periode, prep)
    garde = {'jour': res['jour'], 'rebal': res['rebal'], 'formations': res['formations'],
             'initiales': F4.initiales(res, obj), 'jambes': jambes, 'journal_formations': formations,
             'annuel': O.annuel(res).assign(ligne=nom, periode=periode)}
    fichier = CACHE / 'series' / f'{periode}_{nom}.pkl'
    fichier.parent.mkdir(parents=True, exist_ok=True)
    fichier.write_bytes(pickle.dumps(garde))
    duree = time.monotonic() - debut
    print(f'{periode} {nom}: {duree:.1f} s', flush=True)
    if duree > 1200:
        raise TimeoutError(f'{nom} dépasse 20 minutes sur {periode}')
    return garde


def lire(periode: str, nom: str) -> dict:
    """Joint les deux blocs de validation sans continuité de portefeuille."""
    return SK.joindre([serie(p, nom) for p in ('v1718', 'v1920')]) if periode == '2017-2020' else serie(periode, nom)


def tableau(periode: str) -> pd.DataFrame:
    """Mesure IR, bêta, rotation, coûts et baisse, avec t face à f-271."""
    ref = lire(periode, BASE)['jour']
    lignes = []
    for nom in (BASE, *VARIANTES):
        s = lire(periode, nom)
        d = {'periode': periode, 'ligne': nom, **SK.mesurer_serie(s)}
        if nom != BASE:
            d.update(F4.t_contre(s['jour'], ref))
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(tab: pd.DataFrame) -> dict:
    """Applique la règle publiée avant calcul, sans consulter le test."""
    t = tab.set_index('ligne')
    ref = float(t.loc[BASE, 'IR_net'])
    details = {}
    for nom in VARIANTES:
        x = t.loc[nom]
        ok = (x['IR_net'] >= ref + 0.10 and x['t_diff'] >= 1.5
              and abs(x['beta_quotidien']) <= 0.10 and abs(x['beta_mensuel']) <= 0.10
              and x['rotation_9.3_%/an'] < 400
              and x.get('replis_formation', 0) == 0 and x.get('replis_jambe', 0) == 0)
        details[nom] = {'eligible': bool(ok), 'IR_net': float(x['IR_net']), 't_diff': float(x['t_diff'])}
    admis = sorted((n for n in VARIANTES if details[n]['eligible']),
                   key=lambda n: (-details[n]['IR_net'], n))
    return {'ligne': admis[0] if admis else BASE, 'IR_net_f271': ref, 'candidats': details}


def valider() -> dict:
    """Simule les 48 mois de choix et écrit le verdict avant le test."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    for periode in ('v1718', 'v1920'):
        for nom in VARIANTES:
            simuler(periode, nom)
        tableau(periode).to_csv(SORTIE / f'{periode}.csv', index=False)
    tab = tableau('2017-2020')
    tab.to_csv(SORTIE / 'validation.csv', index=False)
    choix = choisir(tab)
    (SORTIE / 'choix.json').write_text(json.dumps(choix, ensure_ascii=False, indent=2))
    return choix


def test(lecture: str) -> None:
    """Lit le test une seule fois après publication du choix."""
    f = SORTIE / 'choix.json'
    assert f.exists() and not subprocess.run(['git', 'status', '--porcelain', '--', str(f)], capture_output=True, text=True).stdout
    assert subprocess.run(['git', 'ls-files', '--error-unmatch', str(f)], capture_output=True).returncode == 0
    horodatage = SORTIE / 'lecture.json'
    assert not horodatage.exists()
    horodatage.write_text(json.dumps({'numero': lecture, 'debut': datetime.now().isoformat(timespec='seconds')}))
    for nom in VARIANTES:
        simuler('test', nom)
    tableau('test').to_csv(SORTIE / 'test.csv', index=False)
    pd.concat([serie('test', n)['annuel'] for n in (BASE, *VARIANTES)]).to_csv(SORTIE / 'test_annuel.csv', index=False)
    horodatage.write_text(json.dumps({'numero': lecture, 'debut': json.loads(horodatage.read_text())['debut'],
                                      'fin': datetime.now().isoformat(timespec='seconds')}))


if __name__ == '__main__':
    configurer_sources()
    p = argparse.ArgumentParser()
    p.add_argument('etape', choices=('valider', 'test'))
    p.add_argument('--lecture', default='')
    a = p.parse_args()
    if a.etape == 'valider':
        print(valider())
    else:
        assert a.lecture
        test(a.lecture)
