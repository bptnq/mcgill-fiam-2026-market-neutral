"""Bloc Carbon Arc de f-060, Ridge annuel de f-132 et livre f-271."""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as B
from . import carbon_arc_variantes as CA
from . import config as C
from . import f04 as F4
from . import modele as M
from . import optimisation as O
from . import ridge_moyenne as RM
from . import skfolio_f132 as SK
from . import variantes_ridge as VR

SOURCE_CACHE = C.CACHE
SORTIE = C.SORTIES / 'f340'
CACHE = C.CACHE / 'f340'
BASE = SK.BUDGET
VARIANTE = 'f-340_ca_bloc_f271'


def configurer_sources() -> None:
    """Oriente les lectures vers les caches existants, sans les copier."""
    C.CACHE = SOURCE_CACHE
    RM.CACHE = SOURCE_CACHE / 'ridge_moyenne'
    SK.CACHE = SOURCE_CACHE / 'skfolio_f132'
    CA.CACHE = SOURCE_CACHE / 'carbon_arc_variables'


def contexte(periode: str):
    """Construit les entrées f-060 et masque les cibles hors calendrier autorisé."""
    cles, X, noms = M.rangs_mensuels()
    assert len(noms) == 147
    limite = pd.Timestamp('2020-12-31') if periode != 'test' else pd.Timestamp('2026-07-31')
    garder = pd.to_datetime(cles['eom']).to_numpy() <= np.datetime64(limite)
    cles, X = cles.loc[garder].reset_index(drop=True), X[garder]
    v = CA.variables_cache()
    v = v.loc[pd.to_datetime(v['eom']).to_numpy() <= np.datetime64(limite)].reset_index(drop=True)
    if len(v) != len(cles) or not v[['permno', 'eom']].equals(cles[['permno', 'eom']]):
        raise ValueError('panel Carbon Arc non aligné avec les 147 caractéristiques')
    A, noms_bloc = CA.entrees_bloc(cles, v)
    Z = np.hstack([X, A])
    mc = VR.mois(cles['eom']) + np.timedelta64(1, 'M')
    y = cles['ret_exc_lead1m'].to_numpy(dtype=np.float64).copy()
    y[mc > (VR.m('2020-12') if periode != 'test' else VR.m('2026-08'))] = np.nan
    return cles, Z, mc, VR.Sommes(Z, y, np.ones(len(y)), mc), noms_bloc


def previsions(periode: str) -> pd.DataFrame:
    """Réapprend chaque millésime annuel puis moyenne les trois derniers."""
    fichier = CACHE / 'previsions' / f'{periode}_{VARIANTE}.parquet'
    if fichier.exists():
        return pd.read_parquet(fichier)
    cles, Z, mc, sommes, noms_bloc = contexte(periode)
    assert noms_bloc and Z.shape[1] == 147 + len(noms_bloc)
    anciens, morceaux = {}, []
    for annee in RM.ANNEES[periode]:
        idx = np.flatnonzero((mc >= VR.m(f'{annee}-01')) & (mc <= VR.m(f'{annee}-12')))
        if periode == 'test':
            idx = idx[VR.mois(cles['eom'].iloc[idx]) <= VR.m('2026-07')]
        millesimes = range(max(2017, annee - 2), annee + 1)
        for a in millesimes:
            if a not in anciens:
                fin, dv, fv = RM.calendrier(a)
                assert fv < mc[idx].min()
                anciens[a] = VR.ajuster(sommes.total(VR.DEBUT_TRAIN, fin), sommes.total(dv, fv))
        p = cles.loc[idx, ['permno', 'eom']].copy()
        p['ridge'] = RM.moyenne_previsions(Z, idx, [anciens[a] for a in millesimes])
        morceaux.append(p)
    pred = pd.concat(morceaux, ignore_index=True)
    fichier.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(fichier, index=False)
    return pred


def serie(periode: str, nom: str) -> dict:
    """Charge la référence archivée ou la série locale."""
    if nom == BASE:
        return SK.serie(periode, BASE)
    return pickle.loads((CACHE / 'series' / f'{periode}_{VARIANTE}.pkl').read_bytes())


def simuler(periode: str) -> dict:
    """Change uniquement le score avant le moteur f-271."""
    pred = previsions(periode)
    prep = B.preparer(pred, 'ridge', debut=F4.PERIODES[periode][0])
    res, obj, jambes, formations = SK.simuler(BASE, periode, prep)
    garde = {'jour': res['jour'], 'rebal': res['rebal'], 'formations': res['formations'],
             'initiales': F4.initiales(res, obj), 'jambes': jambes, 'journal_formations': formations,
             'annuel': O.annuel(res).assign(ligne=VARIANTE, periode=periode)}
    fichier = CACHE / 'series' / f'{periode}_{VARIANTE}.pkl'
    fichier.parent.mkdir(parents=True, exist_ok=True)
    fichier.write_bytes(pickle.dumps(garde))
    return garde


def lire(periode: str, nom: str) -> dict:
    """Joint les blocs de validation, chacun démarrant avec un livre vide."""
    return SK.joindre([serie(p, nom) for p in ('v1718', 'v1920')]) if periode == '2017-2020' else serie(periode, nom)


def tableau(periode: str) -> pd.DataFrame:
    """Mesure les deux livres et la différence appariée."""
    ref = lire(periode, BASE)['jour']
    lignes = []
    for nom in (BASE, VARIANTE):
        s = lire(periode, nom)
        d = {'periode': periode, 'ligne': nom, **SK.mesurer_serie(s)}
        if nom != BASE:
            d.update(F4.t_contre(s['jour'], ref))
        lignes.append(d)
    return pd.DataFrame(lignes)


def choisir(tab: pd.DataFrame) -> dict:
    """Applique les cinq portes fixées avant le calcul."""
    t = tab.set_index('ligne')
    base, x = t.loc[BASE], t.loc[VARIANTE]
    portes = {'aucun_refus': bool(x.get('replis_formation', 0) == 0 and x.get('replis_jambe', 0) == 0),
              'beta_quotidien': bool(abs(x['beta_quotidien']) <= 0.10),
              'beta_mensuel': bool(abs(x['beta_mensuel']) <= 0.10),
              'rotation': bool(x['rotation_9.3_%/an'] < 400),
              'marge_IR': bool(x['IR_net'] >= base['IR_net'] + 0.10),
              't_diff': bool(x['t_diff'] >= 1.5)}
    return {'ligne': VARIANTE if all(portes.values()) else BASE, 'portes': portes,
            'IR_net_f271': float(base['IR_net']), 'IR_net_f340': float(x['IR_net']),
            't_diff': float(x['t_diff'])}


def valider() -> dict:
    """Calcule la validation et écrit le choix avant le test."""
    SORTIE.mkdir(parents=True, exist_ok=True)
    for periode in ('v1718', 'v1920'):
        simuler(periode)
        tableau(periode).to_csv(SORTIE / f'{periode}.csv', index=False)
    tab = tableau('2017-2020')
    tab.to_csv(SORTIE / 'validation.csv', index=False)
    choix = choisir(tab)
    (SORTIE / 'choix.json').write_text(json.dumps(choix, ensure_ascii=False, indent=2))
    return choix


def test(lecture: str) -> None:
    """Lit le test une fois après le commit du choix."""
    f = SORTIE / 'choix.json'
    assert f.exists() and not subprocess.run(['git', 'status', '--porcelain', '--', str(f)], capture_output=True, text=True).stdout
    assert subprocess.run(['git', 'ls-files', '--error-unmatch', str(f)], capture_output=True).returncode == 0
    horodatage = SORTIE / 'lecture.json'
    assert not horodatage.exists()
    horodatage.write_text(json.dumps({'numero': lecture, 'debut': datetime.now().isoformat(timespec='seconds')}))
    simuler('test')
    tableau('test').to_csv(SORTIE / 'test.csv', index=False)
    pd.concat([serie('test', n)['annuel'] for n in (BASE, VARIANTE)]).to_csv(SORTIE / 'test_annuel.csv', index=False)
    h = json.loads(horodatage.read_text())
    h['fin'] = datetime.now().isoformat(timespec='seconds')
    horodatage.write_text(json.dumps(h))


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
