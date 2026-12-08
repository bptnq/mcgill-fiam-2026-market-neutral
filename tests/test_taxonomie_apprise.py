"""Taxonomie apprise (sorties/taxonomie_apprise/taxonomie.py) : ensemble actif double et point dans le temps."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sorties" / "taxonomie_apprise"))
import taxonomie as T  # noqa: E402


def projeter_exact(x0):
    """Projection orthogonale de x0 sur {S w = bornes} (aucune autre contrainte)."""
    def proj(S, bornes):
        return x0 + S.T @ np.linalg.lstsq(S @ S.T, bornes - S @ x0, rcond=None)[0]
    return proj


def test_plafonner_double_tient_les_deux_partitions():
    rng = np.random.default_rng(1)
    x = rng.normal(0.004, 0.01, 60)
    sect = np.repeat([10, 20, 30], 20)
    grp = np.tile(np.arange(1, 7), 10)
    w, actifs = T.plafonner_double(x, sect, grp, 0.10, 0.03, projeter_exact(x))
    for g in np.unique(sect):
        assert abs(w[sect == g].sum()) <= 0.10 + 1e-9
    for g in np.unique(grp):
        assert abs(w[grp == g].sum()) <= 0.03 + 1e-9
    assert any(k[0] == "g" for k in actifs)


def test_plafonds_infinis_rendent_le_livre():
    x = np.linspace(-0.02, 0.03, 12)
    w, actifs = T.plafonner_double(x, np.repeat([10, 20], 6), np.tile([1, 2, 3], 4), np.inf, np.inf, None)
    assert w is x and actifs == {}


def test_grappes_ignorent_le_futur():
    rng = np.random.default_rng(2)
    n, j = 400, 60
    R = rng.normal(0, 0.02, (n, j)).astype(np.float32)
    R[:, :30] += rng.normal(0, 0.02, (n, 1)).astype(np.float32)        # deux blocs corrélés
    ctx = {"univers": np.ones(j, dtype=bool), "beta_ex_ante": np.ones(j), "styles": rng.normal(size=(j, 4))}
    f = 300
    a = T.grappes_formation(R, f, ctx)["grappe"]
    R2 = R.copy()
    R2[f:] = rng.normal(0, 0.5, R2[f:].shape)
    assert np.array_equal(a, T.grappes_formation(R2, f, ctx)["grappe"])
    assert len(np.unique(a[a > 0])) == T.NB_GRAPPES
