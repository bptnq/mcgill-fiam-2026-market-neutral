"""Les chemins locaux d'un développeur ne doivent pas entrer dans les sources."""
from pathlib import Path


def test_aucun_chemin_utilisateur_dans_src():
    racine = Path(__file__).resolve().parents[1] / "src"
    fautifs = [str(f.relative_to(racine)) for f in racine.rglob("*.py")
               if "/Users/" in f.read_text(encoding="utf-8")]
    assert not fautifs, fautifs
