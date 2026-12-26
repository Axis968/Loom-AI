"""Contrôle du double lanceur Windows avec une discussion UTF-8 simulée."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent.parent
messages = [
    "Yo, je m'appelle Henri et j'aime le foot.",
    "Comment je m'appelle ?",
    "/neuf",
    "J’ai 3 boîtes de 12 billes et je perds 5 billes. Combien m’en reste-t-il ?",
    "/neuf",
    "/reflechir J’achète 4 sachets de 6 bonbons. J’en donne 7. Combien m’en reste-t-il ?",
    "/neuf",
    "/reflechir Pourquoi faut-il sauvegarder son travail ? Donne une raison en une phrase.",
    "Mia est plus grande que Zoé. Inès est plus grande que Mia. Qui est la plus petite ?",
    "Un bus part à 14 h 40 et roule pendant 35 minutes. À quelle heure arrive-t-il ?",
    "/calcul 6 * (5 - 2)",
    "/quitter"
]
if __name__ == "__main__":
    run = subprocess.run(["cmd.exe", "/d", "/c", "Lancer-Nerial-1B.cmd"], cwd=root,
                         input="\n".join(messages)+"\n", encoding="utf-8", capture_output=True, timeout=300)
    print(run.stdout, run.stderr)
    run.check_returncode()
    assert run.stdout.count("Discussion effacée.") == 3
    assert "31 billes" in run.stdout and "17 bonbons" in run.stdout
    assert "nom Henri." in run.stdout
    assert "Vérification en cours" in run.stdout
    assert "Zoé, Mia, Inès" in run.stdout
    assert "15 h 15" in run.stdout
    assert "[outil local] > 18" in run.stdout
