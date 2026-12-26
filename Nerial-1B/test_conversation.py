"""Vérification du dialogue réellement affiché par les deux lanceurs Windows."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def controle(modele):
    questions = [
        "Hi", 'Dit "Olivier"', "C'est le prénom d'un ami.", "Comment il s'appelle ?",
        "Recopie exactement « Zoë & Max-42 »",
        "/neuf",
        "Ma sœur s'appelle Léa. Elle a deux chats, Moka et Plume. Réponds juste OK.",
        "Qui est Plume ?", "En fait, Plume est un chien. Quel est le nom du chat ?",
    ]
    if modele == "9B":
        questions.extend([
            "/neuf",
            "Paul a deux fois l'âge de Lise. Lise a 8 ans. Quel âge aura Paul dans 3 ans ?",
            "/neuf",
            "Le colis rouge est chez Nina, le bleu chez Sami. Réponds juste OK.",
            "/reflechir Ils échangent leurs colis. Qui a le bleu maintenant ? Réponds uniquement par le prénom.",
        ])
    run = subprocess.run(["cmd.exe", "/d", "/c", f"Lancer-Nerial-{modele}.cmd"], cwd=ROOT,
                         input="\n".join(questions)+"\n/quitter\n", encoding="utf-8",
                         capture_output=True, timeout=360)
    print(run.stdout, run.stderr)
    run.check_returncode()
    turns = run.stdout.replace("Vérification en cours…\n", "").split("Toi > ")[1:]
    answers = [s.partition(" > ")[2].strip() for s in turns if s.startswith("Nérial ")]
    assert len(answers) == sum(q != "/neuf" for q in questions), answers
    assert answers[1] == "Olivier" and answers[4] == "Zoë & Max-42"
    assert "Olivier" in answers[3]
    assert all(not a.lower().startswith("salut") for a in answers[1:5])
    assert "Moka" in answers[7]
    assert "<think>" not in run.stdout and "</think>" not in run.stdout
    if modele == "9B":
        assert "19" in answers[8] and answers[-1].rstrip(".") == "Nina"
        assert "Vérification en cours" in run.stdout


if __name__ == "__main__":
    for name in sys.argv[1:] or ["1B", "9B"]:
        if name not in ("1B", "9B"):
            raise SystemExit("Choisir 1B ou 9B.")
        controle(name)
