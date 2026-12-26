"""Voix française facultative. Piper reçoit le texte sur stdin, sans lancer de shell."""
from pathlib import Path
import subprocess
import re
import hashlib

HERE = Path(__file__).resolve().parent
PIPER = HERE / ".voix" / "Scripts" / "python.exe"
VOICE = HERE / "poids" / "fr_FR-siwis-medium.onnx"


def synthese(text):
    if not PIPER.exists():
        raise OSError("Piper absent. Consulte le guide d'installation.")
    for path, digest in [
        (VOICE, "b1d946fd68d0347155fa59bce0a018924abbef3c1561181db45ca463d83963ef"),
        (VOICE.with_suffix(".onnx.json"), "3b3efdbcdcae930c40d8255527170ec5c87bf05e510b67f53d75fd028df40f43")
    ]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Voix invalide ({path.name})")
    spoken = re.sub(r"```.*?```", "Bloc de code.", text, flags=re.S)
    spoken = " ".join(spoken.replace("*", "").replace("#", "").split())
    result = subprocess.run(
        [str(PIPER), "-I", "-X", "utf8", "-m", "piper", "-m", str(VOICE), "-f", "-"],
        input=spoken.encode("utf8"), capture_output=True, timeout=90,
    )
    if result.returncode or not result.stdout.startswith(b"RIFF"):
        raise OSError("La synthèse vocale a échoué.")
    return result.stdout


def lire(text):
    import winsound
    winsound.PlaySound(synthese(text), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
