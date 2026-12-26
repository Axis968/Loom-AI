"""Essai réel du moteur par l'API bureau. Aucun code produit n'est exécuté."""
from contextlib import closing
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

APP = Path(__file__).resolve().parents[1] / "loom-studio/portable-9b/start.py"
CODE = "loom-local/nerial-9b-code"
CHAT = "loom-local/nerial-9b"

def run():
    with subprocess.Popen([sys.executable, "-B", "-u", str(APP), "--port", "0", "--native-stdio"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            config = json.loads(proc.stdout.readline())
            port = urlsplit(config["url"]).port
            headers = {"X-Loom-Desktop": config["token"], "Content-Type": "application/json"}
            def request(path, data=None):
                with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=300)) as conn:
                    conn.request("GET" if data is None else "POST", path,
                                 json.dumps(data) if data else None, headers)
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise RuntimeError(response.read())
                        if data and data["stream"]:
                            records = [json.loads(line) for line in response if line.strip()]
                            assert records[-1].get("done"), records[-1]
                            return "".join(r["message"]["content"] for r in records)
                        return json.load(response)

            names = {m["name"] for m in request("/api/tags")["models"]}
            assert {CODE, CHAT} <= names, names
            print("Deux profils détectés.", flush=True)
            def ask(model, prompt, prior=(), stream=False):
                messages = list(prior) + [{"role":"user", "content":prompt}]
                t = time.monotonic()
                reply = request("/api/chat", {"model":model, "messages":messages, "stream":stream})
                if stream:
                    answer = reply
                else:
                    assert reply["done"] and reply["model"] == model
                    assert reply["loom"]["backend"] == "checkpoint-local"
                    answer = reply["message"]["content"]
                print(prompt, round(time.monotonic() - t, 1), answer, sep="\n", flush=True)

            ask(CHAT, "Comment s'appelle mon collègue ? Juste son prénom.", [
                {"role":"user","content":"Mon collègue s'appelle Olivier."},
                {"role":"assistant","content":"D'accord."}])
            ask(CODE, "Python. Écris uniquement la fonction fusion(xs) qui fusionne les intervalles fermés qui se chevauchent, même non triés, sans modifier l'entrée. Liste de tuples en entrée et sortie.")
            ask(CODE, "JavaScript. Code seul. Écris function uniques(xs) qui déduplique des objets par id en gardant la première occurrence et son ordre. Les id peuvent valoir 0 ou '__proto__'.", stream=True)
            ask(CODE, "SQLite. Code SQL seul. tables clients(id) et achats(client_id, montant). Liste chaque id et la somme de ses achats, 0 si aucun, par id croissant.")
            ask(CODE, "Rust stable. Seulement le code de fn mediane(xs: &[i32]) -> Option<f64>. Moyenne des deux valeurs centrales pour une longueur paire. Évite les débordements.")
        finally:
            proc.stdin.close()

if __name__ == "__main__":
    run()
