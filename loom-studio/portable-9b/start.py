"""Loom Studio – lanceur local pour Python 3.8 ou plus récent."""

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import os
import subprocess
import sys
import native_hub as hub
import socket
from threading import Thread
import webbrowser

HOST = "127.0.0.1"
MAX_INPUT = 8 * 1024 * 1024
ENDPOINT = re.compile(r"http://(localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?/?", re.I)


def load_page():
    page = Path(__file__).with_name("index.html").read_bytes()
    marker = b"<script>window.LOOM_PROXY=true;</script>"
    page, count = re.subn(rb"<head\b[^>]*>", lambda m: m[0] + marker, page, count=1, flags=re.I)
    if not count:
        raise ValueError("Le fichier index.html est incomplet. Extrayez de nouveau l’archive.")
    return page


class Handler(BaseHTTPRequestHandler):
    # HTTP/1.0 closes each response, including streamed replies with unknown length.
    timeout = 20

    def log_message(self, *args):
        # Keep prompts, model names and URL parameters out of the console.
        pass

    def header(self, name):
        values = self.headers.get_all(name, [])
        return values[0] if len(values) == 1 else ("" if values else None)

    def begin(self, status, content_type, size=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; connect-src 'self'; object-src 'none'; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; "
                         "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; font-src 'self' data:")
        self.end_headers()

    def fail(self, status, message):
        body = json.dumps({"error": message}).encode("utf-8")
        self.begin(status, "application/json", len(body))
        self.wfile.write(body)

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        authority = self.server.authority
        origin = self.header("Origin")
        token = self.header("X-Loom-Desktop") or ""
        secret = getattr(self.server, "desktop_token", "")
        desktop = bool(secret and secrets.compare_digest(token.encode(), secret.encode()) and origin is None)
        if self.header("Host") != authority or origin not in (None, "http://" + authority):
            return self.fail(403, "Adresse ou origine refusée.")
        path = self.path.partition("?")[0]
        if self.command == "GET" and path in ("/", "/index.html"):
            page = self.server.page
            self.begin(200, "text/html; charset=utf-8", len(page))
            self.wfile.write(page)
            return
        if (self.command, self.path) not in (("GET", "/api/tags"), ("POST", "/api/chat")):
            return self.fail(404, "Ressource introuvable.")

        # Same-origin GET requests often omit Origin. Fetch Metadata covers them.
        site = self.header("Sec-Fetch-Site")
        if not desktop and (site not in (None, "same-origin") or (origin is None and site is None)):
            return self.fail(403, "Ouvrez Loom Studio depuis ce lanceur.")
        if self.header("Transfer-Encoding") is not None:
            return self.fail(400, "Envoi fragmenté non pris en charge.")

        body = None
        if self.command == "POST":
            if self.headers.get_content_type() != "application/json":
                return self.fail(415, "Envoyez du JSON.")
            length = self.header("Content-Length") or ""
            if not re.fullmatch(r"[0-9]{1,10}", length):
                return self.fail(411, "Taille de la requête manquante ou invalide.")
            if int(length) > MAX_INPUT:
                return self.fail(413, "Le message dépasse la limite de 8 Mio.")
            try:
                body = self.rfile.read(int(length))
                if len(body) != int(length) or not isinstance(json.loads(body.decode("utf-8")), dict):
                    raise ValueError
            except (ValueError, RecursionError):
                return self.fail(400, "Le message JSON est invalide.")
            except socket.timeout:
                return self.fail(408, "Délai de réception du message dépassé.")
        if self.command == "POST":
            model = json.loads(body).get("model")
            if not isinstance(model, str) or not model.strip():
                return self.fail(400, "Sélectionnez un modèle.")
            if model.lower().startswith(hub.PREFIX):
                return hub.native_chat(self, model, body)
            if desktop:
                return self.fail(404, "Modèle Loom local attendu. Aucun repli.")
        elif desktop:
            return self.send_tags([])
        match = ENDPOINT.fullmatch(self.header("X-Loom-Endpoint") or "")
        if not match:
            return self.send_tags([]) if self.command == "GET" and getattr(self.server, "native_models", {}) else self.fail(
                400, "Utilisez une adresse HTTP locale comme http://127.0.0.1:11434.")
        host = "::1" if match[1] == "[::1]" else HOST
        port = int(match[2] or "80")
        if not 1 <= port <= 65535 or (host == HOST and port == self.server.server_port):
            return self.fail(400, "Vérifiez le port du moteur facultatif.")
        self.relay(host, port, body)

    def send_tags(self, optional):
        models = [{"name": tag, "loom": {"device": entry.device, "training_status": entry.trained}}
                  for tag, entry in sorted(getattr(self.server, "native_models", {}).items())]
        models.extend(item for item in optional if isinstance(item, dict)
                      and isinstance(item.get("name", item.get("model")), str)
                      and not item.get("name", item.get("model")).lower().startswith(hub.PREFIX))
        data = hub.encode({"models": models})
        self.begin(200, "application/json", len(data))
        self.wfile.write(data)

    def relay(self, host, port, body):
        # Literal loopback only. HTTPConnection uses neither proxies nor redirects.
        upstream = http.client.HTTPConnection(host, port, timeout=5)
        started = False
        try:
            upstream.connect()
            upstream.sock.settimeout(300)
            headers = {"Content-Type": "application/json"} if body else {}
            upstream.request(self.command, self.path, body, headers)
            with upstream.getresponse() as response:
                if 300 <= response.status < 400:
                    return self.fail(502, "Redirection refusée. Vérifiez l’adresse d’Ollama.")
                if response.status != 200:
                    if self.command == "GET" and getattr(self.server, "native_models", {}):
                        return self.send_tags([])
                    error = "Ollama a renvoyé une erreur HTTP %d." % response.status
                    try:
                        data = json.loads(response.read(65536))
                        if isinstance(data, dict) and isinstance(data.get("error"), str):
                            error = data["error"]
                    except (ValueError, RecursionError):
                        pass
                    return self.fail(response.status if 400 <= response.status < 600 else 502, error)
                if self.command == "GET":
                    data = response.read(4 * 1024 * 1024 + 1)
                    if len(data) > 4 * 1024 * 1024:
                        return self.fail(502, "La liste des modèles est trop volumineuse.")
                    try:
                        optional = json.loads(data)["models"]
                        if not isinstance(optional, list):
                            raise ValueError()
                    except (ValueError, KeyError, TypeError, RecursionError):
                        if not getattr(self.server, "native_models", {}):
                            return self.fail(502, "Inventaire Ollama invalide.")
                        optional = []
                    started = True
                    return self.send_tags(optional)
                self.begin(200, "application/x-ndjson; charset=utf-8")
                started = True
                # read1 forwards each available chunk without waiting for a full buffer.
                while True:
                    chunk = response.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, socket.timeout):
                error = "Ollama met trop de temps à répondre."
            else:
                error = "Connexion à Ollama interrompue. Vérifiez son adresse et lancez Ollama."
            if not started:
                if self.command == "GET" and getattr(self.server, "native_models", {}):
                    return self.send_tags([])
                return self.fail(502, error)
            if self.command == "POST":
                try:
                    self.wfile.write(b"\n" + json.dumps({"error": error}).encode("utf-8") + b"\n")
                except OSError:
                    pass
        finally:
            upstream.close()


def open_page(url):
    try:
        if webbrowser.open(url):
            return
    except (OSError, webbrowser.Error):
        pass
    print("Ouvrez l’adresse indiquée dans votre navigateur.")


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        pass


def main():
    parser = argparse.ArgumentParser(description="Ouvrir Loom Studio dans le navigateur local.")
    parser.add_argument("--port", type=int, default=8765, help="port local (8765 par défaut)")
    parser.add_argument("--no-browser", action="store_true", help="ne pas ouvrir le navigateur")
    parser.add_argument("--desktop", type=Path, help="programme Loom Studio 0.5 à lancer")
    parser.add_argument("--native-stdio", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.native_stdio and args.desktop:
        parser.error("--native-stdio et --desktop sont exclusifs.")
    if not 0 <= args.port <= 65535:
        parser.error("Le port doit être compris entre 1 et 65535.")
    try:
        page = load_page()
        models = hub.inventory()
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
    except OSError:
        parser.exit(1, "Impossible de lire index.html. Extrayez tous les fichiers dans le même dossier.\n")
    try:
        server = Server((HOST, args.port), Handler)
    except OSError:
        parser.exit(1, "Port %d indisponible. Essayez un autre port avec --port.\n" % args.port)
    with server:
        server.page = page
        server.native_models = models
        server.desktop_token = secrets.token_urlsafe(32) if (args.desktop or args.native_stdio) else ""
        port = server.server_port
        server.authority = HOST if port == 80 else "%s:%d" % (HOST, port)
        url = "http://" + server.authority + "/"
        if args.native_stdio:
            print(json.dumps({"url": url, "token": server.desktop_token}), flush=True)
            def lifetime():
                sys.stdin.buffer.read(1)
                server.shutdown()
            Thread(target=lifetime, daemon=True).start()
            server.serve_forever()
            return
        print("Loom Studio 0.5 · " + url, flush=True)
        if args.desktop:
            if not args.desktop.is_file():
                parser.exit(1, "Exécutable Loom Studio 0.5 absent.\n")
            env = os.environ.copy()
            env.update(LOOM_NATIVE_URL=url, LOOM_NATIVE_TOKEN=server.desktop_token)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                return subprocess.call([str(args.desktop.resolve())], env=env)
            finally:
                server.shutdown()
        print("Gardez cette fenêtre ouverte. Appuyez sur Ctrl+C pour arrêter.", flush=True)
        if not args.no_browser:
            Thread(target=open_page, args=(url,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nLoom Studio est arrêté.")


if __name__ == "__main__":
    raise SystemExit(main())
