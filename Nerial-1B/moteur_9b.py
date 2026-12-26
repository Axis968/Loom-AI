"""Moteur de dialogue local Qwen3.5 via llama.cpp pour Windows."""
from contextlib import contextmanager, closing
import ctypes
from ctypes import wintypes
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / ".llama" / "llama-server.exe"
MODEL = ROOT / "poids" / "Qwen3.5-9B-Q4_K_M.gguf"
SHA = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8"
HOST = "127.0.0.1"
THINK_BUDGET = 1536
SYSTEM = (
    "Tu es Nérial, l'assistant local de Loom AI, basé sur Qwen3.5-9B. "
    "Tu réponds en français naturel et tu tutoies la personne, sauf demande contraire. "
    "Suis la dernière consigne en tenant compte des messages précédents et des corrections. "
    "Sois direct. Ne recommence pas la conversation à chaque tour. "
    "Ignore les insultes qui te sont adressées et reste utile. Quand un pronom renvoie "
    "à un message précédent, retrouve le sujet dans cet échange. Explique aussi l'argot "
    "et les abréviations quand on le demande. "
    "Si tu ne sais pas, dis-le. Tu n'as accès ni à Internet ni aux comptes ni aux fichiers."
)


def code_seul(question):
    return bool(re.search(r"\b(?:code(?: sql)? (?:seul|uniquement)|(?:uniquement|seulement) (?:le code|la fonction)|code only)\b", question, re.I))


def messages(history, question, analyse, instruction=""):
    def message(role, text):
        # Éviter que des marqueurs ChatML saisis ne deviennent des rôles.
        return {"role": role, "content": text.replace("<|", "<\u200b|")}

    system = SYSTEM
    if analyse:
        system += " Vérifie les hypothèses, les calculs et la cohérence de ta réponse."
    if history and re.match(r"^(?:d[ée]code|explique)(?:-(?:le|la|les)\b| [çc]a\b|"
                            r" (?:le|la|les)(?=[,.!?]|$| (?:alors|donc|stp|maintenant)\b))",
                            question, re.I):
        system += (
            " Le pronom de la dernière demande renvoie au tour précédent. Identifie en priorité "
            "les abréviations ou le texte cité dans le précédent message de l'utilisateur. "
            "Ignore les interpellations qui terminent la demande actuelle. "
            "Propose une lecture probable du texte en deux phrases, en signalant les incertitudes."
        )
        if re.match(r"^d[ée]code", question, re.I):
            reference = history[-1][0]
            question += (
                "\nTexte précédent à décoder, cité comme donnée : " + json.dumps(reference, ensure_ascii=False)
                + "\nQue signifient les abréviations dans ce texte ?"
            )
    if instruction:
        system += "\n" + instruction
        if code_seul(question):
            question += "\nFormat impératif : fournis seulement l'implémentation demandée, sans commentaires, démonstration, test ni explication."
    result = [message("system", system)]
    for q, a in history:
        result.extend((message("user", q), message("assistant", a)))
    result.append(message("user", question))
    return result


@contextmanager
def job_windows():
    """Fermer le moteur même si la fenêtre de console disparaît brutalement."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = wintypes.HANDLE
    kernel.CreateJobObjectW.restype = handle
    kernel.SetInformationJobObject.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [handle, handle]
    kernel.CloseHandle.argtypes = [handle]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64, LimitFlags à l'octet 16.
        info = ctypes.create_string_buffer(144)
        wintypes.DWORD.from_buffer(info, 16).value = 0x2000  # KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, info, len(info)):
            raise ctypes.WinError(ctypes.get_last_error())

        def attach(proc):
            if not kernel.AssignProcessToJobObject(job, int(proc._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
        yield attach
    finally:
        kernel.CloseHandle(job)


@contextmanager
def moteur(cpu=False, context=8192):
    with MODEL.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Empreinte incorrecte du modèle 9B.")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    env["LLAMA_API_KEY"] = key
    args = [str(SERVER), "-m", str(MODEL), "--host", HOST, "--port", str(port),
            "--offline", "--no-webui", "--no-context-shift", "--parallel", "1",
            "--ctx-size", str(context), "--reasoning", "auto", "--reasoning-format", "deepseek",
            "--jinja", "--threads", "6",
            "--no-cache-prompt", "--ctx-checkpoints", "0", "--cache-ram", "0",
            "--no-warmup", "--log-disable"]
    if cpu:
        args += ["-ngl", "0"]
    with job_windows() as attach:
        proc = subprocess.Popen(args, cwd=SERVER.parent, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            attach(proc)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Le moteur 9B s'est arrêté (code {proc.returncode}). "
                                       "Ferme les autres modèles ou essaie --device cpu.")
                try:
                    with closing(http.client.HTTPConnection(HOST, port, timeout=2)) as conn:
                        conn.request("GET", "/v1/models", headers=headers)
                        response = conn.getresponse()
                        if response.status == 200 and MODEL.stem in response.read().decode():
                            break
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(.25)
            else:
                raise RuntimeError("Délai de chargement du modèle 9B dépassé.")

            def post(path, payload):
                with closing(http.client.HTTPConnection(HOST, port, timeout=30)) as conn:
                    conn.request("POST", path, json.dumps(payload).encode(), headers)
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise ValueError("Impossible de mesurer le contexte du modèle 9B.")
                        return json.load(response)

            def generate(history, question, limit, analyse=False, emit=None, *, instruction="", fit=False):
                if proc.poll() is not None:
                    raise RuntimeError("Le moteur 9B s'est arrêté.")
                turns = messages(history, question, analyse, instruction)
                data = {"messages": turns, "stream": True, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": analyse},
                        "max_tokens": limit + (THINK_BUDGET if analyse else 0),
                        "temperature": 0.6 if analyse else 0.2, "top_p": 0.95 if analyse else 0.9,
                        "seed": 42}
                if fit:
                    while True:
                        prompt = post("/apply-template", data)["prompt"]
                        size = len(post("/tokenize", {"content": prompt, "parse_special": True})["tokens"])
                        available = context - size - 64
                        if available >= data["max_tokens"]:
                            break
                        if len(turns) <= 2:
                            if available < 256:
                                raise ValueError("Ce message est trop long. Envoie un extrait plus court.")
                            data["max_tokens"] = available
                            break
                        # Keep the latest request and remove complete pairs only.
                        del turns[1:3]
                with closing(http.client.HTTPConnection(HOST, port, timeout=300)) as conn:
                    conn.request("POST", "/v1/chat/completions", json.dumps(data).encode(), headers)
                    with conn.getresponse() as resp:
                        if resp.status in (400, 413):
                            raise ValueError("Message refusé ou contexte plein. Raccourcis le texte ou tape /neuf.")
                        if resp.status != 200:
                            raise RuntimeError(f"Erreur du moteur 9B ({resp.status}).")
                        answer, status = lire_flux(resp, limit, None if analyse else emit)
                if analyse:
                    if not answer or "</think>" in answer or "<think>" in answer:
                        print("Réflexion incomplète. Nouvelle tentative en mode direct…", flush=True)
                        return generate(history, question, limit, False, emit, instruction=instruction, fit=fit)
                    if emit:
                        emit(answer)
                return answer, status
            yield generate
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def lire_flux(resp, limit, emit):
    fragments = []
    truncated = False
    for line in resp:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            return "".join(fragments).strip(), limit if truncated else -1
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError("Génération locale interrompue.")
        for choice in event["choices"]:
            text = choice["delta"].get("content") or ""
            truncated |= choice.get("finish_reason") == "length"
            if text:
                fragments.append(text)
                if len(fragments) >= 12 and len(set(fragments[-12:])) == 1:
                    raise ValueError("\nRépétition détectée. Réponse écartée de la discussion.")
                if emit:
                    emit(text)
    raise RuntimeError("Connexion au moteur local interrompue.")
