"""Adaptateur Nérial 9B pour le protocole local de Studio 0.5."""
from dataclasses import dataclass
import json
from pathlib import Path
import select
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Nerial-1B"))
import studio_9b
from moteur_9b import MODEL, SERVER

PREFIX = "loom-local/"


@dataclass(frozen=True)
class LocalModel:
    code: bool
    device: str = "llama.cpp"
    trained: str = "trained"


def inventory():
    if not MODEL.is_file() or not SERVER.is_file():
        raise ValueError("Installe le modèle GGUF et llama.cpp comme indiqué dans Nerial-1B/LISEZ-MOI.md.")
    return {PREFIX + "nerial-9b": LocalModel(False),
            PREFIX + "nerial-9b-code": LocalModel(True)}


def parse_turns(payload):
    turns = payload.get("messages")
    if not isinstance(turns, list) or not turns:
        raise ValueError("Aucun message à traiter.")
    for turn in turns:
        if (not isinstance(turn, dict) or turn.get("role") not in ("assistant", "system", "user")
                or not isinstance(turn.get("content"), str)):
            raise ValueError("Historique invalide.")
    if turns[-1]["role"] != "user":
        raise ValueError("La demande doit se terminer par un message utilisateur.")
    system = turns[:1] if turns[0]["role"] == "system" else []
    recent = turns[len(system):][-19:]
    if recent[0]["role"] == "assistant":
        recent = recent[1:]
    if sum(len(t["content"]) for t in system + recent) > 300000:
        raise ValueError("Historique trop long. Ouvre une nouvelle conversation.")
    return system + recent


def native_chat(handler, tag, body):
    model = getattr(handler.server, "native_models", {}).get(tag)
    if model is None:
        return handler.fail(404, "Modèle Loom absent de la configuration locale. Aucun repli.")
    try:
        payload = json.loads(body)
        turns = parse_turns(payload)
    except (ValueError, AttributeError, UnicodeError) as e:
        return handler.fail(400, str(e))
    stream = payload.get("stream") is True
    content = ""
    if stream:
        handler.begin(200, "application/x-ndjson; charset=utf-8")
    generator = studio_9b.events(turns, model.code)
    ready = {}

    try:
        for event in generator:
            if event is None:
                if stream:
                    handler.wfile.write(b"\n")
                elif select.select([handler.connection], [], [], 0)[0] and not handler.connection.recv(1, socket.MSG_PEEK):
                    break
                continue
            if event["type"] == "ready":
                ready = event
                continue
            if event["type"] == "token":
                delta = event["text"]
                if len(content) + len(delta) > 262144:
                    raise RuntimeError("Réponse du modèle trop volumineuse.")
                content += delta
                if stream and delta:
                    emit(handler, {"model": tag, "message": {"role":"assistant", "content":delta}, "done": False})
                continue
            if not content.strip():
                raise RuntimeError("Le modèle Loom n’a généré aucun texte affichable.")
            result = {"model": tag, "message":{"role":"assistant","content":"" if stream else content},
                      "done":True, "loom":{"backend": "checkpoint-local", "device": ready.get("device",model.device),
                      "training_status": ready.get("training_status", model.trained), "metrics": {}}}
            if stream:
                emit(handler, result)
            else:
                data = encode(result)
                handler.begin(200, "application/json", len(data))
                handler.wfile.write(data)
    except (BrokenPipeError, ConnectionResetError, TimeoutError):
        pass
    except (ValueError, OSError, RuntimeError) as e:
        message = str(e)[:400] or "Échec du moteur Loom."
        try:
            if stream:
                emit(handler, {"error": message})
            else:
                handler.fail(502, message)
        except OSError:
            pass
    finally:
        generator.close()

def encode(data):
    return json.dumps(data,ensure_ascii=True,allow_nan=False).encode("utf-8")

def emit(handler, data):
    handler.wfile.write(encode(data)+b"\n")
