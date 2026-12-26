"""Passerelle pour le protocole natif de Loom Studio 0.5."""
from contextlib import ExitStack
from queue import Empty, Full, Queue
import threading
import time

from atelier_code import instruction
from moteur_9b import code_seul, moteur

LOCK = threading.Lock()
ENGINE = ExitStack()
generate = None
idle = None


def release():
    global generate
    with LOCK:
        if idle is threading.current_thread():
            ENGINE.close()
            generate = None


def parse(turns):
    turns = list(turns)
    system = ""
    if turns[0]["role"] == "system":
        system = turns.pop(0)["content"]
    history = []
    for item in turns:
        if item["role"] == "user":
            history.append([item["content"], ""])
        elif item["role"] == "assistant" and history and not history[-1][1]:
            history[-1][1] = item["content"]
        else:
            raise ValueError("Ordre des messages invalide.")
    question = history.pop()[0].strip()
    if not question:
        raise ValueError("Écris une demande.")
    return history, question, system


def events(turns, code):
    global idle
    history, question, system = parse(turns)
    if not LOCK.acquire(blocking=False):
        raise ValueError("Nérial 9B termine déjà une requête.")
    if idle:
        idle.cancel()
    idle = None
    queue = Queue(64)
    stopped = threading.Event()

    def send(event):
        while not stopped.is_set():
            try:
                queue.put(event, timeout=.2)
                return
            except Full:
                continue
        raise InterruptedError

    def run():
        global generate, idle
        try:
            if generate is None:
                generate = ENGINE.enter_context(moteur(context=16384))
            send({"type": "ready", "device": "llama.cpp"})
            hints = instruction(question, history, code)
            def emit(fragment):
                send({"type": "token", "text": fragment})
            review = code and code_seul(question) and len(question) < 4000
            answer, status = generate(history, question, 3072 if hints else 1536,
                                      emit=None if review else emit, instruction=hints + "\n" + system, fit=True)
            if review:
                if status < 0 and len(answer) < 4500 and not stopped.is_set():
                    check = ("Relis la solution précédente. Simule des entrées normales et limites. "
                             "Vérifie les types de retour des méthodes, les conditions, les doublons et les contraintes. "
                             "Si cette implémentation est correcte, réponds exactement OK. "
                             "En cas de bug, renvoie uniquement le code corrigé intégral sans explication.")
                    corrected, end = generate(history + [(question, answer)], check, 1600,
                                              instruction=system, fit=True)
                    if end < 0 and corrected.strip().rstrip(".").upper() != "OK" and corrected.strip():
                        answer = corrected
                emit(answer)
            if status >= 0:
                emit("\n\n[Limite atteinte. Demande la suite pour continuer.]")
            result = {"type": "done"}
        except Exception as error:
            if not isinstance(error, ValueError):
                ENGINE.close()
                generate = None
            result = RuntimeError(str(error) or "Génération interrompue.")
        finally:
            idle = threading.Timer(300, release)
            idle.daemon = True
            idle.start()
            LOCK.release()
        if not stopped.is_set():
            try:
                send(result)
            except InterruptedError:
                pass

    threading.Thread(target=run, daemon=True).start()
    try:
        deadline = time.monotonic() + 285
        while time.monotonic() < deadline:
            try:
                event = queue.get(timeout=.5)
            except Empty:
                yield None
                continue
            if isinstance(event, Exception):
                raise event
            yield event
            if event["type"] == "done":
                return
        raise RuntimeError("Délai de réponse dépassé. Découpe la demande en étapes.")
    finally:
        stopped.set()
