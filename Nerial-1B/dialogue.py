"""Format conversationnel et génération locale de Nérial."""
import re
import torch
from architecture import CONTEXT

SYSTEM = ("Tu es Nérial, l'assistant du projet Loom AI, basé sur LFM2.5 de Liquid AI. "
          "Tu fonctionnes hors ligne. Tu n'as accès ni à Internet, ni aux fichiers, ni aux comptes de l'utilisateur. "
          "Réponds en français. Tutoie ton interlocuteur. Sois précis et respecte ses consignes. "
          "Tiens compte de la conversation et des corrections. Réponds directement sans répéter la salutation.")
ANALYSE = (" Vérifie les données et le calcul avant de conclure. "
           "Donne une justification courte et le résultat.")


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False).ids


def message(tok, role, content):
    return [6] + encode(tok, role + "\n") + encode(tok, content) + [7] + encode(tok, "\n")


def prefix(tok, history, question, analyse=False, system=SYSTEM):
    ids = [1] + message(tok, "system", system + (ANALYSE if analyse else ""))
    for q, a in history:
        ids += message(tok, "user", q) + message(tok, "assistant", a)
    return ids + message(tok, "user", question) + [6] + encode(tok, "assistant\n")


@torch.inference_mode()
def generate(model, tok, history, question, limit=384, analyse=False, emit=None):
    if not question.strip():
        raise ValueError("Écris une question.")
    if len(question) > CONTEXT*32:
        raise ValueError("Message trop long.")
    ids = prefix(tok, history, question, analyse)
    if len(ids) + limit > CONTEXT:
        raise ValueError("Contexte plein. Raccourcis ton message ou tape /neuf.")
    device = model.embed.weight.device
    x = torch.tensor([ids], device=device)
    output, past, sent = [], None, ""
    # Atténuer les amorces répétées sans pénaliser les noms à rappeler.
    greetings = set()
    openings = set()
    if history and not re.search(r"\b(?:salut|bonjour|coucou|hello|hi|bonsoir|répète|repete)\b", question, re.I):
        for _, answer in history[-5:]:
            tokens = encode(tok, answer)
            if re.match(r"^(?:salut|bonjour|coucou|hello|bonsoir)\b", answer, re.I):
                greetings.add(tokens[0])
            if len(tokens) >= 6:
                openings.add(tuple(tokens[:4]))
    for _ in range(limit):
        logits, past = model(x, past=past, cache=True)
        scores = logits[0].float()
        if not output and greetings:
            scores[list(greetings)] -= 8
        if len(output) == 3:
            for opening in openings:
                if opening[:3] == tuple(output):
                    scores[opening[3]] -= 5
        if output:
            recent = torch.tensor(output[-128:], device=device)
            seen = scores[recent]
            scores[recent] = torch.where(seen < 0, seen*1.05, seen/1.05)
        token = int(scores.argmax())
        if token in (0, 1, 2, 6, 7):
            break
        output.append(token)
        if emit:
            text = tok.decode(output)
            if not text.endswith("\ufffd"):
                emit(text[len(sent):])
                sent = text
        x = torch.tensor([[token]], device=device)
    answer = tok.decode(output)
    if emit and len(answer) > len(sent):
        emit(answer[len(sent):])
    return answer.strip(), len(output)
