"""Nérial 1B · Dialogue français hors ligne."""
import argparse
import secrets
from pathlib import Path
import sys
import subprocess
import unicodedata

from outils import calcul, verifier
from voix import lire

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "poids" / "nerial-1b.safetensors"
SHA = "fcaaeb549d52bdf26bb54c1cecc6294c5f0de771a53aaa281b02d2c73f390083"
HELP = """
  /neuf                 effacer la discussion
  /voix                 activer ou couper la lecture à haute voix
  /lire                 écouter à nouveau la dernière réponse
  /reflechir question   activer la réflexion pour cette question
  /calcul (7 + 4) × 3   calculer une expression
  /quitter              fermer Nérial
"""


def afficher(s):
    return "".join(ch for ch in s if ch == "\n" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs"))


def parler(text):
    try:
        lire(text)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Voix indisponible ({exc}). Le chat reste disponible.", file=sys.stderr)


def repondre(generate, history, question, limit, analyse, native=False):
    if question.startswith("/calcul "):
        return calcul(question[8:]), 0
    verified = verifier(question, history)
    if verified:
        return verified, 0
    if analyse:
        print("Vérification en cours…", flush=True)
    if analyse and not native:
        draft, _ = generate(history, question, min(limit, 224), True)
        review = (f"Demande initiale : {question}\nProposition à vérifier : {draft}\n"
                  "Vérifie cette proposition et corrige toute erreur. Réponds directement à la demande "
                  "initiale avec la réponse finale en français.")
        question = review
    print("Nérial > ", end="", flush=True)
    answer, n = generate(history, question, limit, analyse,
                         lambda s: print(afficher(s), end="", flush=True))
    print()
    return answer, n


def dialogue(generate, opt):
    history = []
    interactive = opt.question is None
    voice = opt.voix
    if interactive:
        print("Écris ton message. /aide pour les commandes, /quitter pour sortir.")
    while True:
        try:
            q = (input("\nToi > ") if interactive else opt.question).strip()
        except EOFError:
            return 0
        if not q:
            if interactive:
                continue
            raise ValueError("Question vide.")
        cmd, _, arg = q.partition(" ")
        cmd = cmd.casefold()
        if interactive and cmd == "/quitter":
            return 0
        if interactive and cmd == "/neuf":
            reset_cache = getattr(generate, "reset_cache", None)
            if reset_cache is not None:
                reset_cache()
            history.clear()
            print("Discussion effacée.")
            continue
        if interactive and cmd == "/voix":
            voice = not voice
            print("Voix activée." if voice else "Voix désactivée.")
            continue
        if interactive and cmd == "/lire":
            if history:
                parler(history[-1][1])
            else:
                print("Aucune réponse à lire.")
            continue
        analyse = opt.reflechir or cmd in ("/reflechir", "/réfléchir")
        if cmd in ("/reflechir", "/réfléchir"):
            q = arg.strip()
        if not q or (cmd.startswith("/") and cmd not in ("/reflechir", "/réfléchir", "/calcul")) or q == "/calcul":
            print(HELP)
            if interactive:
                continue
            return 2
        try:
            answer, n = repondre(generate, history, q, opt.max_tokens, analyse, opt.modele == "9b")
        except ValueError as exc:
            if not interactive:
                raise
            print(exc)
            continue
        if not answer:
            print("Réponse vide. Essaie de reformuler.")
            if interactive:
                continue
            return 2
        if not n:
            print("Nérial [outil local] >", afficher(answer))
        if n == opt.max_tokens:
            print("[Limite de réponse atteinte.]")
        history.append((q, answer))
        if voice:
            parler(answer)
        if not interactive:
            return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="Poser une seule question.")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--voix", action="store_true", help="Lire les réponses en français.")
    parser.add_argument("--reflechir", action="store_true")
    parser.add_argument("--modele", choices=["1b", "9b"], default="1b")
    parser.add_argument("--device", choices=["auto", "cpu", "xpu"], default="auto")
    parser.add_argument("--cache-prefixe", action="store_true",
                        help="Cache hybride 9B expérimental, auto ou CPU, deux checkpoints.")
    opt = parser.parse_args()
    if opt.cache_prefixe and (opt.modele != "9b" or opt.device == "xpu"):
        parser.error("--cache-prefixe exige --modele 9b et --device auto ou cpu.")
    maximum = 3072 if opt.modele == "9b" else 1024
    if opt.max_tokens is None:
        opt.max_tokens = 3072 if opt.modele == "9b" else 384
    if not 1 <= opt.max_tokens <= maximum:
        parser.error(f"--max-tokens attend une valeur de 1 à {maximum}")
    if opt.modele == "9b":
        if opt.device == "xpu":
            parser.error("Le mode 9B utilise Vulkan sur Intel. Choisis --device auto ou cpu.")
        from moteur_9b_opti import moteur
        print("Nérial • Chargement local de Qwen3.5-9B…", flush=True)
        from atelier_code import instruction
        engine_options = {"cpu": opt.device == "cpu", "context": 16384}
        if opt.cache_prefixe:
            engine_options.update(prefix_cache=True, checkpoints=2)
        with moteur(**engine_options) as engine:
            session_key = secrets.token_urlsafe(24) if opt.cache_prefixe else None

            def generate(history, question, limit, analyse=False, emit=None):
                if opt.cache_prefixe:
                    return engine(history, question, limit, analyse, emit,
                                  instruction=instruction(question, history), fit=True, session_key=session_key)
                return engine(history, question, limit, analyse, emit,
                              instruction=instruction(question, history), fit=True)

            if opt.cache_prefixe:
                def reset_cache():
                    nonlocal session_key
                    engine.reset_cache()
                    session_key = secrets.token_urlsafe(24)

                generate.reset_cache = reset_cache
                print("Cache expérimental : deux checkpoints au maximum. /neuf efface le slot.")
            print("Qwen3.5-9B • Q4_K_M • llama.cpp • hors ligne")
            print("Discussion en mémoire uniquement. Vérifie les réponses importantes.")
            return dialogue(generate, opt)
    print("Nérial 1B • Vérification des poids et chargement…", flush=True)
    from functools import partial
    from architecture import load, tokenizer
    from dialogue import generate
    tok = tokenizer()
    model = load(CHECKPOINT, SHA, opt.device)
    count = sum(p.numel() for p in model.parameters())
    if count != 1_000_471_296:
        raise ValueError("Taille du modèle inattendue.")
    print(f"{count:,} paramètres • {model.embed.weight.device} • hors ligne".replace(",", " "))
    print("Adapté de LiquidAI LFM2.5. Réponses expérimentales à vérifier.")
    print("Aucun accès à tes fichiers ni à tes comptes. Discussion en mémoire uniquement.")
    return dialogue(partial(generate, model, tok), opt)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        raise SystemExit(2)
