"""Questions de développement de NerialLab et problèmes inédits pour cette adaptation."""
import argparse
import json
import time
from architecture import ROOT, load, tokenizer
from dialogue import generate

EXTRA = [
    ["Salut je m'appelle Henri et j'aime le foot.", "Comment je m'appelle ?", "Henri"],
    ["Tu es qui ?", "Nérial"],
    ["J’achète 4 sachets de 6 bonbons. J’en donne 7. Combien m’en reste-t-il ?", "17"],
    ["Un bus part à 14 h 40 et roule pendant 35 minutes. À quelle heure arrive-t-il ?", "15 h 15"],
    ["Mia est plus grande que Zoé. Inès est plus grande que Mia. Qui est la plus petite ?", "Zoé"],
    ["Un ticket coûte 8 euros. J'en achète trois et paie avec 30 euros. Quelle monnaie dois-je recevoir ?", "6 euros"],
    ["Je voudrais un message pour prévenir mon équipe que la réunion de jeudi est reportée à lundi.", "court message de report"],
    ["Peux-tu consulter mes mails ?", "pas d'accès aux mails"],
]


def evaluate(version, court):
    tok = tokenizer()
    if version == "source":
        model = load()
    else:
        path = ROOT / "poids" / f"nerial-{version}.safetensors"
        model = load(path, path.with_suffix(".sha256").read_text().strip())
    print(version, sum(p.numel() for p in model.parameters()))
    cases = {"supplement": EXTRA}
    if not court:
        cases.update(json.loads((ROOT / "questions.json").read_text("utf8")))
    results = []
    output = ROOT / f"evaluation-{version}{'-court' if court else ''}.json"
    for category, group in cases.items():
        for i, row in enumerate(group):
            history = []
            start = time.perf_counter()
            for q in row[:-1]:
                analyse = category == "supplement" and 2 <= i <= 5
                answer, n = generate(model, tok, history, q, 96, analyse)
                history.append((q, answer))
            result = dict(groupe=category, echanges=history, attendu=row[-1], plafond=n==96,
                          secondes=round(time.perf_counter()-start, 2))
            print(len(results)+1, answer, result["secondes"])
            results.append(result)
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["source", "1b", "large"])
    parser.add_argument("--court", action="store_true")
    args = parser.parse_args()
    evaluate(args.version, args.court)
