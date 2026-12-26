"""Petits outils déterministes du chat. Aucune exécution de texte comme code."""
import ast
import operator
import re
from fractions import Fraction

OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
}


def calcul(expression):
    expr = expression.strip().replace(",", ".").translate(str.maketrans("−×÷", "-*/"))
    if not 1 <= len(expr) <= 180 or not re.fullmatch(r"[0-9.()+*/ -]+", expr):
        raise ValueError("Utilise des nombres, des parenthèses et les signes + − × ÷.")

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return value(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        raise ValueError("Opération non prise en charge.")

    try:
        result = value(ast.parse(expr, mode="eval").body)
    except SyntaxError:
        raise ValueError("Expression incomplète ou incorrecte.") from None
    except ZeroDivisionError:
        raise ValueError("La division par zéro est impossible.") from None
    if result.denominator == 1:
        return str(result)
    return f"{result} ≈ {float(result):.10g}".replace(".", ",")


def horaire(text):
    # Une seule heure de départ et une durée explicite en minutes.
    if not re.search(r"\b(?:arriv\w*|fin\w*|termin\w*|rentr\w*|sera-t-il)\b", text):
        return
    if re.search(r"\b(?:avant|retard|avance|pause|sauf|moins|si|pas)\b", text):
        return
    times = re.findall(r"\b([01]?\d|2[0-3])\s*(?:h|:)\s*([0-5]\d)\b", text)
    durations = re.findall(r"\b(\d{1,4})\s*(?:min|minutes?)\b", text)
    if len(times) != 1 or len(durations) != 1 or len(re.findall(r"\d+", text)) != 3:
        return
    if not re.search(r"\b(?:dure|pendant|durant|après|plus tard|dans)\b", text):
        return
    hour, minute = map(int, times[0])
    duration = int(durations[0])
    days, minutes = divmod(hour*60 + minute + duration, 1440)
    h, m = divmod(minutes, 60)
    suffix = "" if not days else (" le lendemain" if days == 1 else f" ({days} jours après)")
    return f"{hour} h {minute:02d} + {duration} min = {h} h {m:02d}{suffix}."


def ordre(text):
    # Relations strictes. Un extrême n'est déterminé que s'il est unique.
    dims = {"grand": (0, 1), "petit": (0, -1), "lourd": (1, 1), "léger": (1, -1),
            "rapide": (2, 1), "lent": (2, -1), "âgé": (3, 1), "jeune": (3, -1)}
    clauses = re.split(r"\s*[.;]\s*", text.strip(" ?!"))
    if not 2 <= len(clauses) <= 24:
        return
    question = re.fullmatch(r"qui est (?:le|la) (plus|moins) (\w+)", clauses.pop().lower())
    if not question:
        return

    def axis(comparison, adjective):
        adjective = adjective.lower().replace("légère", "léger")
        if adjective not in dims:
            adjective = adjective.removesuffix("e")
        dimension, sign = dims.get(adjective, (None, 0))
        return dimension, sign if comparison.lower() == "plus" else -sign

    dimension, target = axis(*question.groups())
    if not target:
        return
    edges = {}
    for sentence in clauses:
        match = re.fullmatch(r"([\w-]+) est (plus|moins) (\w+) (?:que |qu['’])([\w-]+)", sentence, re.I)
        if not match:
            return
        a, comp, adj, b = match.groups()
        dim, direction = axis(comp, adj)
        if dim != dimension:
            return
        if direction != target:
            a, b = b, a
        edges.setdefault(a, set()).add(b)
        edges.setdefault(b, set())
    ordered = []
    while edges:
        roots = set(edges) - set().union(*edges.values())
        if not roots:
            return "Ces comparaisons se contredisent."
        if not ordered and len(roots) != 1:
            return "Les informations ne permettent pas de départager " + " et ".join(sorted(roots)) + "."
        ordered.append(sorted(roots))
        for name in roots:
            del edges[name]
    first = ordered[0][0]
    if any(len(group) > 1 for group in ordered):
        return first + "."
    return first + ". Dans l’ordre demandé, on obtient " + ", ".join(g[0] for g in ordered) + "."


def lots(text):
    """Un stock de lots identiques, suivi d'entrées ou sorties dans la même unité."""
    numbers = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
               "six": 6, "sept": 7, "huit": 8, "neuf": 9, "dix": 10, "douze": 12}
    amount = r"(?:[0-9]{1,6}|" + "|".join(numbers) + ")"
    def number(token):
        return int(token) if token.isdecimal() else numbers[token]

    text = text.replace("’", "'").strip(" .?!")
    match = re.fullmatch(
        r"(?:j'ai|j'achète|je prends|je possède|on a|nous avons|il y a) "
        rf"({amount}) ([a-zà-ÿ-]+) de ({amount}) ([a-zà-ÿ-]+)"
        r"(.*?)\s*[.,!?] *combien(?: d[e'] ?[a-zà-ÿ-]+)? (?:m'en |en |me |nous )?"
        r"(?:reste-t-il|reste|ai-je|avons-nous|y a-t-il)(?: en tout| au total| maintenant)?", text)
    if not match:
        return
    groups, container, size, unit, changes = match.groups()
    if container.rstrip("s") == unit.rstrip("s"):
        return
    asked = re.search(r"combien d[e'] ?([a-zà-ÿ-]+)", text)
    if asked and asked[1].rstrip("s") != unit.rstrip("s"):
        return
    total = number(groups)*number(size)
    expression = f"{number(groups)} × {number(size)}"
    while changes:
        change = re.match(
            r"(?:[.,!] *| et | puis |, puis )(?:je |j'en |on |nous |j')"
            r"(donne|donnes|perds|perd|retire|utilise|mange|vends|vend|ajoute|gagne|reçois|achète)"
            rf" ({amount})\b(?: ([a-zà-ÿ-]+)\b(?! (?:je |on |j')))?", changes)
        if not change:
            return
        verb, qty, what = change.groups()
        delta = number(qty)
        if what and what.rstrip("s") == container.rstrip("s"):
            delta *= number(size)
        elif what and what.rstrip("s") != unit.rstrip("s"):
            return
        positive = verb in ("ajoute", "gagne", "reçois", "achète")
        total += delta if positive else -delta
        if total < 0:
            return
        expression += (" + " if positive else " − ") + str(delta)
        changes = changes[change.end():]
    return f"{expression} = {total} {unit}."


def prenom(history, text):
    """Relire uniquement les présentations explicites de la personne dans cette session."""
    demande = re.fullmatch(
        r"(?:comment je m['’]appelle|comment (?:est-ce que )?je me nomme|"
        r"comment m['’]appel(?:le|é)-je|(?:quel est|c['’]est quoi|tu connais|tu te rappelles) mon (?:pré)?nom)"
        r"[ ?.!]*", text, re.I)
    if not demande:
        return
    for q, _ in reversed(history):
        found = re.match(
            r"^(?:(?:salut|bonjour|coucou|yo|en fait|non)[ ,!]+)?"
            r"(?:je m['’]appelle|mon prénom est|mon nom est|appelle-moi) +"
            r"([^\W\d_]+(?:[-’'][^\W\d_]+)*)(?:[.! ,]|$)", q, re.I)
        if found and found[1].casefold() not in ("pas", "plus", "comment"):
            return f"Tu m’as donné le nom {found[1]}."


def repeter(text):
    """Une seule citation, sans consigne de transformation ni autre proposition."""
    m = re.fullmatch(
        r"(?:(?:peux-tu|tu peux|pourrais-tu|please)\s+)?"
        r"(?:dis|dit|dire|répète|repete|repeter|répéter|recopie|recopier|écris|ecris|écrire|ecrire|say|repeat)"
        r"(?:\s+(?:exactement|seulement|juste|uniquement|mot pour mot|exactly|only))?"
        r"(?:\s+|\s*:\s*)"
        r"""(?:"([^"\n]+)"|«([^«»\n]+)»|“([^“”\n]+)”|'([^'\n]+)')"""
        r"\s*[.?!]?", text, re.I)
    if m:
        return next(s for s in m.groups() if s is not None).strip() or None


SMS = {
    "rdv": "rendez-vous", "stp": "s’il te plaît", "svp": "s’il vous plaît",
    "slt": "salut", "bjr": "bonjour", "bsr": "bonsoir", "cc": "coucou",
    "mdr": "mort de rire", "ptdr": "pété de rire", "tkt": "ne t’inquiète pas",
    "jsp": "je ne sais pas", "jpp": "je n’en peux plus", "pk": "pourquoi",
    "ptn": "putain (vulgaire)", "ntm": "nique ta mère (insulte très vulgaire)",
    "nktm": "probablement une variante de « NTM », une insulte très vulgaire signifiant « nique ta mère »",
    "dsl": "désolé", "bcp": "beaucoup", "mtn": "maintenant", "msg": "message",
    "asap": "dès que possible", "brb": "je reviens tout de suite", "idk": "je ne sais pas",
}


def decoder_sms(text, history):
    if history and re.fullmatch(
            r"d[ée]code[ -](?:le|la|les|[çc]a)(?:\s+(?:alors|donc|stp|maintenant)(?:\s+\w+)?)?[ ?!.]*",
            text, re.I):
        source = history[-1][0]
    else:
        direct = re.fullmatch(r"d[ée]code\s+(?:(?:ce |le )?sms\s*[: ]\s*)?(.+)", text, re.I)
        if not direct:
            return
        source = direct[1]
    if len(source) > 180:
        return
    words = dict.fromkeys(re.findall(r"\b\w+\b", source.casefold()))
    if found := [f"{w.upper()} → {SMS[w]}" for w in words if w in SMS]:
        return "Abréviations possibles en langage SMS\n" + "\n".join(found)


def verifier(question, history=()):
    text = question.strip()
    if len(text) > 1500:
        return
    literal = repeter(text) or decoder_sms(text, history)
    if literal:
        return literal
    expr = re.sub(r"^(?:calcule|combien (?:font|fait|vaut)|que (?:vaut|donne))\s*:?\s*", "",
                  text.lower()).rstrip(" ?=")
    if re.fullmatch(r"[0-9.(),+*/ ×÷−-]+", expr) and re.search(r"\d\s*[+*/×÷−-]", expr):
        return calcul(expr)
    return prenom(history, text) or horaire(text.lower()) or ordre(text) or lots(text.lower())
