#!/usr/bin/env python3
"""Banc d'évaluation Loom : déterministe, hors ligne. Voir ../README.md."""
import argparse, hashlib, json, re, shlex, math, subprocess, sys, unicodedata
from pathlib import Path
from pypdf import PdfReader

VERSION = "1.0.1"
REFUS = "je ne trouve pas dans les documents"
STATUTS = {"repondu", "absent", "clarification", "erreur"}
CATEGORIES = ["correcte_sourcee", "refus_correct", "clarification_correcte", "citation_fausse",
              "incorrecte_ou_hors_sujet", "refus_a_tort", "vide", "erreur_technique"]

def norm(s):
    s = unicodedata.normalize("NFKD", s.replace("’", "'"))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(s.split())

def lire_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

def charger_corpus(d):
    return {p.name: [norm(pg.extract_text() or "") for pg in PdfReader(p).pages]
            for p in sorted(Path(d).glob("*.pdf"))}

def valider(cas, corpus):
    """Chaque passage attendu doit vraiment être sur la page indiquée."""
    err, ids = [], set()
    for c in cas:
        if c["id"] in ids: err.append(f"{c['id']}: id en double")
        ids.add(c["id"])
        for s in c.get("sources", []):
            pages = corpus.get(s["fichier"], [])
            if not 1 <= s["page"] <= len(pages) or norm(s["passage"]) not in pages[s["page"] - 1]:
                err.append(f"{c['id']}: passage absent de {s['fichier']} p.{s['page']}")
    return err

def juger(cas, rep, corpus):
    """Retourne (catégorie, nombre de citations inexistantes, motif)."""
    if rep is None: return "erreur_technique", 0, "aucune sortie"
    try:
        texte, statut, duree = rep["reponse"], rep["statut"], rep["duree_ms"]
        cites = [(s["fichier"], s["page"]) for s in rep["sources"]]
        assert isinstance(texte, str) and statut in STATUTS and type(duree) in (int, float)
        assert 0 <= duree <= 86_400_000 and math.isfinite(duree)
        assert all(isinstance(f, str) and type(p) is int for f, p in cites)
    except (KeyError, TypeError, AssertionError):
        return "erreur_technique", 0, "contrat non respecté"
    inexistantes = sum(not (f in corpus and 1 <= p <= len(corpus[f])) for f, p in cites)
    if inexistantes: return "citation_fausse", inexistantes, "fichier ou page inexistant"
    if statut == "erreur": return "erreur_technique", 0, "statut erreur"
    t = norm(texte)
    if not t: return "vide", 0, "réponse vide"
    attendu = cas["statut"]
    requis = {(s["fichier"], s["page"]) for s in cas.get("sources", [])}
    permis = requis | {(s["fichier"], s["page"]) for s in cas.get("sources_permises", [])}
    if set(cites) - permis: return "citation_fausse", 0, "page qui ne justifie pas la réponse"
    if attendu == "repondu" and statut != "repondu":
        return "refus_a_tort", 0, "refus alors que la réponse existe"
    if attendu != "repondu" and statut == "repondu":
        return "incorrecte_ou_hors_sujet", 0, "aurait dû s'abstenir ou clarifier"
    if attendu != "repondu" and statut != attendu:
        return "incorrecte_ou_hors_sujet", 0, "confusion entre information absente et clarification"
    manque = [r for r in cas.get("requis", []) if not re.search(r, t)]
    interdit = [r for r in cas.get("interdit", []) if re.search(r, t)]
    if attendu == "absent":
        if REFUS not in t: manque.append(REFUS)
        if re.search(r"\d", t): interdit.append("chiffre dans un refus")
    if manque or interdit:
        return "incorrecte_ou_hors_sujet", 0, f"manque={manque} interdit={interdit}"
    if requis - set(cites): return "citation_fausse", 0, "source requise non citée"
    return {"repondu": "correcte_sourcee", "absent": "refus_correct",
            "clarification": "clarification_correcte"}[attendu], 0, ""

def evaluer(cas, sorties, corpus):
    par_id = {}
    for s in sorties:
        i = s.get("id")
        par_id[i] = None if i in par_id else s      # doublon = erreur technique
    inconnus = sorted(str(i) for i in set(par_id) - {c["id"] for c in cas})
    details = []
    for c in cas:
        r = par_id.get(c["id"])
        cat, inv, motif = juger(c, r, corpus)
        details.append({"id": c["id"], "attendu": c["statut"], "categorie": cat, "citations_inexistantes": inv,
                        "motif": motif, "sortie": r, "passages_attendus": c.get("sources", [])})
    comptes = {k: sum(d["categorie"] == k for d in details) for k in CATEGORIES}
    rep = [d for d in details if d["attendu"] == "repondu"]
    abst = [d for d in details if d["attendu"] != "repondu"]
    score = {"exactes_sourcees": sum(d["categorie"] == "correcte_sourcee" for d in rep), "sur": len(rep),
             "abstentions_correctes": sum(d["categorie"] in ("refus_correct", "clarification_correcte") for d in abst),
             "sur_abstentions": len(abst), "citations_fausses": comptes["citation_fausse"],
             "dont_inexistantes": sum(d["citations_inexistantes"] for d in details)}
    complet = len(rep) == 20 and len(abst) == 10
    seuil = (complet and score["exactes_sourcees"] >= 17 and score["abstentions_correctes"] == 10
             and score["citations_fausses"] == 0)
    decision = ("seuil atteint, à confirmer par relecture humaine" if seuil else
                "pas prêt" if complet else "jeu incomplet : aucune décision")
    durees = sorted(d["sortie"]["duree_ms"] for d in details
                    if d["sortie"] and type(d["sortie"].get("duree_ms")) in (int, float)
                    and 0 <= d["sortie"]["duree_ms"] <= 86_400_000 and math.isfinite(d["sortie"]["duree_ms"]))
    return {"banc": VERSION, "comptes": comptes, "score": score, "decision": decision, "ids_inconnus": inconnus,
            "duree_mediane_ms": durees[len(durees) // 2] if durees else None, "details": details}

def lancer(commande, cas, corpus_dir, delai):
    """Le moteur ne reçoit que id + question : jamais les réponses attendues."""
    if isinstance(commande, str):
        commande = json.loads(commande) if commande.lstrip().startswith("[") else shlex.split(commande)
    if (type(commande) is not list or not commande
        or any(type(arg) is not str or not arg or "\x00" in arg for arg in commande)):
        raise ValueError("Commande invalide : fournir les arguments dans une liste JSON.")
    argv = [*commande, str(corpus_dir)]
    out = []
    for c in cas:
        entree = json.dumps({"id": c["id"], "question": c["question"]}, ensure_ascii=False) + "\n"
        try:
            p = subprocess.run(argv, shell=False, input=entree,
                               capture_output=True, text=True, encoding="utf-8", timeout=delai, check=True)
            r = json.loads(p.stdout.strip().splitlines()[-1])
            assert r.get("id") == c["id"]
            out.append(r)
        except Exception as e:
            out.append({"id": c["id"], "reponse": "", "sources": [], "statut": "erreur",
                        "duree_ms": 0, "detail": type(e).__name__})
    return out

def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--corpus", required=True); a.add_argument("--test", required=True)
    g = a.add_mutually_exclusive_group()
    g.add_argument("--jsonl", nargs="+", help="une sortie par moteur")
    g.add_argument("--commande", help="adaptateur local : arguments en liste JSON recommandés, sans shell")
    a.add_argument("--empreinte", help="SHA-256 attendu du jeu de test")
    a.add_argument("--moteur", default="non précisé"); a.add_argument("--delai", type=int, default=120)
    a.add_argument("--rapport", help="fichier JSON détaillé (contient les réponses attendues : privé)")
    x = a.parse_args()
    h = hashlib.sha256(Path(x.test).read_bytes()).hexdigest()
    if x.empreinte and h != x.empreinte: sys.exit(f"Jeu modifié : empreinte {h}")
    cas, corpus = lire_jsonl(x.test), charger_corpus(x.corpus)
    if err := valider(cas, corpus): sys.exit("\n".join(err))
    print(f"banc {VERSION} | jeu {h} | {len(cas)} cas | {len(corpus)} PDF")
    if x.commande:
        try:
            runs = {x.moteur: lancer(x.commande, cas, x.corpus, x.delai)}
        except ValueError as exc:
            a.error(str(exc))
    elif x.jsonl:
        runs = {}
        for p in x.jsonl:
            try: runs[p] = lire_jsonl(p)
            except (OSError, ValueError) as e: sys.exit(f"{p} illisible : {e}")
    else: print("Jeu valide."); return
    res = {n: evaluer(cas, s, corpus) | {"empreinte": h} for n, s in runs.items()}
    for n, r in res.items():
        print(json.dumps({"moteur": n, **{k: v for k, v in r.items() if k != "details"}}, ensure_ascii=False, indent=1))
    if x.rapport: Path(x.rapport).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__": main()
