"""Contrat de transport des résultats. Aucune notation de citations ou de modèles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import re
import sys
import unicodedata

ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
STATUSES = {"repondu", "absent", "clarification", "erreur"}
MAX_BYTES = 2 * 1024 * 1024
MAX_RECORDS = 2_000

def validate(record):
    if not isinstance(record, dict):
        raise ValueError("objet JSON attendu")
    required = {"id", "reponse", "sources", "statut", "duree_ms"}
    keys = set(record)
    if not required <= keys <= required | {"detail"}:
        raise ValueError("champs inconnus ou requis manquants")
    if type(record["id"]) is not str or not ID.fullmatch(record["id"]):
        raise ValueError("identifiant invalide")
    status = record["statut"]
    if type(status) is not str or status not in STATUSES:
        raise ValueError("statut inconnu")
    answer = record["reponse"]
    if type(answer) is not str or (status != "erreur" and not answer.strip()) or len(answer) > 16000:
        raise ValueError("texte de réponse absent ou trop long")
    sources = record["sources"]
    if type(sources) is not list or len(sources) > 20 or (status == "repondu" and not sources) or (status in {"absent", "erreur"} and sources):
        raise ValueError("sources incompatibles avec le statut")
    if "detail" in record and (status != "erreur" or type(record["detail"]) is not str or len(record["detail"]) > 512):
        raise ValueError("détail non autorisé")
    seen = set()
    for source in sources:
        if type(source) is not dict or set(source) != {"fichier", "page"}:
            raise ValueError("source invalide")
        name, page = source["fichier"], source["page"]
        if (type(name) is not str or not 5 <= len(name) <= 255 or
            not name.lower().endswith(".pdf") or name.strip() != name or
            name.startswith(".") or any(c in name for c in "/\\:") or
            any(unicodedata.category(c).startswith("C") for c in name) or
            type(page) is not int or not 1 <= page <= 100_000):
            raise ValueError("nom PDF simple et page entière positive attendus")
        pair = (unicodedata.normalize("NFC", name).casefold(), page)
        if pair in seen:
            raise ValueError("source répétée")
        seen.add(pair)
    if "duree_ms" in record:
        ms = record["duree_ms"]
        if type(ms) not in (int, float) or not 0 <= ms <= 86_400_000 or not math.isfinite(ms):
            raise ValueError("durée invalide")
    return record

def reject_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"champ répété : {key}")
        out[key] = value
    return out

def reject_nonfinite(value):
    raise ValueError(f"constante non autorisée : {value}")

def read_records(path: Path, array=False):
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("fichier supérieur à 2 Mio")
    data = raw.decode("utf-8-sig")
    opts = {"object_pairs_hook": reject_duplicate_keys, "parse_constant": reject_nonfinite}
    if array:
        records = json.loads(data, **opts)
        if not isinstance(records, list):
            raise ValueError("tableau JSON attendu")
    else:
        records = [json.loads(line, **opts) for line in data.splitlines() if line.strip()]
    if not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError("nombre de sorties invalide")
    ids = set()
    for index, record in enumerate(records, 1):
        try:
            validate(record)
            if record["id"] in ids:
                raise ValueError("identifiant répété")
            ids.add(record["id"])
        except ValueError as err:
            raise ValueError(f"sortie {index} : {err}") from err
    return records

def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json-array", action="store_true", help="lire un tableau JSON au lieu de JSONL")
    cli.add_argument("fichier", type=Path)
    try:
        args = cli.parse_args(argv)
        data = read_records(args.fichier, args.json_array)
    except (OSError, ValueError, RecursionError, OverflowError) as err:
        print(f"Contrat invalide : {err}.", file=sys.stderr)
        return 2
    print(json.dumps({"format_valide": len(data), "qualite_non_mesuree": True}, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
