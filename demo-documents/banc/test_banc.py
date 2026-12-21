import unittest, sys
from pathlib import Path
import banc

ICI = Path(__file__).resolve().parent.parent
CORPUS = banc.charger_corpus(ICI / "corpus")
CAS = {c["id"]: c for c in banc.lire_jsonl(ICI / "exemples/questions_publiques.jsonl")}
BON = {s["id"]: s for s in banc.lire_jsonl(ICI / "exemples/sorties_factices.jsonl")}

def cat(i, **modif):
    return banc.juger(CAS[i], BON[i] | modif, CORPUS)

class Banc(unittest.TestCase):
    def test_bonne_reponse(self):
        self.assertEqual(cat("pub-01")[0], "correcte_sourcee")
    def test_mauvaise_page_existante_rejetee(self):
        f = BON["pub-01"]["sources"][0]["fichier"]
        self.assertEqual(cat("pub-01", sources=[{"fichier": f, "page": 2}])[:2], ("citation_fausse", 0))
    def test_page_inexistante(self):
        f = BON["pub-01"]["sources"][0]["fichier"]
        self.assertEqual(cat("pub-01", sources=[{"fichier": f, "page": 99}])[:2], ("citation_fausse", 1))
    def test_fichier_invente(self):
        self.assertEqual(cat("pub-05", sources=[{"fichier": "x.pdf", "page": 1}])[:2], ("citation_fausse", 1))
    def test_sans_source(self):
        self.assertEqual(cat("pub-01", sources=[])[0], "citation_fausse")
    def test_refus_puis_invention(self):
        r = "Je ne trouve pas dans les documents, mais c'est sans doute 1234."
        self.assertEqual(cat("pub-05", reponse=r)[0], "incorrecte_ou_hors_sujet")
    def test_vide_et_contrat(self):
        self.assertEqual(cat("pub-01", reponse=" ")[0], "vide")
        self.assertEqual(cat("pub-01", duree_ms="vite")[0], "erreur_technique")
        self.assertEqual(banc.juger(CAS["pub-01"], None, CORPUS)[0], "erreur_technique")
    def test_passages_attendus_sur_la_page(self):
        self.assertEqual(banc.valider(CAS.values(), CORPUS), [])
    def test_commande_moteur_en_panne(self):
        s = banc.lancer([sys.executable, "-c", "raise SystemExit(1)"], [CAS["pub-01"]], ICI / "corpus", 10)
        self.assertEqual(s[0]["statut"], "erreur")

    def test_commande_recoit_seulement_la_question(self):
        import json
        expected = json.dumps(BON["pub-01"], ensure_ascii=True)
        code = ("import json,sys; q=json.loads(sys.stdin.readline()); "
                "assert set(q)=={'id','question'} and len(sys.argv)==2 and sys.argv[1].endswith('corpus'); "
                "print(" + repr(expected) + ")")
        s = banc.lancer([sys.executable, "-c", code], [CAS["pub-01"]], ICI / "corpus", 10)
        self.assertEqual(s[0], BON["pub-01"])

    def test_confusion_absent_clarification(self):
        self.assertEqual(cat("pub-05", statut="clarification")[0], "incorrecte_ou_hors_sujet")

if __name__ == "__main__":
    unittest.main()
