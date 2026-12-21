import json, hashlib, sys
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from pypdf import PdfReader

ARCH = "ARCHIVÉ - NE PLUS APPLIQUER"
OK = "EN VIGUEUR"
D = {}
def doc(f, titre, statut, note, *pages): D[f] = (titre, statut, note, pages)

doc("01_retours_en_vigueur.pdf","Procédure de retour, version 3",OK,"Applicable depuis le 1er mars 2026. Remplace la version 2.",
 ["1. Délais","Un client peut retourner un article acheté dans les 30 jours calendaires suivant la livraison.","Le client demande un numéro de retour avant tout envoi. Le numéro reste valable 10 jours."],
 ["2. Remboursement","Le remboursement est effectué sous 8 jours ouvrés après réception et contrôle de l'article.","Il est versé par le même moyen de paiement que l'achat.","Les frais d'expédition du retour sont à la charge d'Orvelle si l'article est défectueux, sinon à la charge du client."],
 ["3. Exceptions","Les consommables ouverts et les articles gravés sur demande ne sont pas repris.","Un article de location n'entre pas dans cette procédure."])
doc("02_retours_ARCHIVE_2024.pdf","Procédure de retour, version 2",ARCH,"Version archivée le 28 février 2026. Voir la version 3.",
 ["1. Délais","Un client peut retourner un article acheté dans les 14 jours calendaires suivant la livraison."],
 ["2. Remboursement","Le remboursement est effectué sous 21 jours ouvrés, sous forme d'avoir uniquement."])
doc("03_horaires_2026.pdf","Horaires et fermetures 2026",OK,"Applicable depuis le 5 janvier 2026.",
 ["1. Ouverture","L'accueil est ouvert du mardi au samedi de 9 h 30 à 18 h 30.","L'atelier reçoit les dépôts du mardi au vendredi de 10 h à 17 h.","L'accueil est fermé le dimanche et le lundi."],
 ["2. Fermetures annuelles","L'entreprise ferme du 10 au 23 août 2026 inclus.","Une astreinte location reste joignable au poste 290 pendant cette fermeture."])
doc("04_horaires_ARCHIVE_2025.pdf","Horaires 2025",ARCH,"Version archivée le 4 janvier 2026.",
 ["1. Ouverture","L'accueil est ouvert du lundi au vendredi de 9 h à 17 h."])
doc("05_incidents.pdf","Prise en charge d'un incident",OK,"Applicable depuis le 2 février 2026.",
 ["1. Niveaux","Niveau 1 : blessure, fumée, fuite d'eau près d'une prise ou arrêt complet des ventes.","Niveau 2 : panne d'un équipement avec une solution de remplacement.","Niveau 3 : gêne mineure sans effet sur les clients."],
 ["2. Délais de prise en charge","Niveau 1 : prise en charge en 15 minutes, et le responsable de site est prévenu.","Niveau 2 : prise en charge en 4 heures ouvrées.","Niveau 3 : prise en charge en 5 jours ouvrés."],
 ["3. Compte rendu","Tout incident de niveau 1 fait l'objet d'un compte rendu écrit sous 48 heures.","Le compte rendu est déposé dans le classeur Incidents par la personne qui a déclaré l'incident."])
doc("06_contacts_par_role.pdf","Contacts par rôle",OK,"Adresses fictives.",
 ["1. Site et technique","Responsable de site : poste 201, site@orvelle.example.","Référent informatique : poste 230, informatique@orvelle.example.","Chef d'atelier : poste 215, atelier@orvelle.example."],
 ["2. Clients et administration","Service retours : poste 240, retours@orvelle.example.","Comptabilité : poste 250, compta@orvelle.example.","Référent sécurité : poste 260, securite@orvelle.example."])
doc("07_garantie_reparation.pdf","Garantie et réparation",OK,"Applicable depuis le 1er janvier 2026.",
 ["1. Garantie atelier","Une réparation faite par l'atelier est garantie 6 mois, pièces et main-d'oeuvre.","La garantie ne couvre ni l'usure normale ni une chute."],
 ["2. Devis","Le diagnostic coûte 25 euros. Il est déduit de la facture si le client accepte le devis.","Un devis reste valable 45 jours.","Un appareil non récupéré 90 jours après l'avis de fin de travaux est signalé au chef d'atelier."])
doc("08_livraison.pdf","Livraison et expédition",OK,"Applicable depuis le 1er avril 2026.",
 ["1. Délais","Les commandes passées avant 12 h un jour ouvré partent le jour même.","La livraison standard prend 3 jours ouvrés."],
 ["2. Colis abîmé","Le client signale un colis abîmé dans les 48 heures, avec une photo.","Le service retours traite le signalement."])
doc("09_achats_internes.pdf","Achats internes",OK,"Applicable depuis le 1er janvier 2026.",
 ["1. Validation","Jusqu'à 150 euros, un salarié achète seul et remet le justificatif à la comptabilité.","De 150,01 à 1 000 euros, le responsable de site doit valider avant la commande.","Au-delà de 1 000 euros, la direction doit valider et deux devis sont demandés."],
 ["2. Notes de frais","Une note de frais est envoyée à la comptabilité avant le 5 du mois suivant.","Elle est remboursée avec la paie du mois de réception."])
doc("10_conges_absences.pdf","Congés et absences",OK,"Applicable depuis le 1er janvier 2026.",
 ["1. Congés","Une demande de congés se fait au moins 3 semaines avant le départ.","Le responsable de site répond sous 5 jours ouvrés."],
 ["2. Absence imprévue","La personne absente prévient le responsable de site avant 9 h le jour même."])
doc("11_securite_atelier.pdf","Sécurité de l'atelier",OK,"Applicable depuis le 1er janvier 2026.",
 ["1. Équipements","Les lunettes de protection sont obligatoires au poste de meulage.","Les gants sont interdits près de la perceuse à colonne."],
 ["2. Batteries","Une batterie gonflée est placée dans le bac à sable rouge et le référent sécurité est prévenu.","Elle n'est jamais rechargée."])
doc("12_informatique.pdf","Règles informatiques",OK,"Applicable depuis le 1er janvier 2026.",
 ["1. Mots de passe","Un mot de passe compte au moins 14 caractères et n'est jamais partagé."],
 ["2. Matériel perdu","La perte d'un ordinateur ou d'un téléphone professionnel est signalée au référent informatique dans l'heure.","La sauvegarde du serveur a lieu chaque nuit à 2 h."])

import os; os.makedirs("corpus",exist_ok=True)
W,H = A4
manifest = {}
for f,(titre,statut,note,pages) in D.items():
    p = f"corpus/{f}"
    c = canvas.Canvas(p, pagesize=A4, invariant=1)
    for n,(sec,*lignes) in enumerate(pages,1):
        c.setFont("Helvetica-Bold",12); c.drawString(60,H-50,f"Maison Orvelle (entreprise fictive) - {statut}")
        c.setFont("Helvetica-Bold",15); c.drawString(60,H-85,titre)
        c.setFont("Helvetica",10); c.drawString(60,H-103,note)
        c.setFont("Helvetica-Bold",13); c.drawString(60,H-140,sec)
        y = H-168; c.setFont("Helvetica",11)
        for l in lignes:
            for s in simpleSplit(l,"Helvetica",11,W-120): c.drawString(60,y,s); y-=15
            y-=8
        c.setFont("Helvetica",9); c.drawString(60,40,f"{f} - Page {n} / {len(pages)}"); c.showPage()
    c.save()
    manifest[f] = {"statut":"archive" if statut==ARCH else "actif","pages":len(PdfReader(p).pages),
                   "sha256":hashlib.sha256(open(p,"rb").read()).hexdigest()}
json.dump(manifest,open("corpus/manifest.json","w"),indent=1,ensure_ascii=False)
print(len(manifest), sum(m["pages"] for m in manifest.values()))
