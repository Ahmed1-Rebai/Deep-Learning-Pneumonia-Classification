"""Prépare la démonstration en direct : remplit le compteur jusqu'à 12 radios du seuil
et laisse quelques radios dans la file d'attente pour les lire devant le public.

Usage : python plateforme/demo_preparer.py     (le serveur doit tourner)
"""
import json, subprocess, sys, urllib.request
import commun as C

MARGE = 12          # radios étiquetées qui manqueront pour déclencher l'entraînement
URL = "http://127.0.0.1:8000"


def sante():
    return json.load(urllib.request.urlopen(f"{URL}/api/sante", timeout=30))


def envoyer(n, medecin):
    # Les radios de la zone de doute ne sont jamais décidées d'avance : elles restent à lire devant le public.
    subprocess.run([sys.executable, str(C.ICI / "simulateur.py"), "--n", str(n), "--medecin", str(medecin), "--garder-douteux"],
                   stdout=subprocess.DEVNULL, check=True, cwd=C.ICI)


s = sante()
if s["entrainement_en_cours"]:
    raise SystemExit("Un entraînement est en cours : attendez qu'il finisse, puis relancez.")
with C.connexion() as c:
    restantes = len(C.lister(C.FLUX)) - int(C.lire_etat(c, "simulateur_position", 0))
cible = s["seuil_reentrainement"] - MARGE
if restantes < (cible - s["pretes_pour_entrainement"]) + 40:
    raise SystemExit("Il ne reste plus assez de radios pour une démonstration. Repartez de zéro : "
                     "arrêtez le serveur, lancez « python plateforme/preparer_demo.py --raz », puis relancez demo.sh.")
while (manque := cible - sante()["pretes_pour_entrainement"]) > 0:
    print(f"Il manque {manque} radios étiquetées : envoi en cours...", flush=True)
    envoyer(manque, 1.0)
for _ in range(8):                                   # il faut quelques cas douteux à montrer
    if sante()["douteux_en_attente"] >= 4:
        break
    print("Recherche de cas douteux à garder pour la démonstration...", flush=True)
    envoyer(20, 0.0)
s = sante()
print(f"""
Prêt pour la démonstration.
  Version en service : {s['version_active']['id']}
  Compteur           : {s['pretes_pour_entrainement']} / {s['seuil_reentrainement']}
  Radios à lire      : {s['en_attente']}, dont {s['douteux_en_attente']} cas douteux
Ouvrez {URL} et suivez DEMO.md.""")
