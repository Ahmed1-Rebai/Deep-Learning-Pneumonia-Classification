"""Simulateur de machine de radiologie (pour la démonstration).

Envoie au serveur, une par une, les radios d'un dossier rangé en NORMAL/ et PNEUMONIA/.
Avec --medecin, il joue aussi le médecin sur une partie des radios : sa décision est la
vraie étiquette du dossier. Les autres restent dans la file d'attente pour être lues à l'écran.

Usage : python plateforme/simulateur.py --n 230 --medecin 0.9
"""
import argparse, json, random, time, urllib.parse, urllib.request
import commun as C

a = argparse.ArgumentParser()
a.add_argument("--dossier", default=str(C.FLUX), help="dossier d'images (NORMAL/ et PNEUMONIA/)")
a.add_argument("--n", type=int, default=50, help="nombre de radios à envoyer")
a.add_argument("--delai", type=float, default=0.0, help="secondes entre deux radios")
a.add_argument("--medecin", type=float, default=0.0, help="part des radios décidées automatiquement (0 à 1)")
a.add_argument("--garder-douteux", action="store_true", help="laisser au vrai médecin les radios de la zone de doute")
a.add_argument("--serveur", default="http://127.0.0.1:8000")
a.add_argument("--source", default="machine simulée, base Kaggle Chest X-Ray")
o = a.parse_args()

with C.connexion() as c:
    deja = int(C.lire_etat(c, "simulateur_position", 0))
images = C.lister(o.dossier)
random.Random(42).shuffle(images)
lot = images[deja:deja + o.n]
if not lot:
    raise SystemExit("Toutes les radios du dossier ont déjà été envoyées.")


def envoyer(url, donnees, type_):
    r = urllib.request.Request(url, data=donnees, headers={"Content-Type": type_}, method="POST")
    return json.load(urllib.request.urlopen(r, timeout=120))


rng = random.Random(deja)
for i, (chemin, y) in enumerate(lot, 1):
    q = urllib.parse.urlencode({"nom": chemin.rsplit("/", 1)[-1], "source": o.source})
    r = envoyer(f"{o.serveur}/api/radios?{q}", open(chemin, "rb").read(), "application/octet-stream")
    ligne = f"{i:4d}/{len(lot)}  radio {r['id']:5d}  score {r['score']:.2f}  modèle : {r['avis_modele']:9s}"
    douteuse = C.DOUTE_BAS <= r['score'] <= C.DOUTE_HAUT
    if rng.random() < o.medecin and not (o.garder_douteux and douteuse):
        envoyer(f"{o.serveur}/api/radios/{r['id']}/decision", json.dumps({"decision": C.CLASSES[y]}).encode(), "application/json")
        ligne += f"  médecin : {C.CLASSES[y]}"
    print(ligne, flush=True)
    with C.connexion() as c:
        C.ecrire_etat(c, "simulateur_position", deja + i)
    time.sleep(o.delai)
