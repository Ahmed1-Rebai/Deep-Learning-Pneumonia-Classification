"""Étape 1 : prépare la démonstration.

- crée la base de données ;
- enregistre le modèle du notebook comme version 1 et le mesure sur le test figé ;
- prépare le « flux machine » : les 1 044 radios de validation du notebook
  (le modèle ne les a jamais utilisées pour apprendre ses poids).

Usage : python plateforme/preparer_demo.py            (ajouter --raz pour repartir de zéro)
"""
import os, shutil, sys
import commun as C

if "--raz" in sys.argv and C.DONNEES.exists():
    shutil.rmtree(C.DONNEES)
for d in (C.IMAGES, C.CARTES, C.MODELES, C.FLUX):
    d.mkdir(parents=True, exist_ok=True)
C.preparer_base()

# Flux machine : même découpage 80/20 que le notebook (graine 42), on prend les 20 %.
C.paquets_en_plus()
from sklearn.model_selection import train_test_split
tout = C.lister(C.TRAIN)
_, flux = train_test_split(tout, test_size=0.20, stratify=[y for _, y in tout], random_state=42)
n = 0
for chemin, y in flux:
    cible = C.FLUX / C.CLASSES[y] / os.path.basename(chemin)
    cible.parent.mkdir(exist_ok=True)
    if not cible.exists():
        os.symlink(chemin, cible); n += 1
print(f"Flux machine : {len(flux)} radios ({n} liens créés) dans {C.FLUX}")

with C.connexion() as c:
    if C.version_active(c):
        print("Une version active existe déjà : rien d'autre à faire."); sys.exit()

C.activer_gpu()
import numpy as np
from tensorflow import keras
cible = C.MODELES / "v1.keras"
shutil.copy(C.MODELE_DEPART, cible)
modele = keras.models.load_model(cible)
test = C.lister(C.TEST)
X = np.stack([C.charger_image(p) for p, _ in test])
p = modele.predict(X, batch_size=32, verbose=0).ravel()
m = C.mesurer([y for _, y in test], p, C.SEUIL_DECISION)
with C.connexion() as c:
    c.execute("INSERT INTO versions(fichier,creee_le,statut,auc,sensibilite,specificite,exactitude,note) VALUES(?,?,?,?,?,?,?,?)",
              (cible.name, C.maintenant(), "active", m["auc"], m["sensibilite"], m["specificite"], m["exactitude"],
               "Modèle du notebook (MobileNetV2, transfert en deux phases)"))
print(f"Version 1 active. Test figé (seuil {C.SEUIL_DECISION}) : AUC {m['auc']:.4f}, sensibilité {m['sensibilite']:.3f}, "
      f"spécificité {m['specificite']:.3f}, exactitude {m['exactitude']:.3f}")
