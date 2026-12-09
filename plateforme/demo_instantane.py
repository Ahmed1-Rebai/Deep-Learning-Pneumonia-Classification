"""Sauvegarde ou restaure l'état préparé de la démonstration (base, radios, modèles).
Permet de répéter la démonstration autant de fois qu'on veut sans consommer de nouvelles radios.

Usage : python plateforme/demo_instantane.py sauver | restaurer [--outils]     (serveur arrêté pour restaurer)
--outils efface aussi l'état de MLflow, de Prefect et de DVC (services Docker arrêtés) : ils repartent de la base restaurée.
"""
import shutil, sqlite3, sys
import commun as C

COPIE = C.ICI / "donnees_demo_prete"
ELEMENTS = ("radios", "modeles", "gradcam")
action = sys.argv[1] if len(sys.argv) > 1 else ""
if action == "sauver":
    COPIE.mkdir(exist_ok=True)
    with C.connexion() as c:                       # copie cohérente de la base, même serveur allumé
        c.execute("PRAGMA wal_checkpoint(FULL)")
        cible = sqlite3.connect(COPIE / "pulmo.db"); c.backup(cible); cible.close()
    for e in ELEMENTS:
        shutil.copytree(C.DONNEES / e, COPIE / e, dirs_exist_ok=True)
    print("État de démonstration sauvegardé dans", COPIE)
elif action == "restaurer":
    if not (COPIE / "pulmo.db").exists():
        raise SystemExit("Aucune sauvegarde : lancez d'abord la préparation (bash plateforme/demo.sh).")
    for f in C.DONNEES.glob("pulmo.db*"):
        f.unlink()
    shutil.copy(COPIE / "pulmo.db", C.BASE)
    for e in ELEMENTS:
        garder = {p.name for p in (COPIE / e).iterdir()}
        for p in (C.DONNEES / e).iterdir():        # on retire ce qui est arrivé après la sauvegarde
            if p.name not in garder:
                p.unlink()
        shutil.copytree(COPIE / e, C.DONNEES / e, dirs_exist_ok=True)
    if "--outils" in sys.argv:
        for d in (C.ICI / "mlops", C.ICI / "lots", C.ICI / ".dvc"):
            shutil.rmtree(d, ignore_errors=True)
    print("État de démonstration restauré.")
else:
    raise SystemExit(__doc__)
