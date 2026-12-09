"""Le réentraînement vu par Prefect : un flux, six tâches (celles de pipeline.py).

`python flux.py` enregistre le déploiement « reentrainement-pulmo/gpu » auprès du serveur Prefect
et attend. Le serveur Pulmo demande une exécution dès que le compteur de radios étiquetées est atteint.
Chaque exécution tourne dans un nouveau processus : la mémoire de la carte graphique est rendue à la fin.
"""
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
import pipeline

# Sans accents : le graphique de Prefect ne les affiche pas.
NOMS = {"preparer_lot": "1. Lot de radios", "figer_lot": "2. Version du lot (DVC)", "entrainer": "3. Apprentissage (GPU)",
        "evaluer": "4. Mesure sur le test", "garde_fou": "5. Garde-fou", "publier": "6. Publication (ONNX, MLflow)"}


def tache(f):
    # Les objets passés d'une tâche à l'autre (images, modèle) restent en mémoire : pas de cache, pas de stockage.
    return task(f, name=NOMS[f.__name__], persist_result=False, cache_policy=NO_CACHE, log_prints=True)


@flow(name="reentrainement-pulmo", log_prints=True)
def reentrainement():
    return pipeline.executer(tache)


if __name__ == "__main__":
    reentrainement.serve(name="gpu", tags=["pulmo"], limit=1)
