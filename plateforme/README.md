# Pulmo

Prototype d'aide à la lecture des radiographies thoraciques : le modèle donne un score, le médecin décide, et ses décisions servent à réentraîner le modèle.

```bash
bash plateforme/lancer.sh                                   # serveur sur http://localhost:8000
python plateforme/simulateur.py --n 60 --medecin 0.8        # dans un second terminal
```

Avec les outils MLOps (ONNX Runtime, Prefect, DVC, MLflow), sous Docker :

```bash
bash plateforme/docker.sh            # Pulmo :8000, MLflow :5000, Prefect :4200
bash plateforme/docker.sh --arreter
```

Les outils MLOps sont décrits à l'étape 8. Le fonctionnement, les réglages et les limites sont décrits dans [`ETAPES_DU_PROJET.md`](../ETAPES_DU_PROJET.md), étape 4.
