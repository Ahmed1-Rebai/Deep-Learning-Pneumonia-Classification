"""Au démarrage (Docker) : met les versions déjà présentes dans la base au niveau des outils MLOps.

- exporte en ONNX les versions qui n'ont que leur fichier .keras ;
- inscrit dans MLflow celles qui n'y sont pas encore (mesures relues dans la base, sans réentraîner) ;
- replace l'alias « champion » sur la version en service.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import commun as C
import mlops

C.preparer_base()
with C.connexion() as c:
    versions = [dict(r) for r in c.execute("SELECT * FROM versions ORDER BY id")]
    active = C.version_active(c)
suivies = mlops.versions_suivies() if mlops.mlflow_actif() else {}
for v in versions:
    keras_f, onnx_f = C.MODELES / v["fichier"], C.MODELES / f"v{v['id']}.onnx"
    if not keras_f.exists():
        continue
    if not onnx_f.exists():
        from tensorflow import keras
        print(f"Version {v['id']} : export ONNX", flush=True)
        mlops.exporter_onnx(keras.models.load_model(keras_f), onnx_f)
    if mlops.mlflow_actif() and v["id"] not in suivies:
        print(f"Version {v['id']} : inscription dans MLflow", flush=True)
        mesures = {k: v[k] for k in ("auc", "sensibilite", "specificite", "exactitude") if v[k] is not None}
        lot = mlops.lire_lot(f"lot_v{v['id']}")
        mlops.suivre_version(v["id"], v["statut"], mesures, v["note"] or "",
                             keras_f, onnx_f if onnx_f.exists() else None,
                             parametres={"nouvelles": v["nouvelles"], "anciennes": v["anciennes"], "reprise_de_la_base": True},
                             duree=v["duree_s"], lot_dvc=lot)
if mlops.mlflow_actif() and active:
    mlops.aligner_champion(active["id"])
print("Outils MLOps à jour.", flush=True)
