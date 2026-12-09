"""Les trois outils MLOps branchés sur le réentraînement. Chacun est facultatif : sans lui,
la plateforme continue de fonctionner (mode sans Docker).

- DVC      versionne chaque lot de nouvelles radios (une empreinte par lot, les images hors de Git)
- ONNX     format d'échange du modèle, servi par ONNX Runtime
- MLflow   suivi des entraînements et registre des versions, avec les alias champion / challenger
"""
import csv, os, shutil, subprocess
from pathlib import Path
import commun as C

NOM_MODELE = "pulmo-mobilenetv2"
EXPERIENCE = "pulmo-reentrainement"
LOTS = C.ICI / "lots"                       # un dossier par lot + un petit fichier .dvc (lui seul va dans Git)
STOCKAGE_DVC = C.ICI / "mlops" / "dvc_stockage"


# ---------- DVC ----------
def _dvc(*args):
    env = dict(os.environ, DVC_NO_ANALYTICS="1")
    return subprocess.run(["dvc", *args], cwd=C.ICI, env=env, check=True, capture_output=True, text=True).stdout


def versionner_lot(nom, radios):
    """Copie le lot (images + étiquettes) dans lots/<nom>/, puis `dvc add` et `dvc push`.
    Renvoie {"nom", "md5", "fichiers", "octets"} ou None si DVC n'est pas installé."""
    if not shutil.which("dvc"):
        return None
    if not (C.ICI / ".dvc").is_dir():
        _dvc("init", "--no-scm", "-q")
        _dvc("config", "core.analytics", "false")
        STOCKAGE_DVC.mkdir(parents=True, exist_ok=True)
        _dvc("remote", "add", "-d", "-f", "stockage", str(STOCKAGE_DVC))
    dossier = LOTS / nom
    if dossier.exists():
        shutil.rmtree(dossier)
    (dossier / "radios").mkdir(parents=True)
    with open(dossier / "etiquettes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "fichier", "etiquette_medecin", "score_modele", "version_modele", "decidee_le"])
        for r in radios:
            shutil.copyfile(C.IMAGES / r["fichier"], dossier / "radios" / r["fichier"])
            w.writerow([r["id"], r["fichier"], r["decision"], f"{r['score']:.6f}", r["version_modele"], r["decidee_le"]])
    _dvc("add", "-q", str(dossier.relative_to(C.ICI)))
    _dvc("push", "-q", str(dossier.relative_to(C.ICI)) + ".dvc")
    return lire_lot(nom)


def lire_lot(nom):
    f = LOTS / f"{nom}.dvc"
    if not f.exists():
        return None
    info = {"nom": nom}
    for ligne in f.read_text().splitlines():
        cle, _, val = ligne.strip().lstrip("- ").partition(":")
        if cle in ("md5", "size", "nfiles"):
            info[{"size": "octets", "nfiles": "fichiers"}.get(cle, cle)] = val.strip()
    return info


# ---------- ONNX ----------
def exporter_onnx(modele, sortie):
    """Écrit le modèle au format ONNX. Renvoie le chemin, ou None si la conversion n'est pas disponible."""
    try:
        import tf2onnx  # noqa: F401
    except ImportError:
        return None
    import numpy as np
    sortie = Path(sortie)
    modele(np.zeros((1, C.TAILLE, C.TAILLE, 3), "float32"), training=False)    # l'export exige un modèle déjà appelé
    modele.export(str(sortie), format="onnx", verbose=False)
    return sortie


# ---------- MLflow ----------
def mlflow_actif():
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def suivre_version(vid, statut, mesures, note, fichier_keras, fichier_onnx, parametres=None, historique=None, duree=None, lot_dvc=None):
    """Un entraînement = une exécution MLflow + une version dans le registre.
    Toute nouvelle version est d'abord « challenger » ; le garde-fou décide si elle devient « champion »."""
    if not mlflow_actif():
        return None
    import mlflow
    from mlflow import MlflowClient
    client = MlflowClient()
    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=f"pulmo-v{vid}") as run:
        mlflow.set_tags({"pulmo_version": vid, "statut": statut, "garde_fou": note})
        if parametres:
            mlflow.log_params({k: v for k, v in parametres.items() if v is not None})
        if lot_dvc:
            mlflow.set_tags({"lot_dvc": lot_dvc["nom"], "lot_dvc_md5": lot_dvc.get("md5", "")})
        mlflow.log_metrics({f"test_{k}": float(v) for k, v in mesures.items() if isinstance(v, (int, float))})
        if duree is not None:
            mlflow.log_metric("duree_s", float(duree))
        for cle, valeurs in (historique or {}).items():
            for i, x in enumerate(valeurs):
                mlflow.log_metric(cle, x, step=i + 1)
        mlflow.log_artifact(str(fichier_keras), "keras")
        if fichier_onnx:
            import onnx
            info = mlflow.onnx.log_model(onnx.load(str(fichier_onnx)), name="modele_onnx", registered_model_name=NOM_MODELE)
            mv = str(info.registered_model_version)
        else:
            mv = client.create_model_version(NOM_MODELE, f"{run.info.artifact_uri}/keras", run.info.run_id).version
    client.set_model_version_tag(NOM_MODELE, mv, "pulmo_version", str(vid))
    client.set_model_version_tag(NOM_MODELE, mv, "statut", statut)
    client.set_model_version_tag(NOM_MODELE, mv, "garde_fou", note)
    client.set_registered_model_alias(NOM_MODELE, "challenger", mv)
    if statut == "active":
        try:                                        # l'ancien champion est remplacé
            ancien = client.get_model_version_by_alias(NOM_MODELE, "champion").version
            if ancien != mv:
                client.set_model_version_tag(NOM_MODELE, ancien, "statut", "archivee")
        except Exception:
            pass
        client.set_registered_model_alias(NOM_MODELE, "champion", mv)
    return mv


def versions_suivies():
    """{version Pulmo: version MLflow} pour ce qui est déjà dans le registre."""
    from mlflow import MlflowClient
    try:
        return {int(v.tags["pulmo_version"]): v.version for v in MlflowClient().search_model_versions(f"name='{NOM_MODELE}'") if "pulmo_version" in v.tags}
    except Exception:
        return {}


def aligner_champion(vid_actif):
    """Après une restauration de la démonstration : l'alias champion doit désigner la version en service."""
    from mlflow import MlflowClient
    client, v = MlflowClient(), versions_suivies().get(int(vid_actif))
    if v:
        client.set_registered_model_alias(NOM_MODELE, "champion", v)
        try:                                        # pas de challenger tant qu'aucun réentraînement n'a eu lieu
            if client.get_model_version_by_alias(NOM_MODELE, "challenger").version == v:
                client.delete_registered_model_alias(NOM_MODELE, "challenger")
        except Exception:
            pass
