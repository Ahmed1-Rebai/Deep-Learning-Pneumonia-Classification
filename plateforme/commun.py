"""Réglages, base de données et petites fonctions partagées par toute la plateforme."""
import ctypes, os, sqlite3, sys
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
DONNEES = ICI / "donnees"                 # tout ce que la plateforme écrit (base, images, modèles)
IMAGES = DONNEES / "radios"               # radios reçues de la machine
CARTES = DONNEES / "gradcam"              # cartes Grad-CAM calculées à la demande
MODELES = DONNEES / "modeles"             # une version = un fichier .keras
FLUX = DONNEES / "flux_machine"           # images jouées par le simulateur
BASE = DONNEES / "pulmo.db"

MODELE_DEPART = RACINE / "models" / "mobilenetv2_pneumonia.keras"   # modèle retenu dans le notebook
TRAIN = RACINE / "chest_xray" / "train"   # anciennes données (rejouées au réentraînement)
TEST = RACINE / "chest_xray" / "test"     # 624 images figées : le juge de chaque nouvelle version

TAILLE = 224
# Seuil de décision : choisi sur la validation (indice de Youden), jamais sur le test.
SEUIL_DECISION = float(os.environ.get("PULMO_SEUIL_DECISION", "0.81"))
# Nombre de radios étiquetées par le médecin qui déclenche un réentraînement.
# 2 000 en production ; 200 pour voir un cycle complet pendant une démonstration.
SEUIL_REENTRAINEMENT = int(os.environ.get("PULMO_SEUIL_REENTRAINEMENT", "2000"))
# Zone de doute : le modèle n'est sûr ni d'un côté ni de l'autre. Ces radios méritent le plus d'attention.
DOUTE_BAS = float(os.environ.get("PULMO_DOUTE_BAS", "0.20"))
DOUTE_HAUT = float(os.environ.get("PULMO_DOUTE_HAUT", "0.95"))
CLASSES = ("NORMAL", "PNEUMONIA")


def maintenant():
    fuseau = os.environ.get("PULMO_FUSEAU")         # sous Docker, l'horloge du conteneur est en UTC
    if fuseau:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(fuseau)).replace(tzinfo=None).isoformat(timespec="seconds")
    return datetime.now().isoformat(timespec="seconds")


def connexion():
    DONNEES.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(BASE, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    return c


SCHEMA = """
CREATE TABLE IF NOT EXISTS radios (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fichier TEXT NOT NULL,            -- nom du fichier dans donnees/radios
  source TEXT,                      -- machine qui a envoyé la radio
  recue_le TEXT NOT NULL,
  score REAL NOT NULL,              -- probabilité de pneumonie donnée par le modèle
  seuil REAL NOT NULL,
  avis_modele TEXT NOT NULL,        -- NORMAL ou PNEUMONIA (score comparé au seuil)
  version_modele INTEGER NOT NULL,
  decision TEXT,                    -- décision du médecin = l'étiquette
  decidee_le TEXT,
  a_l_aveugle INTEGER DEFAULT 0,    -- 1 si le médecin a décidé sans voir le score
  version_entrainee INTEGER         -- version réentraînée avec cette radio
);
CREATE TABLE IF NOT EXISTS versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fichier TEXT NOT NULL,
  creee_le TEXT NOT NULL,
  statut TEXT NOT NULL,             -- active, archivee ou rejetee
  nouvelles INTEGER DEFAULT 0,      -- radios étiquetées par le médecin utilisées
  anciennes INTEGER DEFAULT 0,      -- anciennes radios rejouées
  auc REAL, sensibilite REAL, specificite REAL, exactitude REAL,   -- sur le test figé
  duree_s REAL,
  note TEXT
);
CREATE TABLE IF NOT EXISTS etat (cle TEXT PRIMARY KEY, valeur TEXT);
"""


def preparer_base():
    with connexion() as c:
        c.executescript(SCHEMA)


def lire_etat(c, cle, defaut=None):
    r = c.execute("SELECT valeur FROM etat WHERE cle=?", (cle,)).fetchone()
    return r["valeur"] if r else defaut


def ecrire_etat(c, cle, valeur):
    c.execute("INSERT INTO etat(cle,valeur) VALUES(?,?) ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
              (cle, str(valeur)))


def version_active(c):
    return c.execute("SELECT * FROM versions WHERE statut='active' ORDER BY id DESC LIMIT 1").fetchone()


def activer_gpu():
    """Charge les bibliothèques CUDA locales (même réglage que le notebook). À appeler avant TensorFlow."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    env = "/home/ahmed/miniconda3/envs/fajr-pro"
    dossiers = [f"{env}/targets/x86_64-linux/lib", "/home/ahmed/miniconda3/pkgs/libcudnn-9.10.2.21-hf7e9902_0/lib", f"{env}/lib"]
    if not os.path.isdir(env):
        return
    os.environ["PATH"] = f"{env}/bin:" + os.environ.get("PATH", "")
    os.environ["XLA_FLAGS"] = f"--xla_gpu_cuda_data_dir={env}"
    for lib in ["libnvJitLink.so.12", "libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcufft.so.11",
                "libcurand.so.10", "libcusolver.so.11", "libcusparse.so.12", "libcudnn.so.9", "libcudnn_graph.so.9",
                "libcudnn_ops.so.9", "libcudnn_cnn.so.9", "libcudnn_adv.so.9", "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9", "libcudnn_engines_runtime_compiled.so.9"]:
        for d in dossiers:
            if os.path.exists(os.path.join(d, lib)):
                ctypes.CDLL(os.path.join(d, lib), mode=ctypes.RTLD_GLOBAL)
                break


def paquets_en_plus():
    """scikit-learn est installé dans un autre environnement de cette machine."""
    sp = "/mnt/data/project/tunisianStt/.venv/lib/python3.13/site-packages"
    if os.path.isdir(sp) and sp not in sys.path:
        sys.path.append(sp)


def charger_image(chemin):
    """Même préparation que le notebook : RGB, 224 x 224, pixels dans [0, 1]."""
    import numpy as np
    from PIL import Image
    im = Image.open(chemin).convert("RGB").resize((TAILLE, TAILLE), Image.NEAREST)
    return np.asarray(im, dtype="float32") / 255.0


def lister(dossier):
    """Liste (chemin, étiquette 0/1) d'un dossier rangé en NORMAL/ et PNEUMONIA/."""
    out = []
    for i, cl in enumerate(CLASSES):
        d = Path(dossier) / cl
        if d.is_dir():
            out += [(str(p), i) for p in sorted(d.iterdir()) if p.suffix.lower() in {".jpeg", ".jpg", ".png"}]
    return out


def mesurer(y, p, seuil):
    """AUC, sensibilité, spécificité et exactitude au seuil donné."""
    import numpy as np
    paquets_en_plus()
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); p = np.asarray(p); d = p >= seuil
    vp = int(((d == 1) & (y == 1)).sum()); vn = int(((d == 0) & (y == 0)).sum())
    fp = int(((d == 1) & (y == 0)).sum()); fn = int(((d == 0) & (y == 1)).sum())
    return dict(auc=float(roc_auc_score(y, p)), sensibilite=vp / max(vp + fn, 1), specificite=vn / max(vn + fp, 1),
                exactitude=(vp + vn) / len(y), fp=fp, fn=fn)
