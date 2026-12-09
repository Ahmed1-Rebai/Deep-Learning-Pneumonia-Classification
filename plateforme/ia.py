"""Le modèle en service : score de pneumonie (ONNX Runtime si disponible, sinon Keras) et carte Grad-CAM (Keras). Tourne sur le processeur
pour laisser la carte graphique libre pendant un réentraînement."""
import os, threading
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
import commun as C

COUCHE_GRADCAM = "block_13_expand_relu"   # cartes 14 x 14 : assez fines pour situer une zone
_verrou = threading.Lock()
_charge = {"id": None, "modele": None, "cam": None}


def _modele(version):
    """Garde en mémoire le modèle Keras de la version active (pour Grad-CAM) ; le recharge si elle a changé."""
    with _verrou:
        if _charge["id"] != version["id"]:
            m = keras.models.load_model(C.MODELES / version["fichier"])
            cam = keras.Model(m.input, [m.get_layer(COUCHE_GRADCAM).output, m.layers[-2].output])
            _charge.update(id=version["id"], modele=m, cam=cam)
        return _charge["modele"], _charge["cam"]


_onnx = {"id": None, "session": None}


def _session_onnx(version):
    """Session ONNX Runtime de la version active, si son fichier .onnx existe. Sinon None : on score avec Keras."""
    fichier = C.MODELES / f"v{version['id']}.onnx"
    with _verrou:
        if _onnx["id"] != version["id"] or (_onnx["session"] is None and fichier.exists()):
            session = None
            if fichier.exists():
                try:
                    import onnxruntime as ort
                    session = ort.InferenceSession(str(fichier), providers=["CPUExecutionProvider"])
                except ImportError:
                    pass
            _onnx.update(id=version["id"], session=session)
        return _onnx["session"]


def moteur(version):
    return "ONNX Runtime" if _session_onnx(version) is not None else "Keras"


def score(chemin, version):
    x = C.charger_image(chemin)[None]
    session = _session_onnx(version)
    if session is not None:
        return float(session.run(None, {session.get_inputs()[0].name: x})[0].ravel()[0])
    m, _ = _modele(version)
    return float(m(x, training=False).numpy().ravel()[0])


def gradcam(chemin, version, sortie):
    """Zones qui ont poussé le score vers « pneumonie », posées en couleur sur la radio."""
    import cv2
    m, cam = _modele(version)
    x = tf.convert_to_tensor(C.charger_image(chemin)[None])
    dense = m.layers[-1]
    with tf.GradientTape() as g:
        cartes, avant = cam(x, training=False)
        logit = tf.matmul(avant, dense.kernel) + dense.bias      # sortie avant la sigmoïde
    poids = tf.reduce_mean(g.gradient(logit, cartes), axis=(1, 2))
    carte = tf.nn.relu(tf.reduce_sum(cartes * poids[:, None, None, :], -1))[0].numpy()
    carte = carte / (carte.max() + 1e-8)
    image = cv2.imread(str(chemin)); h, w = image.shape[:2]
    carte = np.clip(cv2.resize(carte, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    couleur = cv2.applyColorMap(np.uint8(255 * carte), cv2.COLORMAP_INFERNO)
    a = (0.6 * carte)[..., None]
    cv2.imwrite(str(sortie), np.uint8(image * (1 - a) + couleur * a), [cv2.IMWRITE_JPEG_QUALITY, 88])
