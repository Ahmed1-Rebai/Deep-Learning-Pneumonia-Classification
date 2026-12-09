"""Le réentraînement, découpé en étapes. Le même code sert deux fois :

- `python reentrainement.py` : les étapes s'enchaînent dans un simple programme (mode sans Docker) ;
- `flux.py` : chaque étape devient une tâche Prefect, visible dans l'interface de Prefect.

Étapes :
1. preparer_lot   les nouvelles radios (étiquette = décision du médecin) + 3 anciennes pour 1 nouvelle
2. figer_lot      le lot est versionné avec DVC (si DVC est installé)
3. entrainer      le modèle en service est affiné à petit pas (10⁻⁵), comme la phase 2 du notebook
4. evaluer        mesure sur le test figé (624 images, jamais vues à l'entraînement)
5. garde_fou      mise en service seulement si l'AUC ne baisse pas et si la sensibilité reste ≥ 95 %
6. publier        fichier .keras + .onnx, base de la plateforme, suivi et registre MLflow
"""
import random, time
import commun as C
import mlops

ANCIENNES_PAR_NOUVELLE = 3
EPOQUES, LOT, PAS = 4, 32, 1e-5
SENSIBILITE_MIN = 0.95          # on refuse une version qui manquerait plus de 5 % des pneumonies
TOLERANCE_AUC = 0.002           # une baisse plus petite que ça est du bruit


def etape(texte):
    with C.connexion() as c:
        C.ecrire_etat(c, "etape", texte)
    print(C.maintenant(), texte, flush=True)


def preparer_lot():
    with C.connexion() as c:
        active = dict(C.version_active(c))
        nouvelles = [dict(r) for r in c.execute(
            "SELECT id, fichier, decision, score, version_modele, decidee_le FROM radios "
            "WHERE decision IS NOT NULL AND version_entrainee IS NULL ORDER BY id")]
        prochaine = c.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM versions").fetchone()[0]
    if len(nouvelles) < 20:
        raise SystemExit("Pas assez de nouvelles radios étiquetées.")
    etape(f"Préparation des données ({len(nouvelles)} nouvelles radios)")
    rng = random.Random(active["id"])
    # Le flux de démonstration vient du dossier train : on l'écarte des « anciennes » pour ne rien compter deux fois.
    flux = {p.name for p in C.FLUX.rglob("*") if p.is_file() or p.is_symlink()}
    anciennes = [(p, y) for p, y in C.lister(C.TRAIN) if p.rsplit("/", 1)[-1] not in flux]
    anciennes = rng.sample(anciennes, min(len(anciennes), ANCIENNES_PAR_NOUVELLE * len(nouvelles)))
    return {"active": active, "nouvelles": nouvelles, "anciennes": anciennes, "prochaine": prochaine, "t0": time.time()}


def figer_lot(lot):
    """Versionne le lot de nouvelles radios avec DVC. Renvoie son empreinte (ou None sans DVC)."""
    etape("Versionnement du lot (DVC)")
    lot["dvc"] = mlops.versionner_lot(f"lot_v{lot['prochaine']}", lot["nouvelles"])
    return lot


def entrainer(lot):
    C.activer_gpu(); C.paquets_en_plus()
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.model_selection import train_test_split
    active = lot["active"]
    jeu = [(str(C.IMAGES / r["fichier"]), C.CLASSES.index(r["decision"])) for r in lot["nouvelles"]] + lot["anciennes"]
    X = np.stack([C.charger_image(p) for p, _ in jeu]); y = np.array([l for _, l in jeu], "float32")
    Xa, Xv, ya, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    poids = {k: float(len(ya) / (2 * max((ya == k).sum(), 1))) for k in (0, 1)}
    etape("Entraînement de la nouvelle version")
    modele = keras.models.load_model(C.MODELES / active["fichier"])
    for couche in modele.layers:                       # comme la phase 2 : fin du réseau dégelée, BatchNorm figées
        couche.trainable = not isinstance(couche, keras.layers.BatchNormalization)
    for couche in modele.layers[:modele.layers.index(modele.get_layer("block_13_expand"))]:
        couche.trainable = False
    aug = keras.Sequential([keras.layers.RandomRotation(15 / 360, fill_mode="nearest"),
                            keras.layers.RandomZoom(0.15, fill_mode="nearest"),
                            keras.layers.RandomTranslation(0.1, 0.1, fill_mode="nearest")])
    ds = tf.data.Dataset.from_tensor_slices((Xa, ya)).shuffle(len(Xa), seed=42).batch(LOT).map(lambda a, b: (aug(a, training=True), b))
    modele.compile(keras.optimizers.Adam(PAS), "binary_crossentropy", metrics=["accuracy"])
    h = modele.fit(ds, validation_data=(Xv, yv), epochs=EPOQUES, class_weight=poids, verbose=2,
                   callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    lot["gpu"] = bool(tf.config.list_physical_devices("GPU"))
    return modele, {k: [float(x) for x in v] for k, v in h.history.items()}


def evaluer(modele):
    import numpy as np
    etape("Mesure sur le test figé")
    test = C.lister(C.TEST)
    p = modele.predict(np.stack([C.charger_image(f) for f, _ in test]), batch_size=LOT, verbose=0).ravel()
    return C.mesurer([l for _, l in test], p, C.SEUIL_DECISION)


def garde_fou(lot, m):
    """Le champion reste en place tant que le challenger ne fait pas au moins aussi bien."""
    active = lot["active"]
    accepte = m["auc"] >= active["auc"] - TOLERANCE_AUC and m["sensibilite"] >= SENSIBILITE_MIN
    vg = lambda x, n=4: f"{x:.{n}f}".replace(".", ",")
    note = f"AUC {vg(m['auc'])} contre {vg(active['auc'])} pour la version {active['id']}, sensibilité {vg(100 * m['sensibilite'], 1)} %. "
    if accepte:
        note += "Mise en service."
    elif m["sensibilite"] < SENSIBILITE_MIN:
        note += f"Rejetée : elle manquerait trop de pneumonies (minimum exigé : {SENSIBILITE_MIN:.0%}). La version en service reste."
    else:
        note += "Rejetée : son AUC baisse. La version en service reste."
    return accepte, note


def publier(lot, modele, historique, m, accepte, note):
    etape("Publication de la version")
    nouvelles, duree = lot["nouvelles"], time.time() - lot["t0"]
    with C.connexion() as c:
        cur = c.execute("INSERT INTO versions(fichier,creee_le,statut,nouvelles,anciennes,auc,sensibilite,specificite,exactitude,duree_s,note) "
                        "VALUES('',?,?,?,?,?,?,?,?,?,?)", (C.maintenant(), "rejetee", len(nouvelles), len(lot["anciennes"]),
                        m["auc"], m["sensibilite"], m["specificite"], m["exactitude"], duree, note))
        vid = cur.lastrowid
        fichier = f"v{vid}.keras"
        modele.save(C.MODELES / fichier)
        c.execute("UPDATE versions SET fichier=? WHERE id=?", (fichier, vid))
    # Avant la mise en service : le serveur doit trouver le fichier ONNX dès qu'il voit la nouvelle version.
    onnx = mlops.exporter_onnx(modele, C.MODELES / f"v{vid}.onnx")
    with C.connexion() as c:
        if accepte:
            c.execute("UPDATE versions SET statut='archivee' WHERE statut='active'")
            c.execute("UPDATE versions SET statut='active' WHERE id=?", (vid,))
        # Promue ou non, ces radios ont servi : le compteur repart de zéro.
        c.executemany("UPDATE radios SET version_entrainee=? WHERE id=?", [(vid, r["id"]) for r in nouvelles])
    mlops.suivre_version(vid, "active" if accepte else "rejetee", m, note, C.MODELES / fichier, onnx,
                         parametres={"epoques": EPOQUES, "taille_lot": LOT, "pas": PAS, "anciennes_par_nouvelle": ANCIENNES_PAR_NOUVELLE,
                                     "nouvelles": len(nouvelles), "anciennes": len(lot["anciennes"]), "version_de_depart": lot["active"]["id"],
                                     "seuil_decision": C.SEUIL_DECISION, "sensibilite_min": SENSIBILITE_MIN, "tolerance_auc": TOLERANCE_AUC,
                                     "gpu": lot.get("gpu")},
                         historique=historique, duree=duree, lot_dvc=lot.get("dvc"))
    print(C.maintenant(), f"Version {vid} :", note, flush=True)
    return vid


def executer(tache=lambda f: f):
    """Enchaîne les étapes. `tache` permet à Prefect d'envelopper chacune d'elles."""
    try:
        lot = tache(figer_lot)(tache(preparer_lot)())
        modele, historique = tache(entrainer)(lot)
        m = tache(evaluer)(modele)
        accepte, note = tache(garde_fou)(lot, m)
        return tache(publier)(lot, modele, historique, m, accepte, note)
    finally:
        with C.connexion() as c:
            C.ecrire_etat(c, "etape", ""); C.ecrire_etat(c, "entrainement_demande", "")
