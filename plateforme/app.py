"""Pulmo : le serveur. Reçoit les radios, donne un score, enregistre la décision du médecin
et lance le réentraînement quand assez de radios sont étiquetées.

Usage : PULMO_SEUIL_REENTRAINEMENT=200 python plateforme/app.py     puis ouvrir http://localhost:8000
"""
import json, os, subprocess, sys, time, urllib.request, uuid
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import commun as C
import ia

C.preparer_base()
for d in (C.IMAGES, C.CARTES):
    d.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="Pulmo")
_entrainement = {"processus": None}


def _ligne(r):
    d = dict(r)
    d["accord"] = None if d["decision"] is None else d["decision"] == d["avis_modele"]
    return d


def _en_attente_d_entrainement(c):
    return c.execute("SELECT COUNT(*) FROM radios WHERE decision IS NOT NULL AND version_entrainee IS NULL").fetchone()[0]


PREFECT = os.environ.get("PREFECT_API_URL", "").rstrip("/")     # si présent : c'est Prefect qui exécute le réentraînement
DEPLOIEMENT = "reentrainement-pulmo/gpu"
DELAI_MAX = 900                                                  # une demande restée sans suite plus de 15 min est oubliée


def _prefect(chemin, corps=None):
    r = urllib.request.Request(f"{PREFECT}{chemin}", data=None if corps is None else json.dumps(corps).encode(),
                               headers={"Content-Type": "application/json"}, method="GET" if corps is None else "POST")
    return json.load(urllib.request.urlopen(r, timeout=10))


def _en_cours(c):
    if PREFECT:
        t = C.lire_etat(c, "entrainement_demande", "")
        return bool(t) and time.time() - float(t) < DELAI_MAX
    p = _entrainement["processus"]
    return p is not None and p.poll() is None


def _lancer_si_besoin(c):
    if _en_cours(c) or _en_attente_d_entrainement(c) < C.SEUIL_REENTRAINEMENT:
        return
    if PREFECT:
        # Le serveur ne fait que demander une exécution : c'est l'agent Prefect (conteneur « entraineur ») qui entraîne.
        try:
            d = _prefect(f"/deployments/name/{DEPLOIEMENT}")
            _prefect(f"/deployments/{d['id']}/create_flow_run", {"state": {"type": "SCHEDULED"}})
            C.ecrire_etat(c, "entrainement_demande", time.time()); C.ecrire_etat(c, "etape", "Demande envoyée à Prefect")
        except Exception as e:
            print("Prefect injoignable :", e, flush=True)
        return
    journal = open(C.DONNEES / "reentrainement.log", "a")
    _entrainement["processus"] = subprocess.Popen([sys.executable, str(C.ICI / "reentrainement.py")],
                                                  stdout=journal, stderr=subprocess.STDOUT, cwd=C.ICI)


@app.post("/api/radios")
async def recevoir(request: Request, nom: str = "radio.jpeg", source: str = "machine"):
    """La machine envoie une radio (octets bruts du fichier). Le modèle répond par un score."""
    octets = await request.body()
    if not octets:
        raise HTTPException(400, "Fichier vide")
    ext = Path(nom).suffix.lower() if Path(nom).suffix.lower() in {".jpeg", ".jpg", ".png"} else ".jpeg"
    fichier = f"{uuid.uuid4().hex}{ext}"
    (C.IMAGES / fichier).write_bytes(octets)
    with C.connexion() as c:
        v = C.version_active(c)
        try:
            s = ia.score(C.IMAGES / fichier, v)
        except Exception:
            (C.IMAGES / fichier).unlink(missing_ok=True)
            raise HTTPException(400, "Image illisible")
        avis = C.CLASSES[int(s >= C.SEUIL_DECISION)]
        cur = c.execute("INSERT INTO radios(fichier,source,recue_le,score,seuil,avis_modele,version_modele) VALUES(?,?,?,?,?,?,?)",
                        (fichier, source, C.maintenant(), s, C.SEUIL_DECISION, avis, v["id"]))
        return {"id": cur.lastrowid, "score": s, "avis_modele": avis, "version_modele": v["id"]}


@app.get("/api/radios")
def lister(etat: str = "attente", limite: int = 60, douteux: int = 0):
    """attente : les plus douteuses d'abord (score le plus proche du seuil). lues : les plus récentes d'abord."""
    with C.connexion() as c:
        if etat == "attente":
            q = "SELECT * FROM radios WHERE decision IS NULL ORDER BY ABS(score - seuil) ASC LIMIT ?"
        else:
            q = "SELECT * FROM radios WHERE decision IS NOT NULL ORDER BY decidee_le DESC, id DESC LIMIT ?"
        if douteux:
            q = q.replace(" ORDER BY", f" AND score BETWEEN {C.DOUTE_BAS} AND {C.DOUTE_HAUT} ORDER BY")
        return [_ligne(r) for r in c.execute(q, (limite,))]


@app.get("/api/points")
def points(limite: int = 600):
    """Les dernières radios, dans l'ordre d'arrivée : de quoi tracer les courbes du tableau de bord."""
    with C.connexion() as c:
        l = c.execute("SELECT id, score, avis_modele, decision, version_modele, recue_le FROM radios ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
    return [dict(r) for r in reversed(l)]


@app.get("/api/radios/{rid}")
def une(rid: int):
    with C.connexion() as c:
        r = c.execute("SELECT * FROM radios WHERE id=?", (rid,)).fetchone()
    if not r:
        raise HTTPException(404, "Radio inconnue")
    return _ligne(r)


@app.get("/api/radios/{rid}/image")
def image(rid: int):
    return FileResponse(C.IMAGES / une(rid)["fichier"])


@app.get("/api/radios/{rid}/gradcam")
def carte(rid: int):
    r = une(rid)
    sortie = C.CARTES / f"carte_{rid}_v{r['version_modele']}.jpg"
    if not sortie.exists():
        with C.connexion() as c:
            v = c.execute("SELECT * FROM versions WHERE id=?", (r["version_modele"],)).fetchone()
        ia.gradcam(C.IMAGES / r["fichier"], v, sortie)
    return FileResponse(sortie)


@app.post("/api/radios/{rid}/decision")
async def decider(rid: int, request: Request):
    """Le médecin tranche. Sa décision devient l'étiquette de la radio."""
    corps = await request.json()
    if corps.get("decision") not in C.CLASSES:
        raise HTTPException(400, "decision doit valoir NORMAL ou PNEUMONIA")
    with C.connexion() as c:
        n = c.execute("UPDATE radios SET decision=?, decidee_le=?, a_l_aveugle=? WHERE id=? AND version_entrainee IS NULL",
                      (corps["decision"], C.maintenant(), int(bool(corps.get("a_l_aveugle"))), rid)).rowcount
        if not n:
            raise HTTPException(409, "Radio inconnue ou déjà utilisée pour un entraînement")
        _lancer_si_besoin(c)
    return une(rid)


@app.get("/api/sante")
def sante():
    """Tout ce que montre l'écran « Santé du modèle »."""
    with C.connexion() as c:
        v = C.version_active(c)
        f = lambda q, *a: c.execute(q, a).fetchone()[0]
        lues = f("SELECT COUNT(*) FROM radios WHERE decision IS NOT NULL")
        desaccords = f("SELECT COUNT(*) FROM radios WHERE decision IS NOT NULL AND decision<>avis_modele")
        recents = c.execute("SELECT decision<>avis_modele AS d FROM radios WHERE decision IS NOT NULL ORDER BY decidee_le DESC, id DESC LIMIT 100").fetchall()
        histo = [0] * 10
        for (s,) in c.execute("SELECT score FROM radios ORDER BY id DESC LIMIT 500"):
            histo[min(int(s * 10), 9)] += 1
        par_version = [dict(r) for r in c.execute(
            "SELECT version_modele AS version, COUNT(*) AS lues, SUM(decision<>avis_modele) AS desaccords FROM radios "
            "WHERE decision IS NOT NULL GROUP BY version_modele ORDER BY version_modele")]
        return {
            "version_active": dict(v),
            "moteur": ia.moteur(v),
            "outils": {"prefect": bool(PREFECT), "mlflow": bool(os.environ.get("MLFLOW_TRACKING_URI")),
                       "onnx": ia.moteur(v) == "ONNX Runtime", "dvc": (C.ICI / ".dvc").is_dir()},
            "versions": [dict(r) for r in c.execute("SELECT * FROM versions ORDER BY id DESC")],
            "seuil_decision": C.SEUIL_DECISION,
            "seuil_reentrainement": C.SEUIL_REENTRAINEMENT,
            "pretes_pour_entrainement": _en_attente_d_entrainement(c),
            "entrainement_en_cours": _en_cours(c),
            "etape_entrainement": C.lire_etat(c, "etape", ""),
            "en_attente": f("SELECT COUNT(*) FROM radios WHERE decision IS NULL"),
            "lues": lues, "desaccords": desaccords,
            "desaccords_100_dernieres": sum(r["d"] for r in recents), "taille_fenetre": len(recents),
            "histogramme_scores": histo, "par_version": par_version,
            "zone_doute": [C.DOUTE_BAS, C.DOUTE_HAUT],
            "douteux_en_attente": f("SELECT COUNT(*) FROM radios WHERE decision IS NULL AND score BETWEEN ? AND ?", C.DOUTE_BAS, C.DOUTE_HAUT),
            "douteux": f("SELECT COUNT(*) FROM radios WHERE score BETWEEN ? AND ?", C.DOUTE_BAS, C.DOUTE_HAUT),
            "total": f("SELECT COUNT(*) FROM radios"),
            "matrice": {f"{r['avis_modele']}_{r['decision']}": r["n"] for r in c.execute(
                "SELECT avis_modele, decision, COUNT(*) AS n FROM radios WHERE decision IS NOT NULL GROUP BY 1, 2")},
        }


DEMO = os.environ.get("PULMO_DEMO", "0") == "1"
_arrivage = {"processus": None}


@app.get("/api/demo")
def demo_etat():
    p = _arrivage["processus"]
    return {"actif": DEMO, "en_cours": p is not None and p.poll() is None}


@app.post("/api/demo/arrivage")
def demo_arrivage(n: int = 15, medecin: float = 0.8):
    """Mode démonstration : la machine simulée envoie n radios. Le médecin simulé en lit une partie."""
    if not DEMO:
        raise HTTPException(403, "Mode démonstration désactivé")
    p = _arrivage["processus"]
    if p is not None and p.poll() is None:
        raise HTTPException(409, "Un arrivage est déjà en cours")
    journal = open(C.DONNEES / "simulateur.log", "a")
    _arrivage["processus"] = subprocess.Popen(
        [sys.executable, str(C.ICI / "simulateur.py"), "--n", str(min(max(n, 1), 60)), "--medecin", str(medecin), "--delai", "0.35"],
        stdout=journal, stderr=subprocess.STDOUT, cwd=C.ICI)
    return {"ok": True}


app.mount("/", StaticFiles(directory=C.ICI / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("PULMO_HOTE", "127.0.0.1"), port=8000, log_level="warning")
