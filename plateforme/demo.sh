#!/usr/bin/env bash
# Prépare et lance la démonstration en direct de Pulmo.
#   bash plateforme/demo.sh              prépare (ou vérifie) l'état de départ et démarre le serveur
#   bash plateforme/demo.sh --rejouer    remet l'état de départ après une répétition, sans consommer de radios
# Ensuite : ouvrir http://localhost:8000 et suivre DEMO.md
cd "$(dirname "$0")"
PY=${PYTHON:-/home/ahmed/miniconda3/bin/python3}
arreter() { pkill -f "[a]pp.py" 2>/dev/null; sleep 2; }
demarrer() {
  echo "Démarrage du serveur (journal : plateforme/donnees/serveur.log)..."
  PULMO_DEMO=1 PULMO_SEUIL_REENTRAINEMENT=200 nohup "$PY" app.py > donnees/serveur.log 2>&1 &
  until curl -s -m 2 http://127.0.0.1:8000/api/sante >/dev/null; do sleep 1; done
}
if [ "$1" = "--rejouer" ]; then
  arreter; "$PY" demo_instantane.py restaurer || exit 1; demarrer
  "$PY" demo_preparer.py; exit
fi
[ -f donnees/pulmo.db ] || "$PY" preparer_demo.py || exit 1
if ! curl -s -m 2 http://127.0.0.1:8000/api/demo | grep -q '"actif":true'; then
  curl -s -m 2 http://127.0.0.1:8000/api/sante >/dev/null && arreter
  demarrer
fi
"$PY" demo_preparer.py && "$PY" demo_instantane.py sauver
