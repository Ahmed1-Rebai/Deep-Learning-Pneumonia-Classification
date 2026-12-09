#!/usr/bin/env bash
# Lance Pulmo en mode démonstration (réentraînement toutes les 200 radios étiquetées).
# Usage : bash plateforme/lancer.sh           puis ouvrir http://localhost:8000
cd "$(dirname "$0")"
PY=${PYTHON:-/home/ahmed/miniconda3/bin/python3}
[ -f donnees/pulmo.db ] || "$PY" preparer_demo.py
PULMO_SEUIL_REENTRAINEMENT=${PULMO_SEUIL_REENTRAINEMENT:-200} exec "$PY" app.py
