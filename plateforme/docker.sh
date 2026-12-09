#!/usr/bin/env bash
# Pulmo sous Docker, avec MLflow, Prefect, DVC et ONNX Runtime.
#   bash plateforme/docker.sh             démarre les 4 services
#   bash plateforme/docker.sh --rejouer   remet l'état de départ de la démonstration (188 / 200)
#   bash plateforme/docker.sh --arreter   arrête tout
#   bash plateforme/docker.sh <commande docker compose>     ex. : logs -f entraineur
# Ensuite : http://localhost:8000 (Pulmo), http://localhost:5000 (MLflow), http://localhost:4200 (Prefect)
cd "$(dirname "$0")"
export PROJET="$(cd .. && pwd)" UTILISATEUR="$(id -u):$(id -g)"
export PULMO_FUSEAU="${PULMO_FUSEAU:-$(timedatectl show -p Timezone --value 2>/dev/null)}"
dc() { docker compose -f compose.yml -p pulmo "$@"; }
attendre() { until curl -s -m 2 http://127.0.0.1:8000/api/sante >/dev/null; do sleep 1; done; }
pret() { until dc logs entraineur 2>/dev/null | grep -q "Your flow 'reentrainement-pulmo' is being served"; do sleep 2; done; }
demarrer() {
  pkill -f "[a]pp.py" 2>/dev/null && sleep 2      # le serveur sans Docker occupe le même port
  mkdir -p mlops/mlflow mlops/prefect lots
  dc up -d && attendre && pret
  echo "Pulmo   : http://localhost:8000"; echo "MLflow  : http://localhost:5000"; echo "Prefect : http://localhost:4200"
}
case "$1" in
  --arreter) dc down ;;
  --rejouer)
    dc down
    dc run --rm --no-deps api python demo_instantane.py restaurer --outils || exit 1
    demarrer; dc exec api python demo_preparer.py ;;
  "") demarrer ;;
  *) dc "$@" ;;
esac
