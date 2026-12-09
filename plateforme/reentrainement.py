"""Réentraînement en un seul programme (mode sans Docker) : lancé par le serveur quand assez
de radios sont étiquetées. Les étapes sont décrites dans pipeline.py."""
import pipeline

if __name__ == "__main__":
    pipeline.executer()
