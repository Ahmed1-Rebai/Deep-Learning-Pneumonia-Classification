# Image unique de Pulmo. Le code n'est pas copié : il est monté depuis le dépôt (voir compose.yml).
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 HOME=/tmp/pulmo \
    GIT_PYTHON_REFRESH=quiet MPLCONFIGDIR=/tmp/pulmo/mpl
RUN apt-get update && apt-get install -y --no-install-recommends curl git libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
# tf2onnx épingle un vieux protobuf : on l'installe sans ses dépendances, déjà présentes.
RUN pip install --no-deps tf2onnx
RUN mkdir -p /tmp/pulmo && chmod 1777 /tmp/pulmo
# TensorFlow ne trouve pas seul les bibliothèques CUDA installées par pip : on lui donne leurs dossiers.
ENV NV=/usr/local/lib/python3.12/site-packages/nvidia
ENV LD_LIBRARY_PATH=$NV/cublas/lib:$NV/cuda_cupti/lib:$NV/cuda_nvrtc/lib:$NV/cuda_runtime/lib:$NV/cudnn/lib:$NV/cufft/lib:$NV/curand/lib:$NV/cusolver/lib:$NV/cusparse/lib:$NV/nccl/lib:$NV/nvjitlink/lib
