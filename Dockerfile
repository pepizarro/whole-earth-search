# Hugging Face Space (Docker SDK). Data (wes.db, emb*.npy) is not in the image:
# it is pulled from the public dataset repo named in $WES_DATASET at startup.
FROM python:3.12-slim

# CPU-only torch keeps the image ~1 GB instead of several GB of CUDA wheels.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy sentence-transformers fastapi uvicorn httpx "huggingface_hub>=0.34"

# Spaces run as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface HOST=0.0.0.0 PORT=7860
WORKDIR /home/user/app

# Bake the query model into the image so cold starts don't download it.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5', device='cpu')"

COPY --chown=user server.py ./
COPY --chown=user pipeline/embed.py pipeline/
COPY --chown=user static static
COPY --chown=user data/catalog.json data/

EXPOSE 7860
CMD hf download "$WES_DATASET" --repo-type dataset --local-dir data && python server.py
