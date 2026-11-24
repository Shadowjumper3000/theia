FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 theia
WORKDIR /app
COPY pyproject.toml README.md ./
COPY theia ./theia
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .
ENV THEIA_HOME=/data TORCH_HOME=/data/models/torch
USER theia
VOLUME /data
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/matches')" || exit 1
CMD ["theia", "web", "--host", "0.0.0.0", "--port", "8000"]
