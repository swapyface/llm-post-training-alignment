FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md /app/
COPY src /app/src
RUN python -m pip install . --no-deps && useradd --create-home --uid 10001 runner \
    && mkdir -p /work && chown runner:runner /work
USER runner
WORKDIR /work
ENTRYPOINT ["llm-align-run"]
CMD ["--output-dir", "/work/results", "--preset", "smoke"]
