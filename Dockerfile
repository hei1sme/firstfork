FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]" && useradd --no-create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "firstfork.server:app", "--host", "0.0.0.0", "--port", "8000"]
