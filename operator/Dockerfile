FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /operator
COPY operator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY operator/llm_operator ./llm_operator
RUN useradd --create-home --uid 10001 operator
USER 10001
ENV PYTHONPATH=/operator
CMD ["kopf", "run", "--standalone", "--all-namespaces", "--liveness=http://0.0.0.0:8080/healthz", "llm_operator/handlers.py"]
