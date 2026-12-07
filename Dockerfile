FROM python:3.12-slim
WORKDIR /app
RUN python -m pip install --no-cache-dir numpy==2.2.6
COPY experiments/ experiments/
CMD ["python", "experiments/demo_edits.py"]
