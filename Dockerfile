FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --index-url https://pypi.org/simple -r /app/requirements.txt

COPY src /app/src
COPY models /app/models
COPY config /app/config
COPY init.sh train.sh test.sh run.sh /app/
RUN chmod +x /app/init.sh /app/train.sh /app/test.sh /app/run.sh && mkdir -p /app/data /app/output /app/models_runtime

CMD ["/app/run.sh"]
