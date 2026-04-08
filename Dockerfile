FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock requirements.txt ./
RUN pip install uv
RUN uv pip install --system -r requirements.txt

COPY . .


EXPOSE 7860

CMD ["python", "-m", "server.app"]