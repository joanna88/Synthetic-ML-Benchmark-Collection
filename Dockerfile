FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp

WORKDIR /app

# Installed before the rest is copied, so data and documentation changes do not
# trigger a reinstall.
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY shared/ shared/
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e ".[dev,notebooks]"

COPY . .

# Unprivileged default user; compose.yaml can override it to match the host user.
USER 1000:1000

CMD ["pytest", "-p", "no:cacheprovider"]
