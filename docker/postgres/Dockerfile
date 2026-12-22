# PostGIS 3.5 on PostgreSQL 17, plus the pgvector extension for embeddings/RAG.
# This base image is Debian bullseye, which PGDG has moved to its archive
# mirror, so the stock apt.postgresql.org source 404s. Point it at the archive.
FROM postgis/postgis:17-3.5

RUN grep -rl 'apt.postgresql.org' /etc/apt/sources.list /etc/apt/sources.list.d/ \
        | xargs sed -i 's#http://apt.postgresql.org/pub/repos/apt#http://apt-archive.postgresql.org/pub/repos/apt#' \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-17-pgvector \
    && rm -rf /var/lib/apt/lists/*
