ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        gcc \
        g++ \
        openjdk-17-jdk-headless \
        ruby \
        nodejs \
        libc6-dev \
        coreutils \
    && rm -rf /var/lib/apt/lists/*

ENV LANG=C.UTF-8
ENV HOME=/tmp

WORKDIR /tmp

USER 65534:65534
