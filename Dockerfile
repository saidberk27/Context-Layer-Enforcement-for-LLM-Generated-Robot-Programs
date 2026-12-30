# ProcTHOR / AI2-THOR simulatoru (walk_house.py) icin imaj.
# WSL2'deki ~/procthor-env kurulumunun birebir karsiligi: Ubuntu 22.04 + Python 3.10,
# ai2thor 5.0.0, procthor (sabit commit + constants.py yamasi), numpy<2.
# Unity binary'si (~1 GB) imaja gomulmez; ilk calistirmada ai2thor indirir ve
# `ai2thor-cache` volume'unda saklanir (bkz. docker-compose.yml).
FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PROCTHOR_COMMIT=53d5bd4c8c96a699e6a615dc390abb670cc9d353

# GL/Vulkan/X11 kutuphaneleri: Unity (ai2thor) ve pygame/SDL icin.
# xvfb + x11vnc: ekransiz (headless) mod icin; mesa-*: yazilim render (llvmpipe) ve WSLg D3D12 surucusu.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git ca-certificates curl \
        libgl1 libglx-mesa0 libegl1 libgl1-mesa-dri libglu1-mesa \
        libvulkan1 mesa-vulkan-drivers mesa-utils \
        libx11-6 libxext6 libxrandr2 libxcursor1 libxinerama1 libxi6 libxxf86vm1 libxss1 \
        libasound2 libpulse0 fontconfig fonts-dejavu-core \
        xvfb x11vnc x11-utils xauth \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Bagimliliklar (WSL'deki venv'in `pip freeze` ciktisi) - kod degisince bu katman yeniden kurulmaz.
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# procthor: editable kurulum + "no Linux build found" hatasini onleyen yama (branch="main" kaldirilir).
RUN git clone https://github.com/allenai/procthor.git /opt/procthor \
    && git -C /opt/procthor checkout "${PROCTHOR_COMMIT}" \
    && sed -i 's/dict(branch="main", scene="Procedural")/dict(scene="Procedural")/' /opt/procthor/procthor/constants.py \
    && grep -q 'PROCTHOR_INITIALIZATION = dict(scene="Procedural")' /opt/procthor/procthor/constants.py \
    && pip3 install --no-cache-dir --no-deps -e /opt/procthor

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
# Windows'ta CRLF'e donusmus olabilir -> sh bozulmasin
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SDL_VIDEODRIVER=x11

COPY . /app

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python3", "walk_house.py"]
