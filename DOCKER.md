# Simulatoru Docker ile calistirma

Imaj, WSL2'deki `~/procthor-env` kurulumunun karsiligidir: Ubuntu 22.04, Python 3.10, ai2thor 5.0.0,
procthor (sabit commit + `constants.py` yamasi), numpy<2. Kod imaja kopyalanir ama calisirken
`.:/app` olarak baglanir; yani `.py` dosyalarini duzenleyince yeniden build gerekmez, `.env` ve
`knowledge/runtime/traces` diskte kalir.

## Gereksinimler
- Docker Desktop (WSL2 backend) ve **Ubuntu-22.04 icin WSL integration acik**.
- Komutlari Windows PowerShell'den degil, **WSL (Ubuntu-22.04) icinden**, proje klasorunde calistir
  (`/tmp/.X11-unix` ve `/mnt/wslg` baglamalari WSL'deki yollardir).
- `.env` dosyasi (`.env.example`'dan) - AI modu icin `CLINE_API_KEY`.

## WSLg penceresi + GPU (`sim`)
```bash
cd "/mnt/c/Users/csaid/OneDrive/Belgeler/Hacettepe/Robot Learning/Bitirme Projesi"
docker compose build
docker compose run --rm sim
```
Arguman vermek icin komutu ac:
```bash
docker compose run --rm sim python3 walk_house.py --room Kitchen --kit --seed 7
docker compose run --rm sim python3 test_procthor.py
```
Ilk calistirmada ai2thor Unity build'ini (~1 GB) indirir; `ai2thor-cache` volume'unda kalir.

## Ekransiz / VNC (`sim-headless`)
WSLg ya da GPU yoksa (yazilim render, yavas):
```bash
docker compose --profile headless run --rm --service-ports sim-headless
```
Sonra bir VNC istemcisiyle `localhost:5900`'e baglan (sifresiz, yalnizca yerel arayuze acik).

## Notlar
- GPU secimi `docker-compose.yml` icindeki `MESA_D3D12_DEFAULT_ADAPTER_NAME` ile yapilir.
- `docker compose down -v` Unity cache'ini de siler (tekrar indirilir).
- Bu Docker kurulumu henuz calistirilip dogrulanmadi; ilk build/run'da cikan hatayi bana ilet.
- `knowledge/` araclari (`run_agents.py`, `validate.py`) `jsonschema`/`poml` ister; imajda yok,
  simulatorle ilgisi olmadigi icin eklenmedi.
