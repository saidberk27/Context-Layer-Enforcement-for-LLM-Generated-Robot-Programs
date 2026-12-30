"""Cline API istemcisi (OpenAI uyumlu Chat Completions). Sadece standart kutuphane kullanir.

Ayarlar proje kokundeki .env dosyasindan (yoksa ortam degiskenlerinden) okunur:
    CLINE_API_KEY   zorunlu (app.cline.bot -> Settings -> API Keys)
    CLINE_BASE_URL  varsayilan https://api.cline.bot/api/v1
    CLINE_MODEL     provider/model bicimi (ornek: qwen/qwen4-35b-a3b). Virgulle ayrilmis ADAY listesi
                    olabilir -> "model bulunamadi" hatasinda siradaki denenir, calisan aday hatirlanir.
                    Hicbiri olmazsa /models listesinden benzer kimlikler hata mesajinda gosterilir.

Istek:  POST {CLINE_BASE_URL}/chat/completions
        Authorization: Bearer <anahtar>,  X-Response-Format: openai  (OpenAI bicimli yanit icin)
        {"model", "messages", "stream": false, "temperature"}
Yanit:  choices[0].message.content   (dusunen modellerin akil yurutmesi ayri alanda gelir, icerige karismaz)
"""
import json
import os
import re
import urllib.error
import urllib.request

ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
DEFAULT_BASE_URL = "https://api.cline.bot/api/v1"
DEFAULT_MODEL = "z-ai/glm-5.3-flash"   # qwen4-35b-a3b: ZDR acik hesapta saglayici yok
TIMEOUT = 120.0    # sn; dusunen modeller yavas olabilir

_ok_model = None   # basariyla calisan son model kimligi


class LLMError(Exception):
    def __init__(self, msg, model_problem=False):
        super().__init__(msg)
        self.model_problem = model_problem     # model kimligi yanlis / bulunamadi


def load_env(path=ENV_PATH):
    """KEY=VALUE satirlarini os.environ'a yukler (zaten tanimli olanlari ezmez)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k:
                os.environ.setdefault(k, v)


load_env()


def config():
    return {
        "api_key": os.environ.get("CLINE_API_KEY", "").strip(),
        "base_url": (os.environ.get("CLINE_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/"),
        "model": os.environ.get("CLINE_MODEL", "").strip() or DEFAULT_MODEL,
    }


def candidates():
    """Denenecek model kimlikleri (calisan son model basa alinir)."""
    cands = [m.strip() for m in config()["model"].split(",") if m.strip()]
    if _ok_model in cands:
        cands.remove(_ok_model)
        cands.insert(0, _ok_model)
    return cands


def available():
    """API anahtari tanimli mi?"""
    return bool(config()["api_key"])


def model_name():
    return candidates()[0]


def _headers(cfg):
    return {
        "Authorization": "Bearer " + cfg["api_key"],
        "Content-Type": "application/json",
        "X-Response-Format": "openai",
        "X-Title": "ProcTHOR Robot",
        "User-Agent": "procthor-robot/1.0",
    }


def _json(raw):
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise LLMError("Yanit JSON degil: " + raw[:120])
    if isinstance(data, dict) and "choices" not in data and isinstance(data.get("data"), (dict, list)):
        data = data["data"]       # eski bicim: {"success": true, "data": ...}
    return data


def _request(cfg, model, messages, temperature, timeout):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }).encode("utf-8")
    req = urllib.request.Request(cfg["base_url"] + "/chat/completions", data=body, method="POST",
                                 headers=_headers(cfg))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace").strip().replace("\n", " ")[:300]
        low = detail.lower()
        bad_model = e.code in (400, 404, 422) and "model" in low and any(
            w in low for w in ("not found", "not exist", "invalid", "unknown", "unsupported", "no such"))
        # hesapta Zero Data Retention acik ve bu modeli ZDR ile sunan saglayici yok (Cline HTTP 500 doner)
        bad_model = bad_model or "zdr" in low or "zero data retention" in low or "no provider for" in low
        raise LLMError(f"HTTP {e.code} ({model}): {detail or e.reason}", model_problem=bad_model)
    except urllib.error.URLError as e:
        raise LLMError(f"Baglanti hatasi: {e.reason}")
    except OSError as e:          # zaman asimi vb.
        raise LLMError(f"Baglanti hatasi: {e}")

    data = _json(raw)
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        msg = str(err.get("message", err) if isinstance(err, dict) else err)
        low = msg.lower()
        raise LLMError(f"API hatasi ({model}): {msg[:200]}",
                       model_problem="model" in low and ("not found" in low or "invalid" in low))
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("Beklenmeyen yanit: " + raw[:120])
    if isinstance(content, list):  # parca parca icerik
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S)   # bazi modeller icerige gomer
    return content


def list_models(needle):
    """GET /models -> needle iceren model kimlikleri (en iyi caba; hata olursa [])."""
    cfg = config()
    try:
        req = urllib.request.Request(cfg["base_url"] + "/models", headers=_headers(cfg))
        with urllib.request.urlopen(req, timeout=20) as r:
            data = _json(r.read().decode("utf-8", "replace"))
    except Exception:
        return []
    if isinstance(data, dict):
        data = data.get("models") or data.get("data") or []
    ids = [(m.get("id") if isinstance(m, dict) else m) for m in data if m]
    return [i for i in ids if isinstance(i, str) and needle in i.lower()]


def chat(messages, temperature=0.2, timeout=TIMEOUT):
    """messages: [{"role": "system"|"user"|"assistant", "content": str}] -> yanit metni.

    Hata durumunda LLMError firlatir (anahtar yok, HTTP hatasi, baglanti/zaman asimi, bozuk yanit).
    Model kimligi reddedilirse aday listesindeki siradaki denenir.
    """
    global _ok_model
    cfg = config()
    if not cfg["api_key"]:
        raise LLMError("CLINE_API_KEY tanimli degil (.env)")
    last = None
    for model in candidates():
        try:
            out = _request(cfg, model, messages, temperature, timeout)
        except LLMError as e:
            if not e.model_problem:
                raise
            print("Model reddedildi:", e)
            last = e
            continue
        _ok_model = model
        return out
    needle = re.split(r"[-_.\d]", candidates()[0].split("/")[-1])[0].lower()   # qwen4-35b -> qwen
    found = list_models(needle)
    hint = (f"  | Cline'daki '{needle}' modelleri: " + ", ".join(found[:8])
            + "  -> .env'deki CLINE_MODEL'e yaz") if found else ""
    raise LLMError(f"{last}{hint}")
