import hashlib
import json
import os
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

CACHE_DIR = "outputs"
CACHE_FILE = os.path.join(CACHE_DIR, "api_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)


def _load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def _cache_key(messages, temperature, max_tokens, model):
    raw = json.dumps({"msgs": messages, "t": temperature, "mt": max_tokens, "m": model},
                     sort_keys=True, ensure_ascii=False)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def call_llm(messages, temperature=0.0, max_tokens=1024, use_cache=True):
    """调用 DeepSeek，返回文本回复。use_cache=True 时复用已有结果。"""
    model = LLM_MODEL

    key = None
    if use_cache:
        key = _cache_key(messages, temperature, max_tokens, model)
        cache = _load_cache()
        if key in cache:
            return cache[key]
    else:
        cache = None

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )
    result = (response.choices[0].message.content or "").strip()

    if use_cache and cache is not None:
        cache[key] = result
        _save_cache(cache)

    return result


def clear_cache():
    if os.path.exists(CACHE_FILE):
        os.remove(CACHE_FILE)
