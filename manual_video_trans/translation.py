import hashlib
import json
import re
import secrets
import time
from threading import Lock
from typing import Callable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .storage import LocalStore


_BAIDU_RATE_LIMIT_LOCK = Lock()
_BAIDU_LAST_REQUEST = 0.0
_MAX_BAIDU_BATCH_CHARS = 5000


class TranslationError(RuntimeError):
    pass


def _baidu_translate(text: str, credentials: dict[str, str]) -> str:
    app_id = credentials.get("baidu_app_id", "").strip()
    secret = credentials.get("baidu_secret", "").strip()
    if not app_id or not secret:
        raise TranslationError("请先在设置中填写百度翻译 App ID 和密钥。")

    salt = secrets.token_hex(8)
    signature = hashlib.md5(
        f"{app_id}{text}{salt}{secret}".encode("utf-8")
    ).hexdigest()
    payload = urlencode(
        {
            "q": text,
            "from": "en",
            "to": "zh",
            "appid": app_id,
            "salt": salt,
            "sign": signature,
        }
    ).encode("utf-8")
    request = Request(
        "https://fanyi-api.baidu.com/api/trans/vip/translate",
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise TranslationError(f"百度翻译请求失败：{exc}") from exc
    if "error_code" in data:
        if str(data["error_code"]) == "54003":
            raise TranslationError(
                "百度翻译返回 54003（Invalid Access Limit）。"
                "软件会将请求间隔控制在至少 1.05 秒；如果仍出现此错误，"
                "通常还受账号权限、服务额度或平台限流策略影响。"
            )
        raise TranslationError(
            f"百度翻译返回错误 {data['error_code']}：{data.get('error_msg', '')}"
        )
    results = data.get("trans_result") or []
    if not results:
        raise TranslationError("百度翻译没有返回译文。")
    return "\n".join(item.get("dst", "") for item in results).strip()


def _aliyun_translate(text: str, credentials: dict[str, str]) -> str:
    access_key = credentials.get("aliyun_access_key_id", "").strip()
    secret = credentials.get("aliyun_access_key_secret", "").strip()
    if not access_key or not secret:
        raise TranslationError("请先在设置中填写阿里云 AccessKey ID 和 Secret。")

    try:
        from aliyunsdkalimt.request.v20181012 import TranslateGeneralRequest
        from aliyunsdkcore.client import AcsClient

        client = AcsClient(access_key, secret, "cn-hangzhou")
        request = TranslateGeneralRequest.TranslateGeneralRequest()
        request.set_FormatType("text")
        request.set_SourceLanguage("en")
        request.set_TargetLanguage("zh")
        request.set_SourceText(text)
        request.set_Scene("general")
        response = client.do_action_with_exception(request)
        data = json.loads(response.decode("utf-8"))
    except ImportError as exc:
        raise TranslationError(
            "阿里云 SDK 未安装。请按 README 安装项目依赖后重试。"
        ) from exc
    except Exception as exc:
        raise TranslationError(f"阿里云翻译请求失败：{exc}") from exc

    translated = (data.get("Data") or {}).get("Translated", "").strip()
    if not translated:
        raise TranslationError("阿里云翻译没有返回译文。")
    return translated


def _baidu_translate_rate_limited(
    text: str,
    credentials: dict[str, str],
    on_wait: Callable[[float], None] | None = None,
    interval: float = 1.05,
) -> str:
    global _BAIDU_LAST_REQUEST
    interval = max(1.0, float(interval))
    with _BAIDU_RATE_LIMIT_LOCK:
        while True:
            wait = interval - (time.monotonic() - _BAIDU_LAST_REQUEST)
            if wait <= 0:
                break
            if on_wait is not None:
                on_wait(wait)
            time.sleep(min(wait, 0.2))
        _BAIDU_LAST_REQUEST = time.monotonic()
        return _baidu_translate(text, credentials)


def _protect_terms(text: str, terms: list[tuple[str, str]]) -> tuple[str, dict[str, str]]:
    protected = text
    tokens: dict[str, str] = {}
    ordered = sorted(terms, key=lambda item: len(item[0]), reverse=True)
    for index, (source, target) in enumerate(ordered):
        source = source.strip()
        if not source or not target.strip():
            continue
        token = f"ZXQTERM{index:04d}ZXQ"
        pattern = re.escape(source)
        if re.fullmatch(r"[A-Za-z0-9 ]+", source):
            pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
        protected, count = re.subn(pattern, token, protected, flags=re.IGNORECASE)
        if count:
            tokens[token] = target
    return protected, tokens


def translate_text(
    text: str,
    provider: str,
    credentials: dict[str, str],
    store: LocalStore,
    on_rate_limit_wait: Callable[[float], None] | None = None,
    baidu_interval: float = 1.05,
) -> str:
    return translate_text_batch(
        [text],
        provider,
        credentials,
        store,
        baidu_interval=baidu_interval,
        on_rate_limit_wait=on_rate_limit_wait,
    )[0]


def translate_text_batch(
    texts: list[str],
    provider: str,
    credentials: dict[str, str],
    store: LocalStore,
    baidu_interval: float = 1.05,
    on_progress: Callable[[int, int, str], None] | None = None,
    on_rate_limit_wait: Callable[[float], None] | None = None,
) -> list[str]:
    provider_key = provider.lower()
    results = [""] * len(texts)
    pending_by_source: dict[str, list[int]] = {}

    for index, raw_text in enumerate(texts):
        source = raw_text.strip()
        if not source:
            continue
        exact = store.lookup_term(source)
        if exact:
            results[index] = exact
            continue
        cached = store.cached_translation(provider_key, source)
        if cached:
            results[index] = cached
            continue
        pending_by_source.setdefault(source, []).append(index)

    pending = list(pending_by_source.items())
    if not pending:
        if on_progress is not None:
            on_progress(1, 1, "术语表或缓存已提供全部译文。")
        return results

    terms = store.all_terms()
    if provider_key == "baidu":
        chunks: list[list[tuple[str, list[int]]]] = []
        chunk: list[tuple[str, list[int]]] = []
        chunk_chars = 0
        for item in pending:
            source = item[0]
            item_chars = len(source) + 20
            if chunk and chunk_chars + item_chars > _MAX_BAIDU_BATCH_CHARS:
                chunks.append(chunk)
                chunk = []
                chunk_chars = 0
            chunk.append(item)
            chunk_chars += item_chars
        if chunk:
            chunks.append(chunk)

        total_chunks = len(chunks)
        for chunk_index, batch in enumerate(chunks, 1):
            if on_progress is not None:
                on_progress(
                    chunk_index - 1,
                    total_chunks,
                    f"正在合并翻译 {sum(len(indices) for _, indices in batch)} 条文字"
                    f"（第 {chunk_index}/{total_chunks} 批）…",
                )

            nonce = secrets.token_hex(4).upper()
            while any(nonce in source for source, _indices in batch):
                nonce = secrets.token_hex(4).upper()
            markers = [f"ZXQ{nonce}{index:06d}Q" for index in range(len(batch))]
            marker_pattern = re.compile(
                "|".join(re.escape(marker) for marker in markers),
                re.IGNORECASE,
            )
            combined = "\n".join(
                f"{marker}\n{source}"
                for marker, (source, _indices) in zip(markers, batch)
            )
            protected, replacements = _protect_terms(
                combined,
                terms + [(marker, marker) for marker in markers],
            )
            translated = _baidu_translate_rate_limited(
                protected,
                credentials,
                on_rate_limit_wait,
                baidu_interval,
            )
            for token, target in replacements.items():
                translated = translated.replace(token, target)

            matches = list(marker_pattern.finditer(translated))
            if len(matches) != len(batch):
                raise TranslationError(
                    "百度批量翻译结果的分隔标记不完整，请缩小本次识别批次后重试。"
                )
            for index, match in enumerate(matches):
                expected = markers[index]
                if match.group(0).upper() != expected:
                    raise TranslationError(
                        "百度翻译调整了批量文本顺序，无法安全对应译文。"
                    )
                end = matches[index + 1].start() if index + 1 < len(matches) else len(translated)
                target = translated[match.end():end].strip()
                source, result_indices = batch[index]
                for result_index in result_indices:
                    results[result_index] = target
                store.cache_translation(provider_key, source, target)

            if on_progress is not None:
                on_progress(
                    chunk_index,
                    total_chunks,
                    f"批量翻译完成 {chunk_index}/{total_chunks} 批。",
                )
    elif provider_key == "aliyun":
        total = len(pending)
        for index, (source, result_indices) in enumerate(pending, 1):
            if on_progress is not None:
                on_progress(index - 1, total, f"正在翻译文字 {index}/{total}…")
            protected, replacements = _protect_terms(source, terms)
            translated = _aliyun_translate(protected, credentials)
            for token, target in replacements.items():
                translated = translated.replace(token, target)
            for result_index in result_indices:
                results[result_index] = translated
            store.cache_translation(provider_key, source, translated)
            if on_progress is not None:
                on_progress(index, total, f"已翻译 {index}/{total} 条文字。")
    else:
        raise TranslationError(f"不支持的翻译服务：{provider}")

    return results


def test_translation_connection(
    provider: str,
    credentials: dict[str, str],
    baidu_interval: float = 1.05,
) -> str:
    if provider == "baidu":
        return _baidu_translate_rate_limited(
            "test",
            credentials,
            interval=baidu_interval,
        )
    if provider == "aliyun":
        return _aliyun_translate("test", credentials)
    raise TranslationError("手动输入中文不需要连接在线翻译服务。")
