"""Server-side tool & Streamable HTTP MCP hub for flare-voice-gateway.

Provides:
- Built-in ``DeepThinkTool`` (``ask_deep_model``) for escalating complex queries
  to a reasoning-enabled LLM backend (e.g. GLM-5.3-Flash via Hyperflare) with
  an immediate spoken cue so the user hears zero dead air.
- Native MCP Streamable HTTP client (JSON-RPC 2.0 over HTTP POST supporting
  both ``application/json`` and ``text/event-stream`` responses + ``Mcp-Session-Id``
  lifecycle), tailored for Home Assistant's official ``mcp_server`` integration
  (``/api/mcp``) and any other Streamable HTTP MCP server.
- TOML configuration loader (Python 3.12 stdlib ``tomllib``) with ``${ENV_VAR}``
  secret expansion so tokens remain exclusively in root-owned env files.
"""
from __future__ import annotations

import asyncio
import fnmatch
import html
import json
import logging
import os
import re
import time
import tomllib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from flare_voice import __version__

logger = logging.getLogger("flare_voice.tools")

ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MAX_TOOL_RESULT_CHARS = 4000
MCP_PROTOCOL_VERSION = "2025-03-26"
BRAVE_WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
BRAVE_NEWS_SEARCH_URL = "https://api.search.brave.com/res/v1/news/search"
BRAVE_FRESHNESS_MAP = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}

DEFAULT_DEEP_MODEL_SYSTEM_PROMPT = (
    "You are the deep reasoning backend for a live voice assistant. "
    "Think through the request carefully, then provide a clear, accurate, direct answer "
    "that the voice assistant can summarize aloud naturally. "
    "Avoid markdown tables, code fences, or unnecessary preamble unless explicitly requested."
)


def expand_env_vars(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``${VAR}`` placeholders using environment variables."""
    src = os.environ if env is None else env
    if isinstance(value, str):
        return ENV_VAR_RE.sub(lambda m: src.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [expand_env_vars(v, src) for v in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v, src) for k, v in value.items()}
    return value


def _truncate_result(text: str, limit: int = MAX_TOOL_RESULT_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 24].rstrip() + "\n[output truncated]"


def _strip_think_tags(text: str) -> str:
    stripped = THINK_BLOCK_RE.sub("", text).strip()
    if "<think>" in stripped:
        stripped = stripped.split("<think>", 1)[0].strip()
    return stripped


def _compact_json_schema(schema: Any) -> Any:
    """Strip verbose JSON Schema metadata (title, $schema, examples) to save prompt tokens."""
    if isinstance(schema, list):
        return [_compact_json_schema(item) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    drop_keys = {"$schema", "title", "examples"}
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in drop_keys:
            continue
        if k == "properties" and isinstance(v, Mapping):
            out[k] = {pk: _compact_json_schema(pv) for pk, pv in v.items()}
        elif k in ("items", "additionalProperties") and isinstance(v, Mapping):
            out[k] = _compact_json_schema(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            out[k] = [_compact_json_schema(opt) for opt in v]
        else:
            out[k] = v
    return out


def _matches_any_pattern(patterns: tuple[str, ...], remote_name: str, exposed_name: str) -> bool:
    for pat in patterns:
        if fnmatch.fnmatchcase(remote_name, pat) or fnmatch.fnmatchcase(exposed_name, pat):
            return True
    return False


def _parse_json_arguments(raw_args: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    raw = (raw_args or "").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must decode to a JSON object")
    return parsed


@dataclass(frozen=True)
class DeepModelConfig:
    enabled: bool = False
    tool_name: str = "ask_deep_model"
    url: str = ""
    model: str = "spark-llm"
    api_key: str = ""
    enable_thinking: bool = True
    max_tokens: int = 1536
    temperature: float = 0.6
    timeout_s: float = 90.0
    spoken_cue: str = "One second, checking with the deeper model."
    system_prompt: str = DEFAULT_DEEP_MODEL_SYSTEM_PROMPT
    instructions: str = (
        "Use ask_deep_model when the user asks a complex reasoning, math, coding, "
        "architecture, planning, or multi-step analytical question that benefits from "
        "extended thinking. Answer simple conversational questions directly without calling it."
    )


@dataclass(frozen=True)
class WebSearchConfig:
    enabled: bool = False
    provider: str = "brave"
    tool_name: str = "web_search"
    api_key: str = ""
    web_url: str = BRAVE_WEB_SEARCH_URL
    news_url: str = BRAVE_NEWS_SEARCH_URL
    default_count: int = 5
    timeout_s: float = 12.0
    spoken_cue: str = "Let me look that up."
    instructions: str = (
        "Use web_search when the user asks for live or up-to-date information such as current news, "
        "weather, sports scores, stock/crypto prices, recent releases, store hours, or facts you are "
        "not certain about. Use search_type='news' for breaking news or recent headlines."
    )


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    url: str
    bearer_token: str = ""
    enabled: bool = True
    transport: str = "streamable_http"
    prefix: str = ""
    timeout_s: float = 20.0
    spoken_cue: str = ""
    instructions: str = ""
    allow_tools: tuple[str, ...] = ()
    deny_tools: tuple[str, ...] = ()
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    source: str
    spoken_cue: str
    handler: Callable[[dict[str, Any]], Awaitable[str]]

    def openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class DeepThinkTool:
    """Escalates complex voice questions to a thinking-enabled OpenAI-compatible backend."""

    def __init__(self, config: DeepModelConfig) -> None:
        self.config = config

    def register(self, http: httpx.AsyncClient) -> RegisteredTool:
        async def _run(args: dict[str, Any]) -> str:
            question = str(args.get("question") or "").strip()
            if not question:
                return "Error: 'question' is required for ask_deep_model."
            context = str(args.get("context") or "").strip()
            user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}" if context else question

            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"

            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
            }
            endpoint = f"{self.config.url.rstrip('/')}/v1/chat/completions"
            resp = await http.post(endpoint, json=payload, headers=headers, timeout=self.config.timeout_s)
            if resp.status_code >= 400:
                detail = resp.text[:300].strip()
                raise RuntimeError(f"Deep model HTTP {resp.status_code}: {detail}")
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return "The deeper model returned no choices."
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, str):
                cleaned = _strip_think_tags(content)
                if cleaned:
                    return _truncate_result(cleaned)
            # If max_tokens was hit mid-thinking, gracefully report instead of returning blank.
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                return _truncate_result(
                    "The deeper model ran out of response budget while thinking. "
                    "Partial summary: " + reasoning.strip()[-800:]
                )
            return "The deeper model returned an empty answer."

        return RegisteredTool(
            name=self.config.tool_name,
            description=(
                "Consult the deeper reasoning model for complex questions, multi-step analysis, "
                "math, coding, debugging, or detailed planning. Provide the user's full question "
                "and any relevant conversation context."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The full question or task for the deep reasoning model.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Optional brief context from the ongoing conversation.",
                    },
                },
                "required": ["question"],
            },
            source="builtin:deep_model",
            spoken_cue=self.config.spoken_cue,
            handler=_run,
        )


def _clean_snippet(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = HTML_TAG_RE.sub("", html.unescape(text))
    return re.sub(r"\s+", " ", cleaned).strip()


class BraveSearchTool:
    """Fast live web & news search via the Brave Search API."""

    def __init__(self, config: WebSearchConfig) -> None:
        self.config = config

    def register(self, http: httpx.AsyncClient) -> RegisteredTool:
        async def _run(args: dict[str, Any]) -> str:
            query = str(args.get("query") or "").strip()
            if not query:
                return "Error: 'query' is required for web_search."
            search_type = str(args.get("search_type") or "web").strip().lower()
            if search_type not in ("web", "news"):
                search_type = "web"
            try:
                count = int(args.get("count") or self.config.default_count)
            except (TypeError, ValueError):
                count = self.config.default_count
            count = max(1, min(8, count))

            params: dict[str, Any] = {"q": query, "count": count}
            freshness_raw = str(args.get("freshness") or "").strip().lower()
            q_low = query.lower()
            is_weather_q = any(w in q_low for w in ("weather", "forecast", "temperature", "rain", "snow", "humid"))
            if is_weather_q:
                search_type = "web"
            elif freshness_raw in BRAVE_FRESHNESS_MAP:
                params["freshness"] = BRAVE_FRESHNESS_MAP[freshness_raw]
            elif freshness_raw in ("pd", "pw", "pm", "py"):
                params["freshness"] = freshness_raw

            endpoint = self.config.news_url if search_type == "news" else self.config.web_url
            headers = {
                "Accept": "application/json",
                "X-Subscription-Token": self.config.api_key,
            }
            resp = await http.get(endpoint, params=params, headers=headers, timeout=self.config.timeout_s)
            if resp.status_code >= 400:
                detail = resp.text[:240].strip()
                raise RuntimeError(f"Brave Search HTTP {resp.status_code}: {detail}")
            data = resp.json()

            lines: list[str] = []
            if search_type == "news":
                items = data.get("results") or []
                for idx, item in enumerate(items[:count], 1):
                    if not isinstance(item, Mapping):
                        continue
                    title = _clean_snippet(item.get("title"))
                    desc = _clean_snippet(item.get("description"))
                    age = _clean_snippet(item.get("age") or item.get("page_age"))
                    meta_url = item.get("meta_url") if isinstance(item.get("meta_url"), Mapping) else {}
                    source = _clean_snippet(meta_url.get("hostname") or item.get("source"))
                    meta = ", ".join(p for p in (source, age) if p)
                    prefix = f"{idx}. {title}" + (f" ({meta})" if meta else "")
                    lines.append(f"{prefix}: {desc}" if desc else prefix)
            else:
                infobox = data.get("infobox")
                if isinstance(infobox, Mapping):
                    ib_results = infobox.get("results") or []
                    if isinstance(ib_results, list) and ib_results and isinstance(ib_results[0], Mapping):
                        ib = ib_results[0]
                        ib_title = _clean_snippet(ib.get("title"))
                        ib_desc = _clean_snippet(ib.get("long_desc") or ib.get("description"))
                        if ib_title or ib_desc:
                            lines.append(f"Summary ({ib_title}): {ib_desc}" if ib_title else f"Summary: {ib_desc}")
                web_block = data.get("web") if isinstance(data.get("web"), Mapping) else {}
                items = web_block.get("results") or []
                for idx, item in enumerate(items[:count], 1):
                    if not isinstance(item, Mapping):
                        continue
                    title = _clean_snippet(item.get("title"))
                    desc = _clean_snippet(item.get("description"))
                    age = _clean_snippet(item.get("age") or item.get("page_age"))
                    meta_url = item.get("meta_url") if isinstance(item.get("meta_url"), Mapping) else {}
                    host = _clean_snippet(meta_url.get("hostname"))
                    meta = ", ".join(p for p in (host, age) if p)
                    prefix = f"{idx}. {title}" + (f" ({meta})" if meta else "")
                    lines.append(f"{prefix}: {desc}" if desc else prefix)

            if not lines:
                return f"No {search_type} results found for '{query}'."
            return _truncate_result("\n".join(lines))

        return RegisteredTool(
            name=self.config.tool_name,
            description=(
                "Search the live web or recent news via Brave Search for current events, weather, "
                "sports, prices, facts, or documentation."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search query.",
                    },
                    "search_type": {
                        "type": "string",
                        "enum": ["web", "news"],
                        "description": "Use 'news' for current headlines/events, or 'web' (default) for general live lookup.",
                    },
                    "freshness": {
                        "type": "string",
                        "enum": ["day", "week", "month", "year"],
                        "description": "Optional recency filter when the user asks about today or recent developments.",
                    },
                    "count": {
                        "type": "integer",
                        "description": "Number of results to return (1-8, default 5).",
                    },
                },
                "required": ["query"],
            },
            source="builtin:brave_search",
            spoken_cue=self.config.spoken_cue,
            handler=_run,
        )


def _parse_sse_jsonrpc(body_text: str, expected_id: int | None) -> dict[str, Any]:
    """Parse an MCP Streamable HTTP ``text/event-stream`` response body."""
    candidates: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return
        if isinstance(parsed, dict):
            candidates.append(parsed)

    for raw_line in body_text.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            _flush()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    _flush()

    if expected_id is not None:
        for obj in candidates:
            if obj.get("id") == expected_id:
                return obj
    for obj in reversed(candidates):
        if "result" in obj or "error" in obj:
            return obj
    raise RuntimeError("MCP SSE response contained no JSON-RPC result payload")


def _format_mcp_tool_result(result: Mapping[str, Any]) -> str:
    """Flatten an MCP ``tools/call`` result payload into concise text for Fish Thinker."""
    parts: list[str] = []
    content = result.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, Mapping):
                continue
            itype = item.get("type")
            if itype == "text" and isinstance(item.get("text"), str):
                txt = item["text"].strip()
                if txt:
                    parts.append(txt)
            elif itype == "resource" and isinstance(item.get("resource"), Mapping):
                res = item["resource"]
                txt = res.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
            elif itype == "image":
                parts.append("[image content omitted]")
    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False))
    if not parts:
        parts.append(json.dumps(dict(result), ensure_ascii=False))
    joined = "\n".join(parts)
    if result.get("isError"):
        joined = f"Tool error: {joined}"
    return _truncate_result(joined)


class McpStreamableHttpClient:
    """Native MCP Streamable HTTP client (JSON-RPC 2.0 over HTTP POST + optional SSE)."""

    def __init__(self, config: McpServerConfig) -> None:
        self.config = config
        self._session_id: str | None = None
        self._initialized: bool = False
        self._init_lock = asyncio.Lock()
        self._req_counter = 0
        self.healthy: bool = False
        self.last_error: str | None = None
        self.discovered_tools: list[dict[str, Any]] = []

    def _next_id(self) -> int:
        self._req_counter += 1
        return self._req_counter

    def _headers(self) -> dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if self.config.bearer_token:
            hdrs["Authorization"] = f"Bearer {self.config.bearer_token}"
        if self._session_id:
            hdrs["Mcp-Session-Id"] = self._session_id
        for k, v in self.config.headers.items():
            hdrs[k] = v
        return hdrs

    async def _post_rpc(
        self,
        http: httpx.AsyncClient,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
    ) -> dict[str, Any] | None:
        req_id = None if is_notification else self._next_id()
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if req_id is not None:
            body["id"] = req_id
        if params is not None:
            body["params"] = params

        resp = await http.post(
            self.config.url,
            json=body,
            headers=self._headers(),
            timeout=self.config.timeout_s,
        )
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid.strip()

        if is_notification and resp.status_code in (200, 202, 204):
            return None
        if resp.status_code in (400, 404) and self._session_id:
            raise _McpSessionExpiredError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"MCP '{self.config.name}' HTTP {resp.status_code}: {resp.text[:240]}")
        if resp.status_code in (202, 204) or not resp.content:
            return None

        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in ctype:
            rpc_obj = _parse_sse_jsonrpc(resp.text, req_id)
        else:
            rpc_obj = resp.json()

        if not isinstance(rpc_obj, dict):
            raise RuntimeError(f"MCP '{self.config.name}' returned non-object JSON-RPC response")
        if "error" in rpc_obj and rpc_obj["error"] is not None:
            err = rpc_obj["error"]
            msg = err.get("message") if isinstance(err, Mapping) else str(err)
            if isinstance(msg, str) and "session" in msg.lower():
                raise _McpSessionExpiredError(msg)
            raise RuntimeError(f"MCP '{self.config.name}' RPC error: {msg}")
        result = rpc_obj.get("result")
        return result if isinstance(result, dict) else {"value": result}

    async def initialize(self, http: httpx.AsyncClient, *, force: bool = False) -> None:
        async with self._init_lock:
            if self._initialized and not force:
                return
            self._session_id = None
            self._initialized = False
            await self._post_rpc(
                http,
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "flare-voice-gateway", "version": __version__},
                },
            )
            try:
                await self._post_rpc(http, "notifications/initialized", is_notification=True)
            except Exception as exc:
                logger.debug("MCP '%s' notifications/initialized ignored: %s", self.config.name, exc)
            self._initialized = True

    async def list_tools(self, http: httpx.AsyncClient) -> list[dict[str, Any]]:
        await self.initialize(http)
        all_tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(10):
            params = {"cursor": cursor} if cursor else {}
            try:
                result = await self._post_rpc(http, "tools/list", params)
            except _McpSessionExpiredError:
                await self.initialize(http, force=True)
                result = await self._post_rpc(http, "tools/list", params)
            if not isinstance(result, Mapping):
                break
            batch = result.get("tools") or []
            if isinstance(batch, list):
                for t in batch:
                    if isinstance(t, Mapping) and isinstance(t.get("name"), str):
                        all_tools.append(dict(t))
            next_cursor = result.get("nextCursor")
            if isinstance(next_cursor, str) and next_cursor:
                cursor = next_cursor
            else:
                break
        self.discovered_tools = all_tools
        self.healthy = True
        self.last_error = None
        return all_tools

    async def call_tool(self, http: httpx.AsyncClient, remote_name: str, arguments: dict[str, Any]) -> str:
        await self.initialize(http)
        params = {"name": remote_name, "arguments": arguments}
        try:
            result = await self._post_rpc(http, "tools/call", params)
        except _McpSessionExpiredError:
            logger.info("MCP '%s' session expired; re-initializing and retrying %s", self.config.name, remote_name)
            await self.initialize(http, force=True)
            result = await self._post_rpc(http, "tools/call", params)
        if not isinstance(result, Mapping):
            return "Done."
        return _format_mcp_tool_result(result)

    def _is_tool_allowed(self, remote_name: str, exposed_name: str) -> bool:
        if self.config.allow_tools:
            if not _matches_any_pattern(self.config.allow_tools, remote_name, exposed_name):
                return False
        if self.config.deny_tools:
            if _matches_any_pattern(self.config.deny_tools, remote_name, exposed_name):
                return False
        return True

    def build_registered_tools(self, http: httpx.AsyncClient) -> list[RegisteredTool]:
        out: list[RegisteredTool] = []
        for spec in self.discovered_tools:
            remote_name = str(spec["name"])
            exposed_name = f"{self.config.prefix}{remote_name}" if self.config.prefix else remote_name
            if not self._is_tool_allowed(remote_name, exposed_name):
                continue
            description = str(spec.get("description") or f"MCP tool {remote_name} from {self.config.name}").strip()
            raw_schema = spec.get("inputSchema")
            if isinstance(raw_schema, Mapping):
                schema = _compact_json_schema(dict(raw_schema))
                schema.setdefault("type", "object")
                schema.setdefault("properties", {})
            else:
                schema = {"type": "object", "properties": {}}

            async def _invoke(args: dict[str, Any], _rname: str = remote_name) -> str:
                return await self.call_tool(http, _rname, args)

            out.append(
                RegisteredTool(
                    name=exposed_name,
                    description=description,
                    parameters=schema,
                    source=f"mcp:{self.config.name}",
                    spoken_cue=self.config.spoken_cue,
                    handler=_invoke,
                )
            )
        return out


class _McpSessionExpiredError(RuntimeError):
    """Internal signal that the MCP server invalidated Mcp-Session-Id."""


class ToolRegistry:
    """Manages built-in server tools and external Streamable HTTP MCP servers."""

    def __init__(
        self,
        *,
        deep_model: DeepModelConfig | None = None,
        web_search: WebSearchConfig | None = None,
        mcp_servers: list[McpServerConfig] | None = None,
    ) -> None:
        self.deep_model_cfg = deep_model
        self.web_search_cfg = web_search
        self.mcp_clients: list[McpStreamableHttpClient] = [
            McpStreamableHttpClient(cfg) for cfg in (mcp_servers or []) if cfg.enabled
        ]
        self._tools: dict[str, RegisteredTool] = {}
        self._active_mcp_instructions: list[str] = []

    @classmethod
    def from_toml_file(cls, path: str | Path | None, env: Mapping[str, str] | None = None) -> ToolRegistry:
        src_env = os.environ if env is None else env
        if not path:
            return cls._from_env_fallback(src_env)
        p = Path(path)
        if not p.is_file():
            logger.info("Tools config %s not found; falling back to env configuration", p)
            return cls._from_env_fallback(src_env)
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
        data = expand_env_vars(raw, src_env)
        return cls.from_dict(data)

    @classmethod
    def _from_env_fallback(cls, env: Mapping[str, str]) -> ToolRegistry:
        deep_url = (env.get("FLARE_DEEP_MODEL_URL") or "").strip()
        deep_cfg = None
        if deep_url:
            deep_cfg = DeepModelConfig(
                enabled=True,
                url=deep_url,
                model=(env.get("FLARE_DEEP_MODEL_NAME") or "spark-llm").strip(),
                api_key=(env.get("DEEP_MODEL_API_KEY") or "").strip(),
            )
        web_cfg = None
        brave_key = (env.get("BRAVE_API_KEY") or "").strip()
        if brave_key:
            web_cfg = WebSearchConfig(enabled=True, api_key=brave_key)
        mcp_cfgs: list[McpServerConfig] = []
        ha_url = (env.get("HA_MCP_URL") or "").strip()
        if ha_url:
            mcp_cfgs.append(
                McpServerConfig(
                    name="home_assistant",
                    url=ha_url,
                    bearer_token=(env.get("HA_MCP_TOKEN") or "").strip(),
                    prefix="ha_",
                )
            )
        return cls(deep_model=deep_cfg, web_search=web_cfg, mcp_servers=mcp_cfgs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolRegistry:
        deep_cfg: DeepModelConfig | None = None
        dm = data.get("deep_model")
        if isinstance(dm, Mapping) and bool(dm.get("enabled", False)):
            url = str(dm.get("url") or "").strip()
            if url:
                deep_cfg = DeepModelConfig(
                    enabled=True,
                    tool_name=str(dm.get("tool_name") or "ask_deep_model").strip(),
                    url=url,
                    model=str(dm.get("model") or "spark-llm").strip(),
                    api_key=str(dm.get("api_key") or "").strip(),
                    enable_thinking=bool(dm.get("enable_thinking", True)),
                    max_tokens=int(dm.get("max_tokens", 1536)),
                    temperature=float(dm.get("temperature", 0.6)),
                    timeout_s=float(dm.get("timeout_s", 90.0)),
                    spoken_cue=str(dm.get("spoken_cue", "One second, checking with the deeper model.")).strip(),
                    system_prompt=str(dm.get("system_prompt") or DEFAULT_DEEP_MODEL_SYSTEM_PROMPT).strip(),
                    instructions=str(
                        dm.get("instructions")
                        or DeepModelConfig.instructions
                    ).strip(),
                )
            else:
                logger.info("deep_model enabled in config but url is empty; skipping")

        web_cfg: WebSearchConfig | None = None
        ws = data.get("web_search")
        if isinstance(ws, Mapping) and bool(ws.get("enabled", False)):
            api_key = str(ws.get("api_key") or "").strip()
            provider = str(ws.get("provider") or "brave").strip().lower()
            if api_key and provider == "brave":
                web_cfg = WebSearchConfig(
                    enabled=True,
                    provider=provider,
                    tool_name=str(ws.get("tool_name") or "web_search").strip(),
                    api_key=api_key,
                    web_url=str(ws.get("web_url") or BRAVE_WEB_SEARCH_URL).strip(),
                    news_url=str(ws.get("news_url") or BRAVE_NEWS_SEARCH_URL).strip(),
                    default_count=int(ws.get("default_count", 5)),
                    timeout_s=float(ws.get("timeout_s", 12.0)),
                    spoken_cue=str(ws.get("spoken_cue", "Let me look that up.")).strip(),
                    instructions=str(ws.get("instructions") or WebSearchConfig.instructions).strip(),
                )
            elif not api_key:
                logger.info("web_search enabled in config but api_key is empty; skipping")

        mcp_cfgs: list[McpServerConfig] = []
        raw_servers = data.get("mcp_servers") or []
        if isinstance(raw_servers, list):
            for entry in raw_servers:
                if not isinstance(entry, Mapping):
                    continue
                if not bool(entry.get("enabled", True)):
                    continue
                name = str(entry.get("name") or "mcp").strip()
                url = str(entry.get("url") or "").strip()
                if not url:
                    logger.info("MCP server '%s' skipped (url not configured)", name)
                    continue
                allow_raw = entry.get("allow_tools") or []
                deny_raw = entry.get("deny_tools") or []
                hdrs_raw = entry.get("headers") or {}
                mcp_cfgs.append(
                    McpServerConfig(
                        name=name,
                        url=url,
                        bearer_token=str(entry.get("bearer_token") or "").strip(),
                        enabled=True,
                        transport=str(entry.get("transport") or "streamable_http").strip(),
                        prefix=str(entry.get("prefix") or "").strip(),
                        timeout_s=float(entry.get("timeout_s", 20.0)),
                        spoken_cue=str(entry.get("spoken_cue") or "").strip(),
                        instructions=str(entry.get("instructions") or "").strip(),
                        allow_tools=tuple(str(x) for x in allow_raw if isinstance(x, str)),
                        deny_tools=tuple(str(x) for x in deny_raw if isinstance(x, str)),
                        headers={str(k): str(v) for k, v in hdrs_raw.items()} if isinstance(hdrs_raw, Mapping) else {},
                    )
                )
        return cls(deep_model=deep_cfg, web_search=web_cfg, mcp_servers=mcp_cfgs)

    async def refresh(self, http: httpx.AsyncClient) -> dict[str, Any]:
        """Discover tools from all configured MCP servers and rebuild the registry atomically."""
        new_tools: dict[str, RegisteredTool] = {}
        new_instructions: list[str] = []

        if self.deep_model_cfg and self.deep_model_cfg.enabled:
            dt = DeepThinkTool(self.deep_model_cfg).register(http)
            new_tools[dt.name] = dt
            if self.deep_model_cfg.instructions:
                new_instructions.append(self.deep_model_cfg.instructions)

        if self.web_search_cfg and self.web_search_cfg.enabled:
            bt = BraveSearchTool(self.web_search_cfg).register(http)
            new_tools[bt.name] = bt
            if self.web_search_cfg.instructions:
                new_instructions.append(self.web_search_cfg.instructions)

        async def _load_one(client: McpStreamableHttpClient) -> list[RegisteredTool]:
            try:
                await client.list_tools(http)
                tools = client.build_registered_tools(http)
                logger.info("MCP '%s' ready: loaded %d tool(s)", client.config.name, len(tools))
                return tools
            except Exception as exc:
                client.healthy = False
                client.last_error = str(exc)
                logger.warning("MCP '%s' unavailable (isolated; gateway stays online): %s", client.config.name, exc)
                return []

        if self.mcp_clients:
            results = await asyncio.gather(*(_load_one(c) for c in self.mcp_clients))
            for client, tools in zip(self.mcp_clients, results):
                if tools and client.config.instructions:
                    new_instructions.append(client.config.instructions)
                for tool in tools:
                    if tool.name in new_tools:
                        logger.warning(
                            "MCP tool name collision for '%s' (source %s); keeping earlier registration",
                            tool.name,
                            tool.source,
                        )
                        continue
                    new_tools[tool.name] = tool

        self._tools = new_tools
        self._active_mcp_instructions = new_instructions
        return self.summary()

    def is_server_tool(self, name: str) -> bool:
        return name in self._tools

    def spoken_cue(self, name: str) -> str:
        t = self._tools.get(name)
        return t.spoken_cue if t else ""

    def server_tool_specs(self) -> list[dict[str, Any]]:
        return [t.openai_spec() for t in self._tools.values()]

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def extra_system_instructions(self) -> str:
        return "\n\n".join(part for part in self._active_mcp_instructions if part).strip()

    async def execute(self, name: str, raw_arguments: str | Mapping[str, Any]) -> tuple[bool, str, float]:
        """Execute a registered server tool. Never raises; returns ``(ok, result_text, duration_ms)``."""
        t0 = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return False, f"Unknown server tool: {name}", 0.0
        try:
            args = _parse_json_arguments(raw_arguments)
        except Exception as exc:
            return False, f"Invalid JSON arguments for {name}: {exc}", (time.perf_counter() - t0) * 1000.0
        try:
            output = await tool.handler(args)
            dur_ms = (time.perf_counter() - t0) * 1000.0
            logger.info("Server tool '%s' (%s) ok in %.0fms (%d chars)", name, tool.source, dur_ms, len(output))
            return True, output, dur_ms
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            dur_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("Server tool '%s' (%s) failed in %.0fms: %s", name, tool.source, dur_ms, exc)
            return False, f"Tool '{name}' failed: {exc}", dur_ms

    def summary(self) -> dict[str, Any]:
        return {
            "tools": [
                {
                    "name": t.name,
                    "source": t.source,
                    "description": t.description,
                    "has_spoken_cue": bool(t.spoken_cue),
                }
                for t in self._tools.values()
            ],
            "mcp_servers": [
                {
                    "name": c.config.name,
                    "healthy": c.healthy,
                    "tool_count": len(c.discovered_tools),
                    "last_error": c.last_error,
                }
                for c in self.mcp_clients
            ],
        }
