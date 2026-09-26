"""YouTube Live Chat source for local PvZRL Streamer Mode.

The adapter is source-only.  It discovers one active live chat, reads official
YouTube Data API pages on a background worker, and normalizes command-shaped
text messages into privacy-safe ``StreamSourceMessage`` records.  It never
parses viewer commands or calls the game, bridge, PPO, BC, or Adventure code.

The REST ``liveChatMessages.list`` transport intentionally honors every
server-provided ``pollingIntervalMillis`` value.  This keeps the adapter
dependency-light while retaining deterministic page-token resume behavior.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from pvzrl.streamer.source import (
    BoundedStreamMessageBuffer,
    BoundedTtlDeduplicator,
    StreamSourceMessage,
)


YOUTUBE_API_BASE_URL = "https://www.googleapis.com/youtube/v3"
YOUTUBE_TOKEN_URL = "https://oauth2.googleapis.com/token"

YOUTUBE_API_KEY_ENV = "PVZRL_YOUTUBE_API_KEY"
YOUTUBE_ACCESS_TOKEN_ENV = "PVZRL_YOUTUBE_ACCESS_TOKEN"
YOUTUBE_REFRESH_TOKEN_ENV = "PVZRL_YOUTUBE_REFRESH_TOKEN"
YOUTUBE_CLIENT_ID_ENV = "PVZRL_YOUTUBE_CLIENT_ID"
YOUTUBE_CLIENT_SECRET_ENV = "PVZRL_YOUTUBE_CLIENT_SECRET"
YOUTUBE_VIEWER_HASH_SECRET_ENV = "PVZRL_STREAMER_VIEWER_HASH_SECRET"

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,256}$")
_SAFE_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_COMMAND_PREFIXES = frozenset({"!plant", "!slot", "!fuse"})
_AUTH_ERROR_CODES = frozenset(
    {
        "auth_error",
        "forbidden",
        "insufficient_permissions",
        "invalid_credentials",
        "invalid_grant",
        "invalid_token",
        "key_invalid",
        "unauthorized",
        "youtube_signup_required",
    }
)
_QUOTA_ERROR_CODES = frozenset(
    {
        "daily_limit_exceeded",
        "quota_exceeded",
        "user_rate_limit_exceeded",
    }
)
_ENDED_ERROR_CODES = frozenset(
    {
        "broadcast_ended",
        "live_chat_ended",
        "live_chat_not_found",
    }
)


def _diagnostic_code(value: Any, fallback: str) -> str:
    raw = value if isinstance(value, str) else ""
    raw = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw)
    normalized = "".join(
        character if character.isascii() and (character.isalnum() or character in "_.-") else "_"
        for character in raw
    ).strip("_.-")
    return (normalized or fallback)[:128].lower()


def _safe_event_id(value: str) -> str:
    """Retain normal API IDs while mapping unusual IDs onto the safe core grammar."""

    if _SAFE_ID.fullmatch(value) is not None:
        return value
    return "youtube-" + hashlib.sha256(value.encode("utf-8", errors="strict")).hexdigest()


class YouTubeConfigurationError(ValueError):
    """Redacted local configuration failure."""


class YouTubeHttpError(RuntimeError):
    """Redacted YouTube/Google HTTP failure safe for status and logs."""

    def __init__(
        self,
        status: int,
        code: str,
        *,
        retry_after_seconds: float = 0.0,
    ) -> None:
        self.status = int(status)
        self.code = _diagnostic_code(code, "youtube_http_error")
        self.retry_after_seconds = max(0.0, float(retry_after_seconds))
        super().__init__(f"{self.code} (HTTP {self.status})")


@dataclass(frozen=True)
class YouTubeCredentials:
    """API/OAuth material held only in memory by the YouTube adapter."""

    viewer_hash_secret: bytes = field(repr=False)
    api_key: str = field(default="", repr=False)
    access_token: str = field(default="", repr=False)
    refresh_token: str = field(default="", repr=False)
    client_id: str = field(default="", repr=False)
    client_secret: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        def normalize(value: Any, name: str, *, maximum: int = 4_096) -> str:
            if not isinstance(value, str):
                raise YouTubeConfigurationError(f"invalid {name}")
            normalized = value.strip()
            if len(normalized) > maximum or any(
                not 33 <= ord(character) <= 126 for character in normalized
            ):
                raise YouTubeConfigurationError(f"invalid {name}")
            return normalized

        for attribute, name in (
            ("api_key", YOUTUBE_API_KEY_ENV),
            ("access_token", YOUTUBE_ACCESS_TOKEN_ENV),
            ("refresh_token", YOUTUBE_REFRESH_TOKEN_ENV),
            ("client_id", YOUTUBE_CLIENT_ID_ENV),
            ("client_secret", YOUTUBE_CLIENT_SECRET_ENV),
        ):
            object.__setattr__(self, attribute, normalize(getattr(self, attribute), name))
        if not isinstance(self.viewer_hash_secret, (bytes, bytearray)):
            raise YouTubeConfigurationError(f"invalid {YOUTUBE_VIEWER_HASH_SECRET_ENV}")
        secret = bytes(self.viewer_hash_secret)
        if not 16 <= len(secret) <= 4_096:
            raise YouTubeConfigurationError(
                f"{YOUTUBE_VIEWER_HASH_SECRET_ENV} must contain between 16 and 4096 bytes"
            )
        object.__setattr__(self, "viewer_hash_secret", secret)
        if not (self.api_key or self.access_token or self.refresh_token):
            raise YouTubeConfigurationError("YouTube API key or OAuth credentials are required")
        if self.refresh_token and not self.client_id:
            raise YouTubeConfigurationError(
                f"{YOUTUBE_CLIENT_ID_ENV} is required with {YOUTUBE_REFRESH_TOKEN_ENV}"
            )

    @property
    def can_oauth(self) -> bool:
        return bool(self.access_token or (self.refresh_token and self.client_id))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "YouTubeCredentials":
        values = os.environ if env is None else env
        secret = str(values.get(YOUTUBE_VIEWER_HASH_SECRET_ENV, "") or "")
        return cls(
            api_key=str(values.get(YOUTUBE_API_KEY_ENV, "") or ""),
            access_token=str(values.get(YOUTUBE_ACCESS_TOKEN_ENV, "") or ""),
            refresh_token=str(values.get(YOUTUBE_REFRESH_TOKEN_ENV, "") or ""),
            client_id=str(values.get(YOUTUBE_CLIENT_ID_ENV, "") or ""),
            client_secret=str(values.get(YOUTUBE_CLIENT_SECRET_ENV, "") or ""),
            viewer_hash_secret=secret.encode("utf-8"),
        )


@dataclass(frozen=True)
class YouTubeLiveChatSelection:
    video_id: str
    live_chat_id: str = field(repr=False)
    discovery_mode: str
    auth_mode: str


@dataclass(frozen=True)
class YouTubeLiveChatPage:
    items: Tuple[Mapping[str, Any], ...]
    next_page_token: str = field(repr=False)
    polling_interval_seconds: float
    offline_at: str = ""


class YouTubeLiveChatClient(Protocol):
    def discover_live_chat(self, *, video_id: str = "") -> YouTubeLiveChatSelection:
        ...

    def list_messages(
        self,
        selection: YouTubeLiveChatSelection,
        *,
        page_token: str = "",
    ) -> YouTubeLiveChatPage:
        ...


class UrllibYouTubeLiveChatClient:
    """Small official REST client with OAuth refresh and redacted failures."""

    def __init__(
        self,
        credentials: YouTubeCredentials,
        *,
        request_timeout_seconds: float = 10.0,
        max_response_bytes: int = 4 * 1024 * 1024,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._credentials = credentials
        self._request_timeout_seconds = max(0.25, float(request_timeout_seconds))
        self._max_response_bytes = max(1_024, int(max_response_bytes))
        self._urlopen = urlopen
        self._monotonic = monotonic
        self._access_token = str(credentials.access_token or "")
        self._access_token_expires_monotonic = 0.0
        self._token_lock = threading.Lock()

    def discover_live_chat(self, *, video_id: str = "") -> YouTubeLiveChatSelection:
        requested_video = str(video_id or "").strip()
        if requested_video:
            if _SAFE_VIDEO_ID.fullmatch(requested_video) is None:
                raise YouTubeConfigurationError("invalid configured YouTube video ID")
            auth_mode = "api_key" if self._credentials.api_key else "oauth"
            payload = self._request_json(
                "/videos",
                {
                    "part": "liveStreamingDetails",
                    "id": requested_video,
                },
                auth_mode=auth_mode,
            )
            items = payload.get("items")
            if not isinstance(items, list) or not items:
                raise YouTubeHttpError(404, "broadcast_not_found")
            details = items[0].get("liveStreamingDetails") if isinstance(items[0], dict) else None
            if not isinstance(details, dict):
                raise YouTubeHttpError(409, "broadcast_not_live")
            live_chat_id = details.get("activeLiveChatId")
            if not isinstance(live_chat_id, str) or not live_chat_id:
                if details.get("actualEndTime"):
                    raise YouTubeHttpError(410, "broadcast_ended")
                raise YouTubeHttpError(409, "broadcast_not_live")
            return YouTubeLiveChatSelection(
                video_id=requested_video,
                live_chat_id=live_chat_id,
                discovery_mode="explicit_video",
                auth_mode=auth_mode,
            )

        if not self._credentials.can_oauth:
            raise YouTubeConfigurationError(
                "OAuth is required to discover the authenticated channel's active broadcast"
            )
        payload = self._request_json(
            "/liveBroadcasts",
            {
                "part": "id,snippet,status",
                "broadcastStatus": "active",
                "maxResults": "50",
            },
            auth_mode="oauth",
        )
        items = payload.get("items")
        if not isinstance(items, list):
            raise YouTubeHttpError(200, "active_broadcast_response_invalid")
        candidates: List[Tuple[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            candidate_video = item.get("id")
            snippet = item.get("snippet")
            status = item.get("status")
            live_chat_id = snippet.get("liveChatId") if isinstance(snippet, dict) else None
            lifecycle = status.get("lifeCycleStatus") if isinstance(status, dict) else "live"
            if (
                isinstance(candidate_video, str)
                and candidate_video
                and isinstance(live_chat_id, str)
                and live_chat_id
                and lifecycle in {"live", "liveStarting"}
            ):
                candidates.append((candidate_video, live_chat_id))
        if not candidates:
            raise YouTubeHttpError(409, "broadcast_not_live")
        if len(candidates) > 1:
            raise YouTubeHttpError(409, "multiple_active_broadcasts")
        return YouTubeLiveChatSelection(
            video_id=candidates[0][0],
            live_chat_id=candidates[0][1],
            discovery_mode="authenticated_active",
            auth_mode="oauth",
        )

    def list_messages(
        self,
        selection: YouTubeLiveChatSelection,
        *,
        page_token: str = "",
    ) -> YouTubeLiveChatPage:
        parameters = {
            "part": "id,snippet",
            "liveChatId": selection.live_chat_id,
            "maxResults": "2000",
        }
        if page_token:
            parameters["pageToken"] = str(page_token)
        payload = self._request_json(
            "/liveChat/messages",
            parameters,
            auth_mode=selection.auth_mode,
        )
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise YouTubeHttpError(200, "live_chat_response_invalid")
        next_page_token = payload.get("nextPageToken")
        if not isinstance(next_page_token, str) or not next_page_token:
            raise YouTubeHttpError(200, "live_chat_next_page_token_missing")
        interval_millis = payload.get("pollingIntervalMillis", 5_000)
        try:
            interval_seconds = float(interval_millis) / 1_000.0
        except (TypeError, ValueError, OverflowError):
            interval_seconds = 5.0
        if not math.isfinite(interval_seconds) or interval_seconds <= 0.0:
            interval_seconds = 5.0
        offline_at = payload.get("offlineAt")
        return YouTubeLiveChatPage(
            items=tuple(item for item in raw_items if isinstance(item, Mapping)),
            next_page_token=next_page_token,
            polling_interval_seconds=interval_seconds,
            offline_at=str(offline_at or "")[:64],
        )

    def _request_json(
        self,
        endpoint: str,
        parameters: Mapping[str, str],
        *,
        auth_mode: str,
    ) -> Dict[str, Any]:
        normalized_auth = str(auth_mode or "").strip().lower()
        if normalized_auth not in {"api_key", "oauth"}:
            raise YouTubeConfigurationError("invalid YouTube authentication mode")
        for attempt in range(2):
            request_parameters = {str(key): str(value) for key, value in parameters.items()}
            headers = {"Accept": "application/json"}
            if normalized_auth == "oauth":
                token = self._oauth_access_token(force_refresh=False)
                headers["Authorization"] = f"Bearer {token}"
            else:
                if not self._credentials.api_key:
                    raise YouTubeConfigurationError(f"missing {YOUTUBE_API_KEY_ENV}")
                request_parameters["key"] = self._credentials.api_key
            query = urllib.parse.urlencode(request_parameters)
            request = urllib.request.Request(
                f"{YOUTUBE_API_BASE_URL}{endpoint}?{query}",
                headers=headers,
                method="GET",
            )
            try:
                with self._urlopen(request, timeout=self._request_timeout_seconds) as response:
                    return self._read_json(response)
            except urllib.error.HTTPError as exc:
                payload = self._read_error_json(exc)
                code = self._error_code(payload, exc.code)
                if (
                    normalized_auth == "oauth"
                    and int(exc.code) == 401
                    and self._credentials.refresh_token
                    and attempt == 0
                ):
                    self._oauth_access_token(force_refresh=True)
                    continue
                raise YouTubeHttpError(
                    int(exc.code),
                    code,
                    retry_after_seconds=self._retry_after(exc.headers),
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise YouTubeHttpError(
                    0,
                    f"network_{type(exc).__name__.lower()}",
                ) from None
        raise YouTubeHttpError(401, "invalid_credentials")

    def _oauth_access_token(self, *, force_refresh: bool) -> str:
        with self._token_lock:
            now = self._monotonic()
            if (
                not force_refresh
                and self._access_token
                and (
                    self._access_token_expires_monotonic <= 0.0
                    or now + 60.0 < self._access_token_expires_monotonic
                )
            ):
                return self._access_token
            if not self._credentials.refresh_token or not self._credentials.client_id:
                if self._access_token and not force_refresh:
                    return self._access_token
                raise YouTubeConfigurationError("usable YouTube OAuth credentials are required")
            form = {
                "client_id": self._credentials.client_id,
                "refresh_token": self._credentials.refresh_token,
                "grant_type": "refresh_token",
            }
            if self._credentials.client_secret:
                form["client_secret"] = self._credentials.client_secret
            request = urllib.request.Request(
                YOUTUBE_TOKEN_URL,
                data=urllib.parse.urlencode(form).encode("ascii"),
                headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                with self._urlopen(request, timeout=self._request_timeout_seconds) as response:
                    payload = self._read_json(response)
            except urllib.error.HTTPError as exc:
                payload = self._read_error_json(exc)
                raise YouTubeHttpError(int(exc.code), self._error_code(payload, exc.code)) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise YouTubeHttpError(0, f"network_{type(exc).__name__.lower()}") from None
            token = payload.get("access_token")
            if not isinstance(token, str) or not token:
                raise YouTubeHttpError(200, "token_refresh_response_invalid")
            try:
                expires_in = max(60.0, float(payload.get("expires_in", 3_600)))
            except (TypeError, ValueError, OverflowError):
                expires_in = 3_600.0
            self._access_token = token
            self._access_token_expires_monotonic = now + expires_in
            return token

    def _read_json(self, response: Any) -> Dict[str, Any]:
        raw = response.read(self._max_response_bytes + 1)
        if len(raw) > self._max_response_bytes:
            raise YouTubeHttpError(200, "http_response_too_large")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise YouTubeHttpError(200, "http_response_invalid_json") from None
        if not isinstance(payload, dict):
            raise YouTubeHttpError(200, "http_response_invalid_json")
        return payload

    def _read_error_json(self, error: urllib.error.HTTPError) -> Dict[str, Any]:
        try:
            raw = error.read(self._max_response_bytes + 1)
            if len(raw) > self._max_response_bytes:
                return {}
            payload = json.loads(raw.decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _error_code(payload: Mapping[str, Any], status: int) -> str:
        error = payload.get("error")
        if isinstance(error, str):
            return _diagnostic_code(error, f"http_{int(status)}")
        if isinstance(error, Mapping):
            details = error.get("errors")
            if isinstance(details, list) and details and isinstance(details[0], Mapping):
                reason = details[0].get("reason")
                if isinstance(reason, str) and reason:
                    return _diagnostic_code(reason, f"http_{int(status)}")
            reason = error.get("status")
            if isinstance(reason, str) and reason:
                return _diagnostic_code(reason, f"http_{int(status)}")
        return {
            400: "bad_request",
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            429: "rate_limit_exceeded",
        }.get(int(status), f"http_{int(status)}")

    @staticmethod
    def _retry_after(headers: Any) -> float:
        try:
            value = headers.get("Retry-After", "0") if headers is not None else "0"
            parsed = float(value)
            return parsed if math.isfinite(parsed) and parsed > 0.0 else 0.0
        except (AttributeError, TypeError, ValueError, OverflowError):
            return 0.0


@dataclass(frozen=True)
class YouTubeMessageResult:
    kind: str
    message: Optional[StreamSourceMessage] = None
    error_code: str = ""
    event_id: str = ""


class YouTubeLiveChatProtocol:
    """Pure YouTube resource validation, privacy hashing, and dedupe."""

    def __init__(
        self,
        viewer_hash_secret: bytes,
        *,
        max_command_chars: int = 512,
        max_command_bytes: int = 2_048,
        dedupe_capacity: int = 10_000,
        dedupe_ttl_seconds: float = 900.0,
    ) -> None:
        secret = bytes(viewer_hash_secret)
        if not 16 <= len(secret) <= 4_096:
            raise YouTubeConfigurationError("viewer hash secret must contain between 16 and 4096 bytes")
        self._viewer_hash_secret = secret
        self.max_command_chars = max(1, int(max_command_chars))
        self.max_command_bytes = max(1, int(max_command_bytes))
        self._message_ids = BoundedTtlDeduplicator(
            capacity=dedupe_capacity,
            ttl_seconds=dedupe_ttl_seconds,
        )

    def normalize(self, item: Any, *, received_monotonic: float) -> YouTubeMessageResult:
        if not isinstance(item, Mapping):
            return YouTubeMessageResult(kind="malformed", error_code="message_not_object")
        raw_event_id = item.get("id")
        snippet = item.get("snippet")
        if not isinstance(raw_event_id, str) or not raw_event_id or len(raw_event_id) > 512:
            return YouTubeMessageResult(kind="malformed", error_code="invalid_message_id")
        if not isinstance(snippet, Mapping):
            return YouTubeMessageResult(kind="malformed", error_code="invalid_message_snippet")
        message_type = snippet.get("type")
        if message_type == "chatEndedEvent":
            return YouTubeMessageResult(
                kind="ended",
                error_code="live_chat_ended",
                event_id=_safe_event_id(raw_event_id),
            )
        if message_type != "textMessageEvent":
            return YouTubeMessageResult(
                kind="ignored",
                error_code="non_text_event",
                event_id=_safe_event_id(raw_event_id),
            )
        author_channel_id = snippet.get("authorChannelId")
        text_details = snippet.get("textMessageDetails")
        command_text = text_details.get("messageText") if isinstance(text_details, Mapping) else None
        if not isinstance(author_channel_id, str) or not author_channel_id or len(author_channel_id) > 512:
            return YouTubeMessageResult(kind="malformed", error_code="invalid_chat_identity")
        if not isinstance(command_text, str):
            return YouTubeMessageResult(kind="malformed", error_code="invalid_chat_text")
        if len(command_text) > self.max_command_chars:
            return YouTubeMessageResult(kind="malformed", error_code="chat_text_too_long")
        try:
            encoded_text = command_text.encode("utf-8")
            encoded_identity = author_channel_id.encode("utf-8")
        except UnicodeEncodeError:
            return YouTubeMessageResult(kind="malformed", error_code="chat_text_invalid_unicode")
        if len(encoded_text) > self.max_command_bytes:
            return YouTubeMessageResult(kind="malformed", error_code="chat_text_too_long")
        if len(encoded_identity) > 1_024:
            return YouTubeMessageResult(kind="malformed", error_code="invalid_chat_identity")
        first_token = command_text.lstrip().split(maxsplit=1)[0].casefold() if command_text.strip() else ""
        if first_token not in _COMMAND_PREFIXES:
            return YouTubeMessageResult(kind="ignored", error_code="non_command_chat")
        if self._message_ids.seen_or_add(
            f"youtube:{raw_event_id}",
            now=float(received_monotonic),
        ):
            return YouTubeMessageResult(
                kind="duplicate",
                error_code="duplicate_chat_event",
                event_id=_safe_event_id(raw_event_id),
            )
        viewer_hash = hmac.new(
            self._viewer_hash_secret,
            encoded_identity,
            hashlib.sha256,
        ).hexdigest()
        published_at = snippet.get("publishedAt")
        if (
            not isinstance(published_at, str)
            or len(published_at) > 64
            or any(not 33 <= ord(character) <= 126 for character in published_at)
        ):
            published_at = None
        event_id = _safe_event_id(raw_event_id)
        return YouTubeMessageResult(
            kind="message",
            event_id=event_id,
            message=StreamSourceMessage(
                platform="youtube",
                delivery_id=event_id,
                event_id=event_id,
                viewer_hash=viewer_hash,
                command_text=command_text,
                received_monotonic=float(received_monotonic),
                published_at=published_at,
            ),
        )

    def dedupe_size(self) -> int:
        return len(self._message_ids)


class YouTubeLiveChatSource:
    """Background YouTube producer implementing the shared StreamPlatform."""

    def __init__(
        self,
        credentials: Optional[YouTubeCredentials] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
        client: Optional[YouTubeLiveChatClient] = None,
        video_id: str = "",
        queue_capacity: int = 256,
        accepting: bool = True,
        max_command_chars: int = 512,
        max_command_bytes: int = 2_048,
        dedupe_capacity: int = 10_000,
        dedupe_ttl_seconds: float = 900.0,
        backoff_base_seconds: float = 1.0,
        backoff_max_seconds: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
        random_value: Callable[[], float] = random.random,
    ) -> None:
        self._credentials = credentials if credentials is not None else YouTubeCredentials.from_env(env)
        self._client = client if client is not None else UrllibYouTubeLiveChatClient(self._credentials)
        requested_video = str(video_id or "").strip()
        if requested_video and _SAFE_VIDEO_ID.fullmatch(requested_video) is None:
            raise YouTubeConfigurationError("invalid configured YouTube video ID")
        if not requested_video and not self._credentials.can_oauth:
            raise YouTubeConfigurationError(
                "OAuth is required when no explicit YouTube video ID is configured"
            )
        self._video_id = requested_video
        self._buffer = BoundedStreamMessageBuffer(queue_capacity, accepting=False)
        self._protocol = YouTubeLiveChatProtocol(
            self._credentials.viewer_hash_secret,
            max_command_chars=max_command_chars,
            max_command_bytes=max_command_bytes,
            dedupe_capacity=dedupe_capacity,
            dedupe_ttl_seconds=dedupe_ttl_seconds,
        )
        self._backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self._backoff_max_seconds = max(self._backoff_base_seconds, float(backoff_max_seconds))
        self._monotonic = monotonic
        self._random_value = random_value

        self._lifecycle_lock = threading.Lock()
        self._phase_lock = threading.Lock()
        self._diagnostics_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._phase_accepting = bool(accepting)
        self._network_available = False
        self._stop_requested = threading.Event()
        self._counts: Counter[str] = Counter()
        self._diagnostics: Dict[str, Any] = {
            "youtube_connection_state": "stopped",
            "youtube_last_error": "",
            "youtube_worker_alive": False,
            "youtube_shutdown_timed_out": False,
            "youtube_reconnect_attempt": 0,
            "youtube_last_backoff_seconds": 0.0,
            "youtube_polling_interval_seconds": 0.0,
            "youtube_last_message_at": "",
            "youtube_discovery_mode": "explicit_video" if requested_video else "authenticated_active",
            "youtube_broadcast_selected": False,
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(video_configured={bool(self._video_id)}, "
            f"queue_capacity={self._buffer.capacity})"
        )

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_requested.clear()
            self._set_diagnostics(
                youtube_connection_state="starting",
                youtube_last_error="",
                youtube_shutdown_timed_out=False,
                youtube_reconnect_attempt=0,
                youtube_last_backoff_seconds=0.0,
                youtube_broadcast_selected=False,
            )
            self._thread = threading.Thread(
                target=self._thread_main,
                name="pvzrl-youtube-live-chat",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_seconds: float = 5.0) -> bool:
        timeout = max(0.0, float(timeout_seconds))
        self._stop_requested.set()
        self._set_network_available(False, reason="source_stopped", force_epoch=True)
        self._set_diagnostics(youtube_connection_state="stopping")
        with self._lifecycle_lock:
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        alive = bool(thread is not None and thread.is_alive())
        self._set_diagnostics(
            youtube_worker_alive=alive,
            youtube_shutdown_timed_out=alive,
            youtube_connection_state="shutdown_timeout" if alive else "stopped",
        )
        return not alive

    def drain_messages(self, max_items: Optional[int] = None) -> List[StreamSourceMessage]:
        return self._buffer.drain(max_items=max_items)

    def clear(self) -> int:
        return self._buffer.clear()

    def set_accepting(self, accepting: bool, *, reason: str = "phase_change") -> int:
        with self._phase_lock:
            self._phase_accepting = bool(accepting)
            effective_accepting = self._phase_accepting and self._network_available
            return self._buffer.set_accepting(effective_accepting, reason=reason)

    def get_diagnostics(self) -> Dict[str, Any]:
        with self._phase_lock:
            phase_accepting = bool(self._phase_accepting)
            network_available = bool(self._network_available)
        with self._diagnostics_lock:
            diagnostics = dict(self._diagnostics)
            messages_received = int(self._counts["messages_received"])
            diagnostics.update(
                {
                    "stream_source_platform": "youtube",
                    "stream_source_type": "youtube_live_chat_rest",
                    "stream_source_running": bool(diagnostics.get("youtube_worker_alive", False)),
                    "streamer_connection_state": str(
                        diagnostics.get("youtube_connection_state", "stopped") or "stopped"
                    ),
                    "streamer_connected": bool(network_available),
                    "streamer_last_message_at": str(
                        diagnostics.get("youtube_last_message_at", "") or ""
                    ),
                    "streamer_messages_received": messages_received,
                    "youtube_phase_accepting": phase_accepting,
                    "youtube_network_available": network_available,
                    "youtube_pages_received": int(self._counts["pages_received"]),
                    "youtube_messages_received": messages_received,
                    "youtube_messages_enqueued": int(self._counts["messages_enqueued"]),
                    "youtube_history_messages_synced": int(self._counts["history_messages_synced"]),
                    "youtube_duplicate_events": int(self._counts["duplicate_events"]),
                    "youtube_malformed_events": int(self._counts["malformed_events"]),
                    "youtube_ignored_events": int(self._counts["ignored_events"]),
                    "youtube_reconnects": int(self._counts["reconnects"]),
                    "youtube_discovery_attempts": int(self._counts["discovery_attempts"]),
                    "youtube_quota_failures": int(self._counts["quota_failures"]),
                    "youtube_auth_failures": int(self._counts["auth_failures"]),
                    "youtube_broadcast_end_events": int(self._counts["broadcast_end_events"]),
                    "youtube_dedupe_cache_size": int(self._protocol.dedupe_size()),
                }
            )
        diagnostics.update(self._buffer.diagnostics())
        return diagnostics

    def _thread_main(self) -> None:
        self._set_diagnostics(youtube_worker_alive=True)
        try:
            self._run()
        except Exception as exc:
            self._set_network_available(False, reason="youtube_failed")
            self._set_diagnostics(
                youtube_connection_state="failed",
                youtube_last_error=_safe_exception_code(exc),
            )
        finally:
            self._set_network_available(False, reason="youtube_stopped")
            self._set_diagnostics(youtube_worker_alive=False)

    def _run(self) -> None:
        selection: Optional[YouTubeLiveChatSelection] = None
        page_token = ""
        initial_sync = True
        reconnect_attempt = 0
        while not self._stop_requested.is_set():
            try:
                if selection is None:
                    self._increment("discovery_attempts")
                    self._set_diagnostics(youtube_connection_state="discovering")
                    selection = self._client.discover_live_chat(video_id=self._video_id)
                    page_token = ""
                    initial_sync = True
                    self._set_diagnostics(
                        youtube_broadcast_selected=True,
                        youtube_discovery_mode=selection.discovery_mode,
                    )
                self._set_diagnostics(youtube_connection_state="connecting")
                page = self._client.list_messages(selection, page_token=page_token)
                self._increment("pages_received")
                if page.offline_at:
                    raise YouTubeHttpError(410, "live_chat_ended")
                now = self._monotonic()
                _, gate_epoch = self._buffer.gate_snapshot()
                for item in page.items:
                    result = self._protocol.normalize(item, received_monotonic=now)
                    if result.kind == "ended":
                        raise YouTubeHttpError(410, result.error_code or "live_chat_ended")
                    if initial_sync:
                        self._increment("history_messages_synced")
                        continue
                    if result.kind == "message" and result.message is not None:
                        self._increment("messages_received")
                        if self._buffer.publish(result.message, gate_epoch=gate_epoch):
                            self._increment("messages_enqueued")
                        self._set_diagnostics(
                            youtube_last_message_at=str(result.message.published_at or "")[:64]
                        )
                    elif result.kind == "duplicate":
                        self._increment("duplicate_events")
                    elif result.kind == "malformed":
                        self._increment("malformed_events")
                        self._set_diagnostics(youtube_last_error=result.error_code)
                    else:
                        self._increment("ignored_events")
                page_token = page.next_page_token
                initial_sync = False
                reconnect_attempt = 0
                self._set_network_available(True, reason="youtube_connected")
                self._set_diagnostics(
                    youtube_connection_state="connected",
                    youtube_last_error="",
                    youtube_reconnect_attempt=0,
                    youtube_last_backoff_seconds=0.0,
                    youtube_polling_interval_seconds=float(page.polling_interval_seconds),
                )
                if self._stop_requested.wait(max(0.0, float(page.polling_interval_seconds))):
                    break
                continue
            except YouTubeConfigurationError as exc:
                self._buffer.clear()
                self._set_network_available(False, reason="youtube_configuration_error")
                self._set_diagnostics(
                    youtube_connection_state="configuration_error",
                    youtube_last_error=_safe_exception_code(exc),
                )
                return
            except YouTubeHttpError as exc:
                self._buffer.clear()
                self._set_network_available(False, reason="youtube_disconnected")
                code = _diagnostic_code(exc.code, "youtube_http_error")
                if code in _AUTH_ERROR_CODES or exc.status == 401:
                    self._increment("auth_failures")
                    self._set_diagnostics(
                        youtube_connection_state="auth_failed",
                        youtube_last_error=code,
                    )
                    return
                if code in _QUOTA_ERROR_CODES:
                    self._increment("quota_failures")
                    self._set_diagnostics(
                        youtube_connection_state="quota_exhausted",
                        youtube_last_error=code,
                    )
                    return
                if code in _ENDED_ERROR_CODES:
                    self._increment("broadcast_end_events")
                    self._set_diagnostics(
                        youtube_connection_state="ended",
                        youtube_last_error=code,
                    )
                    return
                if code == "live_chat_disabled":
                    self._set_diagnostics(
                        youtube_connection_state="chat_disabled",
                        youtube_last_error=code,
                    )
                    return
                if code == "multiple_active_broadcasts":
                    self._set_diagnostics(
                        youtube_connection_state="configuration_error",
                        youtube_last_error=code,
                    )
                    return
                waiting_for_broadcast = code in {"broadcast_not_found", "broadcast_not_live"}
                retryable_rate_limit = code == "rate_limit_exceeded"
                if waiting_for_broadcast:
                    selection = None
                    page_token = ""
                    initial_sync = True
                elif (
                    not retryable_rate_limit
                    and exc.status not in {0, 408, 409, 425, 429}
                    and not 500 <= exc.status <= 599
                ):
                    self._set_diagnostics(
                        youtube_connection_state="failed",
                        youtube_last_error=code,
                    )
                    return
                self._increment("reconnects")
                delay = max(exc.retry_after_seconds, self._backoff_delay(reconnect_attempt))
                reconnect_attempt += 1
                self._set_diagnostics(
                    youtube_connection_state="waiting_for_broadcast" if waiting_for_broadcast else "backoff",
                    youtube_last_error=code,
                    youtube_reconnect_attempt=reconnect_attempt,
                    youtube_last_backoff_seconds=delay,
                )
                if self._stop_requested.wait(delay):
                    break

    def _backoff_delay(self, attempt: int) -> float:
        raw = min(
            self._backoff_max_seconds,
            self._backoff_base_seconds * (2 ** min(16, int(attempt))),
        )
        jitter = 0.5 + max(0.0, min(1.0, float(self._random_value())))
        return min(self._backoff_max_seconds, raw * jitter)

    def _set_network_available(
        self,
        available: bool,
        *,
        reason: str,
        force_epoch: bool = False,
    ) -> int:
        with self._phase_lock:
            changed = self._network_available != bool(available)
            self._network_available = bool(available)
            if not changed and not force_epoch:
                return self._buffer.clear() if not available else 0
            effective_accepting = self._phase_accepting and self._network_available
            return self._buffer.set_accepting(effective_accepting, reason=reason)

    def _increment(self, key: str, amount: int = 1) -> None:
        with self._diagnostics_lock:
            self._counts[str(key)] += int(amount)

    def _set_diagnostics(self, **values: Any) -> None:
        with self._diagnostics_lock:
            self._diagnostics.update({str(key): value for key, value in values.items()})


def _safe_exception_code(exc: BaseException) -> str:
    if isinstance(exc, YouTubeHttpError):
        return _diagnostic_code(exc.code, "youtube_http_error")
    if isinstance(exc, YouTubeConfigurationError):
        message = str(exc).lower()
        if "oauth" in message:
            return "oauth_configuration_error"
        if "video id" in message:
            return "video_id_configuration_error"
        if "viewer hash" in message:
            return "viewer_hash_configuration_error"
        return "configuration_error"
    return _diagnostic_code(type(exc).__name__.lower(), "youtube_error")


__all__ = [
    "UrllibYouTubeLiveChatClient",
    "YouTubeConfigurationError",
    "YouTubeCredentials",
    "YouTubeHttpError",
    "YouTubeLiveChatClient",
    "YouTubeLiveChatPage",
    "YouTubeLiveChatProtocol",
    "YouTubeLiveChatSelection",
    "YouTubeLiveChatSource",
    "YouTubeMessageResult",
]
