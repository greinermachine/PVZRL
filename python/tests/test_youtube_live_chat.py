"""Bridge-free tests for the YouTube Streamer platform adapter."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import threading
import time
import urllib.error
import urllib.parse
from collections import deque
from typing import Any, Deque, Mapping, Optional

import pytest

from pvzrl.streamer.commands import ViewerCommandController
from pvzrl.streamer.platform import build_stream_platform_source
from pvzrl.streamer.twitch import TwitchCredentials, TwitchEventSubProtocol
from pvzrl.streamer.youtube import (
    UrllibYouTubeLiveChatClient,
    YouTubeConfigurationError,
    YouTubeCredentials,
    YouTubeHttpError,
    YouTubeLiveChatPage,
    YouTubeLiveChatProtocol,
    YouTubeLiveChatSelection,
    YouTubeLiveChatSource,
)


HASH_SECRET = b"test-only-youtube-viewer-hash-secret"
API_KEY = "test-api-key-never-log"
ACCESS_TOKEN = "test-access-token-never-log"


def _credentials(
    *,
    api_key: str = API_KEY,
    access_token: str = "",
    refresh_token: str = "",
    client_id: str = "",
    client_secret: str = "",
) -> YouTubeCredentials:
    return YouTubeCredentials(
        api_key=api_key,
        access_token=access_token,
        refresh_token=refresh_token,
        client_id=client_id,
        client_secret=client_secret,
        viewer_hash_secret=HASH_SECRET,
    )


def _message(
    message_id: str,
    text: str = "!slot 3 6 10",
    *,
    author_id: str = "youtube-channel-42",
    message_type: str = "textMessageEvent",
    published_at: str = "2026-08-30T12:00:00Z",
) -> dict[str, Any]:
    snippet: dict[str, Any] = {
        "type": message_type,
        "publishedAt": published_at,
    }
    if message_type == "textMessageEvent":
        snippet.update(
            {
                "authorChannelId": author_id,
                "textMessageDetails": {"messageText": text},
            }
        )
    return {"id": message_id, "snippet": snippet}


def _twitch_frame(text: str) -> str:
    return json.dumps(
        {
            "metadata": {
                "message_id": "twitch-delivery-1",
                "message_type": "notification",
                "message_timestamp": "2026-08-30T12:00:00Z",
                "subscription_type": "channel.chat.message",
                "subscription_version": "1",
            },
            "payload": {
                "subscription": {
                    "type": "channel.chat.message",
                    "version": "1",
                    "condition": {
                        "broadcaster_user_id": "broadcaster-1",
                        "user_id": "reader-1",
                    },
                },
                "event": {
                    "broadcaster_user_id": "broadcaster-1",
                    "chatter_user_id": "shared-viewer-id",
                    "message_id": "twitch-message-1",
                    "message": {"text": text},
                },
            },
        }
    )


def _wait_until(predicate: Any, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate(), "condition did not become true before timeout"


class _FakeClient:
    def __init__(self, discoveries: Any, pages: Any) -> None:
        self.discoveries: Deque[Any] = deque(discoveries)
        self.pages: Deque[Any] = deque(pages)
        self.discovery_video_ids: list[str] = []
        self.page_tokens: list[str] = []

    def discover_live_chat(self, *, video_id: str = "") -> YouTubeLiveChatSelection:
        self.discovery_video_ids.append(video_id)
        result = self.discoveries.popleft()
        if isinstance(result, BaseException):
            raise result
        return result

    def list_messages(
        self,
        selection: YouTubeLiveChatSelection,
        *,
        page_token: str = "",
    ) -> YouTubeLiveChatPage:
        assert selection.live_chat_id == "chat-1"
        self.page_tokens.append(page_token)
        result = self.pages.popleft()
        if isinstance(result, BaseException):
            raise result
        return result


class _Response:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.raw = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def read(self, maximum: int = -1) -> bytes:
        return self.raw if maximum < 0 else self.raw[:maximum]


class _UrlOpenQueue:
    def __init__(self, *results: Any) -> None:
        self.results: Deque[Any] = deque(results)
        self.requests: list[Any] = []

    def __call__(self, request: Any, *, timeout: float) -> Any:
        assert timeout > 0.0
        self.requests.append(request)
        result = self.results.popleft()
        if isinstance(result, BaseException):
            raise result
        return result


def _selection() -> YouTubeLiveChatSelection:
    return YouTubeLiveChatSelection(
        video_id="video-1",
        live_chat_id="chat-1",
        discovery_mode="explicit_video",
        auth_mode="api_key",
    )


def test_youtube_normalizes_privately_and_deduplicates_message_ids() -> None:
    protocol = YouTubeLiveChatProtocol(HASH_SECRET)
    result = protocol.normalize(_message("message-1"), received_monotonic=12.5)
    assert result.kind == "message"
    assert result.message is not None
    assert result.message.platform == "youtube"
    assert result.message.command_text == "!slot 3 6 10"
    assert result.message.viewer_hash == hmac.new(
        HASH_SECRET,
        b"youtube-channel-42",
        hashlib.sha256,
    ).hexdigest()
    assert "youtube-channel-42" not in repr(result.message)
    duplicate = protocol.normalize(_message("message-1"), received_monotonic=13.0)
    assert duplicate.kind == "duplicate"
    assert protocol.normalize(
        _message("deleted-1", message_type="tombstone"),
        received_monotonic=14.0,
    ).kind == "ignored"
    assert protocol.normalize(
        _message("plain-chat-1", "this is not a viewer command"),
        received_monotonic=15.0,
    ).kind == "ignored"
    assert protocol.normalize(
        _message("malformed-1", author_id=""),
        received_monotonic=16.0,
    ).kind == "malformed"


def test_twitch_and_youtube_feed_the_same_command_pipeline() -> None:
    text = "!plant sunflower 6 10"
    twitch_protocol = TwitchEventSubProtocol(
        TwitchCredentials(
            client_id="client-1",
            access_token="token-1",
            broadcaster_user_id="broadcaster-1",
            eventsub_user_id="reader-1",
            viewer_hash_secret=HASH_SECRET,
        )
    )
    twitch_result = twitch_protocol.parse(_twitch_frame(text), received_monotonic=1.0)
    youtube_result = YouTubeLiveChatProtocol(HASH_SECRET).normalize(
        _message("youtube-message-1", text, author_id="shared-viewer-id"),
        received_monotonic=1.0,
    )
    assert twitch_result.message is not None
    assert youtube_result.message is not None
    twitch_controller = ViewerCommandController()
    youtube_controller = ViewerCommandController()
    assert twitch_controller.parser.parse(twitch_result.message.command_text) == youtube_controller.parser.parse(
        youtube_result.message.command_text
    )
    assert twitch_result.message.viewer_hash == youtube_result.message.viewer_hash


def test_youtube_source_syncs_history_then_publishes_next_page_in_order() -> None:
    client = _FakeClient(
        [_selection()],
        [
            YouTubeLiveChatPage((_message("history-1"),), "page-1", 0.001),
            YouTubeLiveChatPage(
                (
                    _message("history-1"),
                    _message("new-1", "!slot 1 1 1"),
                    _message("new-2", "!fuse 6 10"),
                ),
                "page-2",
                60.0,
            ),
        ],
    )
    source = YouTubeLiveChatSource(
        _credentials(),
        client=client,
        video_id="video-1",
        accepting=True,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
    )
    source.start()
    _wait_until(lambda: source.get_diagnostics()["youtube_messages_enqueued"] == 2)
    messages = source.drain_messages()
    assert [message.event_id for message in messages] == ["new-1", "new-2"]
    assert [message.command_text for message in messages] == ["!slot 1 1 1", "!fuse 6 10"]
    diagnostics = source.get_diagnostics()
    assert diagnostics["youtube_history_messages_synced"] == 1
    assert diagnostics["youtube_duplicate_events"] == 1
    assert diagnostics["streamer_connection_state"] == "connected"
    assert diagnostics["streamer_connected"] is True
    assert client.page_tokens == ["", "page-1"]
    assert source.stop(timeout_seconds=1.0)
    assert source.get_diagnostics()["youtube_worker_alive"] is False


def test_youtube_waits_for_then_discovers_active_broadcast() -> None:
    client = _FakeClient(
        [YouTubeHttpError(409, "broadcastNotLive"), _selection()],
        [YouTubeLiveChatPage((), "page-1", 60.0)],
    )
    source = YouTubeLiveChatSource(
        _credentials(),
        client=client,
        video_id="video-1",
        accepting=True,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
    )
    source.start()
    _wait_until(lambda: source.get_diagnostics()["youtube_connection_state"] == "connected")
    assert source.get_diagnostics()["youtube_discovery_attempts"] == 2
    assert source.get_diagnostics()["youtube_reconnects"] == 1
    assert source.stop(timeout_seconds=1.0)


def test_youtube_retries_transient_http_and_rate_limit_errors() -> None:
    client = _FakeClient(
        [_selection()],
        [
            YouTubeHttpError(500, "backendError"),
            YouTubeHttpError(403, "rateLimitExceeded", retry_after_seconds=0.0),
            YouTubeLiveChatPage((), "page-1", 60.0),
        ],
    )
    source = YouTubeLiveChatSource(
        _credentials(),
        client=client,
        video_id="video-1",
        accepting=True,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
    )
    source.start()
    _wait_until(lambda: source.get_diagnostics()["youtube_connection_state"] == "connected")
    diagnostics = source.get_diagnostics()
    assert diagnostics["youtube_reconnects"] == 2
    assert diagnostics["youtube_last_error"] == ""
    assert source.stop(timeout_seconds=1.0)


@pytest.mark.parametrize(
    ("failure", "expected_state", "counter"),
    [
        (YouTubeHttpError(401, "unauthorized"), "auth_failed", "youtube_auth_failures"),
        (YouTubeHttpError(403, "quotaExceeded"), "quota_exhausted", "youtube_quota_failures"),
        (YouTubeHttpError(403, "liveChatDisabled"), "chat_disabled", None),
        (YouTubeHttpError(410, "liveChatEnded"), "ended", "youtube_broadcast_end_events"),
    ],
)
def test_youtube_terminal_failures_are_redacted_and_nonblocking(
    failure: YouTubeHttpError,
    expected_state: str,
    counter: Optional[str],
) -> None:
    client = _FakeClient([_selection()], [failure])
    source = YouTubeLiveChatSource(
        _credentials(),
        client=client,
        video_id="video-1",
        accepting=True,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
    )
    source.start()
    _wait_until(lambda: source.get_diagnostics()["youtube_connection_state"] == expected_state)
    diagnostics = source.get_diagnostics()
    if counter is not None:
        assert diagnostics[counter] == 1
    serialized = json.dumps(diagnostics)
    assert API_KEY not in serialized
    assert ACCESS_TOKEN not in serialized
    assert source.stop(timeout_seconds=1.0)


def test_youtube_offline_page_terminates_without_replaying_history() -> None:
    client = _FakeClient(
        [_selection()],
        [YouTubeLiveChatPage((_message("history-1"),), "page-1", 1.0, offline_at="2026-08-30T12:01:00Z")],
    )
    source = YouTubeLiveChatSource(
        _credentials(),
        client=client,
        video_id="video-1",
        accepting=True,
    )
    source.start()
    _wait_until(lambda: source.get_diagnostics()["youtube_connection_state"] == "ended")
    assert source.drain_messages() == []
    assert source.stop(timeout_seconds=1.0)


def test_youtube_credentials_and_discovery_fail_closed() -> None:
    with pytest.raises(YouTubeConfigurationError, match="API key or OAuth"):
        YouTubeCredentials(viewer_hash_secret=HASH_SECRET)
    with pytest.raises(YouTubeConfigurationError, match="OAuth is required"):
        YouTubeLiveChatSource(_credentials(), video_id="")


def test_youtube_factory_requires_named_values_and_builds_source() -> None:
    config = {
        "streamer_platform": "youtube",
        "streamer_command_queue_capacity": 8,
        "streamer_message_max_chars": 256,
        "streamer_youtube_api_key_env": "YT_KEY",
        "streamer_youtube_access_token_env": "YT_ACCESS",
        "streamer_youtube_refresh_token_env": "YT_REFRESH",
        "streamer_youtube_client_id_env": "YT_CLIENT",
        "streamer_youtube_client_secret_env": "YT_SECRET",
        "streamer_youtube_video_id": "video-1",
        "streamer_viewer_hash_secret_env": "VIEWER_SECRET",
    }
    with pytest.raises(SystemExit, match="streamer_youtube_environment_missing"):
        build_stream_platform_source(config, env={})
    source = build_stream_platform_source(
        config,
        env={"YT_KEY": API_KEY, "VIEWER_SECRET": HASH_SECRET.decode("ascii")},
    )
    assert isinstance(source, YouTubeLiveChatSource)
    assert source.get_diagnostics()["stream_source_platform"] == "youtube"


def test_rest_client_discovers_explicit_video_and_tracks_page_token_interval() -> None:
    urlopen = _UrlOpenQueue(
        _Response(
            {
                "items": [
                    {
                        "id": "video-1",
                        "liveStreamingDetails": {"activeLiveChatId": "chat-1"},
                    }
                ]
            }
        ),
        _Response(
            {
                "items": [_message("new-1")],
                "nextPageToken": "page-2",
                "pollingIntervalMillis": 2750,
            }
        ),
    )
    client = UrllibYouTubeLiveChatClient(_credentials(), urlopen=urlopen)
    selection = client.discover_live_chat(video_id="video-1")
    page = client.list_messages(selection, page_token="page-1")
    assert selection.live_chat_id == "chat-1"
    assert selection.discovery_mode == "explicit_video"
    assert page.next_page_token == "page-2"
    assert page.polling_interval_seconds == pytest.approx(2.75)
    first_query = urllib.parse.parse_qs(urllib.parse.urlparse(urlopen.requests[0].full_url).query)
    second_query = urllib.parse.parse_qs(urllib.parse.urlparse(urlopen.requests[1].full_url).query)
    assert first_query["id"] == ["video-1"]
    assert second_query["pageToken"] == ["page-1"]


def test_rest_client_uses_oauth_active_discovery_and_refreshes_in_memory() -> None:
    urlopen = _UrlOpenQueue(
        _Response({"access_token": "refreshed-access-token", "expires_in": 3600}),
        _Response(
            {
                "items": [
                    {
                        "id": "video-1",
                        "snippet": {"liveChatId": "chat-1"},
                        "status": {"lifeCycleStatus": "live"},
                    }
                ]
            }
        ),
    )
    credentials = _credentials(
        api_key="",
        refresh_token="refresh-token-never-log",
        client_id="client-id-never-log",
        client_secret="client-secret-never-log",
    )
    client = UrllibYouTubeLiveChatClient(credentials, urlopen=urlopen)
    selection = client.discover_live_chat()
    assert selection.discovery_mode == "authenticated_active"
    assert urlopen.requests[0].method == "POST"
    assert urlopen.requests[1].get_header("Authorization") == "Bearer refreshed-access-token"
    query = urllib.parse.parse_qs(urllib.parse.urlparse(urlopen.requests[1].full_url).query)
    assert query["broadcastStatus"] == ["active"]
    assert "mine" not in query


def test_rest_client_refreshes_an_expired_access_token_and_retries_once() -> None:
    unauthorized = urllib.error.HTTPError(
        "https://redacted.invalid",
        401,
        "Unauthorized",
        {},
        io.BytesIO(
            json.dumps({"error": {"errors": [{"reason": "invalidCredentials"}]}}).encode(
                "utf-8"
            )
        ),
    )
    urlopen = _UrlOpenQueue(
        unauthorized,
        _Response({"access_token": "replacement-access-token", "expires_in": 3600}),
        _Response(
            {
                "items": [
                    {
                        "id": "video-1",
                        "snippet": {"liveChatId": "chat-1"},
                        "status": {"lifeCycleStatus": "live"},
                    }
                ]
            }
        ),
    )
    client = UrllibYouTubeLiveChatClient(
        _credentials(
            api_key="",
            access_token="expired-access-token",
            refresh_token="refresh-token-never-log",
            client_id="client-id-never-log",
        ),
        urlopen=urlopen,
    )
    selection = client.discover_live_chat()
    assert selection.live_chat_id == "chat-1"
    assert urlopen.requests[0].get_header("Authorization") == "Bearer expired-access-token"
    assert urlopen.requests[1].method == "POST"
    assert urlopen.requests[2].get_header("Authorization") == "Bearer replacement-access-token"


def test_rest_client_classifies_quota_without_leaking_credentials() -> None:
    body = io.BytesIO(
        json.dumps({"error": {"errors": [{"reason": "quotaExceeded"}]}}).encode("utf-8")
    )
    error = urllib.error.HTTPError(
        "https://redacted.invalid",
        403,
        "Forbidden",
        {},
        body,
    )
    client = UrllibYouTubeLiveChatClient(
        _credentials(),
        urlopen=_UrlOpenQueue(error),
    )
    with pytest.raises(YouTubeHttpError) as captured:
        client.discover_live_chat(video_id="video-1")
    assert captured.value.code == "quota_exceeded"
    assert API_KEY not in str(captured.value)
