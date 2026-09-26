"""Streamer platform selection at the external chat/source boundary.

This factory is the only place where the authoritative Streamer V1 runtime
chooses Twitch, YouTube, or deterministic local input.  Every returned source
implements the same ``StreamPlatform`` lifecycle and emits the same normalized
privacy-safe viewer-message type.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from pvzrl.streamer.source import (
    DeterministicStreamCommandSource,
    ScriptedStreamSourceRecord,
    StreamPlatform,
)


SUPPORTED_STREAMER_PLATFORMS = ("twitch", "youtube", "mock")


def build_stream_platform_source(
    config: Mapping[str, Any],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> StreamPlatform:
    """Build one source adapter without starting network or worker activity."""

    values = os.environ if env is None else env
    platform = str(config.get("streamer_platform", "twitch") or "twitch").strip().lower()
    capacity = int(config.get("streamer_command_queue_capacity", 256) or 256)
    max_chars = int(config.get("streamer_message_max_chars", 256) or 256)
    if platform == "twitch":
        return _build_twitch_source(config, values, capacity=capacity, max_chars=max_chars)
    if platform == "youtube":
        return _build_youtube_source(config, values, capacity=capacity, max_chars=max_chars)
    if platform == "mock":
        return _build_mock_source(config, values, capacity=capacity, max_chars=max_chars)
    raise SystemExit(f"blocked_reason=invalid_streamer_platform: {platform}")


def _build_twitch_source(
    config: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    capacity: int,
    max_chars: int,
) -> StreamPlatform:
    from pvzrl.streamer.twitch import TwitchCredentials, TwitchEventSubSource

    env_names = {
        "client_id": str(config.get("streamer_twitch_client_id_env") or ""),
        "access_token": str(config.get("streamer_twitch_access_token_env") or ""),
        "broadcaster_user_id": str(config.get("streamer_twitch_broadcaster_id_env") or ""),
        "eventsub_user_id": str(config.get("streamer_twitch_user_id_env") or ""),
        "viewer_hash_secret": str(config.get("streamer_viewer_hash_secret_env") or ""),
    }
    required = ("client_id", "access_token", "broadcaster_user_id", "viewer_hash_secret")
    missing = [
        env_names[key] or f"<{key}_env>"
        for key in required
        if not env_names[key] or not env.get(env_names[key])
    ]
    if missing:
        raise SystemExit(
            "blocked_reason=streamer_twitch_environment_missing: set " + ",".join(missing)
        )
    credentials = TwitchCredentials(
        client_id=env[env_names["client_id"]],
        access_token=env[env_names["access_token"]],
        broadcaster_user_id=env[env_names["broadcaster_user_id"]],
        eventsub_user_id=(
            env.get(env_names["eventsub_user_id"], "")
            if env_names["eventsub_user_id"]
            else ""
        ),
        viewer_hash_secret=env[env_names["viewer_hash_secret"]].encode("utf-8"),
    )
    return TwitchEventSubSource(
        credentials,
        queue_capacity=capacity,
        accepting=False,
        max_command_chars=max_chars,
    )


def _build_youtube_source(
    config: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    capacity: int,
    max_chars: int,
) -> StreamPlatform:
    from pvzrl.streamer.youtube import YouTubeConfigurationError, YouTubeCredentials, YouTubeLiveChatSource

    env_names = {
        "api_key": str(config.get("streamer_youtube_api_key_env") or ""),
        "access_token": str(config.get("streamer_youtube_access_token_env") or ""),
        "refresh_token": str(config.get("streamer_youtube_refresh_token_env") or ""),
        "client_id": str(config.get("streamer_youtube_client_id_env") or ""),
        "client_secret": str(config.get("streamer_youtube_client_secret_env") or ""),
        "viewer_hash_secret": str(config.get("streamer_viewer_hash_secret_env") or ""),
    }
    secret_name = env_names["viewer_hash_secret"]
    if not secret_name or not env.get(secret_name):
        raise SystemExit(
            "blocked_reason=streamer_youtube_environment_missing: set "
            + (secret_name or "<viewer_hash_secret_env>")
        )
    credential_values = {
        key: env.get(name, "") if name else ""
        for key, name in env_names.items()
        if key != "viewer_hash_secret"
    }
    if not any(
        credential_values[key]
        for key in ("api_key", "access_token", "refresh_token")
    ):
        configured_names = [
            env_names[key]
            for key in ("api_key", "access_token", "refresh_token")
            if env_names[key]
        ]
        raise SystemExit(
            "blocked_reason=streamer_youtube_environment_missing: set_one_of="
            + ",".join(configured_names or ("<youtube_auth_env>",))
        )
    try:
        credentials = YouTubeCredentials(
            api_key=credential_values["api_key"],
            access_token=credential_values["access_token"],
            refresh_token=credential_values["refresh_token"],
            client_id=credential_values["client_id"],
            client_secret=credential_values["client_secret"],
            viewer_hash_secret=env[secret_name].encode("utf-8"),
        )
        return YouTubeLiveChatSource(
            credentials,
            video_id=str(config.get("streamer_youtube_video_id") or ""),
            queue_capacity=capacity,
            accepting=False,
            max_command_chars=max_chars,
        )
    except YouTubeConfigurationError as exc:
        raise SystemExit(
            "blocked_reason=invalid_streamer_youtube_configuration: " + str(exc)
        ) from exc


def _build_mock_source(
    config: Mapping[str, Any],
    env: Mapping[str, str],
    *,
    capacity: int,
    max_chars: int,
) -> StreamPlatform:
    mock_path = Path(str(config.get("streamer_mock_script") or ""))
    if not mock_path.is_file():
        raise SystemExit(f"blocked_reason=streamer_mock_script_missing: {mock_path}")
    max_mock_bytes = 16 * 1024 * 1024
    if mock_path.stat().st_size > max_mock_bytes:
        raise SystemExit(
            "blocked_reason=invalid_streamer_mock_script: "
            f"path={mock_path} reason=script_byte_limit_exceeded"
        )
    records = []
    secret_env_name = str(config.get("streamer_viewer_hash_secret_env") or "")
    secret_text = env.get(secret_env_name, "") if secret_env_name else ""
    try:
        with mock_path.open("r", encoding="utf-8") as handle:
            line_number = 0
            while True:
                raw_line = handle.readline(4_097)
                if raw_line == "":
                    break
                line_number += 1
                if line_number > 100_000:
                    raise ValueError("script_record_limit_exceeded")
                if len(raw_line) > 4_096 or (
                    len(raw_line) == 4_096 and not raw_line.endswith("\n")
                ):
                    raise ValueError(f"line_{line_number}_too_long")
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                payload = json.loads(stripped)
                if not isinstance(payload, dict):
                    raise ValueError(f"line_{line_number}_must_be_object")
                allowed = {
                    "command",
                    "viewer_hash",
                    "local_viewer_id",
                    "delivery_id",
                    "event_id",
                    "published_at",
                }
                unexpected = sorted(str(key) for key in payload if str(key) not in allowed)
                if unexpected:
                    raise ValueError(
                        f"line_{line_number}_unexpected_fields={','.join(unexpected)}"
                    )
                command = payload.get("command")
                if not isinstance(command, str):
                    raise ValueError(f"line_{line_number}_command_required")
                local_viewer_id = payload.get("local_viewer_id", "")
                viewer_hash = payload.get("viewer_hash", "")
                if local_viewer_id and not secret_text:
                    raise ValueError(
                        f"line_{line_number}_local_viewer_id_requires="
                        f"{secret_env_name or '<viewer_hash_secret_env>'}"
                    )
                records.append(
                    ScriptedStreamSourceRecord(
                        command_text=command,
                        viewer_hash=str(viewer_hash or ""),
                        local_viewer_id=str(local_viewer_id or ""),
                        delivery_id=str(payload.get("delivery_id") or ""),
                        event_id=str(payload.get("event_id") or ""),
                        published_at=(
                            str(payload.get("published_at"))
                            if payload.get("published_at") is not None
                            else None
                        ),
                    )
                )
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise SystemExit(
            "blocked_reason=invalid_streamer_mock_script: "
            f"path={mock_path} reason={exc}"
        ) from exc
    return DeterministicStreamCommandSource(
        records,
        viewer_hash_secret=secret_text.encode("utf-8") if secret_text else None,
        queue_capacity=capacity,
        accepting=False,
        max_command_chars=max_chars,
    )


__all__ = ["SUPPORTED_STREAMER_PLATFORMS", "build_stream_platform_source"]
