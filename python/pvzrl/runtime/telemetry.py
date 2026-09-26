"""Low-overhead, compatibility-preserving telemetry writers.

Live status is a latest-state artifact, not an event log.  Ordinary updates may
therefore be coalesced, while state transitions and terminal/failure evidence
must be written immediately.  Event streams such as episode JSONL remain
append-only and are never passed through this writer.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Hashable, Iterable, Mapping, Optional, Tuple


DEFAULT_LIVE_STATUS_INTERVAL_SECONDS = 0.5
LIVE_STATUS_SCHEMA_VERSION = 2
DEFAULT_RECENT_EVENT_LIMIT = 24

_SIGNIFICANT_KEYS = (
    "mode",
    "run_mode",
    "status",
    "health",
    "state",
    "blocked_reason",
    "last_error",
    "done_reason",
    "terminal_reason",
    "last_result",
    "latest_terminal_result",
    "current_level",
    "frontier_level",
    "current_attempt",
    "episode",
    "episode_index",
    "current_episode",
    "current_wave",
    "wave",
    "max_wave",
    "screenState",
    "terminalHint",
    "post_win_blocked_reason",
    "post_win_decision",
    "post_win_transition_allowed",
    "post_win_active",
    "post_win_last_state",
    "timeout_classification",
    "soft_timeout_reached",
    "rewardScreenVisible",
    "unlockScreenVisible",
    "seedSelectionActive",
)

_SIGNIFICANT_NESTED_PATHS = (
    ("gameplay", "wave"),
    ("gameplay", "screen_state"),
    ("gameplay", "gameplay_ready"),
    ("agent", "episode"),
    ("adventure", "state"),
    ("adventure", "screenState"),
    ("adventure", "current_level"),
    ("adventure", "current_attempt"),
)

_FORCED_STATUS_VALUES = frozenset(
    {
        "blocked",
        "complete",
        "completed",
        "dead",
        "error",
        "failed",
        "failure",
        "finished",
        "stopped",
        "timeout",
    }
)


def _hashable(value: Any) -> Hashable:
    """Return a stable, cheap token for the small values selected below."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _hashable(item)) for key, item in value.items()))
    return str(value)


def live_status_significant_state(*sources: Optional[Mapping[str, Any]]) -> Tuple[Hashable, ...]:
    """Build the state-change token shared by Adventure Generalist writers.

    Step counters, rewards, sun, and action diagnostics are intentionally not
    included: they are refreshed on the interval.  Lifecycle, screen, episode,
    level, wave, terminal, and blocked state changes bypass the interval.
    """

    token = []
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        token.extend((key, _hashable(source.get(key))) for key in _SIGNIFICANT_KEYS if key in source)
        for path in _SIGNIFICANT_NESTED_PATHS:
            value: Any = source
            for part in path:
                if not isinstance(value, Mapping) or part not in value:
                    value = None
                    break
                value = value[part]
            if value is not None:
                token.append((".".join(path), _hashable(value)))
    return tuple(token)


def live_status_requires_immediate_write(payload: Mapping[str, Any]) -> bool:
    """Return whether a payload contains terminal, timeout, or freeze evidence."""

    status = str(payload.get("status") or "").strip().lower()
    if status in _FORCED_STATUS_VALUES:
        return True
    if str(payload.get("last_error") or "").strip():
        return True
    evidence = " ".join(
        str(payload.get(key) or "").strip().lower()
        for key in ("state", "done_reason", "terminal_reason", "blocked_reason")
    )
    return any(marker in evidence for marker in ("blocked", "complete", "error", "fail", "freeze", "timeout"))


def _lookup(payload: Mapping[str, Any], *paths: str, default: Any = None) -> Any:
    for path in paths:
        value: Any = payload
        for part in path.split("."):
            if not isinstance(value, Mapping) or part not in value:
                value = None
                break
            value = value[part]
        if value is not None and value != "":
            return value
    return default


def _optional_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _utc_iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_live_status_payload(
    payload: Mapping[str, Any],
    *,
    runtime_id: str,
    pid: int,
    started_at_epoch: float,
    heartbeat_sequence: int,
    recent_events: Iterable[Mapping[str, Any]] = (),
    now_epoch: Optional[float] = None,
) -> Dict[str, Any]:
    """Add the v2 canonical envelope while preserving every legacy field.

    Producers remain free to publish their established flat aliases.  This
    projection makes domain ownership explicit for new consumers without
    forcing the GUI or Streamer integrations to migrate atomically.
    """

    now = time.time() if now_epoch is None else float(now_epoch)
    result = dict(payload)
    mode = str(_lookup(result, "mode", "run_mode", default="") or "")
    status = str(_lookup(result, "status", default="unknown") or "unknown")
    active_run = str(_lookup(result, "active_run", "train.run_dir", default="") or "")
    run_id = str(_lookup(result, "run_id", "runtime.run_id", default="") or "")
    if not run_id:
        run_id = Path(active_run).name if active_run else runtime_id
    is_active = status.strip().lower() in {"starting", "running", "active"}

    runtime = dict(_lookup(result, "runtime", default={}) or {})
    runtime.update(
        {
            "mode": mode,
            "status": status,
            "health": _lookup(result, "health", default=""),
            "active": is_active,
            "pid": int(pid),
            "runtime_id": runtime_id,
            "run_id": run_id,
            "active_run": active_run,
            "started_at": _utc_iso(started_at_epoch),
            "started_at_epoch": float(started_at_epoch),
            "updated_at": float(now),
            "uptime_seconds": max(0.0, float(now) - float(started_at_epoch)),
            "heartbeat_sequence": int(heartbeat_sequence),
            "cycle": _lookup(result, "streamer_cycle", "cycle", default=None),
        }
    )

    adventure = dict(_lookup(result, "adventure", default={}) or {})
    adventure.setdefault("current_level", _lookup(result, "current_level", "frontier_level", default=None))
    adventure.setdefault("attempt", _lookup(result, "current_attempt", default=None))
    adventure.setdefault("wave", _lookup(result, "gameplay.wave", "wave", "current_wave", default=None))
    adventure.setdefault("max_wave", _lookup(result, "gameplay.max_wave", "max_wave", "maxWave", default=None))
    adventure.setdefault("selected_seeds", _lookup(result, "selected_loadout", "seed_list", default=[]))
    adventure.setdefault("unlocked_plants", _lookup(result, "unlocked_seeds", "unlock.unlocked_seeds", default=[]))
    adventure.setdefault("seed_capacity", _lookup(result, "effective_seed_capacity", "max_seed_slots", default=None))

    compatibility = dict(_lookup(result, "compatibility", default={}) or {})
    model_compatibility = dict(_lookup(result, "model_compatibility", default={}) or {})
    model = dict(_lookup(result, "model", default={}) or {})
    model.update(
        {
            "checkpoint": str(_lookup(result, "model_path", "current_model_path", default="") or ""),
            "model_family": str(_lookup(result, "model_family", "current_model_family", default="") or ""),
            "total_timesteps": _optional_int(
                _lookup(
                    result,
                    "model_timesteps",
                    "model_steps",
                    "current_model_ppo_steps",
                    "agent.total_timesteps",
                    "total_timesteps",
                    "current_timestep",
                    default=None,
                )
            ),
            "session_timesteps": _optional_int(_lookup(result, "ppo_policy_timesteps", "train.session_timesteps", default=None)),
            "action_space_mode": str(
                _lookup(result, "agent.action_space_mode", "compatibility.action_space_mode", default="") or ""
            ),
            "action_count": _optional_int(_lookup(result, "action_count", "compatibility.action_count", default=None)),
            "action_decoder_version": str(
                _lookup(result, "agent.action_decoder_version", "compatibility.action_decoder_version", default="") or ""
            ),
            "observation_version": str(
                _lookup(result, "agent.observation_version", "compatibility.observation_version", default="") or ""
            ),
            "metadata_path": str(_lookup(result, "metadata_path", "compatibility.metadata_path", default="") or ""),
            "compatible": _lookup(
                result,
                "model_compatibility.compatible",
                "compatibility.compatible",
                default=None,
            ),
        }
    )
    if model_compatibility:
        model["compatibility"] = model_compatibility

    train_source = dict(_lookup(result, "train", default={}) or {})
    training = dict(_lookup(result, "training", default={}) or {})
    training.update(train_source)
    training.update(
        {
            "active": bool(is_active and "train" in mode.lower()),
            "ppo_enabled": bool("train" in mode.lower() or _lookup(result, "ppo_updates_enabled", default=False)),
            "bc_enabled": bool(_lookup(result, "bc_updates_enabled", "streamer_bc_enabled", default=False)),
            "ppo_timesteps": _optional_int(
                _lookup(result, "ppo_policy_timesteps", "cycle_policy_steps_completed", "current_timestep", default=None)
            ),
            "target_timesteps": _optional_int(_lookup(result, "target_timesteps", "train.target_timesteps", default=None)),
            "next_checkpoint": _lookup(result, "next_checkpoint_countdown", default=None),
            "next_evaluation": _lookup(result, "next_evaluation_countdown", default=None),
            "latest_metrics": _lookup(result, "summary", default={}),
        }
    )

    eval_source = dict(_lookup(result, "evaluation", default={}) or {})
    legacy_eval = dict(_lookup(result, "eval", default={}) or {})
    completed = _optional_int(
        _lookup(result, "evaluation_episodes_completed", "eval.episodes_completed", "eval.episodes", default=None)
    )
    total = _optional_int(_lookup(result, "evaluation_episode_limit", default=None))
    successes = _optional_int(_lookup(result, "eval.successes", "total_wins", default=None))
    failures = _optional_int(_lookup(result, "eval.failures", "eval.losses", "losses", default=None))
    evaluation = eval_source
    evaluation.update(
        {
            "active": bool(is_active and "eval" in mode.lower()),
            "evaluation_id": str(_lookup(result, "evaluation_id", default="") or ""),
            "checkpoint": model["checkpoint"],
            "current_level": adventure.get("current_level"),
            "episode": completed,
            "episodes_total": total,
            "successes": successes,
            "failures": failures,
            "progress": (
                min(1.0, float(completed) / float(total))
                if completed is not None and total is not None and total > 0
                else None
            ),
            "result_summary_path": str(_lookup(result, "evaluation_summary_path", default="") or ""),
            "result_episodes_path": str(_lookup(result, "evaluation_episodes_path", default="") or ""),
            "latest_metrics": legacy_eval,
        }
    )

    gameplay = dict(_lookup(result, "gameplay", default={}) or {})
    game = dict(_lookup(result, "game", default={}) or {})
    game.update(gameplay)
    game.update(
        {
            "gameplay_ready": _lookup(result, "gameplay.gameplay_ready", "gameplay.ready", "gameplayReady", default=None),
            "screen_state": _lookup(result, "gameplay.screen_state", "screenState", default=None),
            "sun": _optional_int(_lookup(result, "gameplay.sun", "sun", "current_sun", default=None)),
            "wave": _optional_int(_lookup(result, "gameplay.wave", "wave", "current_wave", default=None)),
            "max_wave": _optional_int(_lookup(result, "gameplay.max_wave", "maxWave", "max_wave", default=None)),
            "plant_count": _optional_int(_lookup(result, "gameplay.plants", "plantCount", "current_plants", default=None)),
            "zombie_count": _optional_int(_lookup(result, "gameplay.zombies", "zombieCount", "current_zombies", default=None)),
            "board_rows": _optional_int(
                _lookup(result, "gameplay.board_rows", "compatibility.live_rows", "compatibility.rows", default=None)
            ),
            "board_cols": _optional_int(
                _lookup(result, "gameplay.board_cols", "compatibility.live_cols", "compatibility.cols", default=None)
            ),
            "policy_rows": _optional_int(_lookup(result, "compatibility.rows", default=None)),
            "policy_cols": _optional_int(_lookup(result, "compatibility.cols", default=None)),
        }
    )

    agent = dict(_lookup(result, "agent", default={}) or {})
    bridge = dict(_lookup(result, "bridge", default={}) or {})
    bridge.update(
        {
            "connected": _lookup(result, "bridge_connected", "bridge.connected", default=None),
            "last_action": agent.get("bridge_action", agent.get("last_action")),
            "last_result": _lookup(result, "last_result", "latest_terminal_result", default=""),
            "failures": _optional_int(
                _lookup(result, "bridge_errors", "eval.infrastructure.bridge_errors", "summary.bridge_errors", default=0)
            ),
        }
    )

    streamer_enabled = bool(
        _lookup(result, "streamer_v1_enabled", "streamer.enabled", default=False)
        or _lookup(result, "streamer_mode", "streamer_platform", default="")
    )
    streamer = dict(_lookup(result, "streamer", default={}) or {})
    streamer.update(
        {
            "enabled": streamer_enabled,
            "platform": str(_lookup(result, "streamer_platform", "stream_coach_platform", default="") or ""),
            "connection_state": _lookup(
                result,
                "stream_connection_state",
                "streamer_connection_state",
                "twitch_connection_state",
                default="off" if not streamer_enabled else "unknown",
            ),
            "queue_depth": _optional_int(
                _lookup(result, "streamer_queue_depth", "queue_depth", "pending_stream_commands", default=0)
            ),
            "last_action_source": str(_lookup(result, "last_action_source", "agent.last_action_source", default="") or ""),
            "viewer_interventions": _optional_int(
                _lookup(result, "viewer_intervention_count", "viewer_interventions", default=0)
            ),
            "commands_received": _optional_int(_lookup(result, "commands_received", default=0)),
            "commands_rejected": _optional_int(_lookup(result, "commands_rejected", default=0)),
        }
    )

    events = [dict(event) for event in recent_events if isinstance(event, Mapping)]
    current_error = str(
        _lookup(result, "last_error", "blocked_reason", "post_win_blocked_reason", default="") or ""
    )
    errors = dict(_lookup(result, "errors", default={}) or {})
    errors.update(
        {
            "current": current_error,
            "count": len(events),
            "recent_events": events,
        }
    )

    result.update(
        {
            "status_schema_version": LIVE_STATUS_SCHEMA_VERSION,
            "updated_at": float(now),
            "runtime_id": runtime_id,
            "run_id": run_id,
            "pid": int(pid),
            "runtime": runtime,
            "adventure": adventure,
            "model": model,
            "training": training,
            "evaluation": evaluation,
            "streamer": streamer,
            "game": game,
            "bridge": bridge,
            "errors": errors,
            "recent_events": events,
        }
    )
    return result


@dataclass(frozen=True)
class LiveStatusWriteStats:
    attempts: int
    payload_builds: int
    writes: int
    skipped: int


class LiveStatusWriter:
    """Atomically publish latest-state JSON with interval/change coalescing."""

    def __init__(
        self,
        path: Optional[Path],
        *,
        min_interval_seconds: float = DEFAULT_LIVE_STATUS_INTERVAL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        canonical: bool = False,
        event_limit: int = DEFAULT_RECENT_EVENT_LIMIT,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = path
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._monotonic = monotonic
        self.canonical = bool(canonical)
        self.event_limit = max(1, int(event_limit))
        self._wall_clock = wall_clock
        self._started_at_epoch = float(self._wall_clock())
        self._runtime_id = uuid.uuid4().hex
        self._heartbeat_sequence = 0
        self._recent_events: Deque[Dict[str, Any]] = deque(maxlen=self.event_limit)
        self._event_fingerprints: Deque[str] = deque(maxlen=self.event_limit)
        self._last_auto_error = ""
        self.last_payload: Dict[str, Any] = {}
        self._last_significant_state: Optional[Hashable] = None
        self._last_write_at: Optional[float] = None
        self._write_index = 0
        self._last_warning_at = 0.0
        self._attempt_count = 0
        self._payload_build_count = 0
        self._write_count = 0
        self._skipped_count = 0

    @property
    def stats(self) -> LiveStatusWriteStats:
        return LiveStatusWriteStats(
            attempts=self._attempt_count,
            payload_builds=self._payload_build_count,
            writes=self._write_count,
            skipped=self._skipped_count,
        )

    @staticmethod
    def _event_context(value: Any) -> Any:
        """Keep event context useful and bounded without copying observations."""

        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            return value[:500]
        if isinstance(value, Mapping):
            context: Dict[str, Any] = {}
            for key, item in list(value.items())[:24]:
                name = str(key)
                lowered = name.lower()
                if (
                    "observation" in lowered
                    or lowered in {"board", "board_state", "raw_state"}
                    or lowered.startswith("raw_")
                ):
                    continue
                context[name] = LiveStatusWriter._event_context(item)
            return context
        if isinstance(value, (list, tuple)):
            return [LiveStatusWriter._event_context(item) for item in list(value)[:8]]
        return str(value)[:500]

    def record_event(
        self,
        event: Any,
        *,
        severity: str = "info",
        step: Optional[int] = None,
        context: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[Any] = None,
    ) -> bool:
        """Record one deduplicated, bounded event for the next canonical publish."""

        supplied: Mapping[str, Any] = event if isinstance(event, Mapping) else {}
        event_name = str(
            supplied.get("event")
            or supplied.get("code")
            or supplied.get("type")
            or supplied.get("name")
            or event
            or "runtime_event"
        ).strip()
        if not event_name:
            return False
        event_severity = str(supplied.get("severity") or severity or "info").strip().lower()
        event_step = _optional_int(supplied.get("step", supplied.get("episode_step", step)))
        if "context" in supplied:
            event_context = supplied.get("context")
        elif context is not None:
            event_context = context
        else:
            event_context = {
                str(key): value
                for key, value in supplied.items()
                if str(key) not in {"event", "code", "type", "name", "severity", "timestamp", "step", "episode_step"}
            }
        if not isinstance(event_context, Mapping):
            event_context = {"detail": event_context}
        cleaned_context = self._event_context(event_context)
        fingerprint = json.dumps(
            [event_name, event_severity, event_step, cleaned_context],
            sort_keys=True,
            ensure_ascii=True,
            default=str,
        )
        if fingerprint in self._event_fingerprints:
            return False
        when = supplied.get("timestamp", timestamp)
        if when is None:
            when = _utc_iso(self._wall_clock())
        normalized: Dict[str, Any] = {
            "event": event_name,
            "severity": event_severity,
            "timestamp": when,
        }
        if event_step is not None:
            normalized["step"] = event_step
        if cleaned_context:
            normalized["context"] = cleaned_context
        self._recent_events.append(normalized)
        self._event_fingerprints.append(fingerprint)
        return True

    def _ingest_payload_events(self, payload: Mapping[str, Any]) -> None:
        candidates = []
        for path in ("events", "safety_events", "agent.safety_events", "errors.recent_events"):
            value = _lookup(payload, path, default=[])
            if isinstance(value, (list, tuple)):
                candidates.extend(value)
        for event in candidates:
            self.record_event(event)

        current_error = str(
            _lookup(payload, "last_error", "blocked_reason", "post_win_blocked_reason", default="") or ""
        ).strip()
        if current_error and current_error != self._last_auto_error:
            self.record_event(
                "runtime_error",
                severity="error",
                step=_optional_int(_lookup(payload, "step", "current_step", "agent.step", default=None)),
                context={"message": current_error},
            )
        self._last_auto_error = current_error

    def _is_due(self, now: float, significant_state: Hashable, *, force: bool) -> bool:
        return bool(
            force
            or self._last_write_at is None
            or significant_state != self._last_significant_state
            or now - self._last_write_at >= self.min_interval_seconds
        )

    def write(
        self,
        payload: Dict[str, Any],
        *,
        force: bool = False,
        significant_state: Optional[Hashable] = None,
    ) -> bool:
        """Publish ``payload`` when due and return whether disk was updated."""

        self._attempt_count += 1
        self._payload_build_count += 1
        now = self._monotonic()
        token = significant_state if significant_state is not None else live_status_significant_state(payload)
        force = bool(force or live_status_requires_immediate_write(payload))
        if not self._is_due(now, token, force=force):
            self._skipped_count += 1
            return False
        return self._publish(payload, now=now, significant_state=token)

    def write_lazy(
        self,
        payload_builder: Callable[[], Dict[str, Any]],
        *,
        significant_state: Hashable,
        force: bool = False,
    ) -> bool:
        """Build and publish a payload only when its cheap state token is due."""

        self._attempt_count += 1
        now = self._monotonic()
        if not self._is_due(now, significant_state, force=force):
            self._skipped_count += 1
            return False
        payload = payload_builder()
        self._payload_build_count += 1
        return self._publish(payload, now=now, significant_state=significant_state)

    def _publish(self, payload: Dict[str, Any], *, now: float, significant_state: Hashable) -> bool:
        published_payload = payload
        if self.canonical:
            self._heartbeat_sequence += 1
            self._ingest_payload_events(payload)
            published_payload = canonical_live_status_payload(
                payload,
                runtime_id=self._runtime_id,
                pid=os.getpid(),
                started_at_epoch=self._started_at_epoch,
                heartbeat_sequence=self._heartbeat_sequence,
                recent_events=self._recent_events,
                now_epoch=self._wall_clock(),
            )
        self.last_payload = published_payload
        if self.path is None:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_index += 1
        tmp_path = self.path.with_name(f"{self.path.name}.{os.getpid()}.{id(self)}.{self._write_index}.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(published_payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp_path, self.path)
                # A transition is published only after the atomic replace
                # succeeds.  A Windows file lock must not make an immediate
                # retry look redundant and suppress the only evidence.
                self._last_write_at = now
                self._last_significant_state = significant_state
                self._write_count += 1
                return True
            except PermissionError:
                time.sleep(0.025 + attempt * 0.005)
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        warning_now = self._monotonic()
        if warning_now - self._last_warning_at > 5.0:
            self._last_warning_at = warning_now
            print(f"[telemetry] warning: live status file is locked; skipped one write to {self.path}", flush=True)
        return False
