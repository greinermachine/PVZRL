"""Structured Adventure evaluation artifacts and offline checkpoint comparison.

The live Adventure runner owns game interaction.  This module owns only pure
classification/aggregation plus durable report serialization, so reports can
be tested without a bridge and compared without mutating a live profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


EVALUATION_SCHEMA_VERSION = 1
EVALUATION_EPISODE_SCHEMA_VERSION = 1
EVALUATION_COMPARISON_SCHEMA_VERSION = 1

SUCCESS = "SUCCESS"
GAMEPLAY_LOSS = "GAMEPLAY_LOSS"
SOFT_STEP_LIMIT = "SOFT_STEP_LIMIT"
HARD_STEP_LIMIT = "HARD_STEP_LIMIT"
BRIDGE_FAILURE = "BRIDGE_FAILURE"
ACTION_TIMEOUT = "ACTION_TIMEOUT"
ENV_CORRUPTION = "ENV_CORRUPTION"
BOARD_REFRESH = "BOARD_REFRESH"
MOWER_RESPAWN = "MOWER_RESPAWN"
RESET_FAILURE = "RESET_FAILURE"
GAME_NOT_READY = "GAME_NOT_READY"
POST_WIN_TRANSITION_FAILURE = "POST_WIN_TRANSITION_FAILURE"
PROCESS_ERROR = "PROCESS_ERROR"
UNKNOWN = "UNKNOWN"

POLICY_TERMINATIONS = frozenset({SUCCESS, GAMEPLAY_LOSS, SOFT_STEP_LIMIT, HARD_STEP_LIMIT})
INFRASTRUCTURE_TERMINATIONS = frozenset(
    {
        BRIDGE_FAILURE,
        ACTION_TIMEOUT,
        ENV_CORRUPTION,
        BOARD_REFRESH,
        MOWER_RESPAWN,
        RESET_FAILURE,
        GAME_NOT_READY,
        POST_WIN_TRANSITION_FAILURE,
        PROCESS_ERROR,
    }
)


def utc_now_iso(epoch: Optional[float] = None) -> str:
    value = time.time() if epoch is None else float(epoch)
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _first(source: Mapping[str, Any], summary: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = source.get(key)
    if value is not None:
        return value
    value = summary.get(key)
    return default if value is None else value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any], *, overwrite: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing report: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass(frozen=True)
class TerminationClassification:
    code: str
    domain: str
    success: bool
    policy_eligible: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "domain": self.domain,
            "success": self.success,
            "policy_eligible": self.policy_eligible,
        }


def classify_termination(values: Mapping[str, Any]) -> TerminationClassification:
    """Classify one terminal attempt from existing environment evidence.

    Specific corruption signals take precedence over generic ``env_corruption``
    so infrastructure failures remain diagnostically useful.
    """

    summary = _mapping(values.get("episode_summary"))
    result = str(_first(values, summary, "result", "") or "").strip().lower()
    done_reason = str(_first(values, summary, "done_reason", "") or "").strip().lower()
    terminal_reason = str(_first(values, summary, "terminal_reason", "") or "").strip().lower()
    blocked_reason = str(
        values.get("blocked_reason")
        or values.get("post_win_blocked_reason")
        or summary.get("blocked_reason")
        or summary.get("post_win_blocked_reason")
        or ""
    ).strip().lower()
    evidence = " ".join((result, done_reason, terminal_reason, blocked_reason))

    board_refreshes = _safe_int(_first(values, summary, "board_refresh_detected_count", 0))
    mower_respawns = _safe_int(_first(values, summary, "mower_respawn_detected_count", 0))
    bridge_errors = _safe_int(_first(values, summary, "bridge_errors", 0))
    reset_failures = _safe_int(_first(values, summary, "reset_failures", 0))
    action_freezes = _safe_int(_first(values, summary, "action_freeze_count", 0))

    if board_refreshes or "board_refresh" in evidence or "board_state_refreshed" in evidence:
        return TerminationClassification(BOARD_REFRESH, "infrastructure", False, False)
    if mower_respawns or "mower_respawn" in evidence:
        return TerminationClassification(MOWER_RESPAWN, "infrastructure", False, False)
    if action_freezes or "action_timeout" in evidence or "action_freeze" in evidence:
        return TerminationClassification(ACTION_TIMEOUT, "infrastructure", False, False)
    if bridge_errors or "bridge_timeout" in evidence or "bridge_error" in evidence:
        return TerminationClassification(BRIDGE_FAILURE, "infrastructure", False, False)
    if (
        reset_failures
        or "reset_failed" in evidence
        or "reset_failure" in evidence
        or "retry_failed" in blocked_reason
    ):
        return TerminationClassification(RESET_FAILURE, "infrastructure", False, False)
    if "gameplay_ready" in evidence or "game_not_ready" in evidence or "seed_selection" in blocked_reason:
        return TerminationClassification(GAME_NOT_READY, "infrastructure", False, False)
    if "post_win" in evidence or result == "post_win_pending":
        return TerminationClassification(POST_WIN_TRANSITION_FAILURE, "infrastructure", False, False)
    if done_reason == "env_corruption" or result == "env_corruption" or "corruption" in evidence:
        return TerminationClassification(ENV_CORRUPTION, "infrastructure", False, False)
    if "process_error" in evidence or "exception" in evidence:
        return TerminationClassification(PROCESS_ERROR, "infrastructure", False, False)
    if result == "win" or done_reason == "win":
        return TerminationClassification(SUCCESS, "success", True, True)
    if result == "loss" or done_reason == "loss":
        return TerminationClassification(GAMEPLAY_LOSS, "policy", False, True)
    if result == "timeout" or done_reason == "timeout":
        timeout_classification = str(
            _first(values, summary, "timeout_classification", "") or ""
        ).strip().lower()
        if "soft" in timeout_classification or "soft" in terminal_reason:
            return TerminationClassification(SOFT_STEP_LIMIT, "policy", False, True)
        return TerminationClassification(HARD_STEP_LIMIT, "policy", False, True)
    return TerminationClassification(UNKNOWN, "unknown", False, False)


def classify_policy_outcome(values: Mapping[str, Any]) -> TerminationClassification:
    """Classify any observed gameplay outcome independently of runtime failure."""

    summary = _mapping(values.get("episode_summary"))
    result = str(_first(values, summary, "result", "") or "").strip().lower()
    done_reason = str(_first(values, summary, "done_reason", "") or "").strip().lower()
    terminal_reason = str(_first(values, summary, "terminal_reason", "") or "").strip().lower()
    if result == "win" or done_reason == "win":
        return TerminationClassification(SUCCESS, "success", True, True)
    if result == "loss" or done_reason == "loss":
        return TerminationClassification(GAMEPLAY_LOSS, "policy", False, True)
    if result == "timeout" or done_reason == "timeout":
        timeout_classification = str(
            _first(values, summary, "timeout_classification", "") or ""
        ).strip().lower()
        if "soft" in timeout_classification or "soft" in terminal_reason:
            return TerminationClassification(SOFT_STEP_LIMIT, "policy", False, True)
        return TerminationClassification(HARD_STEP_LIMIT, "policy", False, True)
    return TerminationClassification(UNKNOWN, "unknown", False, False)


def normalize_count_map(value: Any) -> Dict[str, int]:
    result: Dict[str, int] = {}
    if not isinstance(value, Mapping):
        return result
    for key, raw in value.items():
        count = _safe_int(raw, 0)
        if count:
            result[str(key)] = count
    return dict(sorted(result.items()))


def merge_count_maps(records: Iterable[Mapping[str, Any]], path: Sequence[str]) -> Dict[str, int]:
    totals: Counter[str] = Counter()
    for record in records:
        value: Any = record
        for part in path:
            value = value.get(part) if isinstance(value, Mapping) else None
        totals.update(normalize_count_map(value))
    return dict(sorted(totals.items()))


def infer_control_mode(action_source_counts: Mapping[str, Any], *, configured_default: str = "unknown") -> str:
    active = {
        str(key).strip().lower().replace("-", "_")
        for key, value in action_source_counts.items()
        if _safe_int(value, 0) > 0
    }
    if active & {"twitch", "youtube", "viewer", "stream", "stream_coach"}:
        return "viewer-assisted"
    if active & {"human", "human_coach", "coach"}:
        return "human-assisted"
    if active & {"scripted", "system", "teacher", "automation"}:
        return "scripted/system-assisted"
    if not active or active <= {"model", "policy", "ppo"}:
        return "model-only" if configured_default == "model-only" or active else configured_default
    return "mixed-assisted"


def build_episode_record(
    *,
    evaluation_id: str,
    checkpoint_identity: Mapping[str, Any],
    run_id: str,
    level: Mapping[str, Any],
    attempt: Mapping[str, Any],
    episode_index: int,
    evaluation_seed: Optional[int],
    deterministic: bool,
    configured_control_mode: str,
    recorded_at: Optional[float] = None,
) -> Dict[str, Any]:
    summary = _mapping(attempt.get("episode_summary"))
    classification = classify_termination(attempt)
    policy_outcome = classify_policy_outcome(attempt)
    action_sources = normalize_count_map(_first(attempt, summary, "action_source_counts", {}))
    control_mode = infer_control_mode(action_sources, configured_default=configured_control_mode)
    selected_seeds = list(attempt.get("selected_seeds") or summary.get("selected_seeds") or [])
    level_number = _safe_int(level.get("level", attempt.get("level", 0)))
    attempt_number = _safe_int(attempt.get("attempt", 0))
    condition = {
        "level": level_number,
        "selected_seeds": selected_seeds,
        "deterministic_policy": bool(deterministic),
        "evaluation_seed": evaluation_seed,
        "episode_seed": summary.get("episode_seed"),
        "initialization_state_id": summary.get("initialization_state_id"),
    }
    condition_id = hashlib.sha256(_canonical_json(condition)).hexdigest()[:16]
    reward = _safe_float(_first(attempt, summary, "episode_reward", 0.0))
    episode_steps = _safe_int(_first(attempt, summary, "episode_length", 0))
    wait_actions = _safe_int(_first(attempt, summary, "wait_actions", 0))
    plant_actions = _safe_int(_first(attempt, summary, "plant_actions", 0))
    illegal_actions = _safe_int(_first(attempt, summary, "illegal_actions", 0))
    fusion_attempts = _safe_int(_first(attempt, summary, "fusion_attempted_count", 0))
    fusion_successes = _safe_int(_first(attempt, summary, "fusion_success_count", 0))
    return {
        "schema_version": EVALUATION_EPISODE_SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "recorded_at": utc_now_iso(recorded_at),
        "checkpoint": str(checkpoint_identity.get("path") or ""),
        "checkpoint_sha256": str(checkpoint_identity.get("sha256") or ""),
        "model_timesteps": _safe_int(checkpoint_identity.get("model_timesteps", 0)),
        "run_id": str(run_id),
        "episode_index": int(episode_index),
        "level": level_number,
        "level_label": str(level.get("adventure_level_label") or attempt.get("adventure_level_label") or ""),
        "progression_index": _safe_int(level.get("progression_index", attempt.get("progression_index", 0))),
        "attempt": attempt_number,
        "selected_seeds": selected_seeds,
        "available_seeds": list(attempt.get("available_seeds") or []),
        "unlocked_seeds": list(attempt.get("unlocked_seeds") or []),
        "success": bool(policy_outcome.success),
        "reward": reward,
        "episode_steps": episode_steps,
        "done_reason": str(_first(attempt, summary, "done_reason", "") or ""),
        "termination_reason": str(_first(attempt, summary, "terminal_reason", "") or ""),
        "blocked_reason": str(attempt.get("blocked_reason") or ""),
        "termination": classification.to_dict(),
        "policy_outcome": policy_outcome.to_dict(),
        "control_mode": control_mode,
        "action_source_counts": action_sources,
        "evaluation_seed": evaluation_seed,
        "episode_seed": summary.get("episode_seed"),
        "condition_id": condition_id,
        "condition": condition,
        "progress": {
            "final_wave": _safe_int(_first(attempt, summary, "final_wave", 0)),
            "max_wave": _safe_int(_first(attempt, summary, "max_wave", 0)),
            "zombies_killed": _safe_int(_first(attempt, summary, "zombies_killed", 0)),
        },
        "economy": {
            "sun_spent": _safe_int(_first(attempt, summary, "sun_spent", 0)),
            "sun_remaining": _safe_int(_first(attempt, summary, "sun_remaining", 0)),
        },
        "plants": {
            "placements": _safe_int(_first(attempt, summary, "plants_placed", 0)),
            "successful_placements_by_plant": normalize_count_map(
                _first(attempt, summary, "successful_placements_by_plant", {})
            ),
            "plant_action_counts": normalize_count_map(_first(attempt, summary, "plant_action_counts", {})),
        },
        "actions": {
            "wait_actions": wait_actions,
            "plant_actions": plant_actions,
            "wait_frequency": float(wait_actions) / float(episode_steps) if episode_steps > 0 else 0.0,
            "illegal_actions": illegal_actions,
            "illegal_action_rate": float(illegal_actions) / float(episode_steps) if episode_steps > 0 else 0.0,
            "illegal_reason_counts": normalize_count_map(_first(attempt, summary, "illegal_reason_counts", {})),
        },
        "fusion": {
            "attempts": fusion_attempts,
            "successes": fusion_successes,
            "failures": _safe_int(_first(attempt, summary, "fusion_failed_count", 0)),
            "rejections": _safe_int(_first(attempt, summary, "fusion_rejected_count", 0)),
        },
        "defense": {
            "mowers_lost": _safe_int(_first(attempt, summary, "mowers_lost", 0)),
            "mower_losses_by_row": normalize_count_map(_first(attempt, summary, "mower_losses_by_row", {})),
        },
        "infrastructure": {
            "bridge_errors": _safe_int(_first(attempt, summary, "bridge_errors", 0)),
            "reset_failures": _safe_int(_first(attempt, summary, "reset_failures", 0)),
            "env_corruption_count": _safe_int(_first(attempt, summary, "env_corruption_count", 0)),
            "board_refresh_detected_count": _safe_int(
                _first(attempt, summary, "board_refresh_detected_count", 0)
            ),
            "mower_respawn_detected_count": _safe_int(
                _first(attempt, summary, "mower_respawn_detected_count", 0)
            ),
            "action_freeze_count": _safe_int(_first(attempt, summary, "action_freeze_count", 0)),
        },
    }


def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _median(values: Sequence[float]) -> float:
    return float(statistics.median(values)) if values else 0.0


def _core_group_metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def policy_eligible(record: Mapping[str, Any]) -> bool:
        outcome = _mapping(record.get("policy_outcome"))
        if outcome:
            return bool(outcome.get("policy_eligible"))
        return bool(_mapping(record.get("termination")).get("policy_eligible"))

    policy = [record for record in records if policy_eligible(record)]
    successes = sum(1 for record in policy if bool(record.get("success")))
    policy_failures = len(policy) - successes
    infrastructure = sum(
        1 for record in records if _mapping(record.get("termination")).get("domain") == "infrastructure"
    )
    rewards = [_safe_float(record.get("reward")) for record in policy]
    lengths = [float(_safe_int(record.get("episode_steps"))) for record in policy]
    return {
        "episodes": len(records),
        "policy_episodes": len(policy),
        "successes": successes,
        "failures": policy_failures,
        "infrastructure_failures": infrastructure,
        "unknown_outcomes": sum(
            1
            for record in records
            if not policy_eligible(record)
            and _mapping(record.get("termination")).get("domain") != "infrastructure"
        ),
        "success_rate": float(successes) / float(len(policy)) if policy else None,
        "raw_success_rate": float(successes) / float(len(records)) if records else None,
        "mean_reward": _mean(rewards),
        "median_reward": _median(rewards),
        "mean_episode_steps": _mean(lengths),
        "median_episode_steps": _median(lengths),
        "attempts_per_clear": float(len(policy)) / float(successes) if successes else None,
    }


def aggregate_episode_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ordered = sorted(records, key=lambda item: (_safe_int(item.get("level")), _safe_int(item.get("episode_index"))))
    core = _core_group_metrics(ordered)
    policy = [
        record
        for record in ordered
        if bool(
            _mapping(record.get("policy_outcome")).get(
                "policy_eligible",
                _mapping(record.get("termination")).get("policy_eligible"),
            )
        )
    ]
    termination_counts = Counter(str(_mapping(record.get("termination")).get("code") or UNKNOWN) for record in ordered)
    domain_counts = Counter(str(_mapping(record.get("termination")).get("domain") or "unknown") for record in ordered)
    control_counts = Counter(str(record.get("control_mode") or "unknown") for record in ordered)
    condition_counts = Counter(str(record.get("condition_id") or "unknown") for record in ordered)
    conditions = []
    for condition_id in sorted(condition_counts):
        sample = next(
            (record for record in ordered if str(record.get("condition_id") or "unknown") == condition_id),
            {},
        )
        conditions.append(
            {
                "condition_id": condition_id,
                "episodes": int(condition_counts[condition_id]),
                "condition": dict(_mapping(sample.get("condition"))),
            }
        )
    levels = sorted({_safe_int(record.get("level")) for record in ordered})
    per_level = []
    for level in levels:
        level_records = [record for record in ordered if _safe_int(record.get("level")) == level]
        per_level.append({"level": level, **_core_group_metrics(level_records)})

    total_steps = sum(_safe_int(record.get("episode_steps")) for record in policy)
    wait_actions = sum(_safe_int(_mapping(record.get("actions")).get("wait_actions")) for record in policy)
    illegal_actions = sum(_safe_int(_mapping(record.get("actions")).get("illegal_actions")) for record in policy)
    fusion_attempts = sum(_safe_int(_mapping(record.get("fusion")).get("attempts")) for record in policy)
    fusion_successes = sum(_safe_int(_mapping(record.get("fusion")).get("successes")) for record in policy)
    cleared_levels = sorted({_safe_int(record.get("level")) for record in policy if bool(record.get("success"))})
    by_control_mode = []
    for mode in sorted(control_counts):
        mode_records = [record for record in ordered if str(record.get("control_mode") or "unknown") == mode]
        by_control_mode.append({"control_mode": mode, **_core_group_metrics(mode_records)})

    return {
        **core,
        "termination_counts": dict(sorted(termination_counts.items())),
        "failure_domain_counts": dict(sorted(domain_counts.items())),
        "control_mode_counts": dict(sorted(control_counts.items())),
        "conditions": conditions,
        "by_control_mode": by_control_mode,
        "level_reached": max(levels) if levels else None,
        "level_cleared": max(cleared_levels) if cleared_levels else None,
        "levels_cleared": cleared_levels,
        "per_level": per_level,
        "progress": {
            "mean_final_wave": _mean(
                [float(_safe_int(_mapping(record.get("progress")).get("final_wave"))) for record in policy]
            ),
            "median_final_wave": _median(
                [float(_safe_int(_mapping(record.get("progress")).get("final_wave"))) for record in policy]
            ),
            "final_wave_reached": sum(
                1
                for record in policy
                if _safe_int(_mapping(record.get("progress")).get("max_wave")) > 0
                and _safe_int(_mapping(record.get("progress")).get("final_wave"))
                >= _safe_int(_mapping(record.get("progress")).get("max_wave"))
            ),
        },
        "economy": {
            "total_sun_spent": sum(_safe_int(_mapping(record.get("economy")).get("sun_spent")) for record in policy),
            "mean_sun_spent": _mean(
                [float(_safe_int(_mapping(record.get("economy")).get("sun_spent"))) for record in policy]
            ),
            "mean_sun_remaining": _mean(
                [float(_safe_int(_mapping(record.get("economy")).get("sun_remaining"))) for record in policy]
            ),
        },
        "plants": {
            "total_placements": sum(_safe_int(_mapping(record.get("plants")).get("placements")) for record in policy),
            "successful_placements_by_plant": merge_count_maps(
                policy, ("plants", "successful_placements_by_plant")
            ),
            "plant_action_counts": merge_count_maps(policy, ("plants", "plant_action_counts")),
        },
        "actions": {
            "total_steps": total_steps,
            "wait_actions": wait_actions,
            "wait_frequency": float(wait_actions) / float(total_steps) if total_steps else 0.0,
            "illegal_actions": illegal_actions,
            "illegal_action_rate": float(illegal_actions) / float(total_steps) if total_steps else 0.0,
            "illegal_reason_counts": merge_count_maps(policy, ("actions", "illegal_reason_counts")),
            "action_source_counts": merge_count_maps(policy, ("action_source_counts",)),
        },
        "fusion": {
            "attempts": fusion_attempts,
            "successes": fusion_successes,
            "success_rate": float(fusion_successes) / float(fusion_attempts) if fusion_attempts else None,
        },
        "defense": {
            "mowers_lost": sum(_safe_int(_mapping(record.get("defense")).get("mowers_lost")) for record in policy),
            "mower_losses_by_row": merge_count_maps(policy, ("defense", "mower_losses_by_row")),
        },
        "infrastructure": {
            "bridge_errors": sum(
                _safe_int(_mapping(record.get("infrastructure")).get("bridge_errors")) for record in ordered
            ),
            "reset_failures": sum(
                _safe_int(_mapping(record.get("infrastructure")).get("reset_failures")) for record in ordered
            ),
        },
    }


def evaluation_protocol(config: Mapping[str, Any], *, deterministic: bool) -> Dict[str, Any]:
    maximum_levels = max(1, _safe_int(config.get("max_adventure_levels"), 1))
    return {
        "mode": "single_level" if maximum_levels == 1 else "adventure_sweep",
        "level_selection": "sequential_live_progression",
        "adventure_start_level": max(1, _safe_int(config.get("adventure_start_level"), 1)),
        "max_adventure_levels": maximum_levels,
        "max_attempts_per_level": max(1, _safe_int(config.get("max_attempts_per_level"), 1)),
        "advance_on_wins": max(1, _safe_int(config.get("advance_on_wins"), 1)),
        "evaluation_episode_limit": config.get(
            "evaluation_episode_limit",
            config.get("streamer_evaluation_episode_limit"),
        ),
        "deterministic_policy": bool(deterministic),
        "evaluation_seed": config.get("seed"),
        "paired_episode_conditions_supported": False,
        "pairing_limitation": (
            "The live Adventure profile advances in place and exposes no canonical save-state or episode-seed router; "
            "reports therefore declare observed distributions and comparison fails closed when they differ."
        ),
    }


def checkpoint_identity(model_path: Path, config: Mapping[str, Any], model_timesteps: int) -> Dict[str, Any]:
    path = Path(model_path).resolve()
    metadata_path_text = str(config.get("metadata_path") or "")
    metadata_path = Path(metadata_path_text) if metadata_path_text else None
    stat = path.stat()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": int(stat.st_size),
        "modified_at": utc_now_iso(stat.st_mtime),
        "model_timesteps": int(model_timesteps),
        "metadata_path": str(metadata_path.resolve()) if metadata_path and metadata_path.is_file() else metadata_path_text,
        "metadata_sha256": sha256_file(metadata_path) if metadata_path and metadata_path.is_file() else "",
        "model_family": str(config.get("model_family") or ""),
        "action_space_mode": str(config.get("action_space_mode") or ""),
        "action_count": _safe_int(config.get("action_count"), 0),
        "action_decoder_version": str(config.get("action_decoder_version") or ""),
        "observation_version": str(config.get("observation_version") or ""),
        "observation_shape": list(config.get("observation_shape") or []),
        "rows": _safe_int(config.get("rows"), 0),
        "cols": _safe_int(config.get("cols"), 0),
    }


def _default_control_mode(config: Mapping[str, Any]) -> str:
    if bool(config.get("streamer_v1_enabled") or config.get("stream_coach_enabled")):
        return "unknown"
    if bool(config.get("human_coach_enabled")):
        return "unknown"
    return "model-only"


class EvaluationArtifactWriter:
    """Write one collision-free evaluation directory and one record per episode."""

    def __init__(
        self,
        *,
        run_dir: Path,
        model_path: Path,
        config: Mapping[str, Any],
        model_timesteps: int,
        deterministic: bool,
        evaluation_id: Optional[str] = None,
        started_at: Optional[float] = None,
    ) -> None:
        self.started_epoch = time.time() if started_at is None else float(started_at)
        self.checkpoint = checkpoint_identity(model_path, config, model_timesteps)
        stem = evaluation_id or (
            f"eval-{datetime.fromtimestamp(self.started_epoch, tz=timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-"
            f"{self.checkpoint['sha256'][:8]}"
        )
        root = Path(run_dir) / "evaluations"
        root.mkdir(parents=True, exist_ok=True)
        candidate = root / stem
        suffix = 1
        while True:
            try:
                candidate.mkdir(parents=False, exist_ok=False)
                break
            except FileExistsError:
                suffix += 1
                candidate = root / f"{stem}-{suffix}"
        self.directory = candidate
        self.evaluation_id = candidate.name
        self.episodes_path = candidate / "evaluation_episodes.jsonl"
        self.summary_path = candidate / "evaluation_summary.json"
        self.episodes_path.touch(exist_ok=False)
        self.config = dict(config)
        self.protocol = evaluation_protocol(config, deterministic=deterministic)
        self.deterministic = bool(deterministic)
        self.run_id = str(config.get("run_id") or Path(run_dir).name or self.evaluation_id)
        self.default_control_mode = _default_control_mode(config)
        self.records: List[Dict[str, Any]] = []
        self._seen_keys: set[tuple[int, int]] = set()

    def append_episode(self, level: Mapping[str, Any], attempt: Mapping[str, Any]) -> Dict[str, Any]:
        episode_index = len(self.records) + 1
        key = (
            _safe_int(level.get("level"), 0),
            _safe_int(attempt.get("attempt"), 0),
        )
        if key in self._seen_keys:
            raise ValueError(f"duplicate evaluation episode key: {key}")
        record = build_episode_record(
            evaluation_id=self.evaluation_id,
            checkpoint_identity=self.checkpoint,
            run_id=self.run_id,
            level=level,
            attempt=attempt,
            episode_index=episode_index,
            evaluation_seed=(
                _safe_int(self.config.get("seed")) if self.config.get("seed") is not None else None
            ),
            deterministic=self.deterministic,
            configured_control_mode=self.default_control_mode,
        )
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str) + "\n"
        with self.episodes_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._seen_keys.add(key)
        self.records.append(record)
        return record

    def finalize(self, progression_payload: Mapping[str, Any]) -> Dict[str, Any]:
        completed_epoch = time.time()
        level_context = []
        for level in progression_payload.get("levels", []) if isinstance(progression_payload.get("levels"), list) else []:
            if isinstance(level, Mapping):
                level_context.append({str(key): value for key, value in level.items() if key != "attempt_logs"})
        report = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "evaluation_id": self.evaluation_id,
            "started_at": utc_now_iso(self.started_epoch),
            "completed_at": utc_now_iso(completed_epoch),
            "duration_seconds": max(0.0, completed_epoch - self.started_epoch),
            "run_id": self.run_id,
            "checkpoint": self.checkpoint,
            "model_metadata": {
                "model_family": self.checkpoint.get("model_family"),
                "model_timesteps": self.checkpoint.get("model_timesteps"),
                "action_space_mode": self.checkpoint.get("action_space_mode"),
                "action_count": self.checkpoint.get("action_count"),
                "action_decoder_version": self.checkpoint.get("action_decoder_version"),
                "observation_version": self.checkpoint.get("observation_version"),
                "observation_shape": self.checkpoint.get("observation_shape"),
                "rows": self.checkpoint.get("rows"),
                "cols": self.checkpoint.get("cols"),
            },
            "evaluation_config": {
                "seed": self.config.get("seed"),
                "deterministic": self.deterministic,
                "soft_max_steps": self.config.get("adventure_soft_max_steps"),
                "hard_max_steps": self.config.get("adventure_hard_max_steps"),
                "final_wave_extension": self.config.get("adventure_final_wave_extension"),
                "seed_list": list(self.config.get("seed_list") or []),
                "fusion_policy": self.config.get("fusion_policy"),
                "tactical_masks": bool(self.config.get("tactical_masks")),
            },
            "protocol": self.protocol,
            "stop_reason": str(progression_payload.get("stop_reason") or ""),
            "levels": level_context,
            "summary": aggregate_episode_records(self.records),
            "artifacts": {
                "directory": str(self.directory.resolve()),
                "summary": str(self.summary_path.resolve()),
                "episodes": str(self.episodes_path.resolve()),
            },
        }
        atomic_write_json(self.summary_path, report, overwrite=False)
        return report


def load_evaluation_report(path: Path) -> Dict[str, Any]:
    candidate = Path(path)
    if candidate.is_dir():
        candidate = candidate / "evaluation_summary.json"
    if not candidate.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {candidate}")
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Evaluation report must be a JSON object: {candidate}")
    if _safe_int(payload.get("schema_version"), 0) != EVALUATION_SCHEMA_VERSION:
        raise ValueError(f"Unsupported evaluation schema in {candidate}: {payload.get('schema_version')!r}")
    payload["_report_path"] = str(candidate.resolve())
    return payload


def _contract_signature(report: Mapping[str, Any]) -> tuple[Any, ...]:
    metadata = _mapping(report.get("model_metadata"))
    return (
        metadata.get("model_family"),
        metadata.get("action_space_mode"),
        _safe_int(metadata.get("action_count"), 0),
        metadata.get("action_decoder_version"),
        metadata.get("observation_version"),
        tuple(metadata.get("observation_shape") or []),
        _safe_int(metadata.get("rows"), 0),
        _safe_int(metadata.get("cols"), 0),
    )


def _distribution_signature(report: Mapping[str, Any]) -> tuple[Any, ...]:
    protocol = _mapping(report.get("protocol"))
    summary = _mapping(report.get("summary"))
    config = _mapping(report.get("evaluation_config"))
    per_level = summary.get("per_level") if isinstance(summary.get("per_level"), list) else []
    return (
        protocol.get("mode"),
        protocol.get("level_selection"),
        _safe_int(protocol.get("adventure_start_level"), 0),
        _safe_int(protocol.get("max_adventure_levels"), 0),
        _safe_int(protocol.get("max_attempts_per_level"), 0),
        bool(protocol.get("deterministic_policy")),
        protocol.get("evaluation_seed"),
        config.get("soft_max_steps"),
        config.get("hard_max_steps"),
        bool(config.get("final_wave_extension")),
        tuple(config.get("seed_list") or []),
        config.get("fusion_policy"),
        bool(config.get("tactical_masks")),
        tuple(
            (_safe_int(level.get("level"), 0), _safe_int(level.get("policy_episodes"), 0))
            for level in per_level
            if isinstance(level, Mapping)
        ),
        tuple(sorted(_mapping(summary.get("control_mode_counts")).items())),
        tuple(
            (
                str(condition.get("condition_id") or "unknown"),
                _safe_int(condition.get("episodes"), 0),
            )
            for condition in summary.get("conditions", [])
            if isinstance(condition, Mapping)
        ),
    )


def compare_evaluation_reports(reports: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if len(reports) < 2:
        raise ValueError("At least two evaluation reports are required")
    contract_signatures = {_contract_signature(report) for report in reports}
    distribution_signatures = {_distribution_signature(report) for report in reports}
    reasons: List[str] = []
    if len(contract_signatures) != 1:
        status = "INCOMPATIBLE"
        reasons.append("model_contract_mismatch")
    elif len(distribution_signatures) != 1:
        status = "UNKNOWN"
        reasons.append("evaluation_distribution_mismatch")
    else:
        status = "ALIGNED"

    checkpoints = []
    ids: List[str] = []
    for index, report in enumerate(reports, start=1):
        checkpoint = _mapping(report.get("checkpoint"))
        steps = _safe_int(checkpoint.get("model_timesteps"), 0)
        identifier = str(report.get("evaluation_id") or f"checkpoint_{index}")
        if identifier in ids:
            identifier = f"{identifier}_{index}"
        ids.append(identifier)
        checkpoints.append(
            {
                "id": identifier,
                "label": f"{steps // 1000}k" if steps >= 1000 else f"{steps} steps",
                "evaluation_id": report.get("evaluation_id"),
                "report_path": report.get("_report_path", _mapping(report.get("artifacts")).get("summary", "")),
                "checkpoint": checkpoint.get("path"),
                "checkpoint_sha256": checkpoint.get("sha256"),
                "model_timesteps": steps,
            }
        )

    overall_metric_paths = {
        "success_rate": ("success_rate",),
        "successes": ("successes",),
        "failures": ("failures",),
        "infrastructure_failures": ("infrastructure_failures",),
        "mean_reward": ("mean_reward",),
        "median_reward": ("median_reward",),
        "mean_episode_steps": ("mean_episode_steps",),
        "median_episode_steps": ("median_episode_steps",),
        "attempts_per_clear": ("attempts_per_clear",),
        "mean_final_wave": ("progress", "mean_final_wave"),
        "mean_sun_spent": ("economy", "mean_sun_spent"),
        "wait_frequency": ("actions", "wait_frequency"),
        "illegal_action_rate": ("actions", "illegal_action_rate"),
        "fusion_success_rate": ("fusion", "success_rate"),
        "mowers_lost": ("defense", "mowers_lost"),
        "bridge_errors": ("infrastructure", "bridge_errors"),
        "reset_failures": ("infrastructure", "reset_failures"),
    }

    def metric_value(report: Mapping[str, Any], path: Sequence[str]) -> Any:
        value: Any = _mapping(report.get("summary"))
        for part in path:
            value = value.get(part) if isinstance(value, Mapping) else None
        return value

    overall = {
        metric: {
            identifier: metric_value(report, path)
            for identifier, report in zip(ids, reports)
        }
        for metric, path in overall_metric_paths.items()
    }
    level_numbers = sorted(
        {
            _safe_int(level.get("level"), 0)
            for report in reports
            for level in (_mapping(report.get("summary")).get("per_level") or [])
            if isinstance(level, Mapping)
        }
    )
    per_level: Dict[str, Any] = {}
    for level_number in level_numbers:
        row: Dict[str, Any] = {}
        for identifier, report in zip(ids, reports):
            levels = _mapping(report.get("summary")).get("per_level") or []
            matched = next(
                (level for level in levels if isinstance(level, Mapping) and _safe_int(level.get("level")) == level_number),
                None,
            )
            row[identifier] = (
                {
                    key: matched.get(key)
                    for key in ("policy_episodes", "successes", "failures", "infrastructure_failures", "success_rate", "mean_reward")
                }
                if matched is not None
                else None
            )
        per_level[str(level_number)] = row

    return {
        "schema_version": EVALUATION_COMPARISON_SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "comparability": {
            "status": status,
            "aligned": status == "ALIGNED",
            "reasons": reasons,
            "paired_episode_comparison": False,
            "note": (
                "ALIGNED means declared aggregate distributions match; live episodes are not paired because the game "
                "does not expose a canonical save-state/episode-seed router."
            ),
        },
        "checkpoints": checkpoints,
        "overall": overall,
        "per_level": per_level,
    }


def write_comparison_report(report_paths: Sequence[Path], output_path: Path) -> Dict[str, Any]:
    reports = [load_evaluation_report(path) for path in report_paths]
    comparison = compare_evaluation_reports(reports)
    comparison["artifacts"] = {"comparison": str(Path(output_path).resolve())}
    atomic_write_json(Path(output_path), comparison, overwrite=False)
    return comparison


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare completed PvZRL Adventure evaluation reports.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    compare = subparsers.add_parser("compare", help="Create an aligned multi-checkpoint comparison JSON.")
    compare.add_argument("reports", nargs="+", type=Path, help="Evaluation summary JSON files or report directories.")
    compare.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command != "compare":
        raise SystemExit(f"Unsupported command: {args.command}")
    if len(args.reports) < 2:
        raise SystemExit("At least two evaluation reports are required")
    output = args.output or Path(
        f"evaluation_comparison_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    )
    comparison = write_comparison_report(args.reports, output)
    print(json.dumps({"output": str(output.resolve()), "comparability": comparison["comparability"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
