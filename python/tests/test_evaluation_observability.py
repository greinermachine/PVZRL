from __future__ import annotations

import copy
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import pytest

from pvzrl.adventure.evaluation import (
    ACTION_TIMEOUT,
    BOARD_REFRESH,
    BRIDGE_FAILURE,
    GAMEPLAY_LOSS,
    HARD_STEP_LIMIT,
    POST_WIN_TRANSITION_FAILURE,
    RESET_FAILURE,
    SOFT_STEP_LIMIT,
    SUCCESS,
    EvaluationArtifactWriter,
    aggregate_episode_records,
    atomic_write_json,
    build_arg_parser,
    build_episode_record,
    classify_termination,
    compare_evaluation_reports,
    evaluation_protocol,
    load_evaluation_report,
    write_comparison_report,
)
from pvzrl.adventure.runner import build_rows_payload
from pvzrl.gui.status import LiveStatusReader
from pvzrl.runtime.telemetry import LIVE_STATUS_SCHEMA_VERSION, LiveStatusWriter


CONTRACT: Dict[str, Any] = {
    "run_id": "focused-eval",
    "model_family": "adventure_generalist_14slot",
    "action_space_mode": "adventure_14slot_identity_full_v2",
    "action_count": 841,
    "action_decoder_version": "seedslot14x60_padded6x10_plus_wait_v2",
    "observation_version": "adventure_14slot_identity_full_v2",
    "observation_shape": [4364],
    "rows": 6,
    "cols": 10,
    "seed": 7,
    "seed_list": ["SunFlower", "Peashooter"],
    "max_adventure_levels": 2,
    "max_attempts_per_level": 2,
    "advance_on_wins": 1,
    "adventure_start_level": 1,
    "adventure_soft_max_steps": 2000,
    "adventure_hard_max_steps": 3500,
    "adventure_final_wave_extension": True,
}


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"result": "win"}, SUCCESS),
        ({"result": "loss"}, GAMEPLAY_LOSS),
        ({"result": "timeout", "timeout_classification": "soft_cap"}, SOFT_STEP_LIMIT),
        ({"result": "timeout"}, HARD_STEP_LIMIT),
        ({"bridge_errors": 1}, BRIDGE_FAILURE),
        ({"action_freeze_count": 1}, ACTION_TIMEOUT),
        ({"board_refresh_detected_count": 1}, BOARD_REFRESH),
        ({"blocked_reason": "loss_retry_failed"}, RESET_FAILURE),
        (
            {"result": "win", "post_win_blocked_reason": "post_win_transition_failed"},
            POST_WIN_TRANSITION_FAILURE,
        ),
    ],
)
def test_termination_taxonomy(values: Dict[str, Any], expected: str) -> None:
    assert classify_termination(values).code == expected


def _record(
    *,
    index: int,
    level: int,
    result: str,
    reward: float,
    steps: int,
    source: str,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    attempt: Dict[str, Any] = {
        "attempt": index,
        "result": result,
        "episode_reward": reward,
        "episode_length": steps,
        "selected_seeds": ["SunFlower", "Peashooter"],
        "episode_summary": {
            "action_source_counts": {source: steps},
            "wait_actions": 2,
            "plant_actions": max(0, steps - 2),
            "illegal_actions": 1,
            "sun_spent": 100,
            "sun_remaining": 50,
            "plants_placed": 3,
            "fusion_attempted_count": 2,
            "fusion_success_count": 1,
            "mowers_lost": 0,
        },
    }
    attempt.update(extra or {})
    return build_episode_record(
        evaluation_id="eval-test",
        checkpoint_identity={"path": "model.zip", "sha256": "abc", "model_timesteps": 1000},
        run_id="run-test",
        level={"level": level, "progression_index": level},
        attempt=attempt,
        episode_index=index,
        evaluation_seed=7,
        deterministic=True,
        configured_control_mode="model-only",
        recorded_at=1.0,
    )


def test_aggregate_separates_policy_infrastructure_and_control_modes() -> None:
    records = [
        _record(index=1, level=1, result="win", reward=10.0, steps=10, source="model"),
        _record(index=2, level=1, result="loss", reward=0.0, steps=20, source="twitch"),
        _record(
            index=3,
            level=2,
            result="loss",
            reward=-10.0,
            steps=5,
            source="model",
            extra={"bridge_errors": 1},
        ),
    ]

    summary = aggregate_episode_records(records)

    assert summary["episodes"] == 3
    assert summary["policy_episodes"] == 3
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["raw_success_rate"] == pytest.approx(1 / 3)
    assert summary["infrastructure_failures"] == 1
    assert summary["mean_reward"] == pytest.approx(0.0)
    assert summary["median_episode_steps"] == pytest.approx(10.0)
    assert summary["actions"]["action_source_counts"] == {"model": 15, "twitch": 20}
    assert summary["control_mode_counts"] == {"model-only": 2, "viewer-assisted": 1}
    assert sum(condition["episodes"] for condition in summary["conditions"]) == 3
    assert records[2]["termination"]["code"] == BRIDGE_FAILURE
    assert records[2]["policy_outcome"]["code"] == GAMEPLAY_LOSS
    assert summary["per_level"][0]["level"] == 1


def test_artifacts_are_collision_free_self_describing_and_comparable(tmp_path: Path) -> None:
    model = tmp_path / "checkpoint.zip"
    model.write_bytes(b"checkpoint-one")
    metadata = tmp_path / "checkpoint.metadata.json"
    metadata.write_text(json.dumps(CONTRACT), encoding="utf-8")
    config = {**CONTRACT, "metadata_path": str(metadata)}

    writer = EvaluationArtifactWriter(
        run_dir=tmp_path / "run",
        model_path=model,
        config=config,
        model_timesteps=1000,
        deterministic=True,
        evaluation_id="same-name",
        started_at=1.0,
    )
    assert writer.episodes_path.is_file()
    writer.append_episode(
        {"level": 1, "adventure_level_label": "1-1"},
        {
            "attempt": 1,
            "result": "win",
            "episode_reward": 12.0,
            "episode_length": 15,
            "selected_seeds": ["SunFlower", "Peashooter"],
            "episode_summary": {"action_source_counts": {"model": 15}},
        },
    )
    report = writer.finalize({"stop_reason": "max_levels_reached", "levels": [{"level": 1}]})

    assert report["checkpoint"]["sha256"] == hashlib.sha256(b"checkpoint-one").hexdigest()
    assert report["checkpoint"]["metadata_sha256"] == hashlib.sha256(metadata.read_bytes()).hexdigest()
    assert report["model_metadata"]["action_count"] == 841
    assert report["model_metadata"]["observation_shape"] == [4364]
    assert report["protocol"]["mode"] == "adventure_sweep"
    assert report["protocol"]["paired_episode_conditions_supported"] is False
    assert len(writer.episodes_path.read_text(encoding="utf-8").splitlines()) == 1

    second_writer = EvaluationArtifactWriter(
        run_dir=tmp_path / "run",
        model_path=model,
        config=config,
        model_timesteps=2000,
        deterministic=True,
        evaluation_id="same-name",
        started_at=2.0,
    )
    assert second_writer.directory != writer.directory

    second_report = copy.deepcopy(report)
    second_report["evaluation_id"] = "eval-2000"
    second_report["checkpoint"]["model_timesteps"] = 2000
    aligned = compare_evaluation_reports([report, second_report])
    assert aligned["comparability"]["status"] == "ALIGNED"
    assert aligned["overall"]["success_rate"][writer.evaluation_id] == 1.0
    assert aligned["overall"]["illegal_action_rate"][writer.evaluation_id] == 0.0
    assert aligned["overall"]["mean_final_wave"][writer.evaluation_id] == 0.0
    assert aligned["per_level"]["1"]["eval-2000"]["successes"] == 1
    second_summary_path = tmp_path / "second-evaluation-summary.json"
    comparison_path = tmp_path / "checkpoint-comparison.json"
    atomic_write_json(second_summary_path, second_report)
    serialized = write_comparison_report(
        [writer.summary_path, second_summary_path],
        comparison_path,
    )
    assert comparison_path.is_file()
    assert serialized["comparability"]["status"] == "ALIGNED"
    assert json.loads(comparison_path.read_text(encoding="utf-8"))["schema_version"] == 1

    mismatched_distribution = copy.deepcopy(second_report)
    mismatched_distribution["protocol"]["max_attempts_per_level"] = 3
    assert compare_evaluation_reports([report, mismatched_distribution])["comparability"]["status"] == "UNKNOWN"

    mismatched_conditions = copy.deepcopy(second_report)
    mismatched_conditions["summary"]["conditions"][0]["condition_id"] = "different-live-condition"
    assert compare_evaluation_reports([report, mismatched_conditions])["comparability"]["status"] == "UNKNOWN"

    incompatible = copy.deepcopy(second_report)
    incompatible["model_metadata"]["action_count"] = 701
    assert compare_evaluation_reports([report, incompatible])["comparability"]["status"] == "INCOMPATIBLE"


class _Clock:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def test_canonical_live_status_preserves_aliases_and_bounds_events(tmp_path: Path) -> None:
    path = tmp_path / "live_status.json"
    clock = _Clock(1_000.0)
    writer = LiveStatusWriter(
        path,
        min_interval_seconds=0.0,
        canonical=True,
        event_limit=2,
        wall_clock=clock,
    )
    writer.record_event("first", context={"observation": {"large": "omitted"}, "detail": "one"})
    writer.record_event("second", step=2)
    writer.record_event("third", severity="warning", step=3)
    legacy = {
        "mode": "adventure_generalist_14slot_eval",
        "status": "running",
        "active_run": "runs/example",
        "model_path": "model.zip",
        "action_count": 841,
        "compatibility": {"rows": 6, "cols": 10, "live_rows": 5, "live_cols": 10},
        "gameplay": {"wave": 3, "board_rows": 5, "board_cols": 10},
        "agent": {"last_action_source": "model"},
        "events": [
            {
                "event": "timeout_reset_requested",
                "episode_step": 9,
                "timeout_type": "max_steps",
                "raw_observation": {"large": "omitted"},
            }
        ],
    }
    assert writer.write(legacy)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["mode"] == legacy["mode"]
    assert payload["status_schema_version"] == LIVE_STATUS_SCHEMA_VERSION
    assert payload["runtime"]["heartbeat_sequence"] == 1
    assert payload["model"]["action_count"] == 841
    assert payload["game"]["board_rows"] == 5
    assert payload["game"]["policy_rows"] == 6
    assert payload["streamer"]["last_action_source"] == "model"
    assert [event["event"] for event in payload["recent_events"]] == [
        "third",
        "timeout_reset_requested",
    ]
    timeout_event = payload["recent_events"][-1]
    assert timeout_event["step"] == 9
    assert timeout_event["context"] == {"timeout_type": "max_steps"}
    assert len(payload["errors"]["recent_events"]) == 2


def test_reader_uses_embedded_heartbeat_for_stale_detection(tmp_path: Path) -> None:
    path = tmp_path / "live_status.json"
    path.write_text(json.dumps({"status": "running", "updated_at": time.time() - 60.0}), encoding="utf-8")
    os.utime(path, None)

    payload, info = LiveStatusReader(path).read()

    assert payload is not None
    assert info["age_source"] == "payload.updated_at"
    assert info["age"] >= 30.0
    assert info["health"] == "DEAD"


def test_single_level_protocol_compare_cli_and_six_row_default() -> None:
    protocol = evaluation_protocol(
        {
            **CONTRACT,
            "max_adventure_levels": 1,
            "max_attempts_per_level": 10,
        },
        deterministic=True,
    )
    assert protocol["mode"] == "single_level"
    assert protocol["max_adventure_levels"] == 1
    assert protocol["max_attempts_per_level"] == 10
    args = build_arg_parser().parse_args(
        ["compare", "first/evaluation_summary.json", "second/evaluation_summary.json"]
    )
    assert args.command == "compare"
    assert len(args.reports) == 2
    assert list(build_rows_payload({}, {})) == ["0", "1", "2", "3", "4", "5"]


def test_missing_checkpoint_and_report_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        EvaluationArtifactWriter(
            run_dir=tmp_path / "run",
            model_path=tmp_path / "missing-model.zip",
            config=CONTRACT,
            model_timesteps=0,
            deterministic=True,
        )
    with pytest.raises(FileNotFoundError):
        load_evaluation_report(tmp_path / "missing-evaluation-summary.json")


def test_reader_reports_missing_and_malformed_status(tmp_path: Path) -> None:
    path = tmp_path / "live_status.json"
    reader = LiveStatusReader(path)
    payload, info = reader.read()
    assert payload is None
    assert info["health"] == "MISSING"

    path.write_text('{"status":', encoding="utf-8")
    payload, info = reader.read()
    assert payload is None
    assert info["health"] == "MALFORMED"
    assert info["parse_error"]
