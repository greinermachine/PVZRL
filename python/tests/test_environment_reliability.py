"""Headless contracts: no Unity process or live bridge required."""
from __future__ import annotations

import copy
import numpy as np
import pytest

from pvzrl.core.action_space import (
    ADVENTURE_IDENTITY_ACTION_COUNT,
    CELLS_PER_SLOT,
    adventure_identity_action_to_slot_cell,
    structural_adventure_identity_mask,
)
from pvzrl.testing.refactor_support import make_wrapper, observation_for_wrapper


@pytest.mark.parametrize("rows", [5, 6])
@pytest.mark.parametrize("slots", [0, 1, 4, 14])
def test_structural_mask_keeps_fixed_decoder_and_excludes_padding(rows, slots):
    mask = structural_adventure_identity_mask(slots, rows=rows)
    assert len(mask) == ADVENTURE_IDENTITY_ACTION_COUNT
    assert mask[0]
    assert sum(mask) == 1 + slots * rows * 10
    for action_id in range(1, len(mask)):
        decoded = adventure_identity_action_to_slot_cell(action_id, rows=rows)
        assert (1 + decoded["slot_index"] * CELLS_PER_SLOT
                + decoded["row"] * 10 + decoded["column"]) == action_id
        assert mask[action_id] == (decoded["slot_index"] < slots and decoded["row"] < rows)


def test_reset_seed_reaches_bridge_and_preserves_none(monkeypatch):
    wrapper = make_wrapper()
    wrapper.config.wait_for_board = False
    wrapper.config.wait_gameplay_ready = False
    obs = observation_for_wrapper(wrapper)
    seeds = []
    monkeypatch.setattr(wrapper.base.client, "request",
                        lambda method, **kwargs: seeds.append((method, kwargs["seed"])) or {"ok": True})
    monkeypatch.setattr(wrapper.base, "reset", lambda **kwargs: (
        copy.deepcopy(obs), {"reset": {"ok": True, "resetSuccess": True, "methodUsed": "test_reset"}}))
    try:
        first, _ = wrapper.reset(seed=2**32 + 27)
        sample_1 = wrapper.action_space.sample()
        random_1 = wrapper.np_random.random()
        second, _ = wrapper.reset(seed=2**32 + 27)
        assert sample_1 == wrapper.action_space.sample()
        assert random_1 == wrapper.np_random.random()
        wrapper.reset()
        assert seeds == [("configure", 27)] * 3
        assert wrapper.observation_space.contains(first)
        np.testing.assert_array_equal(first, second)
    finally:
        wrapper.base.client.close()


def test_encoded_observation_rejects_nan_instead_of_training_on_it():
    wrapper = make_wrapper()
    try:
        obs = observation_for_wrapper(wrapper)
        encoded = wrapper._encode_observation(obs)
        assert encoded.dtype == np.float32
        assert wrapper.observation_space.contains(encoded)
        obs = copy.deepcopy(obs)
        obs["time"] = float("nan")
        with pytest.raises(ValueError, match="Non-finite"):
            wrapper._encode_observation(obs)
    finally:
        wrapper.base.client.close()


def test_generalist_reset_seeds_curriculum_before_sampling(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gymnasium import spaces
    import pvzrl.adventure.generalist as generalist
    from tests.test_adventure_generalist_14slot_identity import fake_generalist_env

    env = fake_generalist_env(tmp_path)
    env.action_space = spaces.Discrete(841)
    env.strict_startup_validation = False
    env._base_fusion_policy = "none"
    env.config.fusion_policy = "none"
    env.config.enable_fusion_curriculum = True
    env.config.fusion_curriculum_prob = 0.5
    env.config.plant_types = [1, 1, 0, 0]
    configured = []
    draws = []
    env.base = SimpleNamespace(config=SimpleNamespace(fusion_policy="none"),
                               configure=lambda: configured.append(env.base.config.seed))
    env._safe_adventure_state = lambda: {}
    sample_mode = env._sample_curriculum_mode
    env._sample_curriculum_mode = lambda: draws.append(env.curriculum.rng.random()) or sample_mode()
    env.start_episode_from_observation = lambda observation, reset_info: (observation, reset_info)
    monkeypatch.setattr(generalist, "build_live_status", lambda *_a, **_kw: {})
    monkeypatch.setattr(generalist, "prepare_adventure_gameplay",
                        lambda *_a, **_kw: ({"frame": 1}, {"reset": True}, ""))

    env.reset(seed=127)
    first = env.current_curriculum_mode
    env.reset(seed=127)
    assert env.current_curriculum_mode == first
    assert draws[0] == draws[1]
    assert configured == [127, 127]
