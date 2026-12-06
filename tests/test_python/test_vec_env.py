import gzip
import hashlib
import inspect
import os
import pickle
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.registration import EnvSpec


def _sha(array):
    array = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _ptr(array):
    return int(np.asarray(array).__array_interface__["data"][0])


def _single_info(vector_infos, env_num):
    info = {}
    for key, value in vector_infos.items():
        if key.startswith("_"):
            continue
        mask = vector_infos.get(f"_{key}")
        if mask is not None and not bool(mask[env_num]):
            continue
        if isinstance(value, dict):
            info[key] = _single_info(value, env_num)
        else:
            info[key] = value[env_num]
    return info


def _infos_to_list(vector_infos, num_envs):
    return [_single_info(vector_infos, env_num) for env_num in range(num_envs)]


def _step(env, actions):
    obs, rewards, terminations, truncations, infos = env.step(actions)
    assert truncations.shape == (env.num_envs,)
    assert not np.any(truncations)
    return obs, rewards, terminations, _infos_to_list(infos, env.num_envs)


def test_retro_vec_env_binding_is_private():
    from env_stableretro_turbo import _retro

    assert not hasattr(_retro, "RetroVecEnv")
    assert hasattr(_retro, "_RetroVecEnv")
    for name in (
        "initial_state_names",
        "initial_state_policy_names",
        "initial_state_weights",
        "set_initial_states",
        "set_initial_state_weights",
    ):
        assert not hasattr(_retro._RetroVecEnv, name)


def test_retro_vec_env_legacy_aliases_are_removed():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    params = inspect.signature(RetroVecEnv.__init__).parameters
    assert params["use_fire_reset"].default is False
    assert params["render_mode"].default is None
    assert not any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    assert tuple(params) == (
        "self",
        "game",
        "state",
        "scenario",
        "info",
        "use_restricted_actions",
        "record",
        "players",
        "inttype",
        "obs_type",
        "render_mode",
        "num_envs",
        "num_threads",
        "rom_path",
        "transport",
        "obs_copy",
        "obs_resize",
        "obs_crop",
        "obs_crop_mode",
        "obs_crop_fill",
        "obs_grayscale",
        "obs_resize_algorithm",
        "obs_layout",
        "frame_skip",
        "frame_stack",
        "maxpool_last_two",
        "noop_reset_max",
        "use_fire_reset",
        "sticky_action_prob",
        "reward_clip",
        "info_filter",
        "info_frame_stack_keys",
        "state_catalog",
    )
    assert tuple(parameter.default for parameter in tuple(params.values())[1:]) == (
        inspect.Parameter.empty,
        None,
        None,
        None,
        "default",
        False,
        1,
        "stable",
        "image",
        None,
        1,
        None,
        None,
        "default",
        "safe_view",
        (84, 84),
        None,
        "remove",
        0,
        True,
        "area",
        "chw",
        4,
        4,
        False,
        0,
        False,
        0.0,
        False,
        "all",
        None,
        None,
    )
    assert all(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY
        for parameter in tuple(params.values())[11:]
    )
    for name in (
        "copy_observations",
        "unsafe_zero_copy",
        "info_mode",
        "info_keys",
        "done_on_info",
        "done_on",
        "autoreset_mode",
    ):
        assert name not in params


def test_retro_vec_env_public_export():
    from gymnasium.vector import AutoresetMode

    import env_stableretro_turbo as retro

    assert issubclass(retro.RetroVecEnv, gym.vector.VectorEnv)
    assert retro.RetroVecEnv.metadata["autoreset_mode"] is AutoresetMode.DISABLED
    assert retro.RetroVecEnv.metadata["turbo_api_version"] == 2
    assert retro.RetroVecEnv.metadata["transition_transport"] == "numpy"
    assert retro.RetroVecEnv.metadata["render_modes"] == ["rgb_array"]
    assert "RetroVectorEnv" not in retro.__all__
    assert not hasattr(retro, "RetroVectorEnv")


def test_generic_gymnasium_registration_is_vector_only_and_idempotent(monkeypatch):
    import env_stableretro_turbo as retro

    spec = gym.spec(retro.GYMNASIUM_ENV_ID)
    assert spec.entry_point is None
    assert spec.vector_entry_point == "env_stableretro_turbo:_make_gymnasium_vec_env"
    assert spec.kwargs == {}
    retro._register_gymnasium_env()

    with pytest.raises(gym.error.Error, match="entry_point is not specified"):
        gym.make(retro.GYMNASIUM_ENV_ID, game="Dr88-FamiconIntro")
    with pytest.raises(TypeError, match="game"):
        gym.make_vec(retro.GYMNASIUM_ENV_ID, num_envs=1)

    monkeypatch.setitem(
        gym.registry,
        retro.GYMNASIUM_ENV_ID,
        EnvSpec(
            id=retro.GYMNASIUM_ENV_ID,
            entry_point=None,
            vector_entry_point="tests:conflicting_factory",
        ),
    )
    with pytest.raises(gym.error.Error, match="conflicting specification"):
        retro._register_gymnasium_env()


def test_module_qualified_gymnasium_id_registers_in_a_clean_process():
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-c",
            'exec("""import gymnasium as gym\n'
            "assert 'EnvStableRetroTurbo-v0' not in gym.registry\n"
            "try:\n"
            "    gym.make_vec('env_stableretro_turbo:EnvStableRetroTurbo-v0', num_envs=1)\n"
            "except TypeError as exc:\n"
            "    assert 'game' in str(exc)\n"
            "else:\n"
            "    raise AssertionError('game was not required')\n"
            "spec = gym.spec('EnvStableRetroTurbo-v0')\n"
            "assert spec.vector_entry_point == "
            '\'env_stableretro_turbo:_make_gymnasium_vec_env\'\n""")',
        ],
        check=True,
        cwd=root,
    )


def test_retro_vec_env_imports_without_sb3():
    code = """
import builtins
original_import = builtins.__import__
def blocked_import(name, *args, **kwargs):
    if name == 'stable_baselines3' or name.startswith('stable_baselines3.'):
        raise ModuleNotFoundError(name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked_import
import env_stableretro_turbo
from env_stableretro_turbo.vec_env import RetroVecEnv
assert env_stableretro_turbo.RetroVecEnv is RetroVecEnv
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
    )


def _empty_info_path(tmp_path):
    empty_info = tmp_path / "empty_info.json"
    empty_info.write_text('{"info": {}}', encoding="utf-8")
    return empty_info


def _time_reward_info_path(tmp_path):
    reward_info = tmp_path / "time_reward_info.json"
    reward_info.write_text(
        """
{
  "info": {
    "frame_reward_source": {
      "address": 0,
      "type": "|u1"
    }
  },
  "reward": {
    "time": {
      "measurement": "delta",
      "op": "positive",
      "reference": 0,
      "reward": 1.0,
      "penalty": 0.0
    }
  }
}
""",
        encoding="utf-8",
    )
    return reward_info


def _done_on_frame_info_path(tmp_path):
    done_info = tmp_path / "done_on_frame_info.json"
    done_info.write_text(
        """
{
  "info": {
    "frame_reward_source": {
      "address": 0,
      "type": "|u1"
    }
  },
  "done": {
    "variables": {
      "frame_reward_source": {
        "op": "greater-than",
        "reference": 0
      }
    }
  }
}
""",
        encoding="utf-8",
    )
    return done_info


def _life_counter_info_path(tmp_path):
    life_info = tmp_path / "life_counter_info.json"
    life_info.write_text(
        """
{
  "info": {
    "lives": {
      "address": 0,
      "type": "|u1"
    }
  }
}
""",
        encoding="utf-8",
    )
    return life_info


def _make_test_retro_vec_env(tmp_path, **kwargs):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    num_envs = kwargs.pop("num_envs", 2)
    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    empty_info = _empty_info_path(tmp_path)

    defaults = {
        "obs_resize": (84, 84),
        "obs_grayscale": True,
        "obs_layout": "hwc",
        "frame_skip": 2,
        "frame_stack": 4,
        "num_threads": 2,
    }
    defaults.update(kwargs)
    return RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=num_envs,
        rom_path=str(rom_path),
        info=str(empty_info),
        scenario=str(empty_info),
        **defaults,
    )


def test_generic_gymnasium_factory_runs_native_vector_env(tmp_path):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    empty_info = _empty_info_path(tmp_path)
    env = gym.make_vec(
        "env_stableretro_turbo:EnvStableRetroTurbo-v0",
        game="Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=2,
        num_threads=2,
        rom_path=str(rom_path),
        info=str(empty_info),
        scenario=str(empty_info),
        frame_skip=1,
    )
    try:
        assert isinstance(env, RetroVecEnv)
        observations, _infos = env.reset(seed=7)
        assert env.observation_space.contains(observations)
        transition = env.step(
            np.zeros((2, env.num_buttons), dtype=np.uint8),
        )
        assert env.observation_space.contains(transition[0])
    finally:
        env.close()


def test_retro_vec_env_ram_is_lane_aligned_owned_and_read_only(tmp_path):
    env = _make_test_retro_vec_env(tmp_path, num_envs=2)
    try:
        env.reset(seed=7)
        first = env.ram()
        assert first.shape[0] == 2
        assert first.shape[1] > 0
        assert first.dtype == np.uint8
        assert first.flags.owndata
        assert not first.flags.writeable
        actions = np.zeros((2, env.num_buttons), dtype=np.uint8)
        env.step(actions)
        second = env.ram()
        assert second.flags.owndata
        assert not np.shares_memory(first, second)
    finally:
        env.close()


def _street_fighter_rom_path_or_skip():
    import env_stableretro_turbo as retro

    try:
        return retro.data.get_original_romfile_path(
            "StreetFighterIISpecialChampionEdition-Genesis-v0",
        )
    except FileNotFoundError:
        pytest.skip(
            "StreetFighterIISpecialChampionEdition-Genesis-v0 ROM is not imported locally",
        )


@pytest.mark.parametrize("state", ["default", "none"])
def test_retro_vec_env_genesis_geometry_matches_scalar_if_rom_present(state):
    import env_stableretro_turbo as retro

    game = "StreetFighterIISpecialChampionEdition-Genesis-v0"
    state_value = retro.State.DEFAULT if state == "default" else retro.State.NONE
    rom_path = _street_fighter_rom_path_or_skip()
    scalar = retro.make(game, state=state_value, render_mode="rgb_array")
    env = retro.RetroVecEnv(
        game,
        state=state_value,
        num_envs=1,
        num_threads=1,
        rom_path=rom_path,
        render_mode="rgb_array",
        obs_resize=None,
        obs_grayscale=False,
        obs_layout="hwc",
        frame_skip=1,
        frame_stack=1,
    )
    try:
        assert env.single_observation_space.shape == (200, 256, 3)
        assert env.native.observation_shape() == (200, 256, 3)
        for reset_index in range(3):
            scalar_obs, _ = scalar.reset(seed=reset_index)
            observations, _ = env.reset(seed=reset_index)
            assert observations.shape == (1, 200, 256, 3)
            assert env.observation_space.contains(observations)
            np.testing.assert_array_equal(observations[0], scalar_obs)
            assert np.asarray(env.render()).shape == (
                224,
                256 if state_value == retro.State.DEFAULT else 320,
                3,
            )

            action = np.zeros((1, env.num_buttons), dtype=np.uint8)
            for _ in range(3):
                observations = env.step(action)[0]
                scalar_obs = scalar.step(action[0])[0]
                assert observations.shape == env.observation_space.shape
                np.testing.assert_array_equal(observations[0], scalar_obs)
    finally:
        env.close()
        scalar.close()


@pytest.mark.parametrize("obs_copy", ["copy", "safe_view", "unsafe_view"])
@pytest.mark.parametrize(
    ("obs_layout", "preprocessing"),
    [
        ("hwc", {"obs_grayscale": False, "frame_stack": 1}),
        (
            "chw",
            {
                "obs_crop": (8, 4, 4, 4),
                "obs_grayscale": True,
                "frame_stack": 4,
            },
        ),
        (
            "hwc",
            {
                "obs_crop": (8, 4, 4, 4),
                "obs_crop_mode": "mask",
                "obs_grayscale": True,
                "obs_resize": (84, 84),
                "obs_resize_algorithm": "area",
                "frame_skip": 2,
                "frame_stack": 4,
                "maxpool_last_two": True,
            },
        ),
    ],
)
def test_retro_vec_env_genesis_saved_state_geometry_preprocessing_modes_if_rom_present(
    obs_copy,
    obs_layout,
    preprocessing,
):
    import env_stableretro_turbo as retro

    env = retro.RetroVecEnv(
        "StreetFighterIISpecialChampionEdition-Genesis-v0",
        state=retro.State.DEFAULT,
        num_envs=1,
        num_threads=1,
        rom_path=_street_fighter_rom_path_or_skip(),
        obs_copy=obs_copy,
        obs_layout=obs_layout,
        **preprocessing,
    )
    try:
        assert env.native.observation_shape() == env.single_observation_space.shape
        actions = np.zeros((1, env.num_buttons), dtype=np.uint8)
        for seed in range(2):
            observations = env.reset(seed=seed)[0]
            assert observations.shape == env.observation_space.shape
            assert env.observation_space.contains(observations)
            assert np.any(observations)
            for _ in range(2):
                observations = env.step(actions)[0]
                assert observations.shape == env.observation_space.shape
                assert env.observation_space.contains(observations)
    finally:
        env.close()


def test_retro_vec_env_genesis_catalog_masked_reset_geometry_if_rom_present():
    import env_stableretro_turbo as retro

    state = "Champion.Level1.RyuVsGuile"
    env = retro.RetroVecEnv(
        "StreetFighterIISpecialChampionEdition-Genesis-v0",
        state_catalog=[state],
        num_envs=2,
        num_threads=2,
        rom_path=_street_fighter_rom_path_or_skip(),
        obs_copy="safe_view",
        obs_resize=None,
        obs_grayscale=True,
        obs_layout="hwc",
        frame_skip=1,
        frame_stack=2,
    )
    try:
        observations, infos = env.reset(seed=[11, 22])
        assert observations.shape == (2, 200, 256, 2)
        assert env.state_catalog == (state,)
        np.testing.assert_array_equal(infos["state_index"], [0, 0])

        actions = np.zeros((2, env.num_buttons), dtype=np.uint8)
        observations = env.step(actions)[0]
        unselected = observations[1].copy()
        observations, infos = env.reset(
            seed=[33, None],
            options={
                "reset_mask": np.array([True, False], dtype=np.bool_),
                "state_indices": np.array([0, 0], dtype=np.int32),
            },
        )
        assert observations.shape == env.observation_space.shape
        np.testing.assert_array_equal(observations[1], unselected)
        np.testing.assert_array_equal(infos["state_index"], [0, 0])

        for _ in range(2):
            observations = env.reset()[0]
            assert observations.shape == env.observation_space.shape
            observations = env.step(actions)[0]
            assert observations.shape == env.observation_space.shape
    finally:
        env.close()


def test_retro_vec_env_gymnasium_contract(tmp_path):
    from gymnasium.vector import AutoresetMode

    env = _make_test_retro_vec_env(tmp_path, info_filter="terminal")
    try:
        obs, infos = env.reset(seed=123)
        assert obs.shape == env.observation_space.shape
        assert isinstance(infos, dict)
        assert not {"state", "start_state"} & set(infos)
        assert env.metadata["autoreset_mode"] is AutoresetMode.DISABLED
        assert env.num_envs == 2
        assert env.action_space.shape == (2, *env.single_action_space.shape)
        assert env.observation_space.shape == (
            2,
            *env.single_observation_space.shape,
        )

        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        step_result = env.step(actions)
        assert len(step_result) == 5
        obs, rewards, terminations, truncations, infos = step_result
        assert obs.shape == env.observation_space.shape
        assert rewards.shape == (env.num_envs,)
        assert terminations.shape == (env.num_envs,)
        assert truncations.shape == (env.num_envs,)
        assert isinstance(infos, dict)
    finally:
        env.close()


def test_retro_vec_env_turbo_api_v2_capabilities_ownership_and_rendering(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        obs_copy="safe_view",
        render_mode="rgb_array",
    )
    try:
        observations, infos = env.reset(seed=41)
        assert env.observation_ownership == "safe_view"
        assert env.observation_buffer_depth == 2
        assert env.live_snapshots_deterministic is env.supports_live_snapshots
        assert tuple(env.capabilities) == (
            "supported_action_modes",
            "supported_observation_layouts",
            "supported_observation_color_modes",
            "supported_resize_algorithms",
            "supported_crop_modes",
            "supported_observation_copy_modes",
            "supported_transition_transports",
            "supports_async_step",
            "supports_branching",
            "supports_device_api",
            "supports_emulator_ram",
            "supports_enemy_variants",
            "supports_fire_reset",
            "supports_info_frame_stack",
            "supports_live_snapshots",
            "supports_maxpool_last_two",
            "supports_noop_reset",
            "supports_per_lane_rgb",
            "supports_reward_clipping",
            "supports_snapshot_codec",
            "supports_state_catalog",
            "supports_sticky_action_prob",
            "supports_surface_variants",
        )
        assert env.capabilities["supported_action_modes"] == (
            "all",
            "filtered",
            "discrete",
            "multi_discrete",
            "custom_discrete",
        )
        assert tuple(env.signal_schema) == ()
        with pytest.raises(TypeError, match="NumPy array"):
            env.step([0] * env.num_envs)
        transition = env.step(np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8))
        for value in (
            observations,
            *transition[:4],
            *infos.values(),
            *transition[4].values(),
        ):
            assert value.dtype != np.dtype(object)
        images = env.get_images()
        assert len(images) == env.num_envs
        assert all(image is not None and image.dtype == np.uint8 for image in images)
        np.testing.assert_array_equal(env.render_lane(1), images[1])
        np.testing.assert_array_equal(env.render(), images[0])
    finally:
        env.close()


def test_retro_vec_env_rendering_is_disabled_by_default(tmp_path):
    env = _make_test_retro_vec_env(tmp_path, num_envs=2)
    try:
        env.reset()
        assert env.render() is None
        assert env.render_lane(1) is None
        assert env.get_images() == [None, None]
    finally:
        env.close()


def test_retro_vec_env_v2_shared_defaults_resolve_filtered_chw_stack():
    import env_stableretro_turbo as retro

    env = retro.RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        rom_path=_mario_rom_path_or_skip(),
    )
    try:
        observations, infos = env.reset(seed=23)
        assert observations.shape == (1, 4, 84, 84)
        assert env.action_mode == "filtered"
        assert infos["state_index"].tolist() == [0]
        for name, spec in env.signal_schema.items():
            assert isinstance(spec["dtype"], str)
            assert isinstance(spec["shape"], tuple)
            if spec["available_on_reset"]:
                assert np.dtype(spec["dtype"]) == infos[name].dtype
                assert infos[name].shape[1:] == spec["shape"]
        assert env.render() is None
    finally:
        env.close()


def test_native_retro_vec_env_rejects_frame_geometry_before_observation_write(tmp_path):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo import _retro

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    info_path = _empty_info_path(tmp_path)
    num_buttons = len(retro.get_system_info("Nes")["buttons"])
    native = _retro._RetroVecEnv(
        1,
        str(rom_path),
        str(info_path),
        str(info_path),
        None,
        num_buttons,
        1,
        1,
        (0, 0, 0, 0),
        None,
        1,
        1,
        None,
        False,
        "nearest",
        False,
        0,
        -1,
        0.0,
        False,
        False,
        -1.0,
        1.0,
        1,
        "none",
        False,
        "hwc",
        None,
        None,
        None,
        0,
    )

    assert native.observation_shape() == (1, 1, 3)
    with pytest.raises(RuntimeError, match="native observation buffer is 1x1"):
        native.reset()


@pytest.mark.parametrize(
    "observations",
    [
        np.zeros((2, 2, 3, 1), dtype=np.uint8),
        np.zeros((2, 2, 2, 1), dtype=np.float32),
    ],
)
def test_retro_vec_env_rejects_native_observation_contract_mismatch(observations):
    import gymnasium as gym

    from env_stableretro_turbo.vec_env import RetroVecEnv

    env = RetroVecEnv.__new__(RetroVecEnv)
    env.observation_space = gym.spaces.Box(
        low=0,
        high=255,
        shape=(2, 2, 2, 1),
        dtype=np.uint8,
    )

    with pytest.raises(RuntimeError, match="native test returned observations"):
        env._set_observations(observations, "test")


def _make_crop_retro_vec_env(tmp_path, **kwargs):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    num_envs = kwargs.pop("num_envs", 1)
    info_path = kwargs.pop("info_path", _empty_info_path(tmp_path))
    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    defaults = {
        "obs_resize": None,
        "obs_grayscale": False,
        "obs_layout": "hwc",
        "frame_skip": 1,
        "frame_stack": 1,
        "num_threads": 1,
        "info_filter": "terminal",
    }
    defaults.update(kwargs)

    return RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=num_envs,
        rom_path=str(rom_path),
        info=str(info_path),
        scenario=str(info_path),
        **defaults,
    )


def test_retro_vec_env_crop_mask_signature_defaults():
    from env_stableretro_turbo.retro_env import RetroEnv
    from env_stableretro_turbo.vec_env import RetroVecEnv

    vec_sig = inspect.signature(RetroVecEnv)
    env_sig = inspect.signature(RetroEnv)

    assert vec_sig.parameters["obs_crop_mode"].default == "remove"
    assert vec_sig.parameters["obs_crop_fill"].default == 0
    assert "obs_crop_mode" not in env_sig.parameters
    assert "obs_crop_fill" not in env_sig.parameters


def test_retro_vec_env_crop_mask_preserves_full_canvas_shape(tmp_path):
    full_env = _make_crop_retro_vec_env(tmp_path)
    mask_env = _make_crop_retro_vec_env(
        tmp_path,
        obs_crop=(32, 0, 0, 0),
        obs_crop_mode="mask",
    )
    try:
        full_obs = full_env.reset()[0]
        mask_obs = mask_env.reset()[0]

        assert mask_env.observation_space.shape == full_env.observation_space.shape
        assert mask_obs.shape == full_obs.shape
    finally:
        full_env.close()
        mask_env.close()


def test_retro_vec_env_crop_remove_matches_default(tmp_path):
    default_env = _make_crop_retro_vec_env(
        tmp_path,
        obs_crop=(32, 0, 0, 0),
    )
    explicit_env = _make_crop_retro_vec_env(
        tmp_path,
        obs_crop=(32, 0, 0, 0),
        obs_crop_mode="remove",
    )
    full_env = _make_crop_retro_vec_env(tmp_path)
    try:
        default_obs = default_env.reset()[0]
        explicit_obs = explicit_env.reset()[0]
        full_obs = full_env.reset()[0]

        np.testing.assert_array_equal(explicit_obs, default_obs)
        assert explicit_obs.shape[1] == full_obs.shape[1] - 32
        assert (
            explicit_env.observation_space.shape == default_env.observation_space.shape
        )
    finally:
        default_env.close()
        explicit_env.close()
        full_env.close()


def test_retro_vec_env_crop_none_ignores_mask_mode(tmp_path):
    default_env = _make_crop_retro_vec_env(tmp_path)
    mask_mode_env = _make_crop_retro_vec_env(
        tmp_path,
        obs_crop=None,
        obs_crop_mode="mask",
        obs_crop_fill=123,
    )
    try:
        default_obs = default_env.reset()[0]
        mask_mode_obs = mask_mode_env.reset()[0]

        np.testing.assert_array_equal(mask_mode_obs, default_obs)
        assert (
            mask_mode_env.observation_space.shape == default_env.observation_space.shape
        )
    finally:
        default_env.close()
        mask_mode_env.close()


def test_retro_vec_env_crop_mask_fills_region_before_postprocess(
    tmp_path,
):
    full_env = _make_crop_retro_vec_env(tmp_path)
    mask_env = _make_crop_retro_vec_env(
        tmp_path,
        obs_crop=(32, 0, 0, 0),
        obs_crop_mode="mask",
        obs_crop_fill=17,
    )
    try:
        full_obs = full_env.reset()[0][0]
        mask_obs = mask_env.reset()[0][0]

        assert mask_obs.shape == full_obs.shape
        assert not np.array_equal(mask_obs, full_obs)
        np.testing.assert_array_equal(mask_obs[:32, :, :], 17)
        np.testing.assert_array_equal(mask_obs[32:, :, :], full_obs[32:, :, :])
    finally:
        full_env.close()
        mask_env.close()


@pytest.mark.parametrize("bad_mode", ["hide", "", "MASKED"])
def test_retro_vec_env_rejects_invalid_crop_mode(tmp_path, bad_mode):
    with pytest.raises(ValueError, match="obs_crop_mode must be 'remove' or 'mask'"):
        _make_crop_retro_vec_env(
            tmp_path,
            obs_crop=(32, 0, 0, 0),
            obs_crop_mode=bad_mode,
        )


@pytest.mark.parametrize("bad_fill", [-1, 256])
def test_retro_vec_env_rejects_invalid_crop_fill(tmp_path, bad_fill):
    with pytest.raises(ValueError, match="obs_crop_fill must be between 0 and 255"):
        _make_crop_retro_vec_env(
            tmp_path,
            obs_crop=(32, 0, 0, 0),
            obs_crop_mode="mask",
            obs_crop_fill=bad_fill,
        )


def test_retro_vec_env_disabled_autoreset_keeps_terminal_lane_until_reset(tmp_path):
    from gymnasium.vector import AutoresetMode

    done_info = _done_on_frame_info_path(tmp_path)
    manual_env = _make_crop_retro_vec_env(
        tmp_path,
        info_path=done_info,
        obs_resize=(16, 16),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=2,
        info_filter="terminal",
    )
    try:
        manual_obs, manual_reset_infos = manual_env.reset(seed=[123])
        assert manual_env.metadata["autoreset_mode"] is AutoresetMode.DISABLED
        assert "frame_reward_source" in _single_info(manual_reset_infos, 0)

        actions = np.zeros((1, manual_env.num_buttons), dtype=np.uint8)
        for _ in range(12):
            manual_result = manual_env.step(actions)
            manual_obs, _, manual_done, _, manual_infos = manual_result
            if bool(manual_done[0]):
                break
        else:
            pytest.fail("Dr88 fixture did not reach the terminal frame")

        manual_info = _single_info(manual_infos, 0)
        assert "final_obs" not in manual_info
        assert "final_info" not in manual_info
        terminal_obs = manual_obs.copy()

        with pytest.raises(RuntimeError, match="pending reset"):
            manual_env.step(actions)

        reset_obs, reset_infos = manual_env.reset(
            options={"reset_mask": np.array([True], dtype=np.bool_)},
        )
        assert reset_obs.shape == terminal_obs.shape
        assert "frame_reward_source" in _single_info(reset_infos, 0)
        manual_env.step(actions)
    finally:
        manual_env.close()


@pytest.mark.parametrize("removed_option", ["done_on", "autoreset_mode"])
def test_retro_vec_env_rejects_removed_constructor_options(tmp_path, removed_option):
    with pytest.raises(TypeError, match=removed_option):
        _make_test_retro_vec_env(tmp_path, **{removed_option: None})


def test_retro_vec_env_rejects_unsupported_render_mode_before_resources():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    with pytest.raises(ValueError, match="render_mode"):
        RetroVecEnv("missing-game", render_mode="human")


def test_retro_vec_env_masked_reset_preserves_unselected_lane(tmp_path):

    kwargs = {
        "info_filter": "all",
        "noop_reset_max": 3,
        "sticky_action_prob": 0.5,
    }
    info_path = _time_reward_info_path(tmp_path)
    env = _make_dr88_retro_vec_env(tmp_path, info_path, **kwargs)
    baseline_env = _make_dr88_retro_vec_env(tmp_path, info_path, **kwargs)
    try:
        obs, _ = env.reset(seed=[101, 202])
        baseline_obs, _ = baseline_env.reset(seed=[101, 202])
        np.testing.assert_array_equal(obs, baseline_obs)

        actions = np.zeros((2, env.num_buttons), dtype=np.uint8)
        actions[0, 0] = 1
        actions[1, -1] = 1
        for _ in range(2):
            obs, rewards, terminated, truncated, infos = env.step(actions)
            baseline_result = baseline_env.step(actions)
            np.testing.assert_array_equal(obs, baseline_result[0])
            np.testing.assert_array_equal(rewards, baseline_result[1])
            np.testing.assert_array_equal(terminated, baseline_result[2])
            np.testing.assert_array_equal(truncated, baseline_result[3])

        lane_one_before_reset = obs[1].copy()
        reset_obs, reset_infos = env.reset(
            seed=[303, 999],
            options={"reset_mask": np.array([True, False], dtype=np.bool_)},
        )
        np.testing.assert_array_equal(reset_obs[1], lane_one_before_reset)
        assert "frame_reward_source" in _single_info(reset_infos, 0)
        assert _single_info(reset_infos, 1) == {}

        for _ in range(3):
            result = env.step(actions)
            baseline_result = baseline_env.step(actions)
            np.testing.assert_array_equal(result[0][1], baseline_result[0][1])
            assert result[1][1] == baseline_result[1][1]
            assert result[2][1] == baseline_result[2][1]
            assert result[3][1] == baseline_result[3][1]
            assert _single_info(result[4], 1) == _single_info(baseline_result[4], 1)
    finally:
        env.close()
        baseline_env.close()


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"reset_mask": [True, False]}, TypeError, "NumPy array"),
        (
            {"reset_mask": np.array([True], dtype=np.bool_)},
            ValueError,
            "shape",
        ),
        (
            {"reset_mask": np.array([1, 0], dtype=np.uint8)},
            TypeError,
            "dtype",
        ),
        (
            {"reset_mask": np.array([False, False], dtype=np.bool_)},
            ValueError,
            "at least one lane",
        ),
    ],
)
def test_retro_vec_env_reset_mask_validation(tmp_path, options, error, message):
    env = _make_test_retro_vec_env(tmp_path)
    try:
        with pytest.raises(error, match=message):
            env.reset(options=options)
    finally:
        env.close()


def test_retro_vec_env_explicit_state_indices_and_per_lane_seeds():

    rom_path = _mario_rom_path_or_skip()
    kwargs = {
        "state_catalog": ("Level1-1", "Level1-4"),
        "info_filter": "all",
        "noop_reset_max": 3,
        "sticky_action_prob": 0.5,
    }
    env = _make_mario_retro_vec_env(2, rom_path, **kwargs)
    twin = _make_mario_retro_vec_env(2, rom_path, **kwargs)
    mask = np.array([True, False], dtype=np.bool_)
    try:
        obs, _ = env.reset(seed=123)
        twin_obs, _ = twin.reset(seed=[123, 124])
        np.testing.assert_array_equal(obs, twin_obs)

        lane_one_before = obs[1].copy()
        reset_obs, reset_infos = env.reset(
            seed=[777, 999],
            options={
                "reset_mask": mask,
                "state_indices": np.array([1, 999], dtype=np.int32),
            },
        )
        assert env.active_state_indices()[0] == 1
        np.testing.assert_array_equal(reset_obs[1], lane_one_before)
        assert _single_info(reset_infos, 0)["state_index"] == 1
        assert _single_info(reset_infos, 1) == {}

        default_obs, _ = env.reset(
            seed=[888, None],
            options={
                "reset_mask": mask,
            },
        )
        assert env.active_state_indices()[0] == 0
        np.testing.assert_array_equal(default_obs[1], lane_one_before)
    finally:
        env.close()
        twin.close()


def test_retro_vec_env_manual_reset_validates_before_mutation(tmp_path):
    env = _make_test_retro_vec_env(tmp_path)
    try:
        obs, _ = env.reset(seed=[11, 22])
        before = obs.copy()
        invalid_mask = np.array([True, False], dtype=np.bool_)

        with pytest.raises(ValueError, match="seed sequence length"):
            env.reset(seed=[123], options={"reset_mask": invalid_mask})
        with pytest.raises(TypeError, match="state_indices.*dtype"):
            env.reset(
                options={
                    "reset_mask": invalid_mask,
                    "state_indices": np.array([-1, -1], dtype=np.int64),
                },
            )
        with pytest.raises(ValueError, match="index state_catalog"):
            env.reset(
                options={
                    "reset_mask": invalid_mask,
                    "state_indices": np.array([1, -1], dtype=np.int32),
                },
            )
        with pytest.raises(ValueError, match="unsupported reset option"):
            env.reset(options={"reset_mask": invalid_mask, "unknown": True})

        np.testing.assert_array_equal(env._observations, before)
    finally:
        env.close()


def test_retro_vec_env_direct_rom_uses_power_on_catalog_index_zero(tmp_path):
    env = _make_test_retro_vec_env(tmp_path)
    try:
        _observations, infos = env.reset()
        assert env.state_catalog == ("none",)
        np.testing.assert_array_equal(
            env.active_state_indices(),
            np.zeros(env.num_envs, dtype=np.int32),
        )
        np.testing.assert_array_equal(
            infos["state_index"],
            np.zeros(env.num_envs, dtype=np.int32),
        )
    finally:
        env.close()


@pytest.mark.parametrize("sticky_action_prob", [-0.01, 1.01])
def test_retro_vec_env_rejects_invalid_sticky_action_prob(
    tmp_path,
    sticky_action_prob,
):
    with pytest.raises((RuntimeError, ValueError), match="sticky_action_prob"):
        _make_test_retro_vec_env(
            tmp_path,
            sticky_action_prob=sticky_action_prob,
        )


def test_retro_vec_env_seeded_positive_noop_counts_are_inclusive(tmp_path):
    env = _make_test_retro_vec_env(tmp_path, noop_reset_max=3)
    try:
        _observations, first = env.reset(seed=[17, 18])
        _observations, second = env.reset(seed=[17, 18])
        assert first["noop_reset_count"].dtype == np.int64
        np.testing.assert_array_equal(
            first["noop_reset_count"],
            second["noop_reset_count"],
        )
        assert np.all(first["noop_reset_count"] >= 1)
        assert np.all(first["noop_reset_count"] <= 3)
    finally:
        env.close()


def _make_dr88_retro_vec_env(tmp_path, info_path, **kwargs):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    num_envs = kwargs.pop("num_envs", 2)
    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"

    return RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=num_envs,
        rom_path=str(rom_path),
        info=str(info_path),
        scenario=str(info_path),
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=2,
        frame_stack=4,
        num_threads=2,
        **kwargs,
    )


def test_retro_vec_env_same_process(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        num_envs=4,
        info_filter="terminal",
    )
    try:
        obs = env.reset()[0]
        assert obs.shape == (4, 84, 84, 4)
        assert obs.dtype == np.uint8
        assert all(
            env.single_observation_space.contains(obs[i]) for i in range(env.num_envs)
        )

        actions = np.asarray(
            [env.single_action_space.sample() for _ in range(env.num_envs)],
        )
        obs, rewards, dones, infos = _step(env, actions)
        assert obs.shape == (4, 84, 84, 4)
        assert rewards.shape == (4,)
        assert rewards.dtype == np.float32
        assert dones.tolist() == [False, False, False, False]
        assert len(infos) == 4
        assert all(
            env.single_observation_space.contains(obs[i]) for i in range(env.num_envs)
        )
    finally:
        env.close()


def test_retro_vec_env_rgb_array_render_returns_raw_screen(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        num_envs=2,
        render_mode="rgb_array",
        info_filter="terminal",
    )
    try:
        obs = env.reset()[0]
        screen = env.render()
        other_screen = env.native.get_screen(1)

        assert screen.dtype == np.uint8
        assert screen.ndim == 3
        assert screen.shape[2] == 3
        assert screen.shape[:2] != obs.shape[1:3]
        assert other_screen.shape == screen.shape
    finally:
        env.close()


def test_retro_vec_env_rgb_array_render_updates_with_indexed_video(
    tmp_path,
):
    os.environ["ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP"] = "1"
    env = _make_test_retro_vec_env(
        tmp_path,
        num_envs=1,
        render_mode="rgb_array",
        obs_resize_algorithm="area",
        maxpool_last_two=True,
        info_filter="terminal",
    )
    try:
        env.reset()
        action = np.zeros((1, env.num_buttons), dtype=np.uint8)
        frame_hashes = []
        for _ in range(30):
            frame_hashes.append(_sha(env.render()))
            _step(env, action)

        assert len(set(frame_hashes)) > 1
    finally:
        env.close()
        os.environ.pop("ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP", None)


def test_env_stableretro_turbo_simple_image_viewer_close_ignores_cocoa_shutdown_error():
    from env_stableretro_turbo.rendering import SimpleImageViewer

    class BrokenCloseWindow:
        def close(self):
            raise AttributeError(
                "'CocoaAlternateEventLoop' object has no attribute "
                "'platform_event_loop'",
            )

    viewer = SimpleImageViewer.__new__(SimpleImageViewer)
    viewer.window = BrokenCloseWindow()
    viewer.isopen = True

    viewer.close()

    assert viewer.isopen is False


def test_retro_vec_env_chw_observation_layout(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        obs_layout="chw",
        info_filter="terminal",
    )
    try:
        obs = env.reset()[0]
        assert obs.shape == (2, 4, 84, 84)
        assert obs.dtype == np.uint8
        assert env.single_observation_space.shape == (4, 84, 84)
        assert env.observation_space.shape == (2, 4, 84, 84)
        assert all(
            env.single_observation_space.contains(obs[i]) for i in range(env.num_envs)
        )

        actions = np.asarray(
            [env.single_action_space.sample() for _ in range(env.num_envs)],
        )
        obs, rewards, dones, infos = _step(env, actions)
        assert obs.shape == (2, 4, 84, 84)
        assert rewards.shape == (2,)
        assert rewards.dtype == np.float32
        assert dones.tolist() == [False, False]
        assert len(infos) == 2
        assert all(
            env.single_observation_space.contains(obs[i]) for i in range(env.num_envs)
        )
    finally:
        env.close()


@pytest.mark.parametrize("info_filter", ["terminal", "none"])
def test_retro_vec_env_fast_info_filters(info_filter, tmp_path):
    env = _make_test_retro_vec_env(tmp_path, info_filter=info_filter)
    try:
        env.reset()
        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        _, rewards, dones, infos = _step(env, actions)

        assert rewards.tolist() == [0.0, 0.0]
        assert dones.tolist() == [False, False]
        assert infos == [{}, {}]
    finally:
        env.close()


def test_retro_vec_env_keyword_normalization():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    assert RetroVecEnv._normalize_obs_copy("copy") == "copy"
    assert RetroVecEnv._normalize_obs_copy("safe_view") == "safe_view"
    assert RetroVecEnv._normalize_obs_copy("unsafe_view") == "unsafe_view"
    assert RetroVecEnv._normalize_info_filter(
        {"mode": "terminal", "keys": ("lives", "x_pos")},
    ) == ("terminal", ["lives", "x_pos"])
    with pytest.raises(ValueError, match="info_filter mode"):
        RetroVecEnv._normalize_info_filter("debug")
    with pytest.raises(ValueError, match="unknown info_filter keys"):
        RetroVecEnv._normalize_info_filter({"mode": "terminal", "extra": True})
    assert not hasattr(RetroVecEnv, "_normalize_state_sampling_weights")


def test_retro_vec_env_accepts_retro_env_keyword_shape(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        obs_layout="chw",
        obs_copy="safe_view",
        maxpool_last_two=True,
        noop_reset_max=0,
        use_fire_reset=False,
        sticky_action_prob=0.0,
        info_filter="terminal",
    )
    try:
        obs = env.reset()[0]
        assert env.obs_copy == "safe_view"
        assert not hasattr(env, "copy_observations")
        assert not hasattr(env, "unsafe_zero_copy")
        assert obs.shape == (2, 4, 84, 84)

        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        obs, rewards, dones, infos = _step(env, actions)

        assert obs.shape == (2, 4, 84, 84)
        assert rewards.shape == (2,)
        assert dones.tolist() == [False, False]
        assert infos == [{}, {}]
    finally:
        env.close()


@pytest.mark.parametrize(
    "legacy_kwarg",
    [
        {"frame_maxpool": True},
        {"reset_noops": 0},
        {"action_sticky_prob": 0.0},
        {"unexpected_param": True},
    ],
)
def test_retro_vec_env_rejects_legacy_vector_keyword_shape(
    tmp_path,
    legacy_kwarg,
):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _make_test_retro_vec_env(tmp_path, **legacy_kwarg)


@pytest.mark.parametrize(
    ("invalid_kwarg", "match"),
    [
        ({"num_envs": 0}, "num_envs"),
        ({"num_threads": 0}, "num_threads"),
        ({"obs_resize": (8.5, 8)}, "obs_resize height"),
        ({"obs_crop": (0, 0, -1, 0)}, "obs_crop left"),
        ({"obs_crop_fill": 256}, "obs_crop_fill"),
        ({"obs_resize_algorithm": "linear"}, "obs_resize_algorithm"),
        ({"frame_skip": 0}, "frame_skip"),
        ({"frame_stack": 1.5}, "frame_stack"),
        ({"noop_reset_max": -1}, "noop_reset_max"),
        ({"sticky_action_prob": float("nan")}, "sticky_action_prob"),
        ({"reward_clip": (1.0, -1.0)}, "reward_clip"),
        ({"info_filter": "debug"}, "info_filter"),
    ],
)
def test_retro_vec_env_rejects_invalid_keyword_values(
    tmp_path,
    invalid_kwarg,
    match,
):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    empty_info = _empty_info_path(tmp_path)
    constructor_kwargs = {
        "num_envs": 2,
        "rom_path": str(rom_path),
        "info": str(empty_info),
        "scenario": str(empty_info),
        "obs_resize": (84, 84),
        "obs_grayscale": True,
        "frame_skip": 2,
        "frame_stack": 4,
        "num_threads": 2,
    }
    constructor_kwargs.update(invalid_kwarg)

    with pytest.raises(ValueError, match=match):
        RetroVecEnv(
            "Dr88-FamiconIntro",
            state=retro.State.NONE,
            **constructor_kwargs,
        )


def test_retro_vec_env_validates_mixed_state_config():
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import _STATE_UNSET, RetroVecEnv

    resolve = RetroVecEnv._resolve_state_config
    game = "SuperMarioBros-Nes-v0"

    with pytest.raises(TypeError, match="single state"):
        resolve(retro, game, ["Level1-1", "Level1-4"], None)
    with pytest.raises(TypeError, match="single state"):
        resolve(retro, game, {"Level1-1": 1.0}, None)
    with pytest.raises(ValueError, match="mutually exclusive"):
        resolve(retro, game, "Level1-1", ("Level1-4",))
    with pytest.raises(ValueError, match="at least one state"):
        resolve(retro, game, _STATE_UNSET, ())
    with pytest.raises(ValueError, match="duplicate states"):
        resolve(retro, game, _STATE_UNSET, ("Level1-1", "Level1-1"))

    with pytest.raises(ValueError, match="unknown state"):
        resolve(retro, game, _STATE_UNSET, ("Level1-1", "DefinitelyMissing"))

    with pytest.raises(ValueError, match="empty state"):
        resolve(retro, game, _STATE_UNSET, ("Level1-1", ""))

    states, labels, state_collection = resolve(
        retro,
        game,
        _STATE_UNSET,
        ("Level1-1", "Level1-4"),
    )
    assert states == ["Level1-1", "Level1-4"]
    assert labels == ["Level1-1", "Level1-4"]
    assert state_collection is True

    states, labels, state_collection = resolve(retro, game, "Level1-1", None)
    assert states == ["Level1-1"]
    assert labels == ["Level1-1"]
    assert state_collection is False

    with pytest.raises(TypeError, match="unexpected keyword argument 'states'"):
        RetroVecEnv(game, num_envs=1, states=["Level1-1"])
    with pytest.raises(TypeError, match="unexpected keyword argument 'state_probs'"):
        RetroVecEnv(game, num_envs=1, state_probs=[1.0])


def _mario_rom_path_or_skip():
    import env_stableretro_turbo as retro

    try:
        return retro.data.get_original_romfile_path("SuperMarioBros-Nes-v0")
    except FileNotFoundError:
        pytest.skip("SuperMarioBros-Nes-v0 ROM is not imported locally")


def _make_mario_retro_vec_env(num_envs, rom_path, **kwargs):
    from env_stableretro_turbo.vec_env import RetroVecEnv

    state_kwargs = {}
    if "state_catalog" not in kwargs:
        state_kwargs["state"] = kwargs.pop("state", "Level1-1")
    return RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        num_envs=num_envs,
        rom_path=rom_path,
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=8,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=max(1, num_envs),
        **state_kwargs,
        **kwargs,
    )


def test_retro_vec_env_single_state_active_indices_if_rom_present():
    rom_path = _mario_rom_path_or_skip()
    env = _make_mario_retro_vec_env(
        4,
        rom_path,
        info_filter="none",
    )
    try:
        indices = env.active_state_indices()
        assert indices.dtype == np.int32
        assert indices.shape == (4,)
        assert not indices.flags.writeable
        assert env.active_state_indices() is indices
        assert env.state_catalog == ("Level1-1",)
        with pytest.raises(AttributeError):
            env.state_catalog = ("Level1-4",)

        env.reset()
        np.testing.assert_array_equal(indices, np.zeros(4, dtype=np.int32))
        assert not hasattr(env, "active_states")
        with pytest.raises(ValueError):
            indices[0] = 1
    finally:
        env.close()


def test_retro_vec_env_mixed_states_reset_infos_if_rom_present():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    rom_path = _mario_rom_path_or_skip()
    states = ["Level1-1", "Level1-4", "Level2-1"]
    env = RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        state_catalog=states,
        num_envs=3,
        rom_path=rom_path,
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=3,
        info_filter="terminal",
    )
    try:
        requested = np.arange(len(states), dtype=np.int32)
        _, reset_infos = env.reset(options={"state_indices": requested})
        reset_infos = _infos_to_list(reset_infos, env.num_envs)
        np.testing.assert_array_equal(
            env.active_state_indices(),
            np.arange(len(states), dtype=np.int32),
        )
        assert env.state_catalog == tuple(states)
        assert [info["state_index"] for info in reset_infos] == [0, 1, 2]

        _, reset_infos = env.reset()
        reset_infos = _infos_to_list(reset_infos, env.num_envs)
        np.testing.assert_array_equal(
            env.active_state_indices(),
            np.zeros(len(states), dtype=np.int32),
        )
        assert [info["state_index"] for info in reset_infos] == [0] * len(states)
    finally:
        env.close()


def test_retro_vec_env_duplicate_catalog_is_rejected_if_rom_present():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    rom_path = _mario_rom_path_or_skip()
    states = ["Level1-1", "Level1-4", "Level1-1", "Level1-4"]
    with pytest.raises(ValueError, match="duplicate states"):
        RetroVecEnv(
            "SuperMarioBros-Nes-v0",
            state_catalog=states,
            num_envs=4,
            rom_path=rom_path,
        )


def test_retro_vec_env_catalog_selection_is_explicit_if_rom_present():
    from env_stableretro_turbo.vec_env import RetroVecEnv

    rom_path = _mario_rom_path_or_skip()
    states = ["Level1-1", "Level1-4", "Level2-1"]
    env = RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        state_catalog=states,
        num_envs=12,
        rom_path=rom_path,
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=4,
        info_filter="terminal",
    )
    try:
        indices = env.active_state_indices()
        assert env.state_catalog == tuple(states)
        with pytest.raises(TypeError, match="single state"):
            RetroVecEnv(
                "SuperMarioBros-Nes-v0",
                state={state: 1.0 for state in states},
                num_envs=1,
                rom_path=rom_path,
            )
        for selected in range(len(states)):
            requested = np.full(env.num_envs, selected, dtype=np.int32)
            _, reset_infos = env.reset(options={"state_indices": requested})
            reset_infos = _infos_to_list(reset_infos, env.num_envs)
            np.testing.assert_array_equal(indices, requested)
            reset_indices = [info["state_index"] for info in reset_infos]
            assert reset_indices == [selected] * env.num_envs
    finally:
        env.close()


def test_retro_vec_env_selected_info_keys(tmp_path):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    info_path = _time_reward_info_path(tmp_path)

    common_kwargs = dict(
        state=retro.State.NONE,
        rom_path=str(rom_path),
        info=str(info_path),
        scenario=str(info_path),
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=2,
        frame_stack=4,
        num_threads=1,
        info_filter="all",
    )
    default_env = RetroVecEnv("Dr88-FamiconIntro", num_envs=1, **common_kwargs)
    selected_kwargs = {
        **common_kwargs,
        "info_filter": {"mode": "all", "keys": ["frame_reward_source"]},
    }
    selected_env = RetroVecEnv(
        "Dr88-FamiconIntro",
        num_envs=1,
        **selected_kwargs,
    )
    try:
        default_env.reset()
        selected_env.reset()
        action = np.zeros((1, default_env.num_buttons), dtype=np.uint8)
        default_obs, default_rewards, default_dones, default_infos = _step(
            default_env,
            action,
        )
        selected_obs, selected_rewards, selected_dones, selected_infos = _step(
            selected_env,
            action,
        )

        np.testing.assert_array_equal(default_obs, selected_obs)
        np.testing.assert_array_equal(default_rewards, selected_rewards)
        np.testing.assert_array_equal(default_dones, selected_dones)
        assert selected_infos == [
            {"frame_reward_source": default_infos[0]["frame_reward_source"]},
        ]
    finally:
        default_env.close()
        selected_env.close()


def test_retro_vec_env_observations_do_not_alias_previous_step(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        obs_copy="safe_view",
        info_filter="terminal",
    )
    try:
        obs0 = env.reset()[0]
        obs0_hash = _sha(obs0)
        obs0_ptr = _ptr(obs0)

        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        obs1, _, _, _ = _step(env, actions)

        assert _sha(obs0) == obs0_hash
        assert _ptr(obs1) != obs0_ptr
        assert not np.shares_memory(obs1, obs0)
    finally:
        env.close()


def test_retro_vec_env_unsafe_view_aliases_observations(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        obs_copy="unsafe_view",
        info_filter="terminal",
    )
    try:
        obs0 = env.reset()[0]
        obs0_ptr = _ptr(obs0)

        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        obs1, _, _, _ = _step(env, actions)

        assert _ptr(obs1) == obs0_ptr
        assert np.shares_memory(obs1, obs0)
    finally:
        env.close()


def test_retro_vec_env_forwards_per_env_reset_seeds():
    import gymnasium as gym

    from env_stableretro_turbo.vec_env import RetroVecEnv

    class FakeNative:
        def __init__(self):
            self.reset_calls = []

        def reset(self, seed, reset_mask, state_indices):
            self.reset_calls.append(
                (seed, reset_mask.copy(), state_indices.copy()),
            )
            return np.zeros((3, 2, 2, 1), dtype=np.uint8), [{}, {}, {}]

        def last_noop_reset_counts(self):
            return [0, 0, 0]

    env = RetroVecEnv.__new__(RetroVecEnv)
    env.native = FakeNative()
    env.num_envs = 3
    env.obs_copy = "copy"
    env.observation_space = gym.spaces.Box(
        low=0,
        high=255,
        shape=(3, 2, 2, 1),
        dtype=np.uint8,
    )
    env._state_catalog = ()
    env._active_state_indices = np.full(3, -1, dtype=np.int32)
    env._seeds = [11, None, 37]

    obs = env.reset()[0]

    assert obs.shape == (3, 2, 2, 1)
    assert len(env.native.reset_calls) == 1
    seeds, reset_mask, state_indices = env.native.reset_calls[0]
    assert seeds == [11, None, 37]
    np.testing.assert_array_equal(reset_mask, np.ones(3, dtype=np.bool_))
    np.testing.assert_array_equal(state_indices, np.full(3, -1, dtype=np.int32))
    assert env._seeds == [None, None, None]


def test_retro_vec_env_frame_stack_order(tmp_path):
    env = _make_test_retro_vec_env(tmp_path, info_filter="terminal")
    try:
        obs = env.reset()[0]
        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        saw_new_frame = False

        for _ in range(8):
            prev = obs.copy()
            obs, _, _, _ = _step(env, actions)

            assert np.array_equal(obs[..., :-1], prev[..., 1:])
            saw_new_frame = saw_new_frame or not np.array_equal(
                obs[..., -1],
                prev[..., -1],
            )

        assert saw_new_frame
    finally:
        env.close()


def _native_test_rom_trace(tmp_path, obs_copy, num_threads, seed, actions):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    reward_info = _time_reward_info_path(tmp_path)

    env = RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=8,
        rom_path=str(rom_path),
        info=str(reward_info),
        scenario=str(reward_info),
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=num_threads,
        obs_copy=obs_copy,
        noop_reset_max=1,
        sticky_action_prob=0.25,
        info_filter="all",
    )
    try:
        env.seed(seed)
        obs = env.reset()[0]
        trace = [(_sha(obs), None, None, None)]
        total_reward = 0.0
        for action in actions:
            obs, rewards, dones, infos = _step(env, action)
            total_reward += float(np.sum(rewards))
            trace.append(
                (
                    _sha(obs),
                    rewards.copy(),
                    dones.copy(),
                    _normalize_infos(infos),
                ),
            )
        assert total_reward > 0.0
        return trace
    finally:
        env.close()


@pytest.mark.parametrize("obs_copy", ["copy", "safe_view"])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_retro_vec_env_seed_determinism_ci_rom(
    tmp_path,
    obs_copy,
    num_threads,
):
    actions = np.random.default_rng(20260616).integers(
        0,
        2,
        size=(128, 8, 9),
        dtype=np.uint8,
    )

    first = _native_test_rom_trace(
        tmp_path,
        obs_copy,
        num_threads,
        123,
        actions,
    )
    second = _native_test_rom_trace(
        tmp_path,
        obs_copy,
        num_threads,
        123,
        actions,
    )

    _assert_native_traces_equal(first, second)


def _native_render_skip_trace(tmp_path, *, disable_render_skip, maxpool_last_two):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    if disable_render_skip:
        os.environ["ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP"] = "1"
    else:
        os.environ.pop("ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP", None)

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    done_info = _done_on_frame_info_path(tmp_path)
    env = RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=4,
        rom_path=str(rom_path),
        info=str(done_info),
        scenario=str(done_info),
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=maxpool_last_two,
        num_threads=2,
        obs_copy="copy",
        info_filter="all",
    )
    try:
        env.seed(20260616)
        obs = env.reset()[0]
        trace = [(_sha(obs), None, None, None)]
        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        terminal_count = 0
        for _ in range(12):
            obs, rewards, dones, infos = _step(env, actions)
            terminal_count += int(np.count_nonzero(dones))
            trace.append(
                (
                    _sha(obs),
                    rewards.copy(),
                    dones.copy(),
                    _normalize_infos(infos),
                ),
            )
            if np.any(dones):
                env.reset(options={"reset_mask": dones})
        assert terminal_count > 0
        return trace
    finally:
        env.close()
        os.environ.pop("ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP", None)


@pytest.mark.parametrize("maxpool_last_two", [True, False])
def test_retro_vec_env_nes_render_skip_matches_full_render(
    tmp_path,
    maxpool_last_two,
):
    baseline = _native_render_skip_trace(
        tmp_path,
        disable_render_skip=True,
        maxpool_last_two=maxpool_last_two,
    )
    render_skip = _native_render_skip_trace(
        tmp_path,
        disable_render_skip=False,
        maxpool_last_two=maxpool_last_two,
    )

    _assert_native_traces_equal(baseline, render_skip)


def _has_stella_core():
    root = Path(__file__).resolve().parents[2]
    return (root / "env_stableretro_turbo" / "cores" / "stella.json").exists() and any(
        (root / "env_stableretro_turbo" / "cores").glob("stella_libretro.*"),
    )


def _breakout_rom_path_or_skip():
    import env_stableretro_turbo as retro

    try:
        return retro.data.get_original_romfile_path("Breakout-Atari2600-v0")
    except FileNotFoundError:
        pytest.skip("Breakout-Atari2600-v0 ROM is not imported locally")


def _authority_breakout_state_path():
    return (
        Path(__file__).resolve().parents[2]
        / "env_stableretro_turbo/data/stable/Breakout-Atari2600-v0/Start.state"
    )


def _make_breakout_vec_env(**kwargs):
    from env_stableretro_turbo.vec_env import RetroVecEnv

    if not _has_stella_core():
        pytest.skip("stella core is not built")

    defaults = {
        "state": str(_authority_breakout_state_path()),
        "num_envs": 1,
        "rom_path": _breakout_rom_path_or_skip(),
        "obs_grayscale": True,
        "frame_skip": 4,
        "frame_stack": 4,
        "maxpool_last_two": True,
        "num_threads": 1,
        "obs_copy": "copy",
        "info_filter": "none",
    }
    defaults.update(kwargs)
    return RetroVecEnv("Breakout-Atari2600-v0", **defaults)


def test_retro_vec_env_atari_fire_reset_matches_one_manual_fire_step():
    no_fire_env = _make_breakout_vec_env(
        frame_skip=1,
        frame_stack=1,
        maxpool_last_two=False,
        noop_reset_max=0,
    )
    fire_env = _make_breakout_vec_env(
        frame_skip=1,
        frame_stack=1,
        maxpool_last_two=False,
        noop_reset_max=0,
        use_fire_reset=True,
    )
    try:
        no_fire_env.reset(seed=123)
        fire_observation = fire_env.reset(seed=123)[0]
        fire_action = np.zeros((1, no_fire_env.num_buttons), dtype=np.uint8)
        fire_action[:, 0] = 1
        manual_fire_observation = no_fire_env.step(fire_action)[0]

        np.testing.assert_array_equal(fire_observation, manual_fire_observation)
    finally:
        no_fire_env.close()
        fire_env.close()


def test_retro_vec_env_atari_fire_reset_respects_reset_mask():
    env = _make_breakout_vec_env(
        num_envs=2,
        num_threads=2,
        frame_skip=1,
        frame_stack=1,
        maxpool_last_two=False,
        noop_reset_max=0,
        use_fire_reset=True,
    )
    control = _make_breakout_vec_env(
        frame_skip=1,
        frame_stack=1,
        maxpool_last_two=False,
        noop_reset_max=0,
        use_fire_reset=True,
    )
    try:
        env.reset(seed=[123, 456])
        noops = np.zeros((2, env.num_buttons), dtype=np.uint8)
        before = env.step(noops)[0].copy()
        expected_reset = control.reset(seed=789)[0][0]
        reset_observation = env.reset(
            seed=[789, 1011],
            options={"reset_mask": np.array([True, False])},
        )[0]

        np.testing.assert_array_equal(reset_observation[1], before[1])
        np.testing.assert_array_equal(reset_observation[0], expected_reset)
    finally:
        env.close()
        control.close()


def _scalar_area_resize_grayscale(source, dst_shape):
    src_height, src_width = source.shape
    dst_height, dst_width = dst_shape
    resized = np.empty(dst_shape, dtype=np.uint8)
    for dst_y in range(dst_height):
        src_y0 = dst_y * src_height // dst_height
        src_y1 = max((dst_y + 1) * src_height // dst_height, src_y0 + 1)
        src_y1 = min(src_y1, src_height)
        for dst_x in range(dst_width):
            src_x0 = dst_x * src_width // dst_width
            src_x1 = max((dst_x + 1) * src_width // dst_width, src_x0 + 1)
            src_x1 = min(src_x1, src_width)
            region = source[src_y0:src_y1, src_x0:src_x1]
            resized[dst_y, dst_x] = region.sum(dtype=np.uint32) // region.size
    return resized


@pytest.mark.parametrize("resize_algorithm", ["nearest", "area"])
@pytest.mark.parametrize("obs_layout", ["hwc", "chw"])
@pytest.mark.parametrize("frame_stack", [1, 4])
def test_retro_vec_env_atari_crop_mask_observations_are_visible(
    resize_algorithm,
    obs_layout,
    frame_stack,
):
    crop_fill = 0
    env = _make_breakout_vec_env(
        obs_resize=(84, 84),
        obs_crop=(17, 0, 0, 0),
        obs_crop_mode="mask",
        obs_crop_fill=crop_fill,
        obs_resize_algorithm=resize_algorithm,
        obs_layout=obs_layout,
        frame_stack=frame_stack,
    )
    try:
        observations = [env.reset()[0]]
        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        for step in range(3):
            actions[:, 0] = int(step == 0)
            observations.append(env.step(actions)[0])

        expected_shape = (
            (1, 84, 84, frame_stack)
            if obs_layout == "hwc"
            else (1, frame_stack, 84, 84)
        )
        for observation in observations:
            assert observation.shape == expected_shape
            assert np.any(observation != crop_fill)
        assert len({observation.tobytes() for observation in observations}) > 1
    finally:
        env.close()


def test_retro_vec_env_atari_crop_mask_area_matches_scalar_reference():
    crop_top = 17
    crop_fill = 0
    common = {
        "obs_layout": "hwc",
        "frame_skip": 4,
        "frame_stack": 4,
        "maxpool_last_two": True,
    }
    source_env = _make_breakout_vec_env(
        obs_resize=None,
        obs_crop=None,
        obs_resize_algorithm="nearest",
        **common,
    )
    masked_env = _make_breakout_vec_env(
        obs_resize=(84, 84),
        obs_crop=(crop_top, 0, 0, 0),
        obs_crop_mode="mask",
        obs_crop_fill=crop_fill,
        obs_resize_algorithm="area",
        **common,
    )
    unmasked_env = _make_breakout_vec_env(
        obs_resize=(84, 84),
        obs_crop=None,
        obs_resize_algorithm="area",
        **common,
    )
    actions = np.zeros((1, source_env.num_buttons), dtype=np.uint8)
    try:
        source_obs = source_env.reset()[0]
        masked_obs = masked_env.reset()[0]
        unmasked_obs = unmasked_env.reset()[0]
        for step in range(4):
            source_gray = source_obs[0, :, :, 0]
            masked_source = source_gray.copy()
            masked_source[:crop_top, :] = crop_fill
            masked_reference = _scalar_area_resize_grayscale(
                masked_source,
                (84, 84),
            )
            unmasked_reference = _scalar_area_resize_grayscale(
                source_gray,
                (84, 84),
            )
            masked_gray = masked_obs[0, :, :, 0]
            unmasked_gray = unmasked_obs[0, :, :, 0]

            np.testing.assert_array_equal(masked_gray, masked_reference)
            np.testing.assert_array_equal(unmasked_gray, unmasked_reference)
            fully_masked_rows = sum(
                max((dst_y + 1) * source_gray.shape[0] // 84, 1) <= crop_top
                for dst_y in range(84)
            )
            assert fully_masked_rows > 0
            np.testing.assert_array_equal(
                masked_gray[:fully_masked_rows],
                crop_fill,
            )
            np.testing.assert_array_equal(
                masked_gray[fully_masked_rows:],
                unmasked_gray[fully_masked_rows:],
            )
            assert np.any(masked_gray != crop_fill)

            if step == 3:
                break
            actions[:, 0] = int(step == 0)
            source_obs = source_env.step(actions)[0]
            masked_obs = masked_env.step(actions)[0]
            unmasked_obs = unmasked_env.step(actions)[0]
    finally:
        source_env.close()
        masked_env.close()
        unmasked_env.close()


def test_retro_vec_env_atari_crop_mask_area_general_edges_matches_scalar_reference():
    mask_crop = (3, 4, 5, 6)
    crop_fill = 37
    common = {
        "obs_layout": "hwc",
        "frame_skip": 4,
        "frame_stack": 1,
        "maxpool_last_two": True,
    }
    source_env = _make_breakout_vec_env(
        obs_resize=None,
        obs_crop=None,
        obs_resize_algorithm="nearest",
        **common,
    )
    masked_env = _make_breakout_vec_env(
        obs_resize=(84, 84),
        obs_crop=mask_crop,
        obs_crop_mode="mask",
        obs_crop_fill=crop_fill,
        obs_resize_algorithm="area",
        **common,
    )
    actions = np.zeros((1, source_env.num_buttons), dtype=np.uint8)
    try:
        source_obs = source_env.reset(seed=123)[0]
        masked_obs = masked_env.reset(seed=123)[0]
        for step in range(4):
            source_gray = source_obs[0, :, :, 0]
            masked_source = source_gray.copy()
            top, bottom, left, right = mask_crop
            masked_source[:top, :] = crop_fill
            masked_source[-bottom:, :] = crop_fill
            masked_source[:, :left] = crop_fill
            masked_source[:, -right:] = crop_fill
            expected = _scalar_area_resize_grayscale(masked_source, (84, 84))

            np.testing.assert_array_equal(masked_obs[0, :, :, 0], expected)
            assert np.any(expected != crop_fill)

            if step == 3:
                break
            actions[:, 0] = int(step == 0)
            source_obs = source_env.step(actions)[0]
            masked_obs = masked_env.step(actions)[0]
    finally:
        source_env.close()
        masked_env.close()


def test_retro_vec_env_atari_crop_mask_area_indexed_matches_framebuffer(monkeypatch):
    common = {
        "obs_resize": (84, 84),
        "obs_crop": (17, 0, 0, 0),
        "obs_crop_mode": "mask",
        "obs_crop_fill": 0,
        "obs_resize_algorithm": "area",
        "obs_layout": "chw",
        "frame_skip": 4,
        "frame_stack": 4,
        "maxpool_last_two": True,
        "info_filter": "all",
    }

    def trace(*, indexed: bool):
        if indexed:
            monkeypatch.delenv(
                "ENV_STABLERETRO_TURBO_DISABLE_ATARI_INDEXED_VIDEO",
                raising=False,
            )
        else:
            monkeypatch.setenv("ENV_STABLERETRO_TURBO_DISABLE_ATARI_INDEXED_VIDEO", "1")
        env = _make_breakout_vec_env(**common)
        actions = np.zeros((1, env.num_buttons), dtype=np.uint8)
        try:
            observations = [env.reset(seed=123)[0].copy()]
            for step in range(8):
                actions[:, 0] = int(step == 0)
                observations.append(env.step(actions)[0].copy())
            return observations
        finally:
            env.close()

    framebuffer_trace = trace(indexed=False)
    indexed_trace = trace(indexed=True)
    for indexed_obs, framebuffer_obs in zip(
        indexed_trace,
        framebuffer_trace,
        strict=True,
    ):
        np.testing.assert_array_equal(indexed_obs, framebuffer_obs)


def test_stella_breakout_autodetects_ntsc_palette():
    if not _has_stella_core():
        pytest.skip("stella core is not built")

    import env_stableretro_turbo as retro

    emulator = retro.RetroEmulator(_breakout_rom_path_or_skip())
    state_path = _authority_breakout_state_path()
    try:
        with gzip.open(state_path, "rb") as state_file:
            emulator.set_state(state_file.read())
        for _ in range(300):
            emulator.step()

        assert emulator.get_screen_rate() == pytest.approx(59.92, abs=0.01)
        colors = {
            tuple(color)
            for color in np.unique(emulator.get_screen().reshape(-1, 3), axis=0)
        }
        assert {(72, 72, 200), (72, 160, 72), (200, 72, 66)} <= colors
    finally:
        del emulator


def test_stella_reports_the_submitted_frame_width():
    if not _has_stella_core():
        pytest.skip("stella core is not built")

    import env_stableretro_turbo as retro

    root = Path(__file__).resolve().parents[1]
    emulator = retro.RetroEmulator(str(root / "roms" / "automaton.a26"))
    try:
        assert emulator.get_resolution()[0] == 160
        assert emulator.get_screen().shape[1] == 160
    finally:
        del emulator


def test_stella_live_snapshot_continuation_is_exact():
    if not _has_stella_core():
        pytest.skip("stella core is not built")

    import env_stableretro_turbo as retro

    root = (
        Path(__file__).resolve().parents[2]
        / "env_stableretro_turbo"
        / "data"
        / "stable"
        / "Breakout-Atari2600-v0"
    )
    env = retro.RetroVecEnv(
        "Breakout-Atari2600-v0",
        state=str(root / "Start.state"),
        rom_path=_breakout_rom_path_or_skip(),
        info=str(root / "data.json"),
        scenario=str(root / "scenario.json"),
        num_envs=1,
        frame_skip=4,
        frame_stack=4,
        obs_resize=(84, 84),
        obs_grayscale=True,
        obs_resize_algorithm="area",
        obs_layout="chw",
        render_mode="rgb_array",
        use_restricted_actions=[[], ["BUTTON"], ["RIGHT"], ["LEFT"]],
    )
    try:
        env.reset()
        for action in (0, 1, 2, 3):
            env.step(np.asarray([action]))
        handles = env.capture_snapshots(np.ones(1, dtype=np.bool_))
        suffix = (1, 2, 0, 0)
        expected = []
        for action in suffix:
            observation = env.step(np.asarray([action]))[0]
            expected.append(
                (observation.copy(), env.ram().copy(), env.render_lane(0).copy()),
            )
        env.reset(
            options={
                "reset_mask": np.ones(1, dtype=np.bool_),
                "state_indices": np.full(1, -1, dtype=np.int32),
                "snapshots": list(handles),
            },
        )
        for action, (expected_obs, expected_ram, expected_frame) in zip(
            suffix,
            expected,
            strict=True,
        ):
            observation = env.step(np.asarray([action]))[0]
            np.testing.assert_array_equal(observation, expected_obs)
            np.testing.assert_array_equal(env.ram(), expected_ram)
            np.testing.assert_array_equal(env.render_lane(0), expected_frame)
    finally:
        env.close()


def _native_atari_render_skip_trace(tmp_path, *, disable_render_skip, state_path):
    from env_stableretro_turbo.vec_env import RetroVecEnv

    if disable_render_skip:
        os.environ["ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP"] = "1"
    else:
        os.environ.pop("ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP", None)

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "automaton.a26"
    empty_info = _empty_info_path(tmp_path)
    env = RetroVecEnv(
        "Breakout-Atari2600-v0",
        state=str(state_path),
        num_envs=2,
        rom_path=str(rom_path),
        info=str(empty_info),
        scenario=str(empty_info),
        obs_resize=(84, 84),
        obs_grayscale=True,
        obs_resize_algorithm="area",
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=2,
        obs_copy="copy",
        info_filter="all",
    )
    try:
        env.seed(20260709)
        obs = env.reset()[0]
        trace = [(_sha(obs), None, None, None)]
        actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
        for _ in range(12):
            obs, rewards, dones, infos = _step(env, actions)
            trace.append(
                (
                    _sha(obs),
                    rewards.copy(),
                    dones.copy(),
                    _normalize_infos(infos),
                ),
            )
        return trace
    finally:
        env.close()
        os.environ.pop("ENV_STABLERETRO_TURBO_DISABLE_RENDER_SKIP", None)


def test_retro_vec_env_atari_render_skip_preserves_control_trace(tmp_path):
    if not _has_stella_core():
        pytest.skip("stella core is not built")

    import env_stableretro_turbo as retro

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "automaton.a26"
    emulator = retro.RetroEmulator(str(rom_path))
    state_path = tmp_path / "Start.state"
    state_path.write_bytes(gzip.compress(emulator.get_state(), mtime=0))
    del emulator

    baseline = _native_atari_render_skip_trace(
        tmp_path,
        disable_render_skip=True,
        state_path=state_path,
    )
    render_skip = _native_atari_render_skip_trace(
        tmp_path,
        disable_render_skip=False,
        state_path=state_path,
    )

    # automaton.a26 intentionally does not render a game frame, so its initial
    # framebuffer is not a meaningful pixel oracle for Stella. Rewards,
    # termination, and info must still be identical across the fast path.
    assert len(baseline) == len(render_skip)
    for left, right in zip(baseline, render_skip):
        _, left_rewards, left_dones, left_infos = left
        _, right_rewards, right_dones, right_infos = right
        if left_rewards is not None:
            np.testing.assert_array_equal(left_rewards, right_rewards)
            np.testing.assert_array_equal(left_dones, right_dones)
            assert left_infos == right_infos


def test_retro_vec_env_atari_repeated_state_resets_are_deterministic(tmp_path):
    if not _has_stella_core():
        pytest.skip("stella core is not built")

    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "automaton.a26"
    emulator = retro.RetroEmulator(str(rom_path))
    state_path = tmp_path / "Start.state"
    state_path.write_bytes(gzip.compress(emulator.get_state(), mtime=0))
    del emulator

    empty_info = _empty_info_path(tmp_path)
    env = RetroVecEnv(
        "Breakout-Atari2600-v0",
        state=str(state_path),
        num_envs=2,
        rom_path=str(rom_path),
        info=str(empty_info),
        scenario=str(empty_info),
        obs_resize=(84, 84),
        obs_grayscale=True,
        obs_resize_algorithm="area",
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=2,
        obs_copy="copy",
        info_filter="none",
    )
    actions = np.zeros((env.num_envs, env.num_buttons), dtype=np.uint8)
    reset_mask = np.ones(env.num_envs, dtype=np.bool_)
    baseline = None
    try:
        for _ in range(10):
            obs, _ = env.reset(options={"reset_mask": reset_mask})
            trace = [obs.tobytes()]
            for _ in range(8):
                obs, rewards, terminated, truncated, _ = env.step(actions)
                trace.extend(
                    (
                        obs.tobytes(),
                        rewards.tobytes(),
                        terminated.tobytes(),
                        truncated.tobytes(),
                    ),
                )
            if baseline is None:
                baseline = trace
            else:
                assert trace == baseline
    finally:
        env.close()


def _as_hwc_observation(obs, obs_layout):
    obs = np.asarray(obs)
    if obs_layout == "chw":
        return np.transpose(obs, (0, 2, 3, 1))
    return obs


def _normalize_infos_as_hwc(infos, obs_layout):
    normalized = []
    for info in infos:
        normalized_info = {}
        for key, value in info.items():
            if hasattr(value, "item"):
                value = value.item()
            normalized_info[key] = value
        normalized.append(normalized_info)
    return normalized


def _native_layout_trace(tmp_path, obs_layout, actions):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    root = Path(__file__).resolve().parents[1]
    rom_path = root / "roms" / "Dr88-FamiconIntro.nes"
    done_info = _done_on_frame_info_path(tmp_path)
    env = RetroVecEnv(
        "Dr88-FamiconIntro",
        state=retro.State.NONE,
        num_envs=4,
        rom_path=str(rom_path),
        info=str(done_info),
        scenario=str(done_info),
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=2,
        obs_copy="safe_view",
        info_filter="all",
        obs_layout=obs_layout,
    )
    try:
        env.seed(20260617)
        obs = env.reset()[0]
        trace = [(_sha(_as_hwc_observation(obs, obs_layout)), None, None, None)]
        terminal_count = 0
        for action in actions:
            obs, rewards, dones, infos = _step(env, action)
            terminal_count += int(np.count_nonzero(dones))
            trace.append(
                (
                    _sha(_as_hwc_observation(obs, obs_layout)),
                    rewards.copy(),
                    dones.copy(),
                    _normalize_infos_as_hwc(infos, obs_layout),
                ),
            )
            if np.any(dones):
                env.reset(options={"reset_mask": dones})
        assert terminal_count > 0
        return trace
    finally:
        env.close()


def test_retro_vec_env_chw_matches_hwc_trace(tmp_path):
    actions = np.random.default_rng(20260617).integers(
        0,
        2,
        size=(12, 4, 9),
        dtype=np.uint8,
    )

    hwc = _native_layout_trace(tmp_path, "hwc", actions)
    chw = _native_layout_trace(tmp_path, "chw", actions)

    _assert_native_traces_equal(hwc, chw)


def test_retro_vec_env_mario_infos_if_rom_present():
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    try:
        rom_path = retro.data.get_original_romfile_path("SuperMarioBros-Nes-v0")
    except FileNotFoundError:
        pytest.skip("SuperMarioBros-Nes-v0 ROM is not imported locally")

    expected_keys = {
        "coins",
        "levelHi",
        "levelLo",
        "lives",
        "score",
        "scrolling",
        "time",
        "xscrollHi",
        "xscrollLo",
    }

    env = RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        state="Level1-1",
        num_envs=1,
        rom_path=rom_path,
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=1,
    )
    terminal_env = RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        state="Level1-1",
        num_envs=1,
        rom_path=rom_path,
        obs_resize=(84, 84),
        obs_grayscale=True,
        frame_skip=4,
        frame_stack=4,
        maxpool_last_two=True,
        num_threads=1,
        info_filter="terminal",
    )
    try:
        env.reset()
        terminal_env.reset()
        action = np.zeros((1, env.num_buttons), dtype=np.uint8)
        _, rewards, dones, infos = _step(env, action)
        _, terminal_rewards, terminal_dones, terminal_infos = _step(
            terminal_env,
            action,
        )

        assert rewards.tolist() == terminal_rewards.tolist()
        assert dones.tolist() == terminal_dones.tolist()
        assert terminal_infos == [{}]
        assert len(infos) == 1
        assert expected_keys.issubset(infos[0])
        assert all(
            isinstance(infos[0][key], (int, np.integer)) for key in expected_keys
        )
    finally:
        env.close()
        terminal_env.close()


def test_env_stableretro_turbo_hf_mario_policy_playback_command_parses():
    from env_stableretro_turbo.scripts.play_hf_policy import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "--policy",
            "/tmp/hf-smb-policy/ppo_supermariobros-nes-v0_4500000_steps.zip",
            "--event",
            "level_change",
            "--seed",
            "10007",
            "--max-steps",
            "2500",
            "--episodes",
            "10",
            "--fps",
            "30",
            "--max-width",
            "672",
        ],
    )

    assert str(args.policy) == (
        "/tmp/hf-smb-policy/ppo_supermariobros-nes-v0_4500000_steps.zip"
    )
    assert args.event == "level_change"
    assert args.seed == 10007
    assert args.max_steps == 2500
    assert args.episodes == 10
    assert args.fps == 30
    assert args.max_width == 672
    assert args.deterministic is False


def test_retro_vec_env_mario_all_info_keys_match_default():
    mario_keys = [
        "coins",
        "levelHi",
        "levelLo",
        "lives",
        "score",
        "scrolling",
        "time",
        "xscrollHi",
        "xscrollLo",
    ]
    actions = np.random.default_rng(20260618).integers(
        0,
        2,
        size=(48, 8, 9),
        dtype=np.uint8,
    )

    baseline = _mario_native_trace("copy", 4, 321, actions)
    selected = _mario_native_trace(
        "copy",
        4,
        321,
        actions,
        info_filter={"mode": "all", "keys": mario_keys},
    )

    _assert_native_traces_equal(baseline, selected)


def _mario_native_trace(obs_copy, num_threads, seed, actions, **env_kwargs):
    import env_stableretro_turbo as retro
    from env_stableretro_turbo.vec_env import RetroVecEnv

    try:
        rom_path = retro.data.get_original_romfile_path("SuperMarioBros-Nes-v0")
    except FileNotFoundError:
        pytest.skip("SuperMarioBros-Nes-v0 ROM is not imported locally")

    num_envs = int(env_kwargs.pop("num_envs", 8))
    frame_skip = int(env_kwargs.pop("frame_skip", 4))
    maxpool_last_two = bool(env_kwargs.pop("maxpool_last_two", True))
    info_filter = env_kwargs.pop("info_filter", "all")

    env = RetroVecEnv(
        "SuperMarioBros-Nes-v0",
        state="Level1-1",
        num_envs=num_envs,
        rom_path=rom_path,
        obs_crop=(32, 0, 0, 0),
        obs_resize=(84, 84),
        obs_grayscale=True,
        obs_resize_algorithm="area",
        frame_skip=frame_skip,
        frame_stack=4,
        maxpool_last_two=maxpool_last_two,
        num_threads=num_threads,
        obs_copy=obs_copy,
        info_filter=info_filter,
        **env_kwargs,
    )
    try:
        env.seed(seed)
        obs = env.reset()[0]
        trace = [(_sha(obs), None, None, None)]
        for action in actions:
            assert action.shape == (num_envs, env.num_buttons)
            obs, rewards, dones, infos = _step(env, action)
            trace.append(
                (
                    _sha(obs),
                    rewards.copy(),
                    dones.copy(),
                    _normalize_infos(infos),
                ),
            )
        return trace
    finally:
        env.close()


def _normalize_infos(infos):
    normalized = []
    for info in infos:
        normalized_info = {}
        for key, value in info.items():
            if hasattr(value, "item"):
                value = value.item()
            normalized_info[key] = value
        normalized.append(normalized_info)
    return normalized


def _assert_native_traces_equal(left, right):
    assert len(left) == len(right)
    for step, (left_item, right_item) in enumerate(zip(left, right)):
        left_obs, left_rewards, left_dones, left_infos = left_item
        right_obs, right_rewards, right_dones, right_infos = right_item
        assert left_obs == right_obs, step
        if left_rewards is not None:
            np.testing.assert_array_equal(
                left_rewards,
                right_rewards,
                err_msg=str(step),
            )
        if left_dones is not None:
            np.testing.assert_array_equal(left_dones, right_dones, err_msg=str(step))
        assert left_infos == right_infos, step


def _native_traces_equal(left, right):
    if len(left) != len(right):
        return False
    for left_item, right_item in zip(left, right):
        left_obs, left_rewards, left_dones, left_infos = left_item
        right_obs, right_rewards, right_dones, right_infos = right_item
        if left_obs != right_obs:
            return False
        if left_rewards is not None and not np.array_equal(left_rewards, right_rewards):
            return False
        if left_dones is not None and not np.array_equal(left_dones, right_dones):
            return False
        if left_infos != right_infos:
            return False
    return True


@pytest.mark.parametrize(
    ("num_envs", "frame_skip"),
    [
        (1, 1),
        (4, 1),
        (4, 4),
    ],
)
def test_retro_vec_env_mario_sticky_extremes_match_effective_actions(
    num_envs,
    frame_skip,
):
    rng = np.random.default_rng(20260619 + num_envs + frame_skip)
    actions = rng.integers(0, 2, size=(40, num_envs, 9), dtype=np.uint8)
    actions[0] = 0
    repeated_first_action = np.repeat(actions[:1], actions.shape[0], axis=0)
    trace_kwargs = dict(
        num_envs=num_envs,
        frame_skip=frame_skip,
        maxpool_last_two=False,
    )

    sticky_trace = _mario_native_trace(
        "copy",
        max(1, num_envs),
        123,
        actions,
        sticky_action_prob=1.0,
        **trace_kwargs,
    )
    expected_trace = _mario_native_trace(
        "copy",
        max(1, num_envs),
        123,
        repeated_first_action,
        sticky_action_prob=0.0,
        **trace_kwargs,
    )
    non_sticky_trace = _mario_native_trace(
        "copy",
        max(1, num_envs),
        123,
        actions,
        sticky_action_prob=0.0,
        **trace_kwargs,
    )

    _assert_native_traces_equal(sticky_trace, expected_trace)
    assert not _native_traces_equal(sticky_trace, non_sticky_trace)


@pytest.mark.parametrize("obs_copy", ["copy", "safe_view"])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_retro_vec_env_mario_seed_trace_determinism(
    obs_copy,
    num_threads,
):
    actions = np.random.default_rng(999).integers(
        0,
        2,
        size=(160, 8, 9),
        dtype=np.uint8,
    )

    first = _mario_native_trace(
        obs_copy,
        num_threads,
        123,
        actions,
        noop_reset_max=1,
        sticky_action_prob=0.25,
    )
    second = _mario_native_trace(
        obs_copy,
        num_threads,
        123,
        actions,
        noop_reset_max=1,
        sticky_action_prob=0.25,
    )

    _assert_native_traces_equal(first, second)


@pytest.mark.parametrize(
    ("num_threads", "noop_reset_max", "sticky_action_prob"),
    [
        (1, 0, 0.0),
        (4, 0, 0.0),
        (4, 1, 0.0),
        (4, 1, 0.25),
    ],
)
@pytest.mark.parametrize("obs_copy", ["copy", "safe_view"])
def test_retro_vec_env_mario_seed_matrix(
    obs_copy,
    num_threads,
    noop_reset_max,
    sticky_action_prob,
):
    actions = np.random.default_rng(12345).integers(
        0,
        2,
        size=(96, 8, 9),
        dtype=np.uint8,
    )

    first = _mario_native_trace(
        obs_copy,
        num_threads,
        123,
        actions,
        noop_reset_max=noop_reset_max,
        sticky_action_prob=sticky_action_prob,
    )
    second = _mario_native_trace(
        obs_copy,
        num_threads,
        123,
        actions,
        noop_reset_max=noop_reset_max,
        sticky_action_prob=sticky_action_prob,
    )

    _assert_native_traces_equal(first, second)


@pytest.mark.parametrize("obs_copy", ["copy", "safe_view"])
def test_retro_vec_env_mario_noop_seed_divergence(obs_copy):
    actions = np.random.default_rng(777).integers(
        0,
        2,
        size=(160, 8, 9),
        dtype=np.uint8,
    )

    seed_123_first = _mario_native_trace(
        obs_copy,
        4,
        123,
        actions,
        noop_reset_max=30,
    )
    seed_123_second = _mario_native_trace(
        obs_copy,
        4,
        123,
        actions,
        noop_reset_max=30,
    )
    seed_456 = _mario_native_trace(
        obs_copy,
        4,
        456,
        actions,
        noop_reset_max=30,
    )

    _assert_native_traces_equal(seed_123_first, seed_123_second)
    assert not _native_traces_equal(seed_123_first, seed_456)


def test_retro_vec_env_masked_reset_preserves_unselected_lane_trajectory():

    rom_path = _mario_rom_path_or_skip()
    kwargs = dict(
        state_catalog=("Level1-1", "Level1-4"),
        info_filter="all",
        noop_reset_max=3,
        sticky_action_prob=0.5,
        obs_copy="safe_view",
    )
    env = _make_mario_retro_vec_env(4, rom_path, **kwargs)
    control = _make_mario_retro_vec_env(4, rom_path, **kwargs)
    actions = np.zeros((4, env.num_buttons), dtype=np.uint8)
    actions[:, 7] = 1
    try:
        first = env.reset(seed=20260710)[0]
        control_first = control.reset(seed=20260710)[0]
        np.testing.assert_array_equal(first, control_first)
        env.step(actions)
        control.step(actions)

        mask = np.array([False, True, False, True], dtype=np.bool_)
        before = env._observations.copy()
        reset_obs, reset_infos = env.reset(
            seed=[999, 1000, 1001, 1002],
            options={"reset_mask": mask},
        )
        np.testing.assert_array_equal(reset_obs[~mask], before[~mask])
        for key in ("x_pos", "state_index", "start_source"):
            if key in reset_infos:
                assert np.asarray(reset_infos[f"_{key}"])[~mask].tolist() == [
                    False,
                    False,
                ]

        env_step = env.step(actions)
        control_step = control.step(actions)
        np.testing.assert_array_equal(env_step[0][~mask], control_step[0][~mask])
        np.testing.assert_array_equal(env_step[1][~mask], control_step[1][~mask])
        np.testing.assert_array_equal(
            env.active_state_indices()[~mask],
            control.active_state_indices()[~mask],
        )
    finally:
        env.close()
        control.close()


def test_retro_vec_env_live_snapshots_support_fanout_and_exact_replay(tmp_path):
    env = _make_test_retro_vec_env(
        tmp_path,
        num_envs=4,
        sticky_action_prob=0.5,
        obs_copy="safe_view",
        render_mode="rgb_array",
    )
    capture_mask = np.array([True, False, False, False], dtype=np.bool_)
    try:
        assert env.supports_live_snapshots is True
        with pytest.raises(RuntimeError, match="initial reset"):
            env.capture_snapshots(capture_mask)

        env.reset(seed=17)
        actions = np.zeros((4, env.num_buttons), dtype=np.uint8)
        actions[0, 0] = 1
        env.step(actions)
        handles = env.capture_snapshots(capture_mask)
        assert handles[0] is not None
        assert handles[0].nbytes > 0
        assert handles[1:] == (None, None, None)
        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(handles[0])

        env.step(np.ones_like(actions))
        unselected_before = env._observations[3].copy()
        reset_mask = np.array([True, True, True, False], dtype=np.bool_)
        snapshot_reset_mask = np.array([True, False, True, False], dtype=np.bool_)
        starts = np.full(4, -1, dtype=np.int32)
        starts[1] = 0
        reset_obs, infos = env.reset(
            options={
                "reset_mask": reset_mask,
                "state_indices": starts,
                "snapshots": [handles[0], None, handles[0], None],
            },
        )
        np.testing.assert_array_equal(reset_obs[0], reset_obs[2])
        np.testing.assert_array_equal(reset_obs[3], unselected_before)
        np.testing.assert_array_equal(
            env.native.get_screen(0),
            env.native.get_screen(2),
        )
        assert infos["start_source"].dtype == np.int8
        assert infos["start_source"].tolist() == [1, 0, 1, 0]
        np.testing.assert_array_equal(infos["_start_source"], reset_mask)

        replay_actions = np.zeros_like(actions)
        replay_actions[0, 1] = 1
        replay_actions[2, 1] = 1
        first = env.step(replay_actions)
        np.testing.assert_array_equal(first[0][0], first[0][2])
        assert first[1][0] == first[1][2]
        assert first[2][0] == first[2][2]

        env.reset(
            options={
                "reset_mask": reset_mask,
                "state_indices": starts,
                "snapshots": [handles[0], None, handles[0], None],
            },
        )
        second = env.step(replay_actions)
        for first_value, second_value in zip(first[:4], second[:4], strict=True):
            np.testing.assert_array_equal(
                np.asarray(first_value)[snapshot_reset_mask],
                np.asarray(second_value)[snapshot_reset_mask],
            )
    finally:
        env.close()


def test_retro_vec_env_live_snapshot_owner_and_conflicts_are_atomic(tmp_path):
    env = _make_test_retro_vec_env(tmp_path, num_envs=2)
    other = _make_test_retro_vec_env(tmp_path, num_envs=2)
    mask = np.array([True, False], dtype=np.bool_)
    try:
        env.reset()
        other.reset()
        handles = env.capture_snapshots(mask)
        before = env._observations.copy()
        with pytest.raises(ValueError, match="static state selector"):
            env.reset(
                options={
                    "reset_mask": mask,
                    "state_indices": np.array([0, -1], dtype=np.int32),
                    "snapshots": handles,
                },
            )
        np.testing.assert_array_equal(env._observations, before)

        other_before = other._observations.copy()
        with pytest.raises(ValueError, match="different environment"):
            other.reset(
                options={
                    "reset_mask": mask,
                    "state_indices": np.full(2, -1, dtype=np.int32),
                    "snapshots": handles,
                },
            )
        np.testing.assert_array_equal(other._observations, other_before)

        with pytest.raises(ValueError, match="seed"):
            env.reset(
                seed=[1, None],
                options={
                    "reset_mask": mask,
                    "state_indices": np.full(2, -1, dtype=np.int32),
                    "snapshots": handles,
                },
            )
    finally:
        env.close()
        other.close()

    with pytest.raises(RuntimeError, match="closed environment"):
        env.capture_snapshots(mask)


def test_retro_vec_env_explicit_state_indices_and_validation_are_atomic():

    rom_path = _mario_rom_path_or_skip()
    env = _make_mario_retro_vec_env(
        3,
        rom_path,
        state_catalog=("Level1-1", "Level1-4"),
        info_filter="all",
    )
    try:
        obs, _ = env.reset(seed=7)
        before = obs.copy()
        before_states = env.active_state_indices().copy()
        mask = np.array([True, False, True], dtype=np.bool_)
        starts = np.array([1, 999, 0], dtype=np.int32)
        _, infos = env.reset(options={"reset_mask": mask, "state_indices": starts})
        np.testing.assert_array_equal(
            env.active_state_indices(),
            [1, before_states[1], 0],
        )
        assert _single_info(infos, 0)["state_index"] == 1
        assert _single_info(infos, 2)["state_index"] == 0

        snapshot = env._observations.copy()
        active = env.active_state_indices().copy()
        with pytest.raises((RuntimeError, ValueError), match="state_indices"):
            env.reset(
                options={
                    "reset_mask": np.array([True, False, False], dtype=np.bool_),
                    "state_indices": np.array([9, -1, -1], dtype=np.int32),
                },
            )
        np.testing.assert_array_equal(env._observations, snapshot)
        np.testing.assert_array_equal(env.active_state_indices(), active)

        invalid_masks = [
            [True, False, False],
            np.array([True, False], dtype=np.bool_),
            np.array([1, 0, 0], dtype=np.int8),
            np.zeros(3, dtype=np.bool_),
        ]
        for invalid in invalid_masks:
            with pytest.raises((TypeError, ValueError), match="reset_mask"):
                env.reset(options={"reset_mask": invalid})
        with pytest.raises(ValueError, match="seed sequence"):
            env.reset(seed=[1, 2])
        np.testing.assert_array_equal(before.shape, snapshot.shape)
    finally:
        env.close()
