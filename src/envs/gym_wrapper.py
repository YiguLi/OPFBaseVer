import numpy as np

# 兼容 gymnasium 与 gym
try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - 回退到 gym
    import gym

from .env import DistributionNetworkEnv


class GymDistributionEnv(gym.Env):
    """将自定义配电网环境包装为 Gym 接口，便于 SubprocVecEnv 使用。"""

    metadata = {"render.modes": []}

    def __init__(
        self,
        config_path: str = None,
        flow_backend: str = "pandapower",
        enable_detail_logger: bool = False,
        detail_log_dir: str = None,
        detail_log_interval: int = 0,
    ):
        super().__init__()
        self._env = DistributionNetworkEnv(
            config_path=config_path,
            flow_backend=flow_backend,
            enable_detail_logger=enable_detail_logger,
            detail_log_dir=detail_log_dir,
            detail_log_interval=detail_log_interval,
        )

        # 定义 observation/action space
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._env.get_state_space_info()["state_dim"],),
            dtype=np.float32,
        )

        # 动作空间：前4个为档位索引，后2个为功率上下限
        action_info = self._env.get_action_space_info()
        low = np.array([
            0,
            0,
            0,
            0,
            action_info["p_psh_range"][0],
            action_info["p_bess_range"][0],
        ], dtype=np.float32)
        high = np.array([
            action_info["scb_levels"] - 1,
            action_info["oltc_levels"] - 1,
            action_info["oltc_levels"] - 1,
            action_info["oltc_levels"] - 1,
            action_info["p_psh_range"][1],
            action_info["p_bess_range"][1],
        ], dtype=np.float32)
        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def step(self, action):
        # 确保动作 dtype 与空间一致
        obs, reward, done, info = self._env.step(np.array(action, dtype=np.float32))
        obs = np.asarray(obs, dtype=np.float32)
        # SB3 2.7 的 SubprocVecEnv 期望 Gymnasium 五元组
        terminated = bool(done)
        truncated = False
        return obs, float(reward), terminated, truncated, info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            np.random.seed(seed)
        obs = self._env.reset()
        obs = np.asarray(obs, dtype=np.float32)
        # 返回 (obs, info) 以匹配 SubprocVecEnv reset 解包
        return obs, {}

    def close(self):
        return self._env.close()
