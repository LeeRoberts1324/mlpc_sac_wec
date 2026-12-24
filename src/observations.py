"""Fixed observation scaling. Store every inner tick for staggered histories."""
import numpy as np

from src.config import config


class ObservationHistory:
    def __init__(self, obs=None, controller=None):
        obs = obs or config("observation")
        tick = (controller or config("controller"))["dt_inner_s"]
        self.order = tuple(obs["observation_channel_order"])
        self.center = np.asarray(obs["centers"])
        self.scale = np.asarray(obs["scales"])
        self.stride = round(obs["history_stride_s"] / tick)
        self.length = obs["history_steps"]
        self.shape = self.length, obs["obs_dim"]
        self.reset()

    def reset(self):
        self.index = 0
        self.tick = 0
        self.buffer = np.zeros(self.shape, dtype=np.float32)
        # Five interleaved 91 frame rings allow a fresh window every 20 ms.
        self.rings = [self.buffer] + [np.zeros_like(self.buffer) for _ in range(self.stride - 1)]
        self.heads = [0] * self.stride

    def append(self, raw):
        """Push one raw SI frame per 10 ms and pad startup on the left with the initial frame."""
        if isinstance(raw, dict):
            raw = [raw[key] for key in self.order]
        raw = np.asarray(raw, dtype=float)
        if raw.shape != self.scale.shape or not np.isfinite(raw).all():
            raise ValueError("Invalid observation")
        frame = (raw - self.center) / self.scale
        if self.tick == 0:
            for ring in self.rings:
                ring[:] = frame
        i = self.tick % self.stride
        self.buffer = self.rings[i]
        self.buffer[self.heads[i]] = frame
        self.index = self.heads[i] = (self.heads[i] + 1) % self.length
        self.tick += 1

    def window(self):
        if not self.tick:
            raise ValueError("Empty history")
        return np.roll(self.buffer, -self.index, axis=0)
