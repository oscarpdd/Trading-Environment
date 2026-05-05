import numpy as np
from .base_agent import Agent

class RandomAgent(Agent):
    def __init__(self, companies):
        super().__init__()
        self._companies = companies

    def get_actions(self, state, is_training):
        num_envs = state.shape[0]
        actions = np.random.uniform(low=-1, high=1, size=(num_envs, 2 * len(self._companies) + 1))
        return actions, None, None, None
