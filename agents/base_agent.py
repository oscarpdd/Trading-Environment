from abc import ABC, abstractmethod

class Agent(ABC):
    def __init__(self, actions=None):
        self._actions = actions

    @abstractmethod
    def get_actions(self, state, is_training):
        pass
