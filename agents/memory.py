import random
import pickle
import os

class ReplayMemory:
    def __init__(self, batch_size, memory_size):
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.memory = []

    def push(self, **kwargs):
        if len(self.memory) >= self.memory_size:
            self.memory.pop(0)
        self.memory.append(kwargs)

    def sample(self, batch_size=None):
        batch_size = self.batch_size if batch_size is None else batch_size
        return random.sample(self.memory, batch_size)

    def clear(self):
        self.memory = []

    def load_memory(self, load_path):
        if os.path.exists(load_path):
            with open(load_path, 'rb') as f:
                self.memory = pickle.load(f)

    def save_memory(self, save_path):
        with open(save_path, 'wb') as f:
            pickle.dump(self.memory, f)

    def __len__(self):
        return len(self.memory)
