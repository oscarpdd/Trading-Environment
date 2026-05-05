import numpy as np
import random
import pickle
import os


class ReplayMemory(object):
    """
    Replay Memory class, which stores experiences from agent. Contains
    functions like push to memory, sample from memory, load memory and
    save memory.
    """
    def __init__(self,
                 batch_size=32,
                 memory_size=10000,
                 lambda_parameter=0.95):
        """
        Memory initializer.

        :param batch_size: Size of the batches for the sample method.
        :type batch_size: int
        :param memory_size: Size of the memory.
        :type memory_size: int
        :param lambda_parameter: Parameter for GAE estimator between 0 and 1.
        :type lambda_parameter: float
        """
        self._memory = {
            'step': [None] * memory_size,
            'state': [None] * memory_size,
            'next_state': [None] * memory_size,
            'reward': [None] * memory_size,
            'action': [None] * memory_size,
            'done': [None] * memory_size,
            'episode': [None] * memory_size,
            'advantage': [None] * memory_size,
            'value': [None] * memory_size,
            'next_value': [None] * memory_size,
            'probabilities': [None] * memory_size,
        }
        self._priorities = 100 * np.ones(
            shape=(memory_size, ), dtype=np.float32
        )
        self._memory_size = memory_size
        self._batch_size = batch_size
        self._batch_indexes = [0] * batch_size
        self._push_index = 0
        self._actual_size = 0
        self._samples = {}
        self._lambda = lambda_parameter

    def push(self, **kwargs):
        """
        Stores an experience in the memory.

        :param kwargs: state, next_state, reward, action, done
        """
        for key in kwargs.keys():
            self._memory[key][self._push_index] = kwargs[key]
        self._push_index += 1
        self._actual_size = min(self._actual_size + 1, self._memory_size)
        if self._push_index >= self._memory_size:
            self._push_index -= self._memory_size

    def sample(self, batch_size=None):
        """
        Sample experiences from the memory.

        :param batch_size: Size of the requested batch. If None then batch_size
            is self._batch_size.
        :type batch_size: None|int
        :return:
        """
        # If batch size given, initialize again the batch indexes.
        if batch_size is not None:
            self._batch_indexes = [0] * batch_size
        else:
            batch_size = self._batch_size

        # If batch size is greater than memory size, set memory size as batch
        # size.
        if self._actual_size < batch_size:
            batch_size = self._actual_size

        # Get random indexes of memory.
        self._batch_indexes = random.choices(
            population=range(self._actual_size),
            weights=self._priorities[:self._actual_size],
            k=batch_size,
        )

        # Get the samples from the random indexes.
        self._samples = {}
        for key in self._memory.keys():
            self._samples[key] = np.array(
                list(map(self._memory[key].__getitem__, self._batch_indexes))
            ).astype(np.float32)
        return self._samples

    def __len__(self):
        """
        Returns the number of experiences stored in memory.

        :return: Memory Size.
        :rtype: int
        """
        return self._actual_size

    @property
    def batch_size(self):
        return self._batch_size

    def store_priorities(self, new_priorities):
        """
        Store new priorities into the memory using the last used indexes
        for a batch.

        :param new_priorities: New priorities given from the Agent.
        :type new_priorities: tensorflow.Tensor
        """
        self._priorities[self._batch_indexes] = new_priorities.numpy()

    def reset(self):
        self._memory = {
            'step': [None] * self._memory_size,
            'state': [None] * self._memory_size,
            'next_state': [None] * self._memory_size,
            'reward': [None] * self._memory_size,
            'action': [None] * self._memory_size,
            'done': [None] * self._memory_size,
            'episode': [None] * self._memory_size,
            'advantage': [None] * self._memory_size,
            'value': [None] * self._memory_size,
            'next_value': [None] * self._memory_size,
            'probabilities': [None] * self._memory_size,
        }
        self._priorities = 100 * np.ones(
            shape=(self._memory_size,), dtype=np.float32
        )
        self._batch_indexes = [0] * self._batch_size
        self._push_index = 0
        self._actual_size = 0
        self._samples = {}

    def save_memory(self, save_path, step=0):
        """
        Save the memory on a given path as a pickle file.

        :param save_path: The absolute path where the memory will be saved.
        :type save_path: str
        :param step: The actual step of training.
        :type step: int
        """
        filename = os.path.join(
            save_path, f'environment_saved_samples-step_{step}.pickle'
        )
        with open(filename, 'wb') as file:
            pickle.dump(self._memory, file)

    def load_memory(self, load_path):
        """
        Load a memory from a given path.

        :param load_path: The absolute path of the memory that will be loaded.
        :type load_path: str
        """
        with open(load_path, 'rb') as file:
            self._memory = pickle.load(file)

    def compute_advantages(self, gamma=0.99):
        # Get the unique episodes.
        episodes = []
        for episode in self._memory['episode'][:self._actual_size]:
            if episode not in episodes:
                episodes.append(episode)

        # For every stored episode, get the indexes of steps and order them.
        for episode in episodes:
            indexes = [index for index, value in
                       enumerate(self._memory['episode']) if
                       value == episode]
            sorted_indexes = [index for _, index in
                              sorted(zip(self._memory['step'], indexes))]

            # Calculate GAE.
            advantage = [None] * len(sorted_indexes)
            last_t = sorted_indexes[-1]
            i = len(sorted_indexes) - 1
            for t in reversed(sorted_indexes):
                delta = self._memory['reward'][t] + (
                            gamma * self._memory['next_value'][t] *
                            self._memory['done'][t]) - self._memory['value'][t]
                if t == last_t:
                    advantage[i] = delta
                else:
                    advantage[i] = delta + gamma * self._lambda * advantage[i + 1]
                last_t = t
                i -= 1
            advantage_mean = np.mean(advantage)
            advantage_std = np.std(advantage)
            advantage = (np.array(advantage) - advantage_mean) / advantage_std

            # Assign advantage to memory.
            for index in range(len(sorted_indexes)):
                self._memory['advantage'][sorted_indexes[index]] = advantage[index]
