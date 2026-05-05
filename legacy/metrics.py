import torch
import torch.nn.functional as F
import numpy as np

class MetricTracker:
    def __init__(self, device='cpu'):
        self.device = device
        self.reset()

    def reset(self):
        self.metrics = {
            'mse': [],
            'mae': [],
            'cosine_sim': []
        }

    def update(self, y_pred, y_true):
        with torch.no_grad():
            mse = F.mse_loss(y_pred, y_true).item()
            mae = F.l1_loss(y_pred, y_true).item()
            
            # Cosine Similarity: dim=-1, then mean
            cos_sim = F.cosine_similarity(y_pred, y_true, dim=-1).mean().item()
            
            self.metrics['mse'].append(mse)
            self.metrics['mae'].append(mae)
            self.metrics['cosine_sim'].append(cos_sim)

    def result(self):
        return {
            'mse': np.mean(self.metrics['mse']) if self.metrics['mse'] else 0.0,
            'mae': np.mean(self.metrics['mae']) if self.metrics['mae'] else 0.0,
            'cosine_sim': np.mean(self.metrics['cosine_sim']) if self.metrics['cosine_sim'] else 0.0
        }

def calculate_fitness(mse, mae, cosine_sim):
    # original logic: (sqrt(mse) + mae) * (1 - cosine_sim)
    normalized_loss = np.sqrt(mse)
    fitness = (normalized_loss + mae) * (1 - cosine_sim)
    return fitness
