import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import datetime
import tqdm
import json
import os
from datasets import EnvDataset
from models import AutoEncoder
from utilities import now
from metrics import MetricTracker, calculate_fitness

class Trainer:
    def __init__(self, config_path='encoding_config.json'):
        # Load configuration file
        with open(config_path, 'r') as file:
            self._config = json.load(file)

        # Seeds
        torch.manual_seed(self._config['training']['seed'])
        np.random.seed(self._config['training']['seed'])

        # Paths
        self._experience_name = self._config["training"]["experience_name"]
        self._create_folders()

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"{now()} | Using device: {self.device}")

        # Components
        self._dataset = EnvDataset(config_path=config_path)
        self._model = AutoEncoder(config_path=config_path).to(self.device)
        self._optimizer = optim.Adam(
            self._model.parameters(),
            lr=self._config['training']['learning_rate']
        )
        self._criterion = nn.MSELoss()
        
        # Metrics & Logging
        self._writer = SummaryWriter(self._tensorboard_path)
        self._metrics = {
            'Train': MetricTracker(device=self.device),
            'Validation': MetricTracker(device=self.device),
            'Test': MetricTracker(device=self.device)
        }
        self._global_step = 0

    def _create_folders(self):
        self._runs_path = os.path.join(os.getcwd(), 'runs')
        os.makedirs(self._runs_path, exist_ok=True)
        
        actual_datatime = datetime.datetime.now()
        self._experience_path = os.path.join(
            self._runs_path,
            f'{self._experience_name}-{actual_datatime.strftime("%Y%m%d-%H%M%S")}'
        )
        os.makedirs(self._experience_path, exist_ok=True)
        self._tensorboard_path = os.path.join(self._experience_path, 'tensorboard_data')

        with open(os.path.join(self._experience_path, 'used_config.json'), 'w') as file:
            json.dump(self._config, file, indent=2)

    def _compute_metrics(self, batch, phase='Train'):
        self._model.eval()
        with torch.no_grad():
            reconstruction = self._model(batch)
            self._metrics[phase].update(reconstruction, batch)

    def _write_metrics(self, phase='Train'):
        results = self._metrics[phase].result()
        for name, value in results.items():
            self._writer.add_scalar(f'{phase}/{name}', value, self._global_step)
        
        if phase == 'Validation':
            fitness = self._get_fitness(phase)
            self._writer.add_scalar(f'{phase}/Fitness', fitness, self._global_step)

    def _get_fitness(self, phase='Validation'):
        res = self._metrics[phase].result()
        return calculate_fitness(res['mse'], res['mae'], res['cosine_sim'])

    def _reset_metrics(self):
        for tracker in self._metrics.values():
            tracker.reset()

    def train(self):
        train_loader = self._dataset.get_dataloader(split='train', batch_size=self._config['training']['batch_size'])
        val_loader = self._dataset.get_dataloader(split='validation', batch_size=self._config['training']['batch_size'], shuffle=False)

        # Initial validation
        self._val_step(val_loader, epoch=0)
        best_fitness = self._get_fitness('Validation')
        non_improvement_epochs = 0
        
        print(f"{now()} | Starting training loop...")
        for epoch in range(1, self._config['training']['epochs'] + 1):
            if non_improvement_epochs >= self._config['training'].get('early_stopping_epochs', 20):
                print(f"{now()} | Early stopping triggered.")
                break

            # Train Phase
            self._model.train()
            pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
            for batch in pbar:
                batch = batch.to(self.device)
                
                self._optimizer.zero_grad()
                reconstruction = self._model(batch)
                loss = self._criterion(reconstruction, batch)
                loss.backward()
                self._optimizer.step()
                
                # Update metrics
                self._metrics['Train'].update(reconstruction.detach(), batch)
                self._global_step += 1
                
                if self._global_step % self._config['training'].get('summarize_steps', 100) == 0:
                    self._write_metrics('Train')
                
                pbar.set_postfix(loss=loss.item())

            # Validation Phase
            self._val_step(val_loader, epoch)
            fitness = self._get_fitness('Validation')
            
            # Checkpointing
            improved = fitness < best_fitness
            if improved:
                best_fitness = fitness
                non_improvement_epochs = 0
                torch.save(self._model.state_dict(), os.path.join(self._experience_path, 'best_model.pt'))
            else:
                non_improvement_epochs += 1

            print(f"{now()} | Epoch {epoch} - Fitness: {fitness:.6f} (Best: {best_fitness:.6f})")
            self._reset_metrics()

        # Test
        self.test_model()

    def _val_step(self, loader, epoch):
        self._model.eval()
        for batch in loader:
            batch = batch.to(self.device)
            self._compute_metrics(batch, phase='Validation')
        self._write_metrics('Validation')

    def test_model(self):
        print(f"{now()} | Testing final model...")
        test_loader = self._dataset.get_dataloader(split='test', batch_size=self._config['training']['batch_size'], shuffle=False)
        
        # Load best
        best_path = os.path.join(self._experience_path, 'best_model.pt')
        if os.path.exists(best_path):
            self._model.load_state_dict(torch.load(best_path))
        
        self._model.eval()
        for batch in test_loader:
            batch = batch.to(self.device)
            self._compute_metrics(batch, phase='Test')
        
        res = self._metrics['Test'].result()
        self._write_metrics('Test')
        print(f"{now()} | Test Results: MSE: {res['mse']:.6f}, MAE: {res['mae']:.6f}, CosSim: {res['cosine_sim']:.6f}")

if __name__ == '__main__':
    trainer = Trainer()
    trainer.train()
