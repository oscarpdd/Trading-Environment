import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import datetime
import tqdm
import json
import os
from core.datasets import EnvDataset
from models.architectures import AutoEncoder
from utils.logger import now
from utils.metrics import MetricTracker, calculate_fitness
import shutil


class AutoEncoderTrainer:
    def __init__(self, config_path):
        self._config_path = config_path
        with open(config_path, 'r') as file: 
            self._config = json.load(file)
        
        torch.manual_seed(self._config['training']['seed'])
        self._experience_name = self._config["training"]["experience_name"]
        
        # Paths
        self._save_path = self._config['models']['autoencoder']['save_path']
        self._create_folders()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dataset = EnvDataset(config_path=config_path)
        # 1. Calculate in_features and initialize model
        num_companies = len(self._config['dataset']['companies'])
        num_stocks = len(self._config['dataset']['use_stocks'])
        in_features = (num_companies * num_stocks) + 1
        
        self._model = AutoEncoder(in_features=in_features, config=self._config).to(self.device)
        
        # --- OPTIMIZER CONFIG (No Weight Decay for Biases) ---
        weight_decay = self._config['training'].get('weight_decay')
        params_w_decay = []
        params_no_decay = []
        for name, param in self._model.named_parameters():
            if not param.requires_grad: continue
            if ".bias" in name or "norm" in name:
                params_no_decay.append(param)
            else:
                params_w_decay.append(param)
        
        optimizer_grouped_parameters = [
            {'params': params_w_decay, 'weight_decay': weight_decay},
            {'params': params_no_decay, 'weight_decay': 0.0}
        ]
        
        self._optimizer = optim.Adam(optimizer_grouped_parameters, lr=self._config['training']['learning_rate'])
        self._criterion = nn.MSELoss()
        
        # Todo en la carpeta raíz del experimento para máxima compatibilidad
        self._writer = SummaryWriter(self._experience_path)
        
        self._metrics = {p: MetricTracker(device=self.device) for p in ['Train', 'Validation', 'Test']}
        self._global_step = 0
        self._patience_counter = 0

    def _create_folders(self):
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self._experience_path = os.path.join('runs', f'{self._experience_name}-{ts}')
        os.makedirs(self._experience_path, exist_ok=True)
        os.makedirs(self._save_path, exist_ok=True)
        
        # Guardar copia física del config en el run de TensorBoard
        shutil.copy(self._config_path, os.path.join(self._experience_path, 'config.json'))
        # TAMBIÉN guardarlo en la carpeta de checkpoints para que el agente de RL lo encuentre
        shutil.copy(self._config_path, os.path.join(self._save_path, 'config.json'))

    def train(self):
        history_len = self._config['models']['le_world_model']['history_len']
        train_loader = self._dataset.get_dataloader(
            split='train', 
            batch_size=self._config['training']['batch_size'], 
            shuffle=True,
            seq_len=history_len
        )
        val_loader = self._dataset.get_dataloader(
            split='validation', 
            batch_size=self._config['training']['batch_size'], 
            shuffle=False,
            seq_len=history_len
        )

        best_fitness = float('inf')
        print(f"{now()} | Starting AutoEncoder training. Latent Dim: {self._config['models']['general']['latent_dimension']}")
        
        for epoch in range(self._config['training']['epochs']):
            pbar = tqdm.tqdm(train_loader, desc=f"{now()} | Epoch {epoch+1}")
            self._model.train()
            running_loss = 0.0
            
            for batch in pbar:
                batch = batch.to(self.device)
                s_history = batch[:, :-1]
                s_next = batch[:, 1:]
                
                self._optimizer.zero_grad()
                
                # 1. Forward Pass
                out, z_seq, z_pred = self._model(s_history)
                
                # 2. Triple Loss Components
                # A. Reconstruction Loss (only for the last step)
                recon_loss = self._criterion(out, s_history[:, -1, :-1])
                
                # B. Latent Regularization (SIGReg simple: mean square)
                sigreg_loss = torch.mean(z_seq**2)
                
                # C. Prediction Loss (MSE between predicted z and actual next z)
                with torch.no_grad():
                    # OPTIMIZATION: Most next_z are already in z_seq (shifted), just encode the last one
                    z_last = self._model.encoder(s_next[:, -1]) # (B, Latent)
                    z_next_real = torch.cat([z_seq[:, 1:], z_last.unsqueeze(1)], dim=1)
                
                pred_loss = self._criterion(z_pred, z_next_real)
                
                # 3. Weighted Total Loss
                lewm_cfg = self._config['models']['le_world_model']
                lambda_sig = lewm_cfg.get('lambda_sigreg')
                lambda_pred = lewm_cfg.get('lambda_predictor')
                
                loss = recon_loss + lambda_sig * sigreg_loss + lambda_pred * pred_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                self._optimizer.step()
                
                running_loss += loss.item()
                avg_loss = running_loss / (pbar.n + 1)
                
                pbar.set_postfix({
                    'loss': f"{avg_loss:.4f}",
                    'recon': f"{recon_loss.item():.4f}",
                    'pred': f"{pred_loss.item():.4f}"
                })
                
                target_recon = s_history[:, -1, :-1]
                self._metrics['Train'].update(out.detach(), target_recon)
                self._global_step += 1
                self._write_logs('Train')
                self._writer.add_scalar('Train/recon_loss', recon_loss.item(), self._global_step)
                self._writer.add_scalar('Train/pred_loss', pred_loss.item(), self._global_step)
                self._writer.add_scalar('Train/sigreg_loss', sigreg_loss.item(), self._global_step)
                
                # Latent Space Visualizations (Every 50 steps)
                if self._global_step % 10 == 0:
                    self._writer.add_histogram('Latent/Real', z_seq.detach(), self._global_step)
                    self._writer.add_histogram('Latent/Predicted', z_pred.detach(), self._global_step)
                    self._writer.add_histogram('Latent/Error', (z_pred - z_next_real).detach(), self._global_step)
            
            # Validation
            self._model.eval()
            with torch.no_grad():
                for batch in val_loader: 
                    batch = batch.to(self.device)
                    # For metrics, we only care about the latest step reconstruction
                    out, _, _ = self._model(batch[:, :-1])
                    target = batch[:, -1, :-1]
                    self._metrics['Validation'].update(out, target)
            
            fit = self._get_fitness('Validation')
            if fit < best_fitness:
                best_fitness = fit
                self._patience_counter = 0 # Reset patience
                # Save both to the experience run and the central checkpoint
                checkpoint_path = os.path.join(self._save_path, 'best_encoder.pt')
                torch.save(self._model.state_dict(), checkpoint_path)
                torch.save(self._model.state_dict(), os.path.join(self._experience_path, 'best.pt'))
                print(f"{now()} | New Best Fitness! Saved to {checkpoint_path}")
            else:
                self._patience_counter += 1
            
            self._write_logs('Validation')
            print(f"{now()} | Epoch {epoch + 1} Fitness: {fit:.6f} [Patience: {self._patience_counter}/{self._config['training']['early_stopping_patience']}]")
            
            # --- EARLY STOPPING CHECK ---
            if self._patience_counter >= self._config['training']['early_stopping_patience']:
                print(f"{now()} | Early Stopping triggered after {epoch + 1} epochs!")
                break
                
            for m in self._metrics.values(): 
                m.reset()
        
        # --- FINAL TEST EVALUATION ---
        print(f"\n{now()} | Training Complete. Loading best model for Final Test...")
        checkpoint_path = os.path.join(self._save_path, 'best_encoder.pt')
        self._model.load_state_dict(torch.load(checkpoint_path))
        
        self._model.eval()
        test_loader = self._dataset.get_dataloader(split='test', batch_size=self._config['training']['batch_size'], shuffle=False, seq_len=history_len)
        
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                out, _, _ = self._model(batch[:, :-1])
                target = batch[:, -1, :-1]
                self._metrics['Test'].update(out, target)
        
        test_fit = self._get_fitness('Test')
        # --- FINAL LOGGING & CLEANUP ---
        self._log_hparams(test_fit)
        self._writer.close()
        
        print(f"{now()} | >>> FINAL TEST FITNESS: {test_fit:.6f} <<<")
        print(f"{now()} | Metrics: {self._metrics['Test'].result()}")

    def _log_hparams(self, test_fitness):
        """Registra hiperparámetros de bajo nivel para evitar subcarpetas y asegurar asociación."""
        from torch.utils.tensorboard.summary import hparams
        
        lewm_cfg = self._config['models']['le_world_model']
        train_cfg = self._config['training']
        
        hparam_dict = {
            'lr': train_cfg['learning_rate'],
            'batch_size': train_cfg['batch_size'],
            'epochs': train_cfg['epochs'],
            'patience': train_cfg['early_stopping_patience'],
            'seed': train_cfg['seed'],
            'weight_decay': train_cfg.get('weight_decay', 0),
            'latent_dim': self._config['models']['general']['latent_dimension'],
            # Encoder (LeWM)
            'enc_layers': lewm_cfg['encoder']['num_layers'],
            'enc_heads': lewm_cfg['encoder']['num_heads'],
            'enc_embed': lewm_cfg['encoder']['embed_dim'],
            # Predictor (LeWM)
            'pred_layers': lewm_cfg['predictor']['num_layers'],
            'pred_heads': lewm_cfg['predictor']['num_heads'],
        }
        
        test_results = self._metrics['Test'].result()
        metric_dict = {
            'Test/mse': test_results['mse'],
            'Test/mae': test_results['mae'],
            'Test/cosine_sim': test_results['cosine_sim'],
            'Test/fitness': test_fitness
        }
        
        # Inyectamos los metadatos de hparams directamente en el writer principal
        # Esto evita la creación de subcarpetas redundantes y asegura que TB lo asocie al run
        exp, ssi, sei = hparams(hparam_dict, metric_dict)
        
        self._writer._get_file_writer().add_summary(exp)
        self._writer._get_file_writer().add_summary(ssi)
        self._writer._get_file_writer().add_summary(sei)
        
        # Logueamos los escalares en el paso global actual para los gráficos
        for k, v in metric_dict.items():
            self._writer.add_scalar(k, v, global_step=self._global_step)
            
        self._writer.flush()

    def _write_logs(self, phase):
        res = self._metrics[phase].result()
        for k, v in res.items(): 
            self._writer.add_scalar(f'{phase}/{k}', v, self._global_step)
        self._writer.add_scalar(f'{phase}/fitness', self._get_fitness(phase), self._global_step)

    def _get_fitness(self, phase):
        res = self._metrics[phase].result()
        return calculate_fitness(res['mse'], res['mae'], res['cosine_sim'])
