import os
import json
import pickle
import hashlib
import copy
import numpy as np
import pandas as pd
import yfinance as yf
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from utils.logger import now


class EnvDataset(Dataset):
    """
    Dataset profesional para Trading.
    Asegura una forma (shape) constante del vector de entrada incluso si fallan descargas.
    """
    _FREQS = ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1D', '5D']

    def __init__(self, config_path):
        super().__init__()
        with open(config_path, 'r') as file:
            self._config = json.load(file)
            
        self._companies = list(self._config['dataset']['companies'])
        self._use_stocks = list(self._config['dataset']['use_stocks'])
        self._frequency = self._config['dataset']['frequency']
        self._dates = self._config['dataset']['dates']
        self._normalize = self._config['dataset']['normalize']
        
        # Rutas de almacenamiento
        self._yahoo_path = self._config['dataset']['path']['yahoo']
        self._processed_path = self._config['dataset']['path']['processed']
        os.makedirs(self._yahoo_path, exist_ok=True)
        os.makedirs(self._processed_path, exist_ok=True)
        
        # Identificador único para invalidación de caché inteligente
        self._config_id = self._generate_config_id()
        self._processed_file = os.path.join(self._processed_path, f"Processed_{self._config_id}.pkl")
        self._raw_file = os.path.join(self._yahoo_path, f"Yahoo_{self._config_id}.pkl")
        
        self._normalized_data = None
        self._denormalized_data = None
        self._dates_pd = None
        self._scalers = None
        
        self._load_datasets()

    def _generate_config_id(self):
        """Genera un hash único basado en la configuración del dataset."""
        payload = {
            "tickers": self._companies,
            "features": self._use_stocks,
            "freq": self._frequency,
            "dates": self._dates,
            "v": "4.0" # Preserve config order for action/feature alignment
        }
        return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _load_datasets(self):
        print(f"{now()} | Syncing Datasets (Config ID: {self._config_id[:8]})")
        
        # 1. Carga o descarga de datos raw
        if os.path.exists(self._raw_file):
            print(f"{now()} | Loading raw data from cache...")
            with open(self._raw_file, 'rb') as f:
                yahoo_data = pickle.load(f)
        else:
            yahoo_data = self._download_dataset()
            with open(self._raw_file, 'wb') as f:
                pickle.dump(yahoo_data, f)

        # 2. Alineación y Split inicial (Datos denormalizados)
        self._denormalized_data, self._dates_pd = self._split_and_align(yahoo_data)
        
        # 3. Normalización y Procesamiento
        if os.path.exists(self._processed_file):
            print(f"{now()} | Loading processed features from cache...")
            with open(self._processed_file, 'rb') as f:
                cached = pickle.load(f)
                self._normalized_data = cached['data']
                self._scalers = cached['scalers']
        else:
            self._process_pipeline()
            with open(self._processed_file, 'wb') as f:
                pickle.dump({'data': self._normalized_data, 'scalers': self._scalers}, f)
        
        print(f"{now()} | Datasets fully loaded and synchronized!")

    def _download_dataset(self):
        if self._frequency not in self._FREQS:
            raise ValueError(f"Frequency {self._frequency} not supported. Use: {self._FREQS}")
            
        print(f"{now()} | Downloading market data from Yahoo Finance...")
        
        # Pre-construimos los DataFrames con todas las columnas esperadas (llenas de ceros)
        # Esto garantiza que el shape sea siempre constante (N_empresas * N_features)
        all_columns = []
        for company in self._companies:
            for feat in self._use_stocks:
                all_columns.append(f"{company}_{feat}")
        
        stocks = {}
        for split_name, (s_dt, e_dt) in self._dates.items():
            split_dates = pd.date_range(start=s_dt, end=e_dt, freq=self._frequency)
            stocks[split_name] = pd.DataFrame(0.0, index=split_dates, columns=all_columns, dtype=np.float32)

        all_dates = [d for r in self._dates.values() for d in r]
        start_global, end_global = min(all_dates), max(all_dates)
        
        pbar = tqdm(self._companies, desc="Syncing Tickers")
        for company in pbar:
            ticker = yf.Ticker(company)
            raw_data = ticker.history(start=start_global, end=end_global, interval=self._frequency.lower(), auto_adjust=True)
            if raw_data.index.tz is not None:
                raw_data.index = raw_data.index.tz_localize(None)
            
            if raw_data.empty:
                print(f"\n{now()} | WARNING: No data for {company}. Filling with zeros.")
                continue
            
            for split_name in self._dates.keys():
                # Reindexamos los datos bajados al rango del split
                df_ticker = raw_data.reindex(stocks[split_name].index)
                df_ticker = df_ticker.interpolate(method='pchip').ffill().bfill().fillna(0)
                
                # Solo copiamos las features que nos interesan
                for feat in self._use_stocks:
                    col_name = f"{company}_{feat}"
                    if feat in df_ticker.columns:
                        stocks[split_name][col_name] = df_ticker[feat].astype(np.float32)
            
            pbar.set_description(f"{now()} | Synced {company}")
        return stocks

    def _split_and_align(self, yahoo_data):
        """Prepara los datos denormalizados y sus índices temporales."""
        dates_pd = {}
        denorm = {}
        
        for split in self._dates.keys():
            df = yahoo_data[split]
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
                
            dates_pd[split] = df.index
            denorm[split] = {
                'data': df.to_numpy(dtype=np.float32),
                'timestamps': np.array(df.index.view(np.int64) // 1e9, dtype=np.float32)
            }
        return denorm, dates_pd

    def _process_pipeline(self):
        """Aplica Log-Transform + StandardScaler y normaliza Timestamps."""
        self._normalized_data = copy.deepcopy(self._denormalized_data)
        
        # 1. Normalizar Timestamps (Min-Max para mantener escala temporal)
        train_ts = self._denormalized_data['train']['timestamps']
        ts_min, ts_max = train_ts.min(), train_ts.max()
        ts_range = ts_max - ts_min + 1e-9
        
        for split in self._dates.keys():
            self._normalized_data[split]['timestamps'] = (self._denormalized_data[split]['timestamps'] - ts_min) / ts_range

        # 2. Normalizar Features
        num_features = self._denormalized_data['train']['data'].shape[1]
        self._scalers = [StandardScaler() for _ in range(num_features)]
        
        print(f"{now()} | Normalizing features (Log-Standard)...")
        for i, scaler in enumerate(self._scalers):
            for split in self._dates.keys():
                col = self._normalized_data[split]['data'][:, i]
                # Log-transform for finance data
                self._normalized_data[split]['data'][:, i] = np.log1p(np.maximum(col, 0))
            
            train_col = self._normalized_data['train']['data'][:, i].reshape(-1, 1)
            
            if np.nanstd(train_col) == 0:
                mean_val = np.nanmean(train_col)
                for split in self._dates.keys():
                    self._normalized_data[split]['data'][:, i] -= mean_val
            else:
                scaler.fit(train_col)
                for split in self._dates.keys():
                    c = self._normalized_data[split]['data'][:, i].reshape(-1, 1)
                    self._normalized_data[split]['data'][:, i] = scaler.transform(c).flatten()

    def get_stock_state(self, time, split='train'):
        vector = self._normalized_data[split]['data'][time][None, ...]
        timestamp = self._normalized_data[split]['timestamps'][time].reshape(1, 1)
        return vector, timestamp

    def get_close_value(self, time, split='train'):
        """Obtiene precios de cierre reales (denormalizados)."""
        close_values = {}
        close_idx_in_stocks = self._use_stocks.index('Close')
        for i, company in enumerate(self._companies):
            col_idx = i * len(self._use_stocks) + close_idx_in_stocks
            close_values[company] = self._denormalized_data[split]['data'][time, col_idx]
        return close_values

    def num_days(self, split='train'):
        return len(self._dates_pd[split])

    def __len__(self):
        return self.num_days('train')

    def __getitem__(self, idx):
        # Default behavior for the dataset instance itself (usually train)
        features = self._normalized_data['train']['data'][idx]
        ts = self._normalized_data['train']['timestamps'][idx]
        return torch.tensor(np.append(features, ts), dtype=torch.float32)

    def get_dataloader(self, split='train', batch_size=32, shuffle=True, seq_len=10):
        """Crea un DataLoader de PyTorch optimizado."""
        dataset = SplitDataset(self._normalized_data[split], seq_len=seq_len)
        # pin_memory=True acelera la transferencia CPU -> GPU
        # num_workers > 0 permite carga en paralelo (usamos 2 para no saturar)
        return DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=shuffle, 
            num_workers=2, 
            pin_memory=True
        )


class SplitDataset(Dataset):
    """Wrapper optimizado para manejar secuencias sin overhead de CPU."""
    def __init__(self, split_data, seq_len=10):
        # Pre-convertimos todo a tensores de PyTorch de una sola vez
        # Esto evita miles de llamadas a torch.tensor() y np.concatenate() por segundo
        data_tensor = torch.from_numpy(split_data['data'])
        ts_tensor = torch.from_numpy(split_data['timestamps']).unsqueeze(-1)
        
        self.full_data = torch.cat([data_tensor, ts_tensor], dim=-1).float()
        self.seq_len = seq_len

    def __len__(self):
        return len(self.full_data) - self.seq_len

    def __getitem__(self, idx):
        # Retorna la ventana de historia + 1 paso (target)
        # Slicing de tensores es extremadamente eficiente
        return self.full_data[idx : idx + self.seq_len + 1]
