from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset, DataLoader
from utilities import now
import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import pickle
import tqdm
import json
import copy
import os
import torch


class EnvDataset(Dataset):
    _FREQS = ['1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1D', '5D']

    def __init__(self, config_path):
        super().__init__()

        # Load configuration file for training.
        with open(config_path, 'r') as file:
            self._config = json.load(file)

        # Stores the main config in class.
        self._companies = self._config['dataset']['companies']
        self._use_stocks = self._config['dataset']['use_stocks']
        self._dates = self._config['dataset']['dates']
        self._paths = {
            'yahoo': os.path.join(
                self._config['dataset']['path']['yahoo'],
                f'Yahoo_{self._dates["train"][0]}_{self._dates["test"][1]}.pkl'
            ),
            'processed': os.path.join(
                self._config['dataset']['path']['processed'],
                f'Processed_{self._dates["train"][0]}_{self._dates["test"][1]}.pkl'
            )
        }

        # Load datasets.
        self._normalized_data = None
        self._denormalized_data = None
        self._dates_pd = None
        self._load_datasets()

    @property
    def companies(self):
        return self._companies

    @property
    def use_stocks(self):
        return self._use_stocks

    @property
    def config(self):
        return self._config

    def num_days(self, split='train'):
        return len(self._dates_pd[split])

    def _load_datasets(self):
        self._companies.sort()
        self._use_stocks.sort()
        print(f'{now()} | Loading datasets...')

        # Check if dataset doesn't exist. If that's the case, download the data.
        if not os.path.exists(self._paths['yahoo']):
            yahoo_data = self._download_dataset()
        else:
            if not self.config["dataset"]["frequency"] in self._FREQS:
                raise ValueError(f'Frequency {self.config["dataset"]["frequency"]} not implemented.')
            self._dates_pd = {
                key: pd.date_range(
                    start=self._dates[key][0],
                    end=self._dates[key][1],
                    freq=self.config["dataset"]["frequency"],
                    tz='America/New_York'
                ) for key in self._dates.keys()
            }
            with open(self._paths['yahoo'], 'rb') as file:
                yahoo_data = pickle.load(file)
            print(f'{now()} | Yahoo Data loaded!')

        self._split_data(yahoo_data=yahoo_data)
        del yahoo_data
        if not os.path.exists(self._paths['processed']):
            self._process_data()
        else:
            if self._config['dataset']['normalize']:
                with open(self._paths['processed'], 'rb') as file:
                    processed_data = pickle.load(file)
                self._normalized_data = processed_data['data']
                self._scalers = processed_data['scaler']
                del processed_data
            else:
                self._normalized_data = copy.deepcopy(self._denormalized_data)
        print(f'{now()} | Datasets loaded!')

    def _download_dataset(self):
        # Check if the frequency is ok.
        if not self.config["dataset"]["frequency"] in self._FREQS:
            raise ValueError(
                f'Frequency {self.config["dataset"]["frequency"]} '
                f'not implemented. Use one of the following: {self._FREQS}'
            )

        # Load dates.
        stocks = {
            key: pd.DataFrame() for key in self._dates.keys()
        }
        self._dates_pd = {
            key: pd.date_range(
                start=self._dates[key][0],
                end=self._dates[key][1],
                freq=self.config["dataset"]["frequency"],
                tz='America/New_York'
            ) for key in self._dates.keys()
        }

        # Download data from yahoo finance.
        pbar = tqdm.tqdm(self._companies)
        num_tickers = 0
        for company in pbar:
            company_ticker = yf.Ticker(company)
            for key in self._dates.keys():
                loaded_data = company_ticker.history(
                    start=datetime.datetime.strftime(
                        self._dates_pd[key][0], '%Y-%m-%d'
                    ),
                    end=datetime.datetime.strftime(
                        self._dates_pd[key][-1], '%Y-%m-%d'
                    ),
                    interval=self.config["dataset"]["frequency"].lower()
                )
                if len(loaded_data.index) == 0:
                    continue
                loaded_data.sort_index(inplace=True)
                loaded_data = loaded_data.reindex(self._dates_pd[key])
                loaded_data = loaded_data.interpolate(method='pchip')
                loaded_data = loaded_data.bfill(inplace=False)
                loaded_data = loaded_data.filter(self._use_stocks, axis=1)
                rename_mapping = {
                    stock: f'{company}_{stock}' for stock in self._use_stocks
                }
                loaded_data = loaded_data.rename(columns=rename_mapping)
                stocks[key] = pd.concat([stocks[key], loaded_data], axis=1)
                num_tickers += 1
                pbar.set_description(f'{now()} | Downloading data from Yahoo Finance - '
                                     f'[{company} - {key} data]')
        pbar.close()
        print(f'{now()} | Downloaded '
              f'{num_tickers}/{len(self._dates.keys()) * len(self._companies)} '
              f'from config!')
        del pbar, loaded_data, company_ticker, company, num_tickers

        # Save the data to avoid downloading it every time the script is running.
        print(f'{now()} | Saved the downloading data at '
              f'{self._config["dataset"]["path"]["yahoo"]}'
              f' as Yahoo_START-DATE_END-DATE.pkl')
        with open(self._paths['yahoo'], 'wb') as file:
            pickle.dump(stocks, file)
        print(f'{now()} | Data saved!')
        return stocks

    def _split_data(self, yahoo_data):
        self._denormalized_data = {
            split: {
                'data': yahoo_data[split].loc[self._dates_pd[split]].to_numpy(dtype=np.float32),
                'dates': np.array(self._dates_pd[split].asi8, dtype=np.float32)
            } for split in self._dates.keys()
        }

    def _process_data(self):
        # Initialize object.
        self._normalized_data = {
            split: copy.deepcopy(self._denormalized_data[split])
            for split in self._dates.keys()
        }

        # Create scaler objects.
        self._scalers = [
            MinMaxScaler()
            for _ in range(len(self._companies) * len(self._use_stocks))
        ]

        # Process the data.
        for i, scaler in enumerate(self._scalers):
            scaler.fit(
                np.expand_dims(self._normalized_data['train']['data'][:, i], axis=-1)
            )
            for split in self._dates.keys():
                self._normalized_data[split]['data'][..., i] = scaler.transform(
                    np.expand_dims(
                        self._normalized_data[split]['data'][..., i], axis=-1
                    )
                )[..., 0]

        # Save the processed data in a pickle file.
        with open(self._paths['processed'], 'wb') as file:
            pickle.dump(
                {
                    'data': self._normalized_data,
                    'scaler': self._scalers
                },
                file
            )

    def get_stock_state(self, time, split='train'):
        timestamp = np.array([[self._normalized_data[split]['dates'][time]]])
        stock_state = self._normalized_data[split]['data'][time][None, ...]
        return stock_state, timestamp

    def get_close_value(self, time, split='train'):
        close_values = dict()
        close_index = self._use_stocks.index('Close')
        for company in self._companies:
            company_idx = self._companies.index(company)
            close_idx_cmp = company_idx * len(self._use_stocks) + close_index
            close_values[company] = self._denormalized_data[split]['data'][time, close_idx_cmp]
        return close_values

    def get_dataloader(self, split='train', batch_size=32, shuffle=True):
        # Create a temporary dataset for the specific split
        class SplitDataset(Dataset):
            def __init__(self, data):
                self.data = data
            def __len__(self):
                return len(self.data)
            def __getitem__(self, idx):
                return torch.tensor(self.data[idx], dtype=torch.float32)
        
        data_split = self._normalized_data[split]['data']
        ds = SplitDataset(data_split)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
