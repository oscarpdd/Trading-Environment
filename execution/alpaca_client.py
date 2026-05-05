import alpaca_trade_api as tradeapi
import os
import time
from dotenv import load_dotenv
from utils.logger import now


class AlpacaClient:
    def __init__(self):
        # Cargar variables desde .env
        load_dotenv()
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        base_url = os.getenv("ALPACA_BASE_URL")
        
        if not api_key or not secret_key or not base_url:
            raise ValueError("ALPACA_API_KEY, ALPACA_SECRET_KEY y ALPACA_BASE_URL deben estar configurados en el archivo .env")

        self.api = tradeapi.REST(api_key, secret_key, base_url, api_version='v2')
        self._check_connection()

    def _check_connection(self):
        try:
            account = self.api.get_account()
            print(f"{now()} | Conexión Exitosa | Portfolio: {account.equity} | Buying Power: {account.buying_power}")
        except Exception as e:
            print(f"{now()} | ERROR de conexión con Alpaca: {e}")
            raise

    def get_current_weights(self, symbols):
        """Calcula los pesos actuales del portafolio para una lista de símbolos."""
        account = self.api.get_account()
        total_equity = float(account.equity)
        
        positions = self.api.list_positions()
        weights = {s: 0.0 for s in symbols}
        
        for pos in positions:
            if pos.symbol in weights:
                weights[pos.symbol] = float(pos.market_value) / total_equity
        
        return weights

    def execute_rebalance(self, target_weights):
        """
        Ajusta el portafolio real para coincidir con los pesos objetivo del agente.
        target_weights: dict { symbol: weight } (Ej: {'AAPL': 0.5, 'TSLA': 0.5})
        """
        print(f"{now()} | >>> Iniciando Rebalanceo de Portafolio en Alpaca <<<")
        
        account = self.api.get_account()
        total_equity = float(account.equity)
        
        # 1. Cancelar órdenes pendientes antes de rebalancear
        self.api.cancel_all_orders()
        
        # 2. Primero ejecutamos las VENTAS para liberar capital
        current_positions = {p.symbol: p for p in self.api.list_positions()}
        
        for symbol, target_w in target_weights.items():
            current_w = 0.0
            if symbol in current_positions:
                current_w = float(current_positions[symbol].market_value) / total_equity
            
            # Si el peso actual es mayor al objetivo, vendemos la diferencia
            if current_w > target_w:
                diff_value = (current_w - target_w) * total_equity
                price = float(self.api.get_latest_trade(symbol).price)
                qty = int(diff_value / price)
                if qty > 0:
                    print(f"  Vender {qty} de {symbol} (Reducción de peso: {current_w:.2f} -> {target_w:.2f})")
                    self.api.submit_order(symbol, qty, 'sell', 'market', 'day')

        # Esperar un momento para que las ventas se procesen (opcional pero recomendado)
        time.sleep(1)

        # 3. Luego ejecutamos las COMPRAS con el capital liberado
        for symbol, target_w in target_weights.items():
            current_w = 0.0
            if symbol in current_positions:
                current_w = float(current_positions[symbol].market_value) / total_equity
            
            if target_w > current_w:
                diff_value = (target_w - current_w) * total_equity
                price = float(self.api.get_latest_trade(symbol).price)
                qty = int(diff_value / price)
                if qty > 0:
                    print(f"  Comprar {qty} de {symbol} (Aumento de peso: {current_w:.2f} -> {target_w:.2f})")
                    self.api.submit_order(symbol, qty, 'buy', 'market', 'day')

        print(f"{now()} | >>> Rebalanceo Completado <<<")
