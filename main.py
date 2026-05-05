import argparse
from training.autoencoder_trainer import AutoEncoderTrainer
from training.rl_trainer import RLTrainer

def main():
    parser = argparse.ArgumentParser(description="TradeStockAgent Training Orchestrator")
    parser.add_argument("--mode", type=str, default="rl", choices=["rl", "encoding"], help="Training mode")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    
    args = parser.parse_args()
    
    if args.mode == "encoding":
        config = args.config if args.config else "config/encoding_config.json"
        trainer = AutoEncoderTrainer(config_path=config)
        trainer.train()
    elif args.mode == "rl":
        config = args.config if args.config else "config/reinforcement_config.json"
        trainer = RLTrainer(config_path=config)
        trainer.train()

if __name__ == "__main__":
    main()
