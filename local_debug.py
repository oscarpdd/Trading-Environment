from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from environment import TradingEnv
from utilities import now
from stable_baselines3 import PPO
from datasets import EnvDataset
import torch
import random
import datetime
import json
import os


def get_batch_size(initial_bs, num_envs, num_steps):
    bs = initial_bs
    bs_offset = (num_steps * num_envs) % bs
    while bs_offset > 0:
        if bs_offset > 0.5:
            bs += 1
        elif bs_offset < 0.5:
            bs -= 1
        else:
            bs += random.choices(population=(-1, 1), k=1)
        bs_offset = (num_steps * num_envs) % bs
    print(f'{now()} | Using Batch Size of {bs}')
    return bs


if __name__ == '__main__':
    n_envs = 8
    cpth = r'C:\Users\Oscar\Desktop\PyCharmProjects\TradeAgent\financial_state_encoder\reinforcement_config.json'

    with open(cpth, 'r') as file:
        cfg = json.load(file)

    ds = EnvDataset(config_path=cpth)
    n_steps = ds.__len__()['train']
    batch_size = get_batch_size(
        initial_bs=ds.config['training']['batch_size'],
        num_envs=n_envs,
        num_steps=n_steps
    )

    # Check for Custom Environment support in stable baselines 3.
    env = TradingEnv(dataset=ds, config=ds.config)
    check_env(env)

    print(f'{now()} | Loading environments.')
    # Create Vectorized environments.
    env = SubprocVecEnv(env_fns=[
        lambda: TradingEnv(
            dataset=ds,
            config=ds.config
        )
    ] * n_envs, start_method='spawn')
    val_env = SubprocVecEnv(env_fns=[
        lambda: Monitor(TradingEnv(
            dataset=ds,
            config=ds.config
        ))
    ] * n_envs, start_method='spawn')
    print(f'{now()} | Environments loaded!')

    # Reset the environments and set them the splits.
    env.env_method('reset', seed=0, options=dict(split='train'))
    val_env.env_method('reset', seed=0, options=dict(split='validation'))

    run_path = os.path.join(
        os.getcwd(),
        'runs',
        f'{ds.config["training"]["experience_name"]}-'
        f'{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    )
    os.mkdir(run_path)
    with open(os.path.join(run_path, 'reinforcement_config.json'), 'w') as file:
        json.dump(ds.config, file, indent=2)

    eval_callback = EvalCallback(
        val_env,
        best_model_save_path=os.path.join(run_path, 'logs'),
        log_path=os.path.join(run_path, 'logs'),
        n_eval_episodes=ds.config['training']['num_val_episodes'],
        eval_freq=n_steps,
        deterministic=False,
        render=False
    )

    print(f'{now()} | Creating and loading model.')
    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        policy_kwargs=dict(
            net_arch=dict(pi=ds.config['models']['pi'],
                          vf=ds.config['models']['vf']),
            activation_fn=torch.nn.LeakyReLU),
        gamma=ds.config['environment']['discount_rate'],
        learning_rate=ds.config['training']['learning_rate'],
        n_epochs=ds.config['training']['epochs'],
        seed=ds.config['training']['seed'],
        ent_coef=ds.config['models']['entropy_coefficient'],
        vf_coef=ds.config['models']['value_coefficient'],
        tensorboard_log=run_path,
        batch_size=batch_size,
        n_steps=n_steps,
        device='cuda:0',
    )
    print(f'{now()} | Start learning.')
    model.learn(
        total_timesteps=ds.config['training']['total_timesteps'],
        callback=[eval_callback, ],
    )
    print(f'{now()} | Saving model.')
    model.save(path=os.path.join(run_path, 'ppo_trading_model'))
    print(f'{now()} | Script done.')
