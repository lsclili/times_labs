import time
import numpy as np
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_checker import check_env
import torch
from sb3_contrib import MaskablePPO
from Common.InputGenerator import create_input_dataset
from ReinforcementLearningEnvironmentOptimized import FlexibleJobShopEnv, mask_fn

# For demonstration, we assume FlexibleJobShopEnv is already defined in the same file.
if __name__ == '__main__':

    # ==========================================
    # НАЛАШТУВАННЯ ДЛЯ ВАРІАНТУ 1
    # ==========================================

    total_timesteps = 150_000
    net_arch = [256, 1024]
    batch_size = 128

    # LEARNING_RATE = 1e-3
    LEARNING_RATE = 1e-4


    print(f"Запуск навчання з параметрами:")
    print(f"Timesteps: {TOTAL_TIMESTEPS}")
    print(f"Net Arch: {NET_ARCH}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")

    # Initialize the FJSP environment.
    # Train on 30 orders
    problemDefinition = create_input_dataset(30)
    env = FlexibleJobShopEnv(problemDefinition)
    env = ActionMasker(env, mask_fn)

    # Optional: Check if the environment follows Gymnasium's interface.
    check_env(env, warn=True)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Training on device: {device}")

    import datetime

    run_id = datetime.datetime.now().strftime("%H%M%S")

    steps = 100_000

    policy_kwargs = dict(
        net_arch=[512, 256, 256],
        activation_fn=torch.nn.ReLU,
    )

    model = MaskablePPO(
        policy="MultiInputPolicy",
        env=env,
        tensorboard_log=f"./tensorboard_logs/{len(problemDefinition.orders)}/masked/{run_id}/{steps}",
        policy_kwargs=policy_kwargs,
        normalize_advantage=True,
        verbose=1,
        learning_rate=LEARNING_RATE,  # Параметр варіанту
        batch_size=BATCH_SIZE,  # Параметр варіанту
        n_steps=2048,
        n_epochs=10
    )

    print(model.policy)
    # Train the model for a set number of timesteps.
    model.learn( total_timesteps=steps )

    # Save the trained model.
    model.save("flexible_job_shop_ppo_model_multi_input_masked_actions")

    # Evaluate the trained model.
    obs, _ = env.reset()
    mask = env.action_masks()
    done = False
    total_reward = 0

    start_time = time.time()
    while not done:
        # Let the model predict an action.
        action, _states = model.predict(obs, deterministic=True,action_masks=mask)
        obs, reward, done, truncated, info = env.step(int(np.asarray(action).item()))
        mask = env.action_masks()
        total_reward += reward

    end_time = time.time()

    print("Episode finished. Total reward:", total_reward)
    print(f"\nTotal simulation time: {end_time - start_time:.2f} seconds")

    # Optionally, visualize the schedule.
    env.env.render(mode='visual')
