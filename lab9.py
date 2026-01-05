import time
import numpy as np
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.env_checker import check_env
import torch
from sb3_contrib import MaskablePPO
import datetime

# Імпорти з твого проекту (мають бути в папці з цим скриптом)
from Common.InputGenerator import create_input_dataset
from ReinforcementLearningEnvironmentOptimized import FlexibleJobShopEnv, mask_fn

if __name__ == '__main__':

    # ==========================================
    # НАЛАШТУВАННЯ ДЛЯ ВАРІАНТУ 1
    # ==========================================

    # 1. Загальні параметри (однакові для обох запусків)
    TOTAL_TIMESTEPS = 150_000
    NET_ARCH = [256, 1024]
    BATCH_SIZE = 128

    # 2. Параметр, який ми змінюємо (learning_rate)
    # ЗАПУСК 1: розкоментуй цей рядок
    LEARNING_RATE = 1e-3

    # LEARNING_RATE = 1e-4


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

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Training on device: {device}")

    run_id = datetime.datetime.now().strftime("%H%M%S")

    # Формуємо назву папки логів, щоб розрізняти запуски за learning rate
    log_name = f"lr_{LEARNING_RATE}_bs_{BATCH_SIZE}"

    policy_kwargs = dict(
        net_arch=NET_ARCH,
        activation_fn=torch.nn.ReLU,
    )

    model = MaskablePPO(
        policy="MultiInputPolicy",
        env=env,
        tensorboard_log=f"./tensorboard_logs/{len(problemDefinition.orders)}/masked/{run_id}_{log_name}",
        policy_kwargs=policy_kwargs,
        normalize_advantage=True,
        verbose=1,
        learning_rate=LEARNING_RATE,  # Параметр варіанту
        batch_size=BATCH_SIZE,  # Параметр варіанту
        n_steps=2048,
        n_epochs=10
    )

    print(f"Policy Architecture: {model.policy}")

    # Train the model
    print("Початок навчання...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    print("Навчання завершено.")

    # Save the trained model with a unique name
    model_filename = f"model_variant1_lr_{LEARNING_RATE}.zip"
    model.save(model_filename)
    print(f"Модель збережено як {model_filename}")

    # Evaluate the trained model
    print("Початок перевірки (Evaluation)...")
    obs, _ = env.reset()
    mask = env.action_masks()
    done = False
    total_reward = 0

    start_time = time.time()
    while not done:
        # Let the model predict an action.
        action, _states = model.predict(obs, deterministic=True, action_masks=mask)
        obs, reward, done, truncated, info = env.step(int(np.asarray(action).item()))
        mask = env.action_masks()
        total_reward += reward

    end_time = time.time()

    print("Episode finished. Total reward:", total_reward)
    print(f"\nTotal simulation time: {end_time - start_time:.2f} seconds")

    # Optionally, visualize the schedule.
    # env.env.render(mode='visual')