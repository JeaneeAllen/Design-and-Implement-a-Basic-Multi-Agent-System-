import csv
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

BASE = np.array([-2, -1, -2, 0, 1, 2, 2, 1, 0, 1, 2, 1])
HOURS, CAPACITY, BLOCK = len(BASE), 3, 3
MODES = ("Cooperation", "Competition")
GAMMA = 0.95
METRICS = ("grid_reward", "unmet", "spilled", "battery_use")


# 1. Environment and rewards
class SmartGrid(gym.Env):
    def __init__(self):
        self.action_space = spaces.MultiDiscrete([3, 3])
        self.observation_space = spaces.MultiDiscrete([HOURS + 1, 7, 4, 4])

    def observe(self):
        gap = self.profile[min(self.hour, HOURS - 1)]
        return np.array([self.hour, gap + 3, *self.charge])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.hour = 0
        self.profile = BASE + self.np_random.integers(-1, 2, size=HOURS)
        self.charge = np.ones(2, dtype=int)
        return self.observe(), {}

    def step(self, actions):
        gap = int(self.profile[self.hour])
        need, surplus = max(gap, 0), max(-gap, 0)
        charged = np.zeros(2, dtype=int)
        supplied = np.zeros(2, dtype=int)

        # Alternate priority when both batteries request the last unit of solar.
        first = self.hour % 2
        for i in (first, 1 - first):
            if actions[i] == 1 and surplus > 0 and self.charge[i] < CAPACITY:
                self.charge[i] += 1
                surplus -= 1
                charged[i] = 1
            elif actions[i] == 2 and self.charge[i] > 0:
                self.charge[i] -= 1
                supplied[i] = 1

        output = int(supplied.sum())
        served = min(need, output)
        unmet = need - served
        used = int(charged.sum()) + output

        reward = -4 * unmet - 0.7 * surplus - 0.15 * used - (output - served)
        private = 2 * supplied * served / max(output, 1) - 0.25 * (charged + supplied)
        info = dict(
            unmet=unmet, spilled=surplus, battery_use=used,
            grid_reward=reward, private=private, gap=gap,
        )
        self.hour += 1
        return self.observe(), reward, self.hour == HOURS, False, info


# 2. Q-learning helpers
def new_table(actions):
    return defaultdict(lambda: np.zeros(actions))


def choose(table, state, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(table[state])))
    return int(np.argmax(table[state]))


def update(table, state, action, target):
    table[state][action] += 0.15 * (target - table[state][action])


def local(state, i):
    return (state[0], state[1], state[2 + i])


# 3. High-level strategy choice and hourly battery actions
def episode(env, batteries, manager, rng, seed, fixed=None,
            train_batteries=False, train_manager=False, epsilon=0, demo=False):
    state, _ = env.reset(seed=seed)
    totals = dict.fromkeys(METRICS, 0.0)
    done = False

    while not done:
        start = tuple(state)
        mode = fixed if fixed is not None else choose(manager, start, epsilon, rng)
        block_return = 0.0

        for offset in range(BLOCK):
            tables = batteries[mode]
            keys = [local(state, i) for i in range(2)]
            explore = epsilon if train_batteries else 0
            actions = [choose(tables[i], keys[i], explore, rng) for i in range(2)]
            next_state, reward, terminated, truncated, info = env.step(actions)
            done = terminated or truncated

            if train_batteries:
                for i, table in enumerate(tables):
                    signal = reward if mode == 0 else info["private"][i]
                    future = 0 if done else max(table[local(next_state, i)])
                    update(table, keys[i], actions[i], signal + GAMMA * future)

            for name in METRICS:
                totals[name] += info[name]
            block_return += GAMMA ** offset * reward

            if demo:
                names = ["hold", "charge", "discharge"]
                print(
                    f"Hour {state[0] + 1:2} | {MODES[mode]:11} | gap {info['gap']:+} "
                    f"| requests {[names[a] for a in actions]} | unmet {info['unmet']}"
                )

            state = next_state
            if done:
                break

        if train_manager:
            future = 0 if done else max(manager[tuple(state)])
            update(manager, start, mode, block_return + GAMMA ** (offset + 1) * future)

    return totals


# 4. Training, evaluation, and CSV export
def save_csv(filename, rows):
    with Path(filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    env = SmartGrid()
    rng = np.random.default_rng(42)
    batteries = [[new_table(3), new_table(3)] for _ in MODES]
    manager = new_table(2)
    log, results = [], []

    for mode, name in enumerate(MODES):
        for run in range(1500):
            scores = episode(
                env, batteries, manager, rng, run, fixed=mode,
                train_batteries=True, epsilon=max(0.05, 0.8 * 0.997 ** run),
            )
            log.append(dict(policy=name, episode=run + 1, **scores))

    for run in range(1000):
        scores = episode(
            env, batteries, manager, rng, 2000 + run,
            train_manager=True, epsilon=max(0.05, 0.8 * 0.996 ** run),
        )
        log.append(dict(policy="Adaptive HRL", episode=run + 1, **scores))

    for mode, name in enumerate((*MODES, "Adaptive HRL")):
        fixed = mode if mode < len(MODES) else None
        for seed in range(10000, 10200):
            scores = episode(env, batteries, manager, rng, seed, fixed=fixed)
            results.append(dict(policy=name, seed=seed, **scores))

    save_csv("training_log.csv", log)
    save_csv("evaluation.csv", results)
    print("Saved 4,000 training episodes and 600 evaluation runs.")
    print("\nAdaptive HRL demo (one held-out simulated day)")
    episode(env, batteries, manager, rng, seed=10000, demo=True)


if __name__ == "__main__":
    main()
