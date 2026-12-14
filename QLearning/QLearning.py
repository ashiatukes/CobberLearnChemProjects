import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

output = Path(__file__).resolve().parent

# Create FrozenLake environment
env = gym.make(
    "FrozenLake-v1",
    map_name="4x4",
    is_slippery=False
)

# Initialize Q-table
q_table = np.zeros((
    env.observation_space.n,
    env.action_space.n
))

# Learning parameters
alpha = 0.1
gamma = 0.99
epsilon = 1.0
epsilon_decay = 0.9999
min_epsilon = 0.1
episodes = 20000

rng = np.random.default_rng(42)
rewards = []

# Train the agent
for episode in range(episodes):

    state, info = env.reset()
    total_reward = 0

    for step in range(100):

        if rng.random() < epsilon:
            action = rng.integers(
                env.action_space.n
            )
        else:
            best_actions = np.flatnonzero(
                q_table[state] == np.max(q_table[state])
            )
            action = rng.choice(best_actions)

        next_state, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        future = (
            0 if done
        else np.max(q_table[next_state])
        )

        q_table[state, action] += alpha * (
            reward + gamma * future
            - q_table[state, action]
        )

        state = next_state
        total_reward += reward

        if done:
            break

    rewards.append(total_reward)

    epsilon = max(
        min_epsilon,
        epsilon * epsilon_decay
    )

# Display final Q-table
print("\nFinal Q-Table:")
print(np.round(q_table, 3))

# Display directional policy
directions = ["LEFT", "DOWN", "RIGHT", "UP"]

policy = np.array([
    directions[np.argmax(row)]
    for row in q_table
]).reshape(4, 4)

# Label terminal states
for state in [5, 7, 11, 12]:
    policy.flat[state] = "HOLE"

policy.flat[15] = "GOAL"

print("\nLearned Policy:")
print(policy)

# Test the trained agent
successes = 0

for episode in range(100):

    state, info = env.reset()

    for step in range(100):

        action = np.argmax(q_table[state])

        state, reward, terminated, truncated, info = (
            env.step(action)
        )

        if terminated or truncated:
            if reward == 1:
                successes += 1
            break

success_rate = successes / 100 * 100

print("\nSuccessful test episodes:", successes)
print("Success rate:", success_rate, "%")

# Save Q-table
np.save(output / "FrozenLake_QTable.npy", q_table)

np.savetxt(
    output / "FrozenLake_QTable.csv",
    q_table,
    delimiter=",",
    header="LEFT,DOWN,RIGHT,UP",
    comments=""
)

# Generate Q-table heatmap
plt.figure(figsize=(8, 8))
plt.imshow(q_table, cmap="viridis")
plt.colorbar(label="Q-value")
plt.xticks(range(4), directions)
plt.yticks(range(16))
plt.xlabel("Action")
plt.ylabel("State")
plt.title("FrozenLake Final Q-Table")
plt.tight_layout()
plt.savefig(
    output / "FrozenLake_QTable.png",
    dpi=300
)
plt.close()

# Generate learning curve
window = 100

average_rewards = np.convolve(
    rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(10, 5))
plt.plot(
    range(window, episodes + 1),
    average_rewards
)
plt.xlabel("Training Episode")
plt.ylabel("Average Reward")
plt.title("FrozenLake Learning Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig(
    output / "FrozenLake_Learning_Curve.png",
    dpi=300
)
plt.close()

env.close()

print("\nFrozenLake project complete.")
print("Files saved in:", output)