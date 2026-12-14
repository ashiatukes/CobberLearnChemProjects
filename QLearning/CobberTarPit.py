import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

output = Path(__file__).resolve().parent

# Environment settings
START = 12
GOAL = 3
TAR_PIT = 10

GOAL_REWARD = 100
TAR_PENALTY = -100
MOVE_PENALTY = -1

gamma = 0.9
alpha = 0.5

actions = ["UP", "DOWN", "LEFT", "RIGHT"]
q_table = np.zeros((16, 4))


def move(state, action):
    row, col = divmod(state, 4)

    if action == 0:
        row = max(0, row - 1)
    elif action == 1:
        row = min(3, row + 1)
    elif action == 2:
        col = max(0, col - 1)
    elif action == 3:
        col = min(3, col + 1)

    new_state = row * 4 + col

    if new_state == GOAL:
        return new_state, GOAL_REWARD, True

    if new_state == TAR_PIT:
        return new_state, TAR_PENALTY, True

    return new_state, MOVE_PENALTY, False


def update_q(state, action, reward, new_state, done):
    future = 0 if done else np.max(q_table[new_state])

    q_table[state, action] += alpha * (
        reward + gamma * future - q_table[state, action]
    )


def save_q_table(filename, title):
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.axis("off")

    table = ax.table(
        cellText=np.round(q_table, 2),
        rowLabels=[f"S{i}" for i in range(16)],
        colLabels=actions,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output / filename, dpi=300)
    plt.close(fig)


def manual_episode():
    state = START
    total_reward = 0
    path = [state]

    while True:
        print(f"\nCurrent state: S{state}")
        choice = input("Enter UP, DOWN, LEFT, RIGHT: ")
        choice = choice.strip().upper()

        if choice not in actions:
            print("Invalid action. Try again.")
            continue

        action = actions.index(choice)
        new_state, reward, done = move(state, action)

        update_q(state, action, reward, new_state, done)

        total_reward += reward
        state = new_state
        path.append(state)

        print("Reward:", reward)
        print("Total reward:", total_reward)

        if done:
            break

    print("Path:", path)
    print("Final reward:", total_reward)

    if state == GOAL:
        print("Desired product reached!")
    else:
        print("Tar pit reached!")

    return total_reward


def train(episodes):
    rewards = []

    for episode in range(episodes):
        state = START
        total_reward = 0

        for step in range(200):

            if np.random.random() < 0.2:
                action = np.random.randint(4)
            else:
                best = np.flatnonzero(
                    q_table[state] == np.max(q_table[state])
                )
                action = np.random.choice(best)

            new_state, reward, done = move(state, action)

            update_q(state, action, reward, new_state, done)

            total_reward += reward
            state = new_state

            if done:
                break

        rewards.append(total_reward)

    return rewards


def best_path():
    state = START
    path = [state]

    for step in range(30):
        action = np.argmax(q_table[state])
        state, reward, done = move(state, action)
        path.append(state)

        if done:
            break

    return path


# PART A
print("\nPART A: Staying Out of the Tar Pit")

manual_rewards = []

while len(manual_rewards) < 2:
    print("\nManual Episode", len(manual_rewards) + 1)
    manual_rewards.append(manual_episode())

print("\nManual episode rewards:", manual_rewards)

save_q_table(
    "Part_A_QTable.png",
    "Part A: Manual Exploration"
)

# PART B
print("\nPART B: Finding a Policy")

q_table.fill(0)
rewards_100 = train(100)

print("Reward after 100 episodes:", rewards_100[-1])
print("Q-table after 100 episodes:")
print(np.round(q_table, 2))

path_100 = best_path()
print("Learned path:", path_100)

save_q_table(
    "Part_B_100_Episodes.png",
    "Q-Table After 100 Episodes"
)

# Continue training to 325 episodes
train(225)

path_325 = best_path()

print("\nLearned path after 325 episodes:", path_325)
print("Are the paths identical?", path_100 == path_325)

save_q_table(
    "Part_B_325_Episodes.png",
    "Q-Table After 325 Episodes"
)

plt.figure(figsize=(10, 5))
plt.plot(range(1, 101), rewards_100)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Reinforcement Learning Progress")
plt.grid(True)
plt.tight_layout()
plt.savefig(output / "TarPit_Learning_Curve.png", dpi=300)
plt.close()

# PART C
print("\nPART C: Importance of a Blank Slate")

q_table.fill(0)
run1 = train(30)
table1 = q_table.copy()

save_q_table(
    "Part_C_Run1.png",
    "First Run: 30 Episodes"
)

q_table.fill(0)
run2 = train(30)
table2 = q_table.copy()

save_q_table(
    "Part_C_Run2.png",
    "Second Run: 30 Episodes"
)

print("Run 1 final reward:", run1[-1])
print("Run 2 final reward:", run2[-1])

print("Are the rewards identical?", run1[-1] == run2[-1])
print("Are the Q-tables identical?", np.array_equal(table1, table2))

print("\nLaboratory simulation complete.")
print("Images saved in:", output)
