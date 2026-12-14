# Chapter 15: Learning Through Reinforcement

## Objective
The purpose of this chapter was to understand how reinforcement learning uses rewards, penalties, and previous experiences to improve decision-making.

## Part A: Staying Out of the Tar Pit

Two manual episodes were completed to determine a path from S12 to S3 while avoiding the tar pit.

- Episode 1 reward: 93
- Episode 2 reward: 95

The second episode produced a higher reward because fewer steps were needed to reach the desired product.

## Part B: Finding a Policy

The agent was trained using Q-learning to determine an efficient path to the desired product.

The learned path after both 100 and 325 episodes was:

S12 → S13 → S14 → S15 → S11 → S7 → S3

Both training periods produced the same path, suggesting that 100 episodes were sufficient to identify an efficient policy in this particular run.

## Part C: The Importance of a Blank Slate

The Q-table was reset before completing two separate training runs of 30 episodes.

- Run 1 reward: 91
- Run 2 reward: -104

After the Q-table was cleared, the agent returned to exploration without previous knowledge. Although the same learning process was used, the rewards and Q-tables were different due to randomness during exploration. This demonstrates how individual training results may vary.

## FrozenLake Project

A Python program was created using Gymnasium, NumPy, and Matplotlib to implement Q-learning in the FrozenLake environment.

The Q-table consisted of 16 states and four possible actions. The agent was trained for 20,000 episodes and tested for 100 episodes using its learned policy without exploration.

The FrozenLake environment was configured with non-slippery ice, allowing the agent's movements to be predictable.
### Results

- Successful test episodes: 100 out of 100
- Success rate: 100%

### Learning Curve

![Learning Curve](FrozenLake_Learning_Curve.png)

The average reward increased throughout training, demonstrating that the agent improved its ability to reach the goal through experience.

### Final Q-Table

![Final Q-Table](FrozenLake_QTable.png)

Higher Q-values represent actions associated with better expected outcomes. The Q-table demonstrates how the agent developed a policy for reaching the goal while avoiding holes.

## Conclusion

Reinforcement learning allows an agent to improve its decision-making through trial and error rather than being directly provided with the correct answers. In chemistry, this approach can be used to optimize experimental conditions, improve product yield, and reduce unsuccessful reactions.