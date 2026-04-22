"""
Run a random episode of the CartPole environment.

This is a simple test to ensure that the environment is working correctly.
"""
import gymnasium as gym

env = gym.make("CartPole-v1")
obs, info = env.reset()

print("Observation shape:", obs.shape)   # (4,)
print("Action space:", env.action_space)  # Discrete(2)

# Run one random episode
done = False
total_steps = 0
while not done:
    action = env.action_space.sample()   # random action
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_steps += 1

print("Episode lasted", total_steps, "steps")
env.close()
