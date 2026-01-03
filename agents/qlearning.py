"""
Tabular Q-Learning Agent
Standard RL baseline for comparison
"""

import numpy as np
from collections import defaultdict


class QLearningAgent:
    """
    Standard Q-Learning with ε-greedy exploration
    
    Parameters:
    -----------
    env : gym.Env
        Gymnasium environment
    lr : float, default=0.1
        Learning rate
    gamma : float, default=0.99
        Discount factor
    epsilon : float, default=0.1
        Exploration rate
    """
    
    def __init__(self, env, lr=0.1, gamma=0.99, epsilon=0.1):
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Q(s,a): State-action value function
        self.Q = defaultdict(lambda: np.zeros(env.action_space.n))
    
    def act(self, state):
        """ε-greedy action selection"""
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return int(np.argmax(self.Q[state]))
    
    def update(self, state, action, reward, next_state, terminated):
        """
        Q-learning update
        
        Q(s,a) ← Q(s,a) + α * (r + γ * max Q(s',a') - Q(s,a))
        """
        if terminated:
            td_target = reward
        else:
            td_target = reward + self.gamma * np.max(self.Q[next_state])
        
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.lr * td_error
    
    def get_statistics(self):
        """Get training statistics"""
        return {
            'visited_states': len(self.Q),
            'epsilon': self.epsilon
        }