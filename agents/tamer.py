"""
Pure TAMER Agent with Tabular Representation
Based on Knox & Stone (2009), adapted for Gymnasium
"""

import numpy as np
from collections import defaultdict


class TAMERAgent:
    """
    Pure TAMER agent with tabular H-function
    
    Learns from human evaluative feedback without environment rewards.
    Uses greedy action selection with random tie-breaking (unless epsilon > 0).
    
    Parameters:
    -----------
    env : gym.Env
        Gymnasium environment
    lr : float, default=0.5
        Learning rate for H-function updates
    epsilon : float, default=0.0
        Probability of random action (human noise)
    
    Attributes:
    -----------
    H : np.ndarray, shape (n_states, n_actions)
        Learned human reward function
    """
    
    def __init__(self, env, lr=0.5, epsilon=0.0):
        self.env = env
        self.n_states = env.observation_space.n
        self.n_actions = env.action_space.n
        self.lr = lr
        self.epsilon = epsilon
        
        # H(s,a): Predicted human feedback
        self.H = np.zeros((self.n_states, self.n_actions))
        
        # Statistics
        self.feedback_count = 0
        self.positive_count = 0
        self.negative_count = 0
        
        # Coverage tracking
        self.state_visits = np.zeros(self.n_states, dtype=int)
        self.state_action_visits = np.zeros((self.n_states, self.n_actions), dtype=int)
    
    def act(self, state):
        """
        Select action using greedy policy with tie-breaking
        
        Returns:
        --------
        action : int
            Selected action
        """
        # Exploration / noise 
        if self.epsilon > 0 and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        # Greedy selection with random tie-breaking
        h_values = self.H[state]
        max_value = np.max(h_values)
        best_actions = np.flatnonzero(h_values == max_value)
        return int(np.random.choice(best_actions))
    
    def update(self, state, action, feedback):
        """
        Update H-function from human feedback
        
        H(s,a) ← H(s,a) + α * (h - H(s,a))
        
        Parameters:
        -----------
        state : int
            Current state
        action : int
            Action taken
        feedback : float
            Human evaluative feedback
        """
        # Track feedback statistics
        if feedback != 0:
            self.feedback_count += 1
            if feedback > 0:
                self.positive_count += 1
            else:
                self.negative_count += 1
        
        # TAMER update
        prediction_error = feedback - self.H[state, action]
        self.H[state, action] += self.lr * prediction_error
        
        # Track coverage
        self.state_visits[state] += 1
        self.state_action_visits[state, action] += 1
    
    def get_statistics(self):
        """
        Get training statistics
        
        Returns:
        --------
        stats : dict
            Dictionary of statistics including feedback counts and coverage
        """
        visited_states = np.sum(self.state_visits > 0)
        visited_sa_pairs = np.sum(self.state_action_visits > 0)
        
        return {
            'feedback_count': self.feedback_count,
            'positive_count': self.positive_count,
            'negative_count': self.negative_count,
            'visited_states': visited_states,
            'visited_sa_pairs': visited_sa_pairs,
            'coverage_pct': 100 * visited_states / self.n_states,
        }