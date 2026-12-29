import numpy as np

class CliffBinaryFeedback:
    """
    Binary evaluative feedback for CliffWalking based on human judgment.
    Human observer gives +1 (good behavior) or -1 (bad behavior) when they notice
    something worth commenting on.
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        """
        Parameters:
        -----------
        feedback_sparsity : float (0.0-1.0)
            Probability of giving feedback when applicable. 
            1.0 = always give feedback when something noteworthy happens
        include_step_cost : bool
            If True, adds -0.1 per step 
        """
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
        
        # CliffWalking-v1 is 4x12 grid
        self.GOAL_STATE = 47
        self.START_STATE = 36
        self.CLIFF_STATES = list(range(37, 47))  # bottom row except start/goal
        self.GRID_WIDTH = 12

        # Action meanings: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        
    def _fell(self, next_obs, reward):
        """True if this step fell off the cliff.

        Gymnasium sends the agent straight back to the start after a fall
        (next_obs = 36, reward = -100), so next_obs is never a cliff state:
        the fall shows up only in the reward.
        """
        return reward == -100 or next_obs in self.CLIFF_STATES

    def _get_row_col(self, state):
        """Convert state number to (row, col)"""
        return state // self.GRID_WIDTH, state % self.GRID_WIDTH
        
    def compute(self, obs, action, next_obs, reward, info=None, history=None):
        """
        Returns feedback signal: +1 (good), -1 (bad), or 0 (no comment)
        """
        feedback = 0
        
        # Only give feedback with probability = sparsity
        if np.random.random() > self.sparsity:
            if self.include_step_cost:
                return -0.01
            return 0
        
        obs_row, obs_col = self._get_row_col(obs)
        next_row, next_col = self._get_row_col(next_obs)
        
        # ============================================
        # NEGATIVE FEEDBACK
        # ============================================
        
        # Fell into cliff
        if self._fell(next_obs, reward):
            feedback = -1
        
        # Moving UP in goal column (going away from goal)
        elif obs_col == 11 and next_col == 11 and next_row < obs_row and obs_row > 0:
            feedback = -1  # "No! Go DOWN to the goal, not up!"
        
        # Moving downward toward cliff (not in goal column)
        elif (obs_row < 3) and (next_row > obs_row) and (obs_col != 11):
            feedback = -1  # "Don't go down toward the cliff!"
        
        # ============================================
        # POSITIVE FEEDBACK
        # ============================================
        
        # Reached the goal!
        elif next_obs == self.GOAL_STATE:
            feedback = +1
        
        # Moving down in goal column (toward goal)
        elif obs_col == 11 and next_col == 11 and next_row > obs_row:
            feedback = +1 
        
        # Moving right on safe top route (before goal column)
        elif (obs_row == 0) and (next_row == 0) and (next_col > obs_col) and (obs_col < 11):
            feedback = +1  

        # Moving upward (toward safety), but NOT in goal column
        elif (next_row < obs_row) and (obs_col != 11):
            feedback = +1  

        # ============================================
        # DEFAULT: No feedback
        # ============================================
        
        if self.include_step_cost:
            feedback += -0.1
        
        return feedback
    

class CliffSparseBinaryFeedback:
    """
    Very sparse binary feedback for CliffWalking.
    Only gives strong feedback on terminal states (falling off cliff or reaching goal).
    """
    GOAL_STATE = 47
    CLIFF_REWARD = -100

    def compute(self, obs, action, next_obs, reward, info=None, history=None):
        # --- Strong terminal signals ---
        if reward == self.CLIFF_REWARD:
            return -1    # fell off cliff -> strong negative
        if next_obs == self.GOAL_STATE:
            return +1    # reached goal -> strong positive

        # --- Step penalty (shaping) ---
        return -0.1     # small time pressure 
        # return 0 

