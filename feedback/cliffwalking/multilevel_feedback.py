import numpy as np

class CliffMultilevelFeedback:
    """
    Multi-level feedback (5 levels: -2, -1, 0, +1, +2) for CliffWalking.
    
    Levels represent intensity of human reaction.
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        """
        Parameters:
        -----------
        feedback_sparsity : float (0.0-1.0)
            Probability of giving feedback when applicable
        include_step_cost : bool
            If True, adds -0.1 per step 
        """
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
        
        # CliffWalking layout (4x12 grid)
        self.GOAL_STATE = 47
        self.START_STATE = 36
        self.CLIFF_STATES = set(range(37, 47)) # bottom row except start/goal
        self.GRID_WIDTH = 12
        self.SAFE_ROW = 0  # Top row

        # Action meanings: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        
    def _fell(self, next_obs, reward):
        """True if this step fell off the cliff.

        Gymnasium sends the agent straight back to the start after a fall
        (next_obs = 36, reward = -100), so next_obs is never a cliff state:
        the fall shows up only in the reward.
        """
        return reward == -100 or next_obs in self.CLIFF_STATES

    def _get_row_col(self, state):
        """Convert state to (row, col)"""
        return state // self.GRID_WIDTH, state % self.GRID_WIDTH
    
    def compute(self, obs, action, next_obs, reward, info=None, history=None):
        """
        Returns feedback in range [-1, +1] representing human reaction intensity
        
        Scale:
            -2.0 = "Very bad"
            -1.0 = "Not good"
            0.0 = "No comment"
            +1.0 = "Good"
            +2.0 = "Great"
        """
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0
        
        feedback = 0
        obs_row, obs_col = self._get_row_col(obs)
        next_row, next_col = self._get_row_col(next_obs)
        
        # ============================================
        # LEVEL -2.0: Very bad
        # ============================================
        
        if self._fell(next_obs, reward):
            feedback = -2.0
        
        elif (obs_row <= 2) and (next_row > obs_row) and (obs_col != 11):
            feedback = -2.0
        
        # ============================================
        # LEVEL -1.0: Not good
        # ============================================
        
        elif obs_row == 3 and next_col < obs_col:
            feedback = -1.0
        
        elif obs == next_obs:
            feedback = -1.0
        
        # ============================================
        # LEVEL +2.0: Great 
        # ============================================
        
        elif next_obs == self.GOAL_STATE:
            feedback = +2.0
        
        elif obs_col == 11 and next_col == 11 and next_row > obs_row:
            feedback = +2.0
        
        elif (obs_row == 0) and (next_row == 0) and (next_col > obs_col) and (obs_col < 11):
            feedback = +2.0
        
        # ============================================
        # LEVEL +1.0: Good
        # ============================================
        
        elif (next_row < obs_row) and not (obs_row == 0 and obs_col == 11):
            feedback = +1.0
        
        elif obs_row <= 2 and next_row == obs_row and next_col > obs_col:
            feedback = +1.0
        
        elif next_row == self.SAFE_ROW and obs_row > self.SAFE_ROW:
            feedback = +1.0
        
        # ============================================
        # DEFAULT: 0
        # ============================================
        
        if self.include_step_cost:
            feedback += -0.1

        return feedback


class CliffSparseMultilevelFeedback:
    """
    Multi-level feedback: -2, -1, 0, +1, +2
    
    Only comments on critical events with graded intensity:
    - Reaching goal → +2 
    - Near misses / close calls → +1 or -1
    - Falling into cliff → -2 
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        """
        Parameters:
        -----------
        feedback_sparsity : float (0.0-1.0)
            Probability of giving feedback when applicable
        include_step_cost : bool
            If True, adds -0.1 per step
        """
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
        
        # CliffWalking layout
        self.GOAL_STATE = 47
        self.START_STATE = 36
        self.CLIFF_STATES = set(range(37, 47))
        self.GRID_WIDTH = 12
    
    def _fell(self, next_obs, reward):
        """True if this step fell off the cliff.

        Gymnasium sends the agent straight back to the start after a fall
        (next_obs = 36, reward = -100), so next_obs is never a cliff state:
        the fall shows up only in the reward.
        """
        return reward == -100 or next_obs in self.CLIFF_STATES

    def _get_row_col(self, state):
        """Convert state to (row, col)"""
        return state // self.GRID_WIDTH, state % self.GRID_WIDTH
    
    def compute(self, obs, action, next_obs, reward=None, info=None, history=None):
        """
        Returns feedback in range [-2.0, +2.0]
        """
        # Sparsity check
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0.0
        
        obs_row, obs_col = self._get_row_col(obs)
        next_row, next_col = self._get_row_col(next_obs)
        
        # ============================================
        # LEVEL +2.0: Great
        # ============================================
        
        # Reached goal
        if next_obs == self.GOAL_STATE:
            return 2.0
        
        # ============================================
        # LEVEL +1.0: Good
        # ============================================
        
        # Reached top safe row (major milestone)
        if next_row == 0 and obs_row > 0:
            return 1.0
        
        # Entered goal column safely
        if next_col == 11 and obs_col != 11 and next_row == 0:
            return 1.0
        
        # ============================================
        # LEVEL -2.0: Very bad
        # ============================================
        
        # Fell into cliff
        if self._fell(next_obs, reward):
            return -2.0
        
        # ============================================
        # LEVEL -1.0: Not good
        # ============================================
        
        # Wall bump at goal
        if obs == next_obs and obs_row == 3 and obs_col == 11:
            return -1.0
        
        # Dangerously close to cliff (row 2-3, not in goal column)
        if next_row >= 2 and next_col != 11 and obs_row < next_row:
            return -1.0  
        
        # ============================================
        # DEFAULT: No comment
        # ============================================
        
        if self.include_step_cost:
            return -0.1
        
        return 0.0
