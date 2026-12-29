import numpy as np

class CliffPatternFeedback:
    """
    Pattern-based feedback for CliffWalking.
    
    Detects behavioral patterns:
    - Stuck behavior (repeating actions without progress)
    - Loop detection (visiting same states repeatedly)
    - Good trajectories (consistent progress toward goal)
    - Bad trajectories (moving toward danger)
    
    Feedback scale: -2.0 to +2.0
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        """
        Parameters:
        -----------
        feedback_sparsity : float (0.0-1.0)
            Probability of giving feedback when applicable
            1.0 = always provide feedback when pattern detected
        include_step_cost : bool
            If True, adds -0.1 per step to encourage efficiency
        """
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
        
        # CliffWalking layout (4x12 grid)
        self.GOAL_STATE = 47
        self.START_STATE = 36
        self.CLIFF_STATES = set(range(37, 47))
        self.GRID_WIDTH = 12
        self.SAFE_ROW = 0
        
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
    
    def _get_action_streak(self, history, action):
        """Count consecutive occurrences of action in recent history"""
        if "recent_actions" not in history or not history["recent_actions"]:
            return 0
        
        recent = history["recent_actions"][-5:]
        streak = 0
        for a in reversed(recent):
            if a == action:
                streak += 1
            else:
                break
        return streak
    
    def _detect_stuck_behavior(self, history, obs, action):
        """
        Detect if agent is stuck (not making progress)
        
        Stuck patterns:
        - Repeating same action but visiting same 1-2 states
        - Oscillating between two actions (A-B-A-B pattern)
        
        Returns True if stuck, False otherwise
        """
        if "recent_actions" not in history or len(history["recent_actions"]) < 4:
            return False
        
        recent_actions = history["recent_actions"][-4:]
        recent_states = history.get("recent_states", [])[-4:] if "recent_states" in history else []
        
        # Pattern 1: Same action repeated, but not making progress
        if len(set(recent_actions)) == 1 and len(recent_actions) >= 3:
            # Check if states are also repeating (stuck in place)
            if len(recent_states) >= 3 and len(set(recent_states)) <= 2:
                return True
        
        # Pattern 2: Oscillating (A-B-A-B pattern)
        if len(recent_actions) >= 4:
            if (recent_actions[-1] != recent_actions[-2] and 
                recent_actions[-2] == recent_actions[-4] and
                recent_actions[-1] == recent_actions[-3]):
                return True
        
        return False
    
    def _detect_loop(self, history):
        """
        Detect if agent is looping through same small set of states
        
        Returns True if in a loop, False otherwise
        """
        if "recent_states" not in history or len(history["recent_states"]) < 8:
            return False
        
        # Check if last 8 states contain only 2-3 unique states (tight loop)
        recent = history["recent_states"][-8:]
        unique_states = len(set(recent))
        
        return unique_states <= 3
    
    def _is_making_progress(self, history):
        """
        Check if agent is visiting new states (exploring/progressing)
        
        Returns True if making progress, False otherwise
        """
        if "recent_states" not in history or len(history["recent_states"]) < 3:
            return True  # Benefit of the doubt early on
        
        recent = history["recent_states"][-3:]
        unique_recent = len(set(recent))
        
        # Making progress if visiting different states
        return unique_recent >= 2
    
    def compute(self, obs, action, next_obs, reward, info=None, history=None):
        """
        Returns feedback based on detected behavioral patterns
        Feedback range: -2.0 to +2.0
        
        Priority order:
        1. Terminal states (goal/cliff)
        2. Stuck behavior detection
        3. Positive patterns (good trajectories)
        4. Negative patterns (bad trajectories)
        5. Default (neutral or step cost)
        """
        # Sparsity check (skip feedback probabilistically)
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0.0
        
        # Initialize history if needed (shouldn't happen, but safety check)
        if history is None:
            history = {}
        
        feedback = 0.0
        obs_row, obs_col = self._get_row_col(obs)
        next_row, next_col = self._get_row_col(next_obs)
        
        # Get action streak
        action_streak = self._get_action_streak(history, action)
        
        # ============================================
        # PRIORITY 1: Terminal states (highest magnitude)
        # ============================================
        if next_obs == self.GOAL_STATE:
            return +2.0
        
        if self._fell(next_obs, reward):
            return -2.0
        
        # ============================================
        # PRIORITY 2: Stuck behavior (strong negative)
        # ============================================
        if self._detect_stuck_behavior(history, obs, action):
            return -1.5
        
        if self._detect_loop(history):
            return -1.0
        
        # ============================================
        # PRIORITY 3: Positive patterns
        # ============================================
        
        # Strong pattern: Descending in goal column AND making progress
        if (obs_col == 11 and action == 2 and next_row > obs_row and 
            self._is_making_progress(history)):
            return +2.0
        
        # Strong pattern: Moving right on safe top row with consistent progress
        if (obs_row == self.SAFE_ROW and action == 1 and next_col > obs_col and 
            obs_col < 11 and action_streak >= 2):
            return +1.5
        
        # Good pattern: Consistently moving up to safety (not in goal column)
        if (action == 0 and next_row < obs_row and obs_col != 11 and 
            action_streak >= 2):
            return +1.0
        
        # Single good move: Descending in goal column
        if obs_col == 11 and action == 2 and next_row > obs_row:
            return +1.0
        
        # Single good move: Moving right toward goal on safe rows
        if obs_row <= 1 and action == 1 and next_col > obs_col and obs_col < 11:
            return +0.5
        
        # Single good move: Moving up to safety
        if action == 0 and next_row < obs_row and obs_col != 11:
            return +0.5
        
        # ============================================
        # PRIORITY 4: Negative patterns
        # ============================================
        
        # Dangerous pattern: Consistently moving DOWN toward cliff (not goal column)
        if (action == 2 and next_row > obs_row and obs_col != 11 and 
            obs_row < 3 and action_streak >= 2):
            return -1.5
        
        # Bad pattern: Consistently moving LEFT (away from goal)
        if (action == 3 and next_col < obs_col and obs_col > 3 and 
            action_streak >= 2):
            return -1.0
        
        # Single bad move: Moving DOWN toward cliff (not in goal column)
        if action == 2 and next_row > obs_row and obs_col != 11 and obs_row <= 2:
            return -1.0
        
        # Single bad move: Moving away from goal in goal column
        if obs_col == 11 and action != 2 and obs_row < 3:
            return -0.5
        
        # ============================================
        # DEFAULT: No clear pattern detected
        # ============================================
        
        if self.include_step_cost:
            feedback += -0.1
        
        return feedback
