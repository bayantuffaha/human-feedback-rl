"""
Pattern-based feedback for Taxi
Detects behavioral patterns and provides graded feedback
"""

import numpy as np
from .taxi_feedback_utils import (
    TAXI_LOCATION_COORDS,
    SAFE_ROW,
    decode_taxi_state,
    get_target_column,
    get_target_row,
    get_action_streak,
    detect_wall_stuck,
    detect_oscillating,
    detect_loop,
    detect_illegal_action_spam,
    is_making_progress
)

class TaxiPatternFeedback:
    """
    Pattern-based feedback for Taxi using safe corridor strategy
    
    Detects behavioral patterns:
    - Stuck behavior (oscillating, repeated wall bumps)
    - Loop detection (visiting same states repeatedly)
    - Good trajectories (consistent progress on corridor)
    - Bad trajectories (wandering, repeated mistakes)
    - Illegal action spam
    
    Feedback scale: -2.0 to +2.0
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
        
    def compute(self, obs, action, next_obs, reward, history=None):
        """
        Returns feedback based on detected behavioral patterns
        Feedback range: -2.0 to +2.0
        """
        # Sparsity check
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0.0
        
        if history is None:
            history = {}
        
        # Decode states
        taxi_row, taxi_col, pass_loc, dest = decode_taxi_state(obs)
        next_taxi_row, next_taxi_col, next_pass_loc, next_dest = decode_taxi_state(next_obs)
        
        taxi_pos = (taxi_row, taxi_col)
        next_taxi_pos = (next_taxi_row, next_taxi_col)
        taxi_moved = (taxi_pos != next_taxi_pos)
        
        # Get action streak and target info
        action_streak = get_action_streak(history, action)
        target_col = get_target_column(pass_loc, dest)
        target_row = get_target_row(pass_loc, dest)
        
        # ============================================
        # PRIORITY 1: Terminal events (major achievements)
        # ============================================
        
        if reward == 20:
            return +2.0
        
        if pass_loc != 4 and next_pass_loc == 4:
            return +2.0
        
        # Arrived at passenger location
        if pass_loc < 4 and action < 4:
            pass_pos = TAXI_LOCATION_COORDS[pass_loc]
            prev_at_passenger = (taxi_pos == pass_pos)
            now_at_passenger = (next_taxi_pos == pass_pos)
            if not prev_at_passenger and now_at_passenger:
                return +2.0
        
        # Arrived at destination location
        if pass_loc == 4 and action < 4:
            dest_pos = TAXI_LOCATION_COORDS[dest]
            prev_at_dest = (taxi_pos == dest_pos)
            now_at_dest = (next_taxi_pos == dest_pos)
            if not prev_at_dest and now_at_dest:
                return +2.0
        
        # ============================================
        # PRIORITY 2: Stuck/Bad Patterns 
        # ============================================
        
        # Illegal action spam
        if reward == -10 and detect_illegal_action_spam(history):
            return -2.0 
        
        # Single illegal action
        if reward == -10:
            return -1.5
        
        # Oscillating (stuck behavior)
        if detect_oscillating(history):
            return -1.5 
        
        # Wall stuck (repeated wall bumps)
        if detect_wall_stuck(history):
            return -1.0 
        
        # Loop detection
        if detect_loop(history):
            return -1.0 
        
        # Wrong action at wrong location
        if action >= 4:
            at_location = any(taxi_pos == loc for loc in TAXI_LOCATION_COORDS.values())
            if not at_location:
                return -1.0
        
        # ============================================
        # PRIORITY 3: Positive Patterns
        # ============================================
        
        if action < 4 and taxi_moved:
            in_target_column = (taxi_col == target_col)
            
            # Pattern: Sustained corridor navigation
            if taxi_row == SAFE_ROW and action_streak >= 3:
                # Moving horizontally in corridor with good streak
                if ((action == 2 and target_col > taxi_col) or 
                    (action == 3 and target_col < taxi_col)):
                    return +2.0  
            
            # Pattern: Reaching safe corridor with progress
            if not in_target_column:
                if taxi_row < SAFE_ROW:
                    if action == 0 and next_taxi_row > taxi_row:
                        if next_taxi_row == SAFE_ROW and is_making_progress(history):
                            return +2.0  # Reached corridor
                        elif action_streak >= 2:
                            return +1.0  # Consistent movement toward corridor
                
                elif taxi_row > SAFE_ROW:
                    if action == 1 and next_taxi_row < taxi_row:
                        if next_taxi_row == SAFE_ROW and is_making_progress(history):
                            return +2.0  # Reached corridor
                        elif action_streak >= 2:
                            return +1.0  # Consistent movement toward corridor
                
                # In corridor, moving horizontally
                elif taxi_row == SAFE_ROW:
                    if target_col > taxi_col and action == 2 and next_taxi_col > taxi_col:
                        return +1.0
                    elif target_col < taxi_col and action == 3 and next_taxi_col < taxi_col:
                        return +1.0
            
            # Pattern: Efficient final approach (in target column)
            elif in_target_column:
                if target_row > taxi_row:
                    if action == 0 and next_taxi_row > taxi_row and action_streak >= 2:
                        return +1.5  # Consistent movement toward target
                    elif action == 0 and next_taxi_row > taxi_row:
                        return +1.0
                
                elif target_row < taxi_row:
                    if action == 1 and next_taxi_row < taxi_row and action_streak >= 2:
                        return +1.5  # Consistent movement toward target
                    elif action == 1 and next_taxi_row < taxi_row:
                        return +1.0
        
        # ============================================
        # PRIORITY 4: Negative Patterns
        # ============================================
        
        if action < 4 and taxi_moved:
            in_target_column = (taxi_col == target_col)
            
            # Pattern: Consistently moving away from corridor
            if not in_target_column and action_streak >= 3:
                if taxi_row == SAFE_ROW:
                    # In corridor but moving wrong direction
                    if (target_col > taxi_col and action == 3) or (target_col < taxi_col and action == 2):
                        return -1.5
            
            # Pattern: Leaving target column repeatedly
            if in_target_column and next_taxi_col != target_col:
                # Check if this is a pattern (happened recently)
                if "recent_actions" in history and len(history["recent_actions"]) >= 2:
                    recent = history["recent_actions"][-2:]
                    left_column_count = sum(1 for a in recent if a in [2, 3]) 
                    if left_column_count >= 1:
                        return -1.0  
        
        # ============================================
        # DEFAULT: No clear pattern detected
        # ============================================
        
        if self.include_step_cost:
            return -0.1
        
        return 0.0
