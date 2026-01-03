"""
Binary evaluative feedback for Taxi 
"""

import numpy as np
from .taxi_feedback_utils import (
    TAXI_LOCATION_COORDS,
    SAFE_ROW,
    decode_taxi_state,
    get_target_column,
    get_target_row
)

class TaxiBinaryFeedback:
    """
    Binary feedback that encourages "safe corridor" navigation
    
    Strategy: Just like CliffWalking prioritized the safe top path,
    this prioritizes horizontal movement through the middle row (row 2)
    where there are no wall obstacles.
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        """
        Parameters:
        -----------
        feedback_sparsity : float (0.0-1.0)
            Probability of giving feedback when applicable
        include_step_cost : bool
            If True, adds -0.1 penalty for each step
        """
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
    
    def compute(self, obs, action, next_obs, reward, history=None):
        """
        Returns: +1 (good), -1 (bad), or 0 (no comment)
        """
        # Sparsity check
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0.0
        
        # Decode states
        taxi_row, taxi_col, pass_loc, dest = decode_taxi_state(obs)
        next_taxi_row, next_taxi_col, next_pass_loc, next_dest = decode_taxi_state(next_obs)
        
        taxi_pos = (taxi_row, taxi_col)
        next_taxi_pos = (next_taxi_row, next_taxi_col)
        taxi_moved = (taxi_pos != next_taxi_pos)
        
        # ============================================
        # PRIORITY 1: Critical Events 
        # ============================================
        
        # Successful dropoff
        if reward == 20:
            return +1
        
        # Successful pickup
        if pass_loc != 4 and next_pass_loc == 4:
            return +1
        
        # Illegal action
        if reward == -10:
            return -1
        
        # Arrived at passenger location
        if pass_loc < 4 and action < 4:
            pass_pos = TAXI_LOCATION_COORDS[pass_loc]
            prev_at_passenger = (taxi_pos == pass_pos)
            now_at_passenger = (next_taxi_pos == pass_pos)
            if not prev_at_passenger and now_at_passenger:
                return +1
        
        # Arrived at destination location (with passenger)
        if pass_loc == 4 and action < 4:
            dest_pos = TAXI_LOCATION_COORDS[dest]
            prev_at_dest = (taxi_pos == dest_pos)
            now_at_dest = (next_taxi_pos == dest_pos)
            if not prev_at_dest and now_at_dest:
                return +1
        
        # Wrong action at wrong location
        if action >= 4:
            at_location = any(taxi_pos == loc for loc in TAXI_LOCATION_COORDS.values())
            if not at_location:
                return -1
        
        # ============================================
        # PRIORITY 2: Safe Corridor Navigation
        # ============================================
        
        if action < 4 and taxi_moved:  # Movement action that succeeded
            target_col = get_target_column(pass_loc, dest)
            target_row = get_target_row(pass_loc, dest)
            
            # Determine if we're in target column
            in_target_column = (taxi_col == target_col)
            entering_target_column = (next_taxi_col == target_col and taxi_col != target_col)
        
            # ============================================
            # PHASE 1: Not in target column yet - use safe corridor
            # ============================================
            if not in_target_column and not entering_target_column:
                # Strategy: Get to safe corridor (row 2), then move horizontally
                
                # STEP 1: Guide to safe corridor if not there
                if taxi_row < SAFE_ROW:  # Too high, need to go south
                    if action == 0 and next_taxi_row > taxi_row: 
                        return +1  
                    elif action == 1 and next_taxi_row < taxi_row:  
                        return -1 
                
                elif taxi_row > SAFE_ROW:  # Too low, need to go north
                    if action == 1 and next_taxi_row < taxi_row:  
                        return +1  
                    elif action == 0 and next_taxi_row > taxi_row:  
                        return -1  
                
                # STEP 2: Once in safe corridor, move horizontally toward target column
                elif taxi_row == SAFE_ROW:
                    if target_col > taxi_col:  # Need to go east
                        if action == 2 and next_taxi_col > taxi_col:  
                            return +1 
                        elif action == 3 and next_taxi_col < taxi_col: 
                            return -1  
                    
                    elif target_col < taxi_col:  # Need to go west
                        if action == 3 and next_taxi_col < taxi_col: 
                            return +1  
                        elif action == 2 and next_taxi_col > taxi_col: 
                            return -1  
            
            # ============================================
            # PHASE 2: In target column - final vertical approach
            # ============================================
            elif in_target_column or entering_target_column:
                # Now move vertically to target row
                
                if target_row > taxi_row:  # Need to go south
                    if action == 0 and next_taxi_row > taxi_row: 
                        return +1  
                    elif action == 1 and next_taxi_row < taxi_row: 
                        return -1  
                
                elif target_row < taxi_row:  # Need to go north
                    if action == 1 and next_taxi_row < taxi_row:
                        return +1  
                    elif action == 0 and next_taxi_row > taxi_row:  
                        return -1  
                
                # Penalize leaving target column
                elif taxi_col == target_col and next_taxi_col != target_col:
                    return -1 
        
        # ============================================
        # DEFAULT: No comment
        # ============================================
        
        if self.include_step_cost:
            return -0.1
        
        return 0.0

class TaxiSparseBinaryFeedback:
    """
    Binary feedback: +1 (good), -1 (bad), 0 (no comment)
    
    Comment only on obvious achievements and mistakes
    - Achievements: pickup, dropoff, arriving at correct location
    - Mistakes: illegal actions, wall bumps
    """
    
    def __init__(self, feedback_sparsity=1.0, include_step_cost=False):
        self.sparsity = feedback_sparsity
        self.include_step_cost = include_step_cost
    
    def compute(self, obs, action, next_obs, reward, history=None):
        """
        Returns: +1 (good), -1 (bad), or 0 (no comment)
        """
        # Sparsity check 
        if np.random.random() > self.sparsity:
            return -0.01 if self.include_step_cost else 0.0
        
        # Decode states
        taxi_row, taxi_col, pass_loc, dest = decode_taxi_state(obs)
        next_taxi_row, next_taxi_col, next_pass_loc, next_dest = decode_taxi_state(next_obs)
        
        taxi_pos = (taxi_row, taxi_col)
        next_taxi_pos = (next_taxi_row, next_taxi_col)
        
        # ============================================
        # CRITICAL POSITIVE EVENTS (Achievements)
        # ============================================
        
        # Successful dropoff 
        if reward == 20:
            return +1
        
        # Successful pickup
        if pass_loc != 4 and next_pass_loc == 4:
            return +1
        
        # Arrived at passenger location
        if pass_loc < 4 and action < 4:
            pass_pos = TAXI_LOCATION_COORDS[pass_loc]
            if taxi_pos != pass_pos and next_taxi_pos == pass_pos:
                return +1
        
        # Arrived at dropoff location (with passenger)
        if pass_loc == 4 and action < 4:
            dest_pos = TAXI_LOCATION_COORDS[dest]
            if taxi_pos != dest_pos and next_taxi_pos == dest_pos:
                return +1
        
        # ============================================
        # CRITICAL NEGATIVE EVENTS (Mistakes)
        # ============================================
        
        # Illegal pickup/dropoff
        if reward == -10:
            return -1
        
        # Wall bump (tried to move but didn't change position)
        if action < 4:  # movement action
            if taxi_pos == next_taxi_pos:
                return -1  
        
        # Pickup/dropoff when not at any location
        if action == 4 or action == 5:
            at_location = any(taxi_pos == loc for loc in TAXI_LOCATION_COORDS.values())
            if not at_location:
                return -1
        
        # ============================================
        # DEFAULT: No comment
        # ============================================
        
        if self.include_step_cost:
            return -0.1
        
        return 0.0 
