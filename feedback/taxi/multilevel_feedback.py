"""
Multi-level evaluative feedback for Taxi
Graded feedback intensity (5 levels: -2, -1, 0, +1, +2)
"""

import numpy as np
from .taxi_feedback_utils import (
    TAXI_LOCATION_COORDS,
    SAFE_ROW,
    decode_taxi_state,
    get_target_column,
    get_target_row
)

class TaxiMultilevelFeedback:
    """
    Multi-level feedback with safe corridor navigation strategy
    
    Feedback scale:
        -2.0 = "Very bad" (critical mistakes)
        -1.0 = "Not good" (minor mistakes)
         0.0 = "No comment" (neutral)
        +1.0 = "Good" (helpful progress)
        +2.0 = "Great" (major achievements)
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
        Returns feedback in range [-2.0, +2.0] representing intensity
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
        
        feedback = 0.0
        
        # ============================================
        # LEVEL +2.0: Great (Major achievements)
        # ============================================
        
        # Successful dropoff (task complete!)
        if reward == 20:
            return 2.0
        
        # Successful pickup
        if pass_loc != 4 and next_pass_loc == 4:
            return 2.0
        
        # Arrived at passenger location (ready to pickup)
        if pass_loc < 4 and action < 4:
            pass_pos = TAXI_LOCATION_COORDS[pass_loc]
            prev_at_passenger = (taxi_pos == pass_pos)
            now_at_passenger = (next_taxi_pos == pass_pos)
            if not prev_at_passenger and now_at_passenger:
                return 2.0
        
        # Arrived at destination location (ready to dropoff)
        if pass_loc == 4 and action < 4:
            dest_pos = TAXI_LOCATION_COORDS[dest]
            prev_at_dest = (taxi_pos == dest_pos)
            now_at_dest = (next_taxi_pos == dest_pos)
            if not prev_at_dest and now_at_dest:
                return 2.0
        
        # ============================================
        # LEVEL -2.0: Very bad (Critical mistakes)
        # ============================================
        
        # Illegal action
        if reward == -10:
            return -2.0
        
        # Wrong action at wrong location
        if action >= 4:
            at_location = any(taxi_pos == loc for loc in TAXI_LOCATION_COORDS.values())
            if not at_location:
                return -2.0
        
        # ============================================
        # Navigation feedback (context-dependent)
        # ============================================
        
        if action < 4 and taxi_moved:  # Movement action that succeeded
            target_col = get_target_column(pass_loc, dest)
            target_row = get_target_row(pass_loc, dest)
            
            in_target_column = (taxi_col == target_col)
            entering_target_column = (next_taxi_col == target_col and taxi_col != target_col)
            
            # Determine proximity to target
            target_pos = TAXI_LOCATION_COORDS[pass_loc if pass_loc < 4 else dest]
            dist_to_target = abs(taxi_row - target_pos[0]) + abs(taxi_col - target_pos[1])
            
            # Action meanings: 0=South, 1=North, 2=East, 3=West
            
            # ============================================
            # PHASE 1: Not in target column - corridor navigation
            # ============================================
            if not in_target_column and not entering_target_column:
                
                # Moving to safe corridor
                if taxi_row < SAFE_ROW:  # Too high
                    if action == 0 and next_taxi_row > taxi_row:  # Going south
                        # Reaching corridor is great!
                        if next_taxi_row == SAFE_ROW:
                            return 2.0
                        else:
                            return 1.0
                    elif action == 1 and next_taxi_row < taxi_row:  # Going north (wrong)
                        return -1.0
                
                elif taxi_row > SAFE_ROW:  # Too low
                    if action == 1 and next_taxi_row < taxi_row:  # Going north
                        # Reaching corridor is great!
                        if next_taxi_row == SAFE_ROW:
                            return 2.0
                        else:
                            return 1.0
                    elif action == 0 and next_taxi_row > taxi_row:  # Going south (wrong)
                        return -1.0
                
                # In safe corridor - horizontal movement
                elif taxi_row == SAFE_ROW:
                    if target_col > taxi_col:  # Need to go east
                        if action == 2 and next_taxi_col > taxi_col:  # Moving east
                            # Entering target column is great!
                            if next_taxi_col == target_col:
                                return 2.0
                            else:
                                return 1.0
                        elif action == 3 and next_taxi_col < taxi_col:  # Moving west (wrong)
                            return -1.0
                    
                    elif target_col < taxi_col:  # Need to go west
                        if action == 3 and next_taxi_col < taxi_col:  # Moving west
                            # Entering target column is great!
                            if next_taxi_col == target_col:
                                return 2.0
                            else:
                                return 1.0
                        elif action == 2 and next_taxi_col > taxi_col:  # Moving east (wrong)
                            return -1.0
            
            # ============================================
            # PHASE 2: In target column - final approach
            # ============================================
            elif in_target_column or entering_target_column:
                
                # Close to target (1-2 steps) - stricter feedback
                if dist_to_target <= 2:
                    if target_row > taxi_row:  # Need to go south
                        if action == 0 and next_taxi_row > taxi_row:
                            return 1.0
                        elif action == 1 and next_taxi_row < taxi_row:  # Wrong direction
                            return -2.0  # Very bad when close!
                    
                    elif target_row < taxi_row:  # Need to go north
                        if action == 1 and next_taxi_row < taxi_row:
                            return 1.0
                        elif action == 0 and next_taxi_row > taxi_row:  # Wrong direction
                            return -2.0  # Very bad when close!
                    
                    # Leaving target column when close
                    if taxi_col == target_col and next_taxi_col != target_col:
                        return -2.0
                
                # Further from target (3+ steps) - gentler feedback
                else:
                    if target_row > taxi_row:  # Need to go south
                        if action == 0 and next_taxi_row > taxi_row:
                            return 1.0
                        elif action == 1 and next_taxi_row < taxi_row:
                            return -1.0
                    
                    elif target_row < taxi_row:  # Need to go north
                        if action == 1 and next_taxi_row < taxi_row:
                            return 1.0
                        elif action == 0 and next_taxi_row > taxi_row:
                            return -1.0
                    
                    # Leaving target column
                    if taxi_col == target_col and next_taxi_col != target_col:
                        return -1.0
        
        # ============================================
        # LEVEL -1.0: Minor mistakes
        # ============================================
        
        # Wall bump (tried to move but didn't)
        if action < 4 and not taxi_moved:
            return -1.0
        
        # ============================================
        # DEFAULT: No comment
        # ============================================
        
        if self.include_step_cost:
            feedback = -0.1
        
        return feedback

class TaxiSparseMultilevelFeedback:
    """
    Multi-level feedback: -2, -1, 0, +1, +2
    
    Comment on obvious achievements and mistakes with graded intensity
    - Major achievements (pickup, dropoff) → +2
    - Minor achievements (arrivals) → +1
    - Minor mistakes (wall bumps) → -1
    - Major mistakes (illegal actions) → -2
    
    This is the event-based analog of Binary Sparse feedback,
    testing whether graded intensity helps without navigation guidance.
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
        Returns feedback in range [-2.0, +2.0] representing intensity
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
        # LEVEL +2.0: Great (Major achievements)
        # ============================================
        
        # Successful dropoff 
        if reward == 20:
            return 2.0
        
        # Successful pickup
        if pass_loc != 4 and next_pass_loc == 4:
            return 2.0
        
        # ============================================
        # LEVEL +1.0: Good (Minor achievements)
        # ============================================
        
        # Arrived at passenger location 
        if pass_loc < 4 and action < 4:
            pass_pos = TAXI_LOCATION_COORDS[pass_loc]
            if taxi_pos != pass_pos and next_taxi_pos == pass_pos:
                return 1.0  
        
        # Arrived at dropoff location (with passenger in taxi)
        if pass_loc == 4 and action < 4:
            dest_pos = TAXI_LOCATION_COORDS[dest]
            if taxi_pos != dest_pos and next_taxi_pos == dest_pos:
                return 1.0  
        
        # ============================================
        # LEVEL -2.0: Very bad (Major mistakes)
        # ============================================
        
        # Illegal pickup/dropoff 
        if reward == -10:
            return -2.0  
        
        # Pickup/dropoff when not at any location 
        if action >= 4:  # Pickup or dropoff action
            at_location = any(taxi_pos == loc for loc in TAXI_LOCATION_COORDS.values())
            if not at_location:
                return -2.0  
        
        # ============================================
        # LEVEL -1.0: Not good (Minor mistakes)
        # ============================================
        # Wall bump (tried to move but didn't change position)
        if action < 4:  # Movement action
            if taxi_pos == next_taxi_pos:
                return -1.0  
        
        # ============================================
        # DEFAULT: No comment
        # ============================================
        if self.include_step_cost:
            return -0.1
        
        return 0.0  

