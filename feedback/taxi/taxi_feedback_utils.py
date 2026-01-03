"""
Shared utility functions for Taxi feedback mechanisms
"""
# ============================================
# Taxi Environment Constants
# ============================================

TAXI_LOCATION_COORDS = {
    0: (0, 0),  # R (Red)
    1: (0, 4),  # G (Green)
    2: (4, 0),  # Y (Yellow)
    3: (4, 3),  # B (Blue)
}

SAFE_ROW = 2  # Middle row with no walls in Taxi grid


# ============================================
# State Decoding
# ============================================

def decode_taxi_state(state):
    """
    Decode Taxi state into components
    
    Parameters:
    -----------
    state : int
        Encoded state from Taxi environment
    
    Returns:
    --------
    tuple : (taxi_row, taxi_col, passenger_loc, destination)
        - taxi_row: int (0-4)
        - taxi_col: int (0-4)
        - passenger_loc: int (0-3 = at location, 4 = in taxi)
        - destination: int (0-3, location index)
    """
    destination = state % 4
    state = state // 4
    passenger_loc = state % 5
    state = state // 5
    taxi_col = state % 5
    taxi_row = state // 5
    return taxi_row, taxi_col, passenger_loc, destination


# ============================================
# Target Computation
# ============================================

def get_target_location(passenger_loc, dest):
    """
    Get current target location (passenger or destination)
    
    Parameters:
    -----------
    passenger_loc : int
        Passenger location (0-3 = at location, 4 = in taxi)
    dest : int
        Destination location index (0-3)
    
    Returns:
    --------
    tuple : (row, col) of target location
    """
    if passenger_loc < 4:  # Need to get passenger
        return TAXI_LOCATION_COORDS[passenger_loc]
    else:  # Have passenger, go to destination
        return TAXI_LOCATION_COORDS[dest]


def get_target_column(passenger_loc, dest):
    """Get the column we should be navigating toward"""
    target_pos = get_target_location(passenger_loc, dest)
    return target_pos[1]


def get_target_row(passenger_loc, dest):
    """Get the row of our current target location"""
    target_pos = get_target_location(passenger_loc, dest)
    return target_pos[0]

# ============================================
# Event Detection
# ============================================

def detected_arrival_at_passenger(obs, next_obs, action, pass_loc):
    """
    Check if agent just arrived at passenger location
    
    Parameters:
    -----------
    obs, next_obs : int
        Current and next states
    action : int
        Action taken
    pass_loc : int
        Passenger location
    
    Returns:
    --------
    bool : True if just arrived at passenger
    """
    if pass_loc >= 4 or action >= 4:  # Passenger in taxi or not movement
        return False
    
    taxi_row, taxi_col, _, _ = decode_taxi_state(obs)
    next_taxi_row, next_taxi_col, _, _ = decode_taxi_state(next_obs)
    
    taxi_pos = (taxi_row, taxi_col)
    next_taxi_pos = (next_taxi_row, next_taxi_col)
    pass_pos = TAXI_LOCATION_COORDS[pass_loc]
    
    prev_at_passenger = (taxi_pos == pass_pos)
    now_at_passenger = (next_taxi_pos == pass_pos)
    
    return not prev_at_passenger and now_at_passenger


def detected_arrival_at_destination(obs, next_obs, action, pass_loc, dest):
    """
    Check if agent just arrived at destination (with passenger)
    
    Parameters:
    -----------
    obs, next_obs : int
        Current and next states
    action : int
        Action taken
    pass_loc : int
        Passenger location
    dest : int
        Destination location
    
    Returns:
    --------
    bool : True if just arrived at destination with passenger
    """
    if pass_loc != 4 or action >= 4:  # Passenger not in taxi or not movement
        return False
    
    taxi_row, taxi_col, _, _ = decode_taxi_state(obs)
    next_taxi_row, next_taxi_col, _, _ = decode_taxi_state(next_obs)
    
    taxi_pos = (taxi_row, taxi_col)
    next_taxi_pos = (next_taxi_row, next_taxi_col)
    dest_pos = TAXI_LOCATION_COORDS[dest]
    
    prev_at_dest = (taxi_pos == dest_pos)
    now_at_dest = (next_taxi_pos == dest_pos)
    
    return not prev_at_dest and now_at_dest


# ============================================
# Pattern Detection (for Pattern-based feedback)
# ============================================

def get_action_streak(history, action):
    """
    Count consecutive occurrences of action in recent history
    
    Parameters:
    -----------
    history : dict
        History dictionary with 'recent_actions' key
    action : int
        Action to check
    
    Returns:
    --------
    int : Number of consecutive times action appears at end of history
    """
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


def detect_oscillating(history):
    """
    Detect oscillating behavior (A-B-A-B pattern)
    
    Parameters:
    -----------
    history : dict
        History with 'recent_actions' and 'recent_states'
    
    Returns:
    --------
    bool : True if oscillating pattern detected
    """
    if "recent_actions" not in history or len(history["recent_actions"]) < 4:
        return False
    
    recent = history["recent_actions"][-4:]
    
    # Check for A-B-A-B pattern
    if (recent[-1] != recent[-2] and 
        recent[-2] == recent[-4] and
        recent[-1] == recent[-3]):
        # Also check if positions are repeating (stuck)
        if "recent_states" in history and len(history["recent_states"]) >= 4:
            recent_states = history["recent_states"][-4:]
            if len(set(recent_states)) <= 2:
                return True
    
    return False


def detect_wall_stuck(history):
    """
    Detect if agent is repeatedly bumping into walls
    
    Parameters:
    -----------
    history : dict
        History with 'recent_actions' and 'recent_states'
    
    Returns:
    --------
    bool : True if stuck at wall
    """
    if "recent_actions" not in history or len(history["recent_actions"]) < 3:
        return False
    
    if "recent_states" not in history or len(history["recent_states"]) < 3:
        return False
    
    recent_actions = history["recent_actions"][-3:]
    recent_states = history["recent_states"][-3:]
    
    # Same action repeated, same state repeated = wall bumping
    return len(set(recent_actions)) == 1 and len(set(recent_states)) == 1


def detect_loop(history):
    """
    Detect if agent is looping through same small set of states
    
    Parameters:
    -----------
    history : dict
        History with 'recent_states'
    
    Returns:
    --------
    bool : True if in a loop
    """
    if "recent_states" not in history or len(history["recent_states"]) < 8:
        return False
    
    recent = history["recent_states"][-8:]
    unique_states = len(set(recent))
    
    # Tight loop: visiting only 2-3 unique states
    return unique_states <= 3


def detect_illegal_action_spam(history):
    """
    Detect if agent is repeatedly trying illegal pickup/dropoff
    
    Parameters:
    -----------
    history : dict
        History with 'recent_actions'
    
    Returns:
    --------
    bool : True if spamming illegal actions
    """
    if "recent_actions" not in history or len(history["recent_actions"]) < 3:
        return False
    
    recent = history["recent_actions"][-3:]
    
    # Check if multiple recent actions are pickup/dropoff (4 or 5)
    illegal_count = sum(1 for a in recent if a >= 4)
    
    return illegal_count >= 2


def is_making_progress(history):
    """
    Check if agent is visiting new states (not stuck)
    
    Parameters:
    -----------
    history : dict
        History with 'recent_states'
    
    Returns:
    --------
    bool : True if making progress (visiting different states)
    """
    if "recent_states" not in history or len(history["recent_states"]) < 3:
        return True  # Benefit of the doubt early on
    
    recent = history["recent_states"][-3:]
    unique_recent = len(set(recent))
    
    return unique_recent >= 2