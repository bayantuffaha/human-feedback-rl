import numpy as np
from tqdm import trange


def train_agent(env, agent, feedback_fn, n_episodes, max_steps=200, seed=None):
    """
    Universal training loop (Works for both TAMER and Q-Learning)
    
    Automatically detects agent type and uses appropriate training
    
    Parameters:
    -----------
    env : gym.Env
        Training environment
    agent : TAMER or QLearning
        Agent to train
    feedback_fn : FeedbackFunction or None
        Feedback function (None for Q-learning)
    n_episodes : int
        Number of episodes
    max_steps : int
        Max steps per episode
    seed : int or None
        Seeds the environment's first reset and its action space (used for
        epsilon-greedy exploration), so a run is reproducible. Seed NumPy's
        global generator too (feedback sparsity and tie-breaking use it).
    
    Returns:
    --------
    episode_returns : np.ndarray
        Episode returns
    """
    from agents.tamer import TAMERAgent
    from agents.qlearning import QLearningAgent

    is_tamer = isinstance(agent, TAMERAgent)
    is_qlearning = isinstance(agent, QLearningAgent)

    if seed is not None:
        env.action_space.seed(seed)

    episode_returns = []

    desc = "TAMER" if is_tamer else "Q-Learning" if is_qlearning else "Unknown"
    for ep in trange(n_episodes, desc=f"Training {desc}", leave=False):
        state, _ = env.reset(seed=seed if ep == 0 else None)
        
        # Initialize history for feedback functions that need it
        history = {'recent_actions': [], 'recent_states': []}
        
        if hasattr(feedback_fn, 'reset_episode'):
            feedback_fn.reset_episode()
        
        done = False
        total_reward = 0
        steps = 0
        
        while not done and steps < max_steps:
            steps += 1
            
            # Get action
            action = agent.act(state)
            
            # Take step
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            
            if not is_qlearning:
                # Update history
                history['recent_states'].append(state)
                history['recent_actions'].append(action)
                if len(history['recent_states']) > 10:
                    history['recent_states'].pop(0)
                    history['recent_actions'].pop(0)
                
                # Get feedback
                feedback = feedback_fn.compute(
                    obs=state,
                    action=action,
                    next_obs=next_state,
                    reward=reward,
                    history=history
                )
                
                # TAMER update
                agent.update(state, action, feedback)
            else:
                # Q-learning update
                agent.update(state, action, reward, next_state, terminated)
            
            state = next_state
        
        episode_returns.append(total_reward)
    
    return np.array(episode_returns)
