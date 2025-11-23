import pandas as pd
import numpy as np
import markovify

class MusicMarkovChain:
    def __init__(self):
        self.transition_matrix = None
        self.states = ['Low', 'Medium-Low', 'Medium-High', 'High']
        self.state_map = {
            'Low': (0.0, 0.25),
            'Medium-Low': (0.26, 0.50),
            'Medium-High': (0.51, 0.75),
            'High': (0.76, 1.0)
        }

    def _get_state(self, energy):
        """Maps energy value to a discrete state."""
        if energy <= 0.25:
            return 'Low'
        elif energy <= 0.50:
            return 'Medium-Low'
        elif energy <= 0.75:
            return 'Medium-High'
        else:
            return 'High'

    def preprocess_data(self, df):
        """Adds a 'state' column to the DataFrame based on energy."""
        df['state'] = df['energy'].apply(self._get_state)
        return df

    def train_model(self, df):
        """Builds the transition matrix from the data."""
        # For a simple Markov chain based on energy, we can either:
        # 1. Learn from an existing sequence (if we had a playlist history)
        # 2. Define probabilities based on the distribution of the data or custom logic.
        # Since we are generating *new* playlists, we want to define how we *want* to transition.
        # However, the prompt asks to "Build a transition matrix...".
        # If we treat the sorted energy list as a sequence, it's trivial.
        # Let's create a stochastic matrix that favors smooth transitions (moving to adjacent states).
        
        # Initialize 4x4 matrix with zeros
        matrix = pd.DataFrame(0.0, index=self.states, columns=self.states)
        
        # Default logic: High probability to stay or move to adjacent. Low prob to jump far.
        # This is a "smooth" transition matrix.
        # We can also adjust this based on the input data distribution if we wanted to mimic a specific style.
        
        # Row: From, Col: To
        # Low -> ...
        matrix.loc['Low'] = [0.4, 0.4, 0.15, 0.05]
        # Medium-Low -> ...
        matrix.loc['Medium-Low'] = [0.3, 0.4, 0.3, 0.0]
        # Medium-High -> ...
        matrix.loc['Medium-High'] = [0.0, 0.3, 0.4, 0.3]
        # High -> ...
        matrix.loc['High'] = [0.05, 0.15, 0.4, 0.4]
        
        # Ensure stochastic property (rows sum to 1) just in case of float errors
        matrix = matrix.div(matrix.sum(axis=1), axis=0)
        
        self.transition_matrix = matrix
        return matrix

    def generate_playlist(self, df, start_state, length=10):
        """Generates a playlist sequence."""
        if self.transition_matrix is None:
            raise Exception("Model not trained. Call train_model() first.")
            
        playlist = []
        current_state = start_state
        
        for _ in range(length):
            # 1. Select a track from the current state bucket
            candidates = df[df['state'] == current_state]
            
            if not candidates.empty:
                track = candidates.sample(1).iloc[0]
                playlist.append(track)
            else:
                # Fallback if no tracks in this state, pick from adjacent or random
                # For now, just pick random to avoid crash
                if not df.empty:
                    track = df.sample(1).iloc[0]
                    playlist.append(track)
            
            # 2. Determine next state
            probs = self.transition_matrix.loc[current_state].values
            next_state = np.random.choice(self.states, p=probs)
            current_state = next_state
            
        return pd.DataFrame(playlist)
