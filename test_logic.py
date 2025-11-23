import pandas as pd
from markov_chain import MusicMarkovChain

def test_logic():
    print("Testing Markov Chain Logic...")
    
    # Mock Data
    data = {
        'name': [f'Track {i}' for i in range(20)],
        'artist': ['Artist X'] * 20,
        'energy': [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9] * 2 + [0.5, 0.5, 0.5, 0.5]
    }
    df = pd.DataFrame(data)
    
    mc = MusicMarkovChain()
    
    # Test Preprocessing
    df = mc.preprocess_data(df)
    print("Preprocessing Done. States assigned:")
    print(df['state'].value_counts())
    
    # Test Training
    matrix = mc.train_model(df)
    print("\nTransition Matrix:")
    print(matrix)
    
    # Verify Stochastic Property
    row_sums = matrix.sum(axis=1)
    print("\nRow Sums (Should be all 1.0):")
    print(row_sums)
    assert all(abs(x - 1.0) < 1e-6 for x in row_sums), "Matrix is not stochastic!"
    
    # Test Generation
    playlist = mc.generate_playlist(df, start_state='Medium-High', length=5)
    print("\nGenerated Playlist:")
    print(playlist[['name', 'energy', 'state']])
    
    assert len(playlist) == 5, "Playlist length mismatch!"
    print("\nTest Passed Successfully!")

if __name__ == "__main__":
    test_logic()
