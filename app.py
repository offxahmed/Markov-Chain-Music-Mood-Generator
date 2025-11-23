import streamlit as st
import pandas as pd
from spotify_client import SpotifyClient
from markov_chain import MusicMarkovChain
from utils import plot_energy_flow

# Page Config
st.set_page_config(page_title="Markov Mood Music", page_icon="🎵", layout="wide")

# Title and Intro
st.title("🎵 Markov-Chain Music Mood Generator")
st.markdown("""
Generate dynamic Spotify playlists based on energy levels using a 4-state Markov chain.
Target a specific mood and let the math handle the flow!
""")

# Sidebar - Configuration
st.sidebar.header("Configuration")

# Spotify Credentials
client_id = st.sidebar.text_input("Spotify Client ID", type="password")
client_secret = st.sidebar.text_input("Spotify Client Secret", type="password")

if not client_id or not client_secret:
    st.sidebar.warning("Please enter your Spotify Credentials to proceed.")
    st.stop()

# Initialize Client
sp_client = SpotifyClient(client_id, client_secret)
if not sp_client.authenticate():
    st.stop()

st.sidebar.success("Spotify Authenticated!")

# User Inputs
st.sidebar.header("Playlist Settings")
query = st.sidebar.text_input("Seed Genre/Artist", value="Pop")
playlist_length = st.sidebar.slider("Playlist Length", min_value=5, max_value=50, value=10)
start_mood = st.sidebar.selectbox("Starting Mood", ["Low", "Medium-Low", "Medium-High", "High"], index=2)

# Main App Logic
if st.sidebar.button("Generate Playlist"):
    with st.spinner("Fetching tracks from Spotify..."):
        try:
            # 1. Fetch Data
            raw_tracks = sp_client.search_tracks(query, limit=50) # Fetch enough to have variety
            if not raw_tracks:
                st.error("No tracks found for this query.")
                st.stop()
                
            df = sp_client.get_audio_features(raw_tracks)
            
            # 2. Process Data
            mc = MusicMarkovChain()
            df = mc.preprocess_data(df)
            
            # 3. Train Model (Define Transitions)
            mc.train_model(df)
            
            # 4. Generate Playlist
            playlist_df = mc.generate_playlist(df, start_state=start_mood, length=playlist_length)
            
            # 5. Display Results
            st.subheader("Generated Playlist")
            st.dataframe(playlist_df[['name', 'artist', 'energy', 'state']])
            
            # 6. Visualization
            st.subheader("Energy Flow Analysis")
            fig = plot_energy_flow(playlist_df)
            st.plotly_chart(fig, use_container_width=True)
            
            # 7. Transition Matrix Visualization
            st.subheader("Underlying Markov Transition Matrix")
            st.dataframe(mc.transition_matrix.style.background_gradient(cmap='Blues'))
            
        except Exception as e:
            st.error(f"An error occurred: {e}")

# Footer
st.markdown("---")
st.markdown("Built with Python, Spotipy, and Streamlit.")
