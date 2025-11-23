import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import pandas as pd
import streamlit as st

class SpotifyClient:
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret
        self.sp = None

    def authenticate(self):
        """Authenticates with Spotify using Client Credentials flow."""
        try:
            auth_manager = SpotifyClientCredentials(
                client_id=self.client_id,
                client_secret=self.client_secret
            )
            self.sp = spotipy.Spotify(auth_manager=auth_manager)
            return True
        except Exception as e:
            st.error(f"Authentication Failed: {e}")
            return False

    def search_tracks(self, query, limit=50):
        """Searches for tracks and returns a list of track objects."""
        if not self.sp:
            raise Exception("Spotify client not authenticated.")
        
        results = self.sp.search(q=query, limit=limit, type='track')
        return results['tracks']['items']

    def get_audio_features(self, tracks):
        """Fetches audio features for a list of tracks and returns a DataFrame."""
        if not self.sp:
            raise Exception("Spotify client not authenticated.")
        
        track_ids = [track['id'] for track in tracks]
        features_list = []
        
        # Spotipy allows fetching up to 100 tracks at a time
        batch_size = 100
        for i in range(0, len(track_ids), batch_size):
            batch = track_ids[i:i + batch_size]
            features = self.sp.audio_features(batch)
            features_list.extend(features)
            
        # Combine track info with features
        data = []
        for track, feats in zip(tracks, features_list):
            if feats: # Filter out None features
                track_data = {
                    'name': track['name'],
                    'artist': track['artists'][0]['name'],
                    'id': track['id'],
                    'uri': track['uri'],
                    'energy': feats['energy'],
                    'danceability': feats['danceability'],
                    'valence': feats['valence'],
                    'tempo': feats['tempo']
                }
                data.append(track_data)
                
        return pd.DataFrame(data)
