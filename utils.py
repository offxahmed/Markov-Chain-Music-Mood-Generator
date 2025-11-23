import plotly.express as px

def plot_energy_flow(playlist_df):
    """Generates a line plot of energy levels over the playlist."""
    fig = px.line(playlist_df, y='energy', x=playlist_df.index, 
                  title='Playlist Energy Flow',
                  labels={'index': 'Track Sequence', 'energy': 'Energy Level'},
                  markers=True)
    fig.update_layout(yaxis_range=[0, 1])
    return fig
