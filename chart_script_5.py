
import plotly.graph_objects as go

# Data
benign_proba = [0.02, 0.03, 0.04, 0.05, 0.08, 0.12, 0.15, 0.18, 0.21, 0.23, 0.24, 0.26, 0.28, 0.31, 0.33, 0.35, 0.37, 0.39, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.61, 0.63, 0.65, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.81, 0.83, 0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97, 0.98, 0.99]
malignant_proba = [0.05, 0.08, 0.12, 0.15, 0.18, 0.22, 0.25, 0.28, 0.32, 0.35, 0.38, 0.41, 0.44, 0.48, 0.51, 0.54, 0.57, 0.60, 0.63, 0.66, 0.69, 0.72, 0.75, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.89, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.96, 0.97, 0.97, 0.98, 0.98, 0.98, 0.99, 0.99, 0.99]

# Create figure
fig = go.Figure()

# Add benign distribution
fig.add_trace(go.Histogram(
    x=benign_proba,
    nbinsx=30,
    name='Benign',
    marker_color='#1FB8CD',
    opacity=0.75
))

# Add malignant distribution
fig.add_trace(go.Histogram(
    x=malignant_proba,
    nbinsx=30,
    name='Malignant',
    marker_color='#DB4545',
    opacity=0.75
))

# Add vertical line at threshold 0.5
fig.add_vline(x=0.5, line_dash="dash", line_color="#13343B", line_width=2.5)

# Add vertical line at optimal threshold 0.25
fig.add_vline(x=0.25, line_dash="dot", line_color="#964325", line_width=2.5)

# Update layout
fig.update_layout(
    title='Prob Dist by Class',
    xaxis_title='Probability',
    yaxis_title='Frequency',
    barmode='overlay',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

# Set x-axis range to 0-1
fig.update_xaxes(range=[0, 1])

fig.update_traces(cliponaxis=False)

# Save as PNG and SVG
fig.write_image('chart.png')
fig.write_image('chart.svg', format='svg')
