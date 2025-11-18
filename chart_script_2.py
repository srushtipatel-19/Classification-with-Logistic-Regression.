
import plotly.graph_objects as go

# Data
thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
accuracy = [0.947, 0.956, 0.956, 0.982, 0.982, 0.974, 0.974, 0.974, 0.965, 0.974, 0.965, 0.965, 0.965, 0.965, 0.947, 0.947, 0.921, 0.904]
precision = [0.891, 0.911, 0.911, 0.976, 0.976, 0.976, 0.976, 0.976, 0.975, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
recall = [0.976, 0.976, 0.976, 0.976, 0.976, 0.952, 0.952, 0.952, 0.929, 0.929, 0.905, 0.905, 0.905, 0.905, 0.857, 0.857, 0.786, 0.738]
f1_score = [0.932, 0.943, 0.943, 0.976, 0.976, 0.964, 0.964, 0.964, 0.951, 0.963, 0.950, 0.950, 0.950, 0.950, 0.923, 0.923, 0.880, 0.849]

# Brand colors
colors = ['#1FB8CD', '#DB4545', '#2E8B57', '#5D878F']

# Create figure
fig = go.Figure()

# Add traces
fig.add_trace(go.Scatter(
    x=thresholds,
    y=accuracy,
    mode='lines+markers',
    name='Accuracy',
    line=dict(color=colors[0], width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=thresholds,
    y=precision,
    mode='lines+markers',
    name='Precision',
    line=dict(color=colors[1], width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=thresholds,
    y=recall,
    mode='lines+markers',
    name='Recall',
    line=dict(color=colors[2], width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=thresholds,
    y=f1_score,
    mode='lines+markers',
    name='F1-Score',
    line=dict(color=colors[3], width=2),
    marker=dict(size=6)
))

# Update layout
fig.update_layout(
    title='Threshold Tuning Performance',
    xaxis_title='Dec. Threshold',
    yaxis_title='Score',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.05,
        xanchor='center',
        x=0.5
    )
)

# Update traces
fig.update_traces(cliponaxis=False)

# Update axes
fig.update_xaxes(range=[0.05, 1.0])
fig.update_yaxes(range=[0.7, 1.05])

# Save as PNG and SVG
fig.write_image('threshold_tuning.png')
fig.write_image('threshold_tuning.svg', format='svg')
