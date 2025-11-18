
import plotly.graph_objects as go

# Data
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
threshold_05 = [0.9649, 0.975, 0.9286, 0.9512]
threshold_025 = [0.9825, 0.9762, 0.9762, 0.9762]

# Create grouped bar chart
fig = go.Figure()

# Add bars for threshold 0.5
fig.add_trace(go.Bar(
    name='Threshold 0.5',
    x=metrics,
    y=threshold_05,
    marker_color='#1FB8CD'
))

# Add bars for threshold 0.25
fig.add_trace(go.Bar(
    name='Threshold 0.25',
    x=metrics,
    y=threshold_025,
    marker_color='#DB4545'
))

# Update layout
fig.update_layout(
    title='Model Performance: Default vs Optimal Threshold',
    xaxis_title='Metric',
    yaxis_title='Score',
    barmode='group',
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.05,
        xanchor='center',
        x=0.5
    )
)

# Update traces with cliponaxis
fig.update_traces(cliponaxis=False)

# Set y-axis range to show values clearly
fig.update_yaxes(range=[0.9, 1.0])

# Save as PNG and SVG
fig.write_image('chart.png')
fig.write_image('chart.svg', format='svg')
