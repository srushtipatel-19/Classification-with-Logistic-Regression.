
import plotly.graph_objects as go

# Data provided
x = [-6, -5.75, -5.5, -5.25, -5, -4.75, -4.5, -4.25, -4, -3.75, -3.5, -3.25, -3, -2.75, -2.5, -2.25, -2, -1.75, -1.5, -1.25, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6]
sigmoid = [0.0025, 0.0032, 0.0041, 0.0053, 0.0067, 0.0085, 0.0110, 0.0143, 0.0183, 0.0235, 0.0298, 0.0375, 0.0474, 0.0592, 0.0735, 0.0907, 0.1192, 0.1456, 0.1824, 0.2227, 0.2689, 0.3200, 0.3775, 0.4378, 0.5, 0.5622, 0.6225, 0.6800, 0.7311, 0.7773, 0.8176, 0.8544, 0.8808, 0.9093, 0.9265, 0.9408, 0.9526, 0.9625, 0.9702, 0.9761, 0.9817, 0.9857, 0.9890, 0.9915, 0.9933, 0.9947, 0.9959, 0.9968, 0.9975]

# Create the figure
fig = go.Figure()

# Add the sigmoid line
fig.add_trace(go.Scatter(
    x=x,
    y=sigmoid,
    mode='lines',
    name='Sigmoid',
    line=dict(color='#1FB8CD')
))

# Add the point at x=0, sigmoid=0.5
fig.add_trace(go.Scatter(
    x=[0],
    y=[0.5],
    mode='markers',
    name='x=0',
    marker=dict(size=10, color='#DB4545')
))

# Add horizontal reference line at y=0.5
fig.add_hline(y=0.5, line_dash="dash", line_color="gray", line_width=1)

# Update layout with labels, title, and grid
fig.update_layout(
    title="Sigmoid in Logistic Regression",
    xaxis_title="x",
    yaxis_title="sigmoid(x)",
    showlegend=True,
    xaxis=dict(showgrid=True),
    yaxis=dict(showgrid=True),
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

# Enable cliponaxis
fig.update_traces(cliponaxis=False)

# Save as PNG and SVG
fig.write_image("chart.png")
fig.write_image("chart.svg", format="svg")
