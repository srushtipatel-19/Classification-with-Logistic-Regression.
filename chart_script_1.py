
import plotly.graph_objects as go

# Data for ROC curve
fpr = [0, 0.01389, 0.02778, 0.05556, 0.08333, 0.12500, 0.19444, 0.27778, 0.37500, 0.48611, 0.59722, 0.76389, 0.90278, 1.0]
tpr = [0, 0.02381, 0.04762, 0.07143, 0.11905, 0.16667, 0.23810, 0.28571, 0.35714, 0.45238, 0.54762, 0.69048, 0.92857, 1.0]

# Create figure
fig = go.Figure()

# Add ROC curve
fig.add_trace(go.Scatter(
    x=fpr,
    y=tpr,
    mode='lines+markers',
    name='ROC Curve',
    line=dict(color='#1FB8CD', width=3),
    marker=dict(size=6, color='#1FB8CD'),
    hovertemplate='FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>'
))

# Add diagonal reference line
fig.add_trace(go.Scatter(
    x=[0, 1],
    y=[0, 1],
    mode='lines',
    name='Random',
    line=dict(color='#DB4545', width=2, dash='dash'),
    hovertemplate='FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra></extra>'
))

# Update layout
fig.update_layout(
    title='ROC - Logistic Reg (AUC = 0.9960)',
    xaxis_title='False Pos Rate',
    yaxis_title='True Pos Rate',
    showlegend=True,
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

# Update axes
fig.update_xaxes(range=[0, 1.05])
fig.update_yaxes(range=[0, 1.05])

# Update traces with cliponaxis
fig.update_traces(cliponaxis=False)

# Save as PNG and SVG
fig.write_image('roc_curve.png')
fig.write_image('roc_curve.svg', format='svg')
