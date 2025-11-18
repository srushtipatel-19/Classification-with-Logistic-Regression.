
import plotly.graph_objects as go
import numpy as np

# Confusion matrix data
confusion_matrix = np.array([[71, 1], [3, 39]])

# Create the heatmap
fig = go.Figure(data=go.Heatmap(
    z=confusion_matrix,
    x=['Predicted<br>Benign (0)', 'Predicted<br>Malignant (1)'],
    y=['Actual<br>Benign (0)', 'Actual<br>Malignant (1)'],
    text=confusion_matrix,
    texttemplate='%{text}',
    textfont={"size": 20},
    colorscale='Blues',
    showscale=True,
    hoverongaps=False
))

# Update layout
fig.update_layout(
    title='Confusion Matrix - LR (Thresh=0.5)',
    xaxis_title='',
    yaxis_title='',
)

# Save as PNG and SVG
fig.write_image('confusion_matrix.png')
fig.write_image('confusion_matrix.svg', format='svg')
