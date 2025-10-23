import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from tabulate import tabulate
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.animation as animation
from matplotlib.widgets import Slider

# --- To Save Results ---

# Define output directory
output_dir = "/Users/deepanks/Desktop/coding/Artificial_intelligence/machine_learning/Processing_Single_input/LinearEqLearner/Output1"
os.makedirs(output_dir, exist_ok=True)

train_plot_path = os.path.join(output_dir, "training_plot.png")
test_plot_path = os.path.join(output_dir, "testing_plot.png")
loss_plot_path = os.path.join(output_dir, "loss_surface_plot.png")

# ---- Baby machine learning model --------

class SimpleLinearRegression:
    def __init__(self, learning_rate=0.01):
        self.slope = 0.0
        self.intercept = 0.0
        self.learning_rate = learning_rate
        self.trace = [(0.0,0.0)]

    def predict(self, x):
        return self.slope * x + self.intercept

    def update(self, x, y_true):
        y_pred = self.predict(x)
        error = y_pred - y_true
        self.slope -= self.learning_rate * error * x
        self.intercept -= self.learning_rate * error
        loss = self.compute_loss(x, y_true)
        self.trace.append((self.slope, self.intercept))

    def compute_loss(self, x, y):
        y_pred = self.predict(x)
        return ((y_pred - y) ** 2) / 2

    def show_equation(self):
        return f"y = {self.slope:.4f} * x + {self.intercept:.4f}"

# Input true slope and intercept
try:
    true_slope = float(input("Enter the slope (m): "))
    true_intercept = float(input("Enter the y-intercept: "))
    print(f"Equation entered to train the model:\ny = {true_slope} * x + {true_intercept}")
except ValueError:
    print("Invalid input. Exiting.")
    exit()

# --- Training Phase ---

# Generate 300 training data points
x_data = np.random.uniform(-10, 10, 500)
# x_data = np.full(500, 10)
y_data = true_slope * x_data + true_intercept


# Train model
model = SimpleLinearRegression(learning_rate=0.02)
y_predicted = []
print(f"The learning rate of the model is {model.learning_rate}")

for x, y in zip(x_data, y_data):
    print(f"Now x = {x:.4f}, y (predicted by model) = {model.predict(x):.4f}, y expected = {y:.4f}")
    y_predicted.append(model.predict(x))
    model.update(x, y)

# Sort for plotting
combined = sorted(zip(x_data, y_data, y_predicted), key=lambda t: t[0])
x_sorted, y_sorted, y_pred_sorted = zip(*combined)

# Plot training results
plt.figure(figsize=(10, 6))
plt.plot(x_sorted, y_sorted, 'bo', label='True y (Actual Data)', alpha=0.6)
plt.plot(x_sorted, y_pred_sorted, 'r--', label='Predicted y (Model Output)', linewidth=2)
plt.title("True vs Predicted Values (Training Phase) using Simple Linear Regression")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.savefig(train_plot_path)  # Save training plot
plt.show()

# Display training data table (unsorted) with fancy borders
print("\nTraining Data Table (Unsorted):\n")
table = [["S.No", "x", "True y", "Predicted y"]]
for i, (x, y_true, y_pred) in enumerate(zip(x_data, y_data, y_predicted), start=1):
    table.append([i, f"{x:.4f}", f"{y_true:.4f}", f"{y_pred:.4f}"])
print(tabulate(table, headers="firstrow", tablefmt="fancy_grid"))

# Prepare trace for loss surface
m_trace = [m for m, _ in model.trace]
c_trace = [c for _, c in model.trace]

# Calculate the means of x_data and y_data
mean_x_data = np.mean(x_data)
mean_y_data = np.mean(y_data)

 # Convert m_trace and c_trace to numpy arrays to allow element-wise operations
m_trace_array = np.array(m_trace)
c_trace_array = np.array(c_trace)

# Create an array of mean_y_data repeated for each value in m_trace and c_trace
mean_y_data_array = np.full_like(m_trace_array, mean_y_data)

# Compute the loss trace: (m * x_val + c - mean_y_data) ** 2 / 2 for each trace point
l_trace = ((m_trace_array * mean_x_data + c_trace_array - mean_y_data_array) ** 2) / 2

print("l_trace is \n")
print(l_trace)

# Create meshgrid for loss surface
m_vals = np.linspace(min(min(m_trace), 0) - 1, max(max(m_trace), 0) + 1, 50)
c_vals = np.linspace(min(min(c_trace), 0) - 1, max(max(c_trace), 0) + 1, 50)
M, C = np.meshgrid(m_vals, c_vals)
Z = np.array([[((m * mean_x_data + c - mean_y_data) ** 2) / 2 for m in m_vals] for c in c_vals])

print("Z is \n")
print(Z)

# Plot 3D loss surface

fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(M, C, Z, alpha=0.6, cmap='viridis')
ax.plot(m_trace, c_trace, l_trace, color='r', marker='o', markersize=2, label='Gradient Descent Path')

ax.scatter(0, 0, 0, color='blue', s=80, label='Origin (0,0,0)')

ax.scatter(m_trace[-1], c_trace[-1], l_trace[-1], color='lime', s=100, label='Final Params')

# Project the starting point onto the m-c plane
start_m = m_trace[0]
start_c = c_trace[0]
start_l = l_trace[0]

# Scatter the starting point
ax.scatter(start_m, start_c, start_l, color='orange', s=100, label='Starting Point')

# Dotted lines for projection
# Vertical line from (start_m, start_c, start_l) to (start_m, start_c, 0)
ax.plot([start_m, start_m], [start_c, start_c], [start_l, 0], color='black', linestyle='--', linewidth=1)
# Line along m-axis to (start_m, 0, 0)
ax.plot([start_m, start_m], [start_c, 0], [0, 0], color='black', linestyle='--', linewidth=1)
# Line along c-axis to (0, start_c, 0)
ax.plot([start_m, 0], [start_c, start_c], [0, 0], color='black', linestyle='--', linewidth=1)


ax.set_xlabel('Slope (m)')
ax.set_ylabel('Intercept (c)')
ax.set_zlabel('Loss (L)')
ax.set_title('3D Loss Surface with Gradient Descent Path and Origin')
# Adjust z-limits to match the range of l_trace
ax.set_zlim(0, max(l_trace) + 1)
ax.legend()
plt.tight_layout()
plt.savefig(loss_plot_path)
plt.show()

#animating
# --- Animate Gradient Descent Path with Pause/Replay ---

fig_anim = plt.figure(figsize=(12, 8))
ax_anim = fig_anim.add_subplot(111, projection='3d')
ax_anim.plot_surface(M, C, Z, alpha=0.6, cmap='viridis')
ax_anim.set_xlabel('Slope (m)')
ax_anim.set_ylabel('Intercept (c)')
ax_anim.set_zlabel('Loss (L)')
ax_anim.set_title('3D Loss Surface with Animated Gradient Descent')
ax_anim.set_zlim(0, max(l_trace) + 1)

# Initialize the path line and point
line, = ax_anim.plot([], [], [], color='red', marker='o', markersize=3, label='Gradient Descent Path')
point, = ax_anim.plot([], [], [], color='lime', marker='o', markersize=8)

# Pause control variable
is_paused = False  # True if animation is paused

def init():
    line.set_data([], [])
    line.set_3d_properties([])
    point.set_data([], [])
    point.set_3d_properties([])
    return line, point

def update(frame):
    if not is_paused:
        line.set_data(m_trace[:frame], c_trace[:frame])
        line.set_3d_properties(l_trace[:frame])
        point.set_data(m_trace[frame-1:frame], c_trace[frame-1:frame])
        point.set_3d_properties(l_trace[frame-1:frame])
    return line, point

def on_click(event):
    global is_paused
    if event.key == ' ':  # Space bar to pause/play
        is_paused = not is_paused
    elif event.key == 'r':  # 'r' to replay
        anim.frame_seq = anim.new_frame_seq()  # Restart animation

# Connect the key press event
fig_anim.canvas.mpl_connect('key_press_event', on_click)

# Create animation
anim = animation.FuncAnimation(fig_anim, update, frames=len(m_trace), init_func=init,
                                blit=True, interval=20, repeat=False)

plt.legend()
plt.show()


# Print final learned equation
learned_eq = model.show_equation()
print("\nFinal Learned Equation by Model:")
print(learned_eq)

# --- Testing Phase ---

# Generate 180 test data points
x_test = np.random.uniform(10, 20, 180)
y_test_true = true_slope * x_test + true_intercept
y_test_pred = [model.predict(x) for x in x_test]

# Sort for plotting
combined_test = sorted(zip(x_test, y_test_true, y_test_pred), key=lambda t: t[0])
x_test_sorted, y_test_true_sorted, y_test_pred_sorted = zip(*combined_test)

# Plot test results
plt.figure(figsize=(10, 6))
plt.plot(x_test_sorted, y_test_true_sorted, 'go', label='True y (Actual Test Data)', alpha=0.6)
plt.plot(x_test_sorted, y_test_pred_sorted, 'm--', label='Predicted y (Model Output)', linewidth=2)
plt.title("Testing Phase: True vs Predicted Values")
plt.xlabel("x (Test Data)")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.savefig(test_plot_path)
plt.show()

# Calculate performance metrics
mae = np.mean(np.abs(np.array(y_test_true) - np.array(y_test_pred)))
mse = np.mean((np.array(y_test_true) - np.array(y_test_pred)) ** 2)
rmse = np.sqrt(mse)

print("\n--- Model Performance on Test Data ---")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

# Display test data table (unsorted) with fancy borders
print("\nTest Data Table (Unsorted, Testing Phase):\n")
table_test = [["S.No", "x", "True y", "Predicted y"]]
for i, (x, y_true, y_pred) in enumerate(zip(x_test, y_test_true, y_test_pred), start=1):
    table_test.append([i, f"{x:.4f}", f"{y_true:.4f}", f"{y_pred:.4f}"])
print(tabulate(table_test, headers="firstrow", tablefmt="fancy_grid"))

# Create DataFrames for tables (unsorted data) with serial number
df_train = pd.DataFrame({
    "S.No": range(1, len(x_data) + 1),
    "x": [f"{x:.4f}" for x in x_data],
    "True y": [f"{y:.4f}" for y in y_data],
    "Predicted y": [f"{y:.4f}" for y in y_predicted]
})

df_test = pd.DataFrame({
    "S.No": range(1, len(x_test) + 1),
    "x": [f"{x:.4f}" for x in x_test],
    "True y": [f"{y:.4f}" for y in y_test_true],
    "Predicted y": [f"{y:.4f}" for y in y_test_pred]
})

# Create a PDF to store the results
pdf_path = os.path.join(output_dir, "ML_Report.pdf")
user_eq= f"y={true_slope}*x + {true_intercept:.4f}"

with PdfPages(pdf_path) as pdf:
    # Summary page
    plt.figure(figsize=(8.5, 11))
    plt.axis('off')
    summary_text = f"""
    Simple Linear Regression Report

    User Given Equation:
    {user_eq}

    Final Learned Equation:
    {learned_eq}

    --- Model Performance on Test Data ---
    Mean Absolute Error (MAE): {mae:.4f}
    Mean Squared Error (MSE): {mse:.4f}
    Root Mean Squared Error (RMSE): {rmse:.4f}

    Total Training Points: {len(x_data)}
    Total Testing Points: {len(x_test)}

    Training Learning Rate: {model.learning_rate}
    """
    plt.text(0.05, 0.95, summary_text, verticalalignment='top', fontsize=12, wrap=True)
    pdf.savefig()
    plt.close()

    # Add plots to PDF
    for path in [train_plot_path, test_plot_path, loss_plot_path]:
        img = plt.imread(path)
        plt.figure(figsize=(10, 6))
        plt.imshow(img)
        plt.axis('off')
        pdf.savefig()
        plt.close()

    # Add tables to PDF (unsorted) with borders
    def add_table_to_pdf(df, title):
        chunks = [df.iloc[i:i + 35] for i in range(0, len(df), 35)]
        for i, chunk in enumerate(chunks):
            plt.figure(figsize=(8.5, 11))
            ax = plt.gca()
            ax.axis('off')

            # Create table data with headers
            table_data = chunk.values.tolist()  # Data rows
            headers = chunk.columns.tolist()  # Headers: ['S.No', 'x', 'True y', 'Predicted y']

            # Create table
            table = ax.table(
                cellText=table_data,
                colLabels=headers,  # Use headers explicitly
                loc='center',
                cellLoc='center',
                colColours=['#f0f0f0'] * len(headers),  # Light gray header background
                bbox=[0.1, 0.1, 0.8, 0.8]  # Adjusted table size
            )

            # Style table
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.5)  # Adjust row height
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor('black')  # Black borders
                cell.set_linewidth(0.5)
                if row == 0:
                    cell.set_text_props(weight='bold')  # Bold headers
                    cell.set_facecolor('#d3d3d3')  # Darker gray for headers
                else:
                    cell.set_facecolor('#ffffff')  # White for data cells

            # Add title
            plt.title(f"{title} - Part {i + 1}", fontsize=12, pad=20)
            pdf.savefig()
            plt.close()

    add_table_to_pdf(df_train, "Training Data Table (Unsorted)")
    add_table_to_pdf(df_test, "Testing Data Table (Unsorted)")

print(f"PDF report saved at: {pdf_path}")

""" 
After testing on few equations, it is found that a learning rate of 0.02 and testing data of 600 points performs well
"""
# Extract the trace of m and c
m_trace = [item[0] for item in model.trace]
c_trace = [item[1] for item in model.trace]

# Set meshgrid limits based on m_trace and c_trace
m_min, m_max = min(m_trace), max(m_trace)
c_min, c_max = min(c_trace), max(c_trace)

# Add a little margin for better visuals
m_margin = (m_max - m_min) * 0.2
c_margin = (c_max - c_min) * 0.2

# Define m_vals and c_vals for the meshgrid
m_vals = np.linspace(m_min - m_margin, m_max + m_margin, 50)
c_vals = np.linspace(c_min - c_margin, c_max + c_margin, 50)

# Meshgrid
M, C = np.meshgrid(m_vals, c_vals)


# Initialize the figure and axis for the plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')


# Loss surface computation based on m and c values
Z = np.array([[np.mean((m * x_data + c - y_data) ** 2) / 2 for m in m_vals] for c in c_vals])

# Plot the loss surface
ax.plot_surface(M, C, Z, alpha=0.6, cmap='viridis')

# Initialize the plot labels
ax.set_xlabel('Slope (m)')
ax.set_ylabel('Intercept (c)')
ax.set_zlabel('Loss (L)')
ax.set_title('3D Loss Surface')

# Create slider axes and slider for selecting x value
ax_slider = plt.axes([0.25, 0.05, 0.65, 0.03], facecolor='lightgoldenrodyellow')
x_slider = Slider(ax_slider, 'X', min(x_data), max(x_data), valinit=x_data[0], valstep=0.1)

# Update function for recalculating the loss surface based on slider value
def update(val):
    x_val = x_slider.val
    y_val = x_val * true_slope + true_intercept  # Calculate y value using the true slope and intercept

    # Recalculate the loss surface for the selected x_val
    updated_Z = np.array([[np.mean((m * x_val + c - y_val) ** 2) / 2 for m in m_vals] for c in c_vals])

    # Clear the previous plot and plot the updated surface
    ax.clear()
    ax.plot_surface(M, C, updated_Z, alpha=0.6, cmap='viridis')

 # Convert m_trace and c_trace to numpy arrays to allow element-wise operations
    m_trace_array = np.array(m_trace)
    c_trace_array = np.array(c_trace)

    # Compute the loss trace: (m * x_val + c - y_val) ** 2 for each trace point
    loss_trace = ((m_trace_array * x_val + c_trace_array - y_val) ** 2) / 2

     # Plot the gradient descent trace for slope (m) and intercept (c)
    ax.plot(m_trace, c_trace, loss_trace, color='r', marker='o', markersize=3, label='Gradient Descent Path')

    # Set labels and title for the plot
    ax.set_xlabel('Slope (m)')
    ax.set_ylabel('Intercept (c)')
    ax.set_zlabel('Loss (L)')
    ax.set_title('3D Loss Surface')

    # Redraw the plot with the updated loss surface
    fig.canvas.draw_idle()

# Attach the update function to the slider
x_slider.on_changed(update)

# Show the plot
plt.show()



