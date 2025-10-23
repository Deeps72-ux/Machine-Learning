import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from tabulate import tabulate
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation

# --- To Save Results ---

# Define output directory
output_dir = "/Users/deepanks/Desktop/coding/Artificial_intelligence/machine_learning/Processing_Single_input/QuadraticEqLearner/Output1"
os.makedirs(output_dir, exist_ok=True)

train_plot_path = os.path.join(output_dir, "training_plot.png")
test_plot_path = os.path.join(output_dir, "testing_plot.png")
# loss_plot_path = os.path.join(output_dir, "loss_surface_plot.png")

# ---- Baby machine learning model --------

class QuadraticRegression:
    def __init__(self, learning_rate=0.0001):
        self.a = 0.0
        self.b = 0.0
        self.c = 0.0
        self.learning_rate = learning_rate
        self.trace = []

    def predict(self, x):
        return self.a * x**2 + self.b * x + self.c

    def update(self, x, y_true):
        y_pred = self.predict(x)
        error = y_pred - y_true
        self.a -= self.learning_rate * error * (x ** 2)
        self.b -= self.learning_rate * error * x
        self.c -= self.learning_rate * error
        loss = self.compute_loss(x_data, y_data)
        self.trace.append((self.a, self.b, self.c, loss))  # <-- collect a,b,c,loss

    def compute_loss(self, x, y):
        y_pred = self.predict(x)
        return np.mean((y_pred - y) ** 2) / 2

    def show_equation(self):
        return f"y = {self.a:.4f} * x² + {self.b:.4f} * x + {self.c:.4f}"

# Input true slope and intercept
try:
    true_a = float(input("Enter the coefficient of x² (a) : "))
    true_b = float(input("Enter the coefficient of x (b): "))
    true_c = float(input("Enter the constant in the quadratic equation (c):"))
    print(f"Equation entered to train the model:\ny = {true_a} * x² + {true_b}*x + {true_c}")
except ValueError:
    print("Invalid input. Exiting.")
    exit()

# --- Training Phase ---

# Generate 300 training data points
x_data = np.random.uniform(-10, 10, 5000)
y_data = true_a * x_data**2 + true_b * x_data + true_c

# Train model
model = QuadraticRegression(learning_rate=0.000895)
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
plt.title("True vs Predicted Values (Training Phase) using Quadratic Regression")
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

# --- 3D Plot Setup ---
# Create a grid of values for a, b, c to simulate the varying model parameters.
a_vals = np.linspace(-10, 10, 50)
b_vals = np.linspace(-10, 10, 50)
c_vals = np.linspace(-10, 10, 50)

# Prepare a meshgrid for 3D space
A, B, C = np.meshgrid(a_vals, b_vals, c_vals)

# Define the loss function (mean squared error) based on the model's prediction
# Here we are simulating the loss surface as a function of a, b, and c
loss = np.zeros_like(A)


# Define the quadratic model loss surface
def quadratic_loss(a, b, c, x_data, y_data):
    # Compute predicted y using the model with parameters a, b, c
    y_pred = a * x_data**2 + b * x_data + c
    # Calculate MSE
    return np.mean((y_pred - y_data) ** 2) / 2

# Generate some training data
x_data = np.random.uniform(-10, 10, 1000)
y_data = true_a * x_data**2 + true_b * x_data + true_c

# Calculate the loss for each point in the grid
for i in range(len(a_vals)):
    for j in range(len(b_vals)):
        for k in range(len(c_vals)):
            loss[i, j, k] = quadratic_loss(A[i, j, k], B[i, j, k], C[i, j, k], x_data, y_data)

# --- 3D Plot --- 
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot loss surface
sc = ax.scatter(A, B, C, c=loss.flatten(), cmap='viridis', s=10)

# Mark the origin with a red 'X'
ax.scatter(0, 0, 0, color='r', s=100, label='Origin (0, 0, 0)', marker='x')

# Labels and Title
ax.set_xlabel('a (Coefficient of x²)')
ax.set_ylabel('b (Coefficient of x)')
ax.set_zlabel('c (Constant)')
ax.set_title('3D Loss Surface: Varying a, b, c')

# Add color bar to represent loss values
fig.colorbar(sc, ax=ax, label='Loss (Mean Squared Error)')

# Display the plot
plt.legend()
plt.show()

# Print final learned equation
learned_eq = model.show_equation()
print("\nFinal Learned Equation by Model:")
print(learned_eq)

# --- Testing Phase ---

# Generate 180 test data points
x_test = np.random.uniform(-20, 20, 180)
y_test_true = true_a * x_test**2 + true_b * x_test + true_c 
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
user_eq= f"y={true_a}*x² + {true_b:.4f}*x + {true_c:.4f}"

with PdfPages(pdf_path) as pdf:
    # Summary page
    plt.figure(figsize=(8.5, 11))
    plt.axis('off')
    summary_text = f"""
    Quadratic Regression Report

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
    for path in [train_plot_path, test_plot_path]:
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
