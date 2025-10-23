#y=(tanh(tanh(x.W_1+b_1)W_2+b_2))W_3+b_3
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.font_manager as fm

import os

# Define output directory to store the result PDF
output_dir = "/Users/deepanks/Desktop/coding/Artificial_intelligence/machine_learning/Processing_Single_input/TrignometryLearner/Output1/"
os.makedirs(output_dir, exist_ok=True)

# pdf_path = os.path.join(output_dir,"NN_Report.pdf")
def write_text_to_pdf(pdf, title, sections, fontsize=10, heading_fontsize=12):
    def new_page():
        fig = plt.figure(figsize=(11.7, 8.3))  # A4 landscape
        plt.axis('off')
        return fig

    y_start = 0.95
    line_spacing = 0.035
    bottom_margin = 0.05

    fig = new_page()
    y = y_start

    fig.text(0.02, y, title, fontsize=heading_fontsize + 2, weight='bold')
    y -= line_spacing * 2

    for heading, content in sections.items():
        content_lines = content.strip().split('\n')

        # Reserve space: heading + lines + section gap
        required_space = line_spacing * (1 + len(content_lines) + 0.5)
        if y - required_space < bottom_margin:
            pdf.savefig(fig)
            plt.close(fig)
            fig = new_page()
            y = y_start

            # Reprint the title if you want (optional)
            # fig.text(0.02, y, title, fontsize=heading_fontsize + 2, weight='bold')
            # y -= line_spacing * 2

        # fig.text(0.02, y, heading, fontsize=heading_fontsize, weight='bold')
        y -= line_spacing

        for i, line in enumerate(content_lines):
            if y - line_spacing < bottom_margin:
                pdf.savefig(fig)
                plt.close(fig)
                fig = new_page()
                y = y_start

            # Optional: Reprint heading at top of new page if you want
            # if i == 0 or reprint_heading_on_split:
            if i == 0:
                fig.text(0.02, y, heading, fontsize=heading_fontsize, weight='bold')
                y -= line_spacing

            fig.text(0.03, y, line, fontsize=fontsize)
            y -= line_spacing


        y -= line_spacing * 0.5  # Extra gap after section

    pdf.savefig(fig)
    plt.close(fig)


# Activation function: tanh and its derivative
def tanh(x,plot=False):
    if plot:
        # Generate a range of x values for plotting
        x_vals = np.linspace(-5, 5, 100)
        y_vals = np.tanh(x_vals)  # Compute tanh for these x values
        
        # Plot tanh(x) for the range of x_vals
        plt.figure(figsize=(6, 4))
        plt.plot(x_vals, y_vals, label='tanh(x)', color='blue')
        plt.title('tanh(x) Activation Function')
        plt.xlabel('x')
        plt.ylabel('tanh(x)')
        plt.grid(True)
        plt.legend()
        plt.show()

    return np.tanh(x)

def tanh_derivative(x,plot=False):
    if plot:
        x_vals = np.linspace(-5, 5, 400)
        y_vals = 1.0 - np.tanh(x_vals) ** 2
        plt.figure(figsize=(6, 4))
        plt.plot(x_vals, y_vals, label="tanh'(x)", color='red')
        plt.title('Derivative of tanh(x)')
        plt.xlabel('x')
        plt.ylabel("tanh'(x)")
        plt.grid(True)
        plt.legend()
        plt.show()
    return 1.0 - np.tanh(x)**2

# Initialize weights and biases
def initialize_parameters():
    # np.random.seed(0)
    # implementing Xavier initialization for tanh
    W1 = np.random.randn(1, 25) *  np.sqrt(1 / 1)
    b1 = np.zeros((1, 25))
    W2 = np.random.randn(25, 25) * np.sqrt(1 / 25)
    b2 = np.zeros((1, 25))
    W3 = np.random.randn(25, 1) * np.sqrt(1 / 25)
    b3 = np.zeros((1, 1))
    return W1, b1, W2, b2, W3, b3

# Forward pass
def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = X @ W1 + b1
    A1 = tanh(Z1)

    Z2 = A1 @ W2 + b2
    A2 = tanh(Z2)

    Z3 = A2 @ W3 + b3   

    return Z1, A1, Z2, A2, Z3

# Mean squared error loss
def compute_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

# Backward pass
def backward(X, y_true, Z1, A1, Z2, A2, Z3, W1, W2, W3):
    m = X.shape[0]
    dL_dZ3 = (Z3 - y_true)/m # actually it should be done after each x. So we divide by m as else it would be large
    dL_dW3 = A2.T @ dL_dZ3 # dZ3 @ A2 and dZ3 @ A2.T are giving valueError:matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 16 is different from 1)
    dL_db3 = np.sum(dL_dZ3, axis=0, keepdims=True)

    dL_dA2 = dL_dZ3 @ W3.T
    dL_dZ2 = dL_dA2 * tanh_derivative(Z2)
    dL_dW2 = A1.T @ dL_dZ2
    dL_db2 = np.sum(dL_dZ2, axis=0, keepdims=True)

    dL_dA1 = dL_dZ2 @ W2.T
    dL_dZ1 = dL_dA1 * tanh_derivative(Z1)
    dL_dW1 = X.T @ dL_dZ1
    dL_db1 = np.sum(dL_dZ1, axis=0, keepdims=True)

    return dL_dW1, dL_db1, dL_dW2, dL_db2, dL_dW3, dL_db3

# Update parameters
def update_parameters(W1, b1, W2, b2, W3, b3, dL_dW1, dL_db1, dL_dW2, dL_db2, dL_dW3, dL_db3, learning_rate):
    #update first layer
    W1 -= learning_rate * dL_dW1
    b1 -= learning_rate * dL_db1
    #update second layer
    W2 -= learning_rate * dL_dW2
    b2 -= learning_rate * dL_db2
    #update third layer
    W3 -= learning_rate * dL_dW3
    b3 -= learning_rate * dL_db3
    #return updated values
    return W1, b1, W2, b2, W3, b3

# ------  MAIN FLOW ----------
# Generate 200 training samples
# np.random.seed(0)
X_train = np.random.uniform(low=-3*np.pi, high=3*np.pi, size=(5000, 1))
y_train = np.sin(X_train)

# Initialize parameters
W1, b1, W2, b2, W3, b3 = initialize_parameters()

#Display the initial state of the neural network


# Training parameters
epochs = 1500
batch_size = 16
learning_rate = 0.01

initial_sections = {
    "Weights of Layer 1 (W1):": np.array2string(W1, separator=', '),
    "Bias of Layer 1 (b1):": np.array2string(b1, separator=', ',precision=1, floatmode='fixed'),
    "Weights of Layer 2 (W2):": np.array2string(W2, separator=', '),
    "Bias of Layer 2 (b2):": np.array2string(b2, separator=', ',precision=1, floatmode='fixed'),
    "Weights of Output Layer (W3):": np.array2string(W3, separator=', '),
    "Bias of Output Layer (b3):": np.array2string(b3, separator=', ',precision=1, floatmode='fixed')
}
initial_pdf_path = os.path.join(output_dir, "NN_Report_Initial.pdf")
# Save Initial Report
with PdfPages("Output1/NN_Report_Initial.pdf") as pdf:
    write_text_to_pdf(pdf, "Neural Network Initial State", initial_sections)


print("The initial neural network : \n")
print(W1,"\n",b1,'\n',W2,'\n',b2,'\n',W3,'\n',b3,'\n')

print(f"PDF report saved at: {initial_pdf_path}")


# Training loop
for epoch in range(epochs):
    permutation = np.random.permutation(X_train.shape[0])
    X_train_shuffled = X_train[permutation]
    y_train_shuffled = y_train[permutation]

    # print("Starting the training loop")
    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]

        # Forward pass
        Z1, A1, Z2, A2, Z3 = forward(X_batch, W1, b1, W2, b2, W3, b3)

        # Compute loss (optional: you can print it)
        loss = compute_loss(Z3, y_batch)

        # Backward pass
        dW1, db1, dW2, db2, dW3, db3 = backward(X_batch, y_batch, Z1, A1, Z2, A2, Z3, W1, W2, W3)

        # Update parameters
        W1, b1, W2, b2, W3, b3 = update_parameters(W1, b1, W2, b2, W3, b3, dW1, db1, dW2, db2, dW3, db3, learning_rate)

    # (Optional) Print loss every 50 epochs
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss:.6f}")

#Display the final state of the neural network
print("The final neural network state : \n")
print(W1,"\n",b1,'\n',W2,'\n',b2,'\n',W3,'\n',b3,'\n')

final_pdf_path = os.path.join(output_dir, "NN_Report_Final.pdf")

final_sections = {
    "Learning Rate:": str(learning_rate),
    "Epochs:": str(epochs),
    "Weights of Layer 1 (W1):": np.array2string(W1,separator=', '),
    "Bias of Layer 1 (b1):": np.array2string(b1,separator=', '),
    "Weights of Layer 2 (W2):": np.array2string(W2,separator=', '),
    "Bias of Layer 2 (b2):": np.array2string(b2,separator=', '),
    "Weights of Output Layer (W3):": np.array2string(W3,separator=', '),
    "Bias of Output Layer (b3):": np.array2string(b3,separator=', ')
}

# Save Final Report
with PdfPages("Output1/NN_Report_Final.pdf") as pdf:
    write_text_to_pdf(pdf, "Neural Network Final State", final_sections)

print(f"PDF report saved at: {final_pdf_path}")


# Testing
X_test = np.linspace(-6*np.pi, 6*np.pi, 900).reshape(-1, 1)
y_test = np.sin(X_test)
_, _, _, _, y_pred = forward(X_test, W1, b1, W2, b2, W3, b3)

# Plot the results
""" plt.plot(X_test, y_test, label='True $\sin(x)$')
plt.plot(X_test, y_pred, label='NN Approximation')
plt.grid()
plt.legend()
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.title("Trigonometric Function Approximator (Manual NN)")
plt.show() """

# Assuming X_test, y_test, y_pred are defined
# Prompt user for plot options
show_true_plot = input("Show the True sin(x) plot? (y/n): ").strip().lower() == 'y'
show_nn_plot = input("Show the Neural Network approximation plot? (y/n): ").strip().lower() == 'y'

# Check if at least one plot is selected
if not (show_true_plot or show_nn_plot):
    print("No plots selected. Exiting.")
    exit()

# Create the plot
plt.figure()
if show_true_plot:
    plt.plot(X_test, y_test, label='True $\sin(x)$')
if show_nn_plot:
    plt.plot(X_test, y_pred, label='NN Approximation')

plt.grid()
plt.legend()
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.title("Trigonometric Function Approximator (Manual NN)")
plt.show()



