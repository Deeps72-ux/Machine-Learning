import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# Activation Functions
# -------------------------

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

# -------------------------
# Initialize Parameters
# -------------------------

def initialize_parameters(input_dim=1, hidden1=64, hidden2=64, output_dim=1):
    # He initialization for ReLU
    W1 = np.random.randn(input_dim, hidden1) * np.sqrt(2 / input_dim)
    b1 = np.zeros((1, hidden1))

    W2 = np.random.randn(hidden1, hidden2) * np.sqrt(2 / hidden1)
    b2 = np.zeros((1, hidden2))

    W3 = np.random.randn(hidden2, output_dim) * np.sqrt(2 / hidden2)
    b3 = np.zeros((1, output_dim))

    return W1, b1, W2, b2, W3, b3

# -------------------------
# Forward Pass
# -------------------------

def forward(X, W1, b1, W2, b2, W3, b3):
    Z1 = X @ W1 + b1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2
    A2 = relu(Z2)

    Z3 = A2 @ W3 + b3  # Linear output

    return Z1, A1, Z2, A2, Z3

# -------------------------
# Loss
# -------------------------

def compute_loss(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)

# -------------------------
# Backward Pass
# -------------------------

def backward(X, y, Z1, A1, Z2, A2, Z3, W2, W3):
    m = X.shape[0]

    dZ3 = (Z3 - y) / m
    dW3 = A2.T @ dZ3
    db3 = np.sum(dZ3, axis=0, keepdims=True)

    dA2 = dZ3 @ W3.T
    dZ2 = dA2 * relu_derivative(Z2)
    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * relu_derivative(Z1)
    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2, dW3, db3

# -------------------------
# Update
# -------------------------

def update(W1, b1, W2, b2, W3, b3,
           dW1, db1, dW2, db2, dW3, db3,
           lr):

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2
    W3 -= lr * dW3
    b3 -= lr * db3

    return W1, b1, W2, b2, W3, b3

# -------------------------
# Training Function
# -------------------------

def train_function(target_function,
                   x_range=(-5, 5),
                   epochs=2000,
                   batch_size=64,
                   lr=0.001):

    # Generate training data
    X = np.linspace(x_range[0], x_range[1], 5000).reshape(-1, 1)
    y = target_function(X)

    # Normalize input and output
    X_mean, X_std = X.mean(), X.std()
    y_mean, y_std = y.mean(), y.std()

    X_norm = (X - X_mean) / X_std
    y_norm = (y - y_mean) / y_std

    W1, b1, W2, b2, W3, b3 = initialize_parameters()

    for epoch in range(epochs):

        perm = np.random.permutation(len(X_norm))
        X_shuff = X_norm[perm]
        y_shuff = y_norm[perm]

        for i in range(0, len(X_norm), batch_size):
            Xb = X_shuff[i:i+batch_size]
            yb = y_shuff[i:i+batch_size]

            Z1, A1, Z2, A2, Z3 = forward(Xb, W1, b1, W2, b2, W3, b3)

            dW1, db1, dW2, db2, dW3, db3 = backward(
                Xb, yb, Z1, A1, Z2, A2, Z3, W2, W3
            )

            W1, b1, W2, b2, W3, b3 = update(
                W1, b1, W2, b2, W3, b3,
                dW1, db1, dW2, db2, dW3, db3,
                lr
            )

        if (epoch+1) % 200 == 0:
            _, _, _, _, pred = forward(X_norm, W1, b1, W2, b2, W3, b3)
            loss = compute_loss(pred, y_norm)
            print(f"Epoch {epoch+1}, Loss: {loss:.6f}")

    print("\nLearned Parameters:\n")
    print("Layer 1 Weights (W1):\n", W1)
    print("Layer 1 Bias (b1):\n", b1)

    print("\nLayer 2 Weights (W2):\n", W2)
    print("Layer 2 Bias (b2):\n", b2)

    print("\nOutput Layer Weights (W3):\n", W3)
    print("Output Layer Bias (b3):\n", b3)

    # Return trained model and normalization parameters
    return (W1, b1, W2, b2, W3, b3,
            X_mean, X_std,
            y_mean, y_std)

# -------------------------
# Testing / Plotting
# -------------------------

def test_and_plot(model, target_function, x_range=(-5, 5)):
    W1, b1, W2, b2, W3, b3, X_mean, X_std, y_mean, y_std = model

    X_test = np.linspace(x_range[0], x_range[1], 1000).reshape(-1, 1)
    y_true = target_function(X_test)

    X_norm = (X_test - X_mean) / X_std
    _, _, _, _, y_pred_norm = forward(X_norm, W1, b1, W2, b2, W3, b3)
    y_pred = y_pred_norm * y_std + y_mean

    plt.plot(X_test, y_true, label="True Function")
    plt.plot(X_test, y_pred, label="NN Approximation")
    plt.legend()
    plt.grid()
    plt.show()

# -------------------------
# Choose Any Function
# -------------------------

# Example 1:
# target = lambda x: np.sin(x)

# Example 2:
# target = lambda x: 2*x + 5

# Example 3:
# target = lambda x: x**2

# Example 4:
target = lambda x: x**3+x**2

model = train_function(target, x_range=(-5, 5))
test_and_plot(model, target, x_range=(-5, 5))
