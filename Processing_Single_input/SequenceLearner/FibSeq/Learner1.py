import numpy as np
import matplotlib.pyplot as plt

# --- Generate Fibonacci sequence ---
def fibonacci(n):
    seq = [1, 1]
    for _ in range(2, n):
        seq.append(seq[-1] + seq[-2])
    print("The fibanocci sequence of ",n," terms is :\n ",seq)
    return seq

# --- Training data ---
N = 80
X = np.arange(1, N + 1).reshape(-1, 1)
y = np.log(np.array(fibonacci(N)).reshape(-1, 1))  # log-scale
print(" y is ",y)

X_norm = X / N
print("X_norm = ",X_norm)
print("X is ",X)
y_max = y.max()
y_norm = y / y_max
print("y normal = ",y_norm)

# --- Neural Network ---
class SimpleNN:
    def __init__(self):
        self.W1 = np.random.randn(1, 32) * 0.1
        self.b1 = np.zeros((1, 32))
        self.W2 = np.random.randn(32, 1) * 0.1
        self.b2 = np.zeros((1, 1))

    def relu(self, x):
        return np.maximum(0, x)

    def relu_deriv(self, x):
        return (x > 0).astype(float)

    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return self.z2

    def backward(self, x, y_true, y_pred, lr=0.001):
        dz2 = y_pred - y_true
        dW2 = self.a1.T @ dz2
        db2 = dz2.sum(axis=0, keepdims=True)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.relu_deriv(self.z1)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        # Gradient clipping to avoid explosion
        max_grad = 5.0
        for grad in [dW1, dW2, db1, db2]:
            np.clip(grad, -max_grad, max_grad, out=grad)

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

# --- Train model ---
model = SimpleNN()
epochs = 5000

for epoch in range(epochs):
    y_pred = model.forward(X_norm)
    model.backward(X_norm, y_norm, y_pred)

    if epoch % 500 == 0:
        loss = np.mean((y_pred - y_norm) ** 2)
        print(f"Epoch {epoch}, Loss: {loss:.6f}")


# Predict and denormalize
N = 50
X = np.arange(1, N + 1).reshape(-1, 1)
y = np.log(np.array(fibonacci(N)).reshape(-1, 1))  # log-scale

X_norm = X / N
print("X_norm = ",X_norm)
print("X = ",X)
y_max = y.max()
y_norm = y / y_max
y_pred = model.forward(X_norm)
y_pred_fib = np.exp(y_pred * y_max)

# Actual Fibonacci values
actual_fib = fibonacci(N)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(X.flatten(), actual_fib, label='Actual Fibonacci', marker='o')
plt.plot(X.flatten(), y_pred_fib.flatten(), label='Predicted', marker='x')
plt.title("Fibonacci Approximation using Manual Neural Network")
plt.xlabel("n")
plt.ylabel("f(n)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# --- User interaction loop ---
print("\n--- Fibonacci Approximator ---")
print("Enter a positive integer n to get f(n) ≈ Fibonacci(n)")
print("Type 'exit' or 'quit' to stop.\n")

while True:
    user_input = input("n = ").strip().lower()
    if user_input in ['exit', 'quit']:
        print("👋 Goodbye!")
        break

    try:
        n = int(user_input)
        if n <= 0:
            raise ValueError("Must be a positive integer.")

        x_input = np.array([[n]]) / N
        y_out = model.forward(x_input)
        pred = np.exp(y_out[0][0] * y_max)  # un-log and un-normalize

        if np.isnan(pred) or np.isinf(pred):
            raise ValueError("Prediction was unstable (NaN/Inf)")

        print(f"✅ f({n}) ≈ {int(round(pred))}\n")
    except Exception as e:
        print(f"❌ Invalid input: {e}\n")
