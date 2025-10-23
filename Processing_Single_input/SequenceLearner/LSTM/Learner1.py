import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

class LSTM:
    def __init__(self, input_size, hidden_size, output_size):
        """
        Initialize LSTM with input, hidden, and output dimensions.
        input_size: Number of input features
        hidden_size: Number of hidden units in LSTM cell
        output_size: Number of output units
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Initialize weights and biases
        # Forget gate
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.bf = np.zeros((hidden_size, 1))
        # Input gate
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.bi = np.zeros((hidden_size, 1))
        # Cell gate
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.bc = np.zeros((hidden_size, 1))
        # Output gate
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.bo = np.zeros((hidden_size, 1))
        # Output layer
        self.Wy = np.random.randn(output_size, hidden_size) * 0.1
        self.by = np.zeros((output_size, 1))

        # Cache for forward and backward pass
        self.cache = {}
        self.grads = {}

    def sigmoid(self, x):
        """Sigmoid activation function."""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def tanh(self, x):
        """Tanh activation function."""
        return np.tanh(x)

    def forward(self, x, h_prev, c_prev):
        """
        Forward pass for a single time step.
        x: Input at current time step (input_size, 1)
        h_prev: Previous hidden state (hidden_size, 1)
        c_prev: Previous cell state (hidden_size, 1)
        Returns: h_t, c_t, cache for backward pass
        """
        # Concatenate input and previous hidden state
        concat = np.vstack((h_prev, x))

        # Forget gate
        f_t = self.sigmoid(self.Wf @ concat + self.bf)
        # Input gate
        i_t = self.sigmoid(self.Wi @ concat + self.bi)
        # Cell gate (candidate)
        c_tilde = self.tanh(self.Wc @ concat + self.bc)
        # Output gate
        o_t = self.sigmoid(self.Wo @ concat + self.bo)

        # Cell state update
        c_t = f_t * c_prev + i_t * c_tilde
        # Hidden state update
        h_t = o_t * self.tanh(c_t)

        # Output layer
        y_t = self.Wy @ h_t + self.by

        # Store cache for backpropagation
        self.cache['h_t'] = h_t
        self.cache['c_t'] = c_t
        self.cache['c_prev'] = c_prev
        self.cache['f_t'] = f_t
        self.cache['i_t'] = i_t
        self.cache['c_tilde'] = c_tilde
        self.cache['o_t'] = o_t
        self.cache['concat'] = concat
        self.cache['h_prev'] = h_prev
        self.cache['x'] = x

        return h_t, c_t, y_t

    def backward(self, dh_next, dc_next, y_t, y_true):
        """
        Backward pass for a single time step.
        dh_next: Gradient of hidden state from next time step
        dc_next: Gradient of cell state from next time step
        y_t: Predicted output
        y_true: True output
        """
        # Gradient of loss with respect to output
        dy = y_t - y_true

        # Gradients for output layer
        self.grads['Wy'] = dy @ self.cache['h_t'].T
        self.grads['by'] = dy
        dh = self.Wy.T @ dy + dh_next

        # Gradients through output gate
        c_t = self.cache['c_t']
        o_t = self.cache['o_t']
        do = dh * self.tanh(c_t) * o_t * (1 - o_t)

        # Gradients through cell state
        dc = dh * o_t * (1 - self.tanh(c_t) ** 2) + dc_next
        dc_prev = dc * self.cache['f_t']
        df = dc * self.cache['c_prev'] * self.cache['f_t'] * (1 - self.cache['f_t'])
        di = dc * self.cache['c_tilde'] * self.cache['i_t'] * (1 - self.cache['i_t'])
        dc_tilde = dc * self.cache['i_t'] * (1 - self.cache['c_tilde'] ** 2)

        # Gradients for weights and biases
        concat = self.cache['concat']
        self.grads['Wf'] = df @ concat.T
        self.grads['bf'] = df
        self.grads['Wi'] = di @ concat.T
        self.grads['bi'] = di
        self.grads['Wc'] = dc_tilde @ concat.T
        self.grads['bc'] = dc_tilde
        self.grads['Wo'] = do @ concat.T
        self.grads['bo'] = do

        # Gradient for previous hidden state and input
        dconcat = (self.Wf.T @ df + self.Wi.T @ di + self.Wc.T @ dc_tilde + self.Wo.T @ do)
        dh_prev = dconcat[:self.hidden_size]
        # dx = dconcat[self.hidden_size:]  # Not used in this example

        return dh_prev, dc_prev

    def update_weights(self, learning_rate):
        """Update weights and biases using gradients."""
        self.Wf -= learning_rate * self.grads['Wf']
        self.bf -= learning_rate * self.grads['bf']
        self.Wi -= learning_rate * self.grads['Wi']
        self.bi -= learning_rate * self.grads['bi']
        self.Wc -= learning_rate * self.grads['Wc']
        self.bc -= learning_rate * self.grads['bc']
        self.Wo -= learning_rate * self.grads['Wo']
        self.bo -= learning_rate * self.grads['bo']
        self.Wy -= learning_rate * self.grads['Wy']
        self.by -= learning_rate * self.grads['by']

    def train(self, X, Y, epochs=100, learning_rate=0.01):
        """
        Train the LSTM on a sequence dataset.
        X: Input sequence (num_samples, timesteps, input_size)
        Y: Target sequence (num_samples, timesteps, output_size)
        """
        for epoch in range(epochs):
            total_loss = 0
            for i in range(X.shape[0]):
                h_t = np.zeros((self.hidden_size, 1))
                c_t = np.zeros((self.hidden_size, 1))
                loss = 0

                # Forward pass through time
                for t in range(X.shape[1]):
                    x_t = X[i, t].reshape(-1, 1)
                    y_true = Y[i, t].reshape(-1, 1)
                    h_t, c_t, y_t = self.forward(x_t, h_t, c_t)
                    loss += np.mean((y_t - y_true) ** 2)

                # Backward pass through time
                dh_next = np.zeros_like(h_t)
                dc_next = np.zeros_like(c_t)
                for t in reversed(range(X.shape[1])):
                    x_t = X[i, t].reshape(-1, 1)
                    y_true = Y[i, t].reshape(-1, 1)
                    _, _, y_t = self.forward(x_t, h_t, c_t)  # Recompute for cache
                    dh_next, dc_next = self.backward(dh_next, dc_next, y_t, y_true)

                # Update weights
                self.update_weights(learning_rate)
                total_loss += loss / X.shape[1]

            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss / X.shape[0]:.4f}")

# Example usage: Predict the next value in a sine wave sequence
def generate_sine_data(timesteps, num_samples):
    """Generate synthetic sine wave data."""
    X = np.zeros((num_samples, timesteps, 1))
    Y = np.zeros((num_samples, timesteps, 1))
    for i in range(num_samples):
        t = np.linspace(i * timesteps, (i + 1) * timesteps, timesteps + 1)
        sine_wave = np.sin(0.1 * t)
        X[i, :, 0] = sine_wave[:-1]
        Y[i, :, 0] = sine_wave[1:]
    return X, Y

# Parameters
input_size = 1
hidden_size = 32
output_size = 1
timesteps = 10
num_samples = 100

# Generate data
X, Y = generate_sine_data(timesteps, num_samples)

# Initialize and train LSTM
lstm = LSTM(input_size, hidden_size, output_size)
lstm.train(X, Y, epochs=100, learning_rate=0.01)


# Inference and plotting
h_t = np.zeros((hidden_size, 1))
c_t = np.zeros((hidden_size, 1))

predicted = []
true_vals = []

for t in range(timesteps):
    x_t = X[0, t].reshape(-1, 1)
    y_true = Y[0, t]
    h_t, c_t, y_t = lstm.forward(x_t, h_t, c_t)
    predicted.append(y_t.item())
    true_vals.append(y_true.item())

plt.figure(figsize=(10, 5))
plt.plot(range(timesteps), true_vals, label="True")
plt.plot(range(timesteps), predicted, label="Predicted", linestyle='--')
plt.xlabel("Time step")
plt.ylabel("Sine value")
plt.title("LSTM Prediction vs True Sine Wave")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()