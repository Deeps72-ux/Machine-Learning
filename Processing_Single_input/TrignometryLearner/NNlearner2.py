import numpy as np
import matplotlib.pyplot as plt

# Define activation functions and their derivatives
class Activation:
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    @staticmethod
    def sigmoid_derivative(x):
        sig = Activation.sigmoid(x)
        return sig * (1 - sig)

# Neural network class
class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01):
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        self.W1 = np.random.randn(input_size, hidden_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size)
        self.b2 = np.zeros((1, output_size))
    
    def forward(self, X):
        # Save input
        self.X = X
        
        # Input to hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = Activation.sigmoid(self.z1)
        
        # Hidden to output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.output = self.z2  # No activation in output layer (linear)
        
        return self.output
    
    def backward(self, y_true):
        m = y_true.shape[0]  # Number of samples
        
        # Calculate loss gradient w.r.t output
        d_loss_output = 2 * (self.output - y_true) / m
        
        # Gradients for W2 and b2
        dW2 = np.dot(self.a1.T, d_loss_output)
        db2 = np.sum(d_loss_output, axis=0, keepdims=True)
        
        # Propagate to hidden layer
        d_hidden = np.dot(d_loss_output, self.W2.T) * Activation.sigmoid_derivative(self.z1)
        
        # Gradients for W1 and b1
        dW1 = np.dot(self.X.T, d_hidden)
        db1 = np.sum(d_hidden, axis=0, keepdims=True)
        
        # Update parameters
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def train(self, X, y, epochs=1000):
        for epoch in range(epochs):
            y_pred = self.forward(X)
            self.backward(y)
            
            if epoch % 100 == 0:
                loss = np.mean((y_pred - y) ** 2)
                print(f"Epoch {epoch} - Loss: {loss:.6f}")
    
    def predict(self, X):
        return self.forward(X)

# Main program
def main():
    # Generate training data
    X_train = np.linspace(-2 * np.pi, 2 * np.pi, 1000).reshape(-1, 1)
    y_train = np.sin(X_train)  # Change this to cos(X_train) or tan(X_train) if you want
    
    # Initialize the model
    model = SimpleNeuralNetwork(input_size=1, hidden_size=10, output_size=1, learning_rate=0.01)
    
    # Train the model
    model.train(X_train, y_train, epochs=1000)
    
    # Testing and plotting
    X_test = np.linspace(-2 * np.pi, 2 * np.pi, 1000).reshape(-1, 1)
    y_true = np.sin(X_test)
    y_pred = model.predict(X_test)
    
    plt.plot(X_test, y_true, label="True sin(x)")
    plt.plot(X_test, y_pred, label="Predicted", linestyle="--")
    plt.legend()
    plt.title("Simple Neural Network Learning sin(x)")
    plt.xlabel("x (radians)")
    plt.ylabel("sin(x)")
    plt.grid(True)
    plt.show()
    
    # Interactive testing
    while True:
        user_input = input("Enter angle in radians (or 'exit' to quit): ")
        if user_input.lower() in ['exit', 'quit']:
            break
        try:
            x_value = float(user_input)
            prediction = model.predict(np.array([[x_value]]))
            print(f"Predicted sin({x_value}): {prediction[0][0]:.6f}")
        except:
            print("Please enter a valid number.")

# Entry point
if __name__ == "__main__":
    main()
