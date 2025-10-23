import matplotlib.pyplot as plt

class QuadraticRegression:
    def __init__(self, learning_rate=0.01):
        self.a = 0.0
        self.b = 0.0
        self.c = 0.0
        self.learning_rate = learning_rate

    def predict(self, x):
        return self.a * x**2 + self.b * x + self.c

    def update(self, x, y_true):
        y_pred = self.predict(x)
        error = y_pred - y_true

        # Gradient descent update
        self.a -= self.learning_rate * error * (x ** 2)
        self.b -= self.learning_rate * error * x
        self.c -= self.learning_rate * error

    def show_equation(self):
        return f"y = {self.a:.4f} * x² + {self.b:.4f} * x + {self.c:.4f}"

# Interactive Training Loop
model = QuadraticRegression(learning_rate=0.01)

x_data = []
y_true_data = []
y_pred_data = []

print("Quadratic Regression Interactive Trainer")
print("Type 'exit' to stop the training.\n")

while True:
    try:
        x_input = input("Enter input x: ")
        if x_input.lower() == 'exit':
            break

        x = float(x_input)
        y_pred = model.predict(x)
        print(f"Predicted y: {y_pred:.4f}")

        y_true_input = input("Enter true y: ")
        if y_true_input.lower() == 'exit':
            break

        y_true = float(y_true_input)
        model.update(x, y_true)
        model.show_equation()
        print("Learning rate is ", model.learning_rate)
        print("\n--- Next Iteration ---\n")

        # Store data for plotting
        x_data.append(x)
        y_true_data.append(y_true)
        y_pred_data.append(model.predict(x))  # Updated prediction after model update

    except ValueError:
        print("Invalid input. Please enter numerical values.\n")

# Plotting
plt.scatter(x_data, y_true_data, color='blue', label='True Data Points')
plt.plot(x_data, y_pred_data, color='red', label='Predicted Line (model fit)')
plt.title("Quadratic Regression Fit")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()
