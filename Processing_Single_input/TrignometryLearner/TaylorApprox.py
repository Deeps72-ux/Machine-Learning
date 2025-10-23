import numpy as np
import matplotlib.pyplot as plt
import math

def taylor_sin(x, terms=50):
    sin_approx = np.zeros_like(x, dtype=np.float64)
    for n in range(terms):
        coeff = (-1)**n
        numerator = x**(2*n + 1)
        denominator = math.factorial(2*n + 1)
        sin_approx += coeff * numerator / denominator
    return sin_approx

# Define the x range
x = np.linspace(-8*np.pi, 8*np.pi, 1000)

# Calculate true sin(x)
true_sin = np.sin(x)

# Calculate Taylor approximation
approx_sin = taylor_sin(x, terms=50)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(x, true_sin, label='True sin(x)', color='blue', linewidth=2)
plt.plot(x, approx_sin, label='Taylor Approximation (50 terms)', linestyle='--', color='red')
plt.title('Taylor Series Approximation of sin(x)')
plt.xlabel('x')
plt.ylabel('sin(x)')
plt.legend()
plt.grid(True)
plt.show()
