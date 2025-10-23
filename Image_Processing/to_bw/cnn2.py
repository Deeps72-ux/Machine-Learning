import numpy as np
from PIL import Image

# Helper Functions
def rgb_to_grayscale(image):
    """Convert RGB image to grayscale using standard formula for reference."""
    return np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])

def sigmoid(x):
    """Sigmoid activation function."""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    """Derivative of sigmoid for backpropagation."""
    sig = sigmoid(x)
    return sig * (1 - sig)

def convolve2d(image, kernel, stride=1, padding=1):
    """Perform 2D convolution on a single channel with padding."""
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    output_height = (img_height - kernel_height + 2 * padding) // stride + 1
    output_width = (img_width - kernel_width + 2 * padding) // stride + 1
    output = np.zeros((output_height, output_width))

    # Add padding
    padded_image = np.pad(image, padding, mode='constant')

    # Convolution
    for i in range(0, img_height - kernel_height + 2 * padding + 1, stride):
        for j in range(0, img_width - kernel_width + 2 * padding + 1, stride):
            window = padded_image[i:i + kernel_height, j:j + kernel_width]
            output[i // stride, j // stride] = np.sum(window * kernel)
    return output

def convolve_rgb(image, kernels, stride=1, padding=1):
    """Apply convolution to each RGB channel and sum to produce one output channel."""
    channels = [convolve2d(image[:, :, c], kernels[c], stride, padding) for c in range(3)]
    return sum(channels)

# CNN Class
class SimpleCNN:
    def __init__(self, kernel_size=3, learning_rate=0.00001):
        """Initialize CNN with a 3x3 kernel for each RGB channel."""
        self.kernel_size = kernel_size
        self.learning_rate = learning_rate
        # Initialize kernels closer to grayscale weights
        base_weights = np.array([0.2989, 0.5870, 0.1140]) / 9  # Spread over 3x3
        self.kernels = [np.ones((kernel_size, kernel_size)) * base_weights[i] for i in range(3)]
        self.bias = 0.0

    def forward(self, image):
        """Forward pass: convolve RGB image and apply sigmoid."""
        conv_output = convolve_rgb(image, self.kernels, stride=1, padding=1)
        output = conv_output + self.bias
        output = sigmoid(output)
        return output, conv_output

    def backward(self, image, output, conv_output, target):
        """Backward pass: compute gradients and update weights."""
        # Compute gradient of loss w.r.t. output (MSE loss)
        error = output - target
        d_output = error * sigmoid_derivative(conv_output)

        # Gradient for bias
        d_bias = np.sum(d_output)
        # Clip bias gradient
        d_bias = np.clip(d_bias, -1, 1)

        # Gradient for kernels
        d_kernels = [np.zeros_like(k) for k in self.kernels]
        img_height, img_width = image.shape[:2]
        padding = 1
        padded_image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), mode='constant')

        for c in range(3):
            for i in range(img_height):
                for j in range(img_width):
                    window = padded_image[i:i + self.kernel_size, j:j + self.kernel_size, c]
                    d_kernels[c] += d_output[i, j] * window
            # Clip kernel gradients
            d_kernels[c] = np.clip(d_kernels[c], -1, 1)

        # Debug: Print gradient magnitudes
        grad_mags = [np.abs(d_k).max() for d_k in d_kernels]
        print(f"Gradient magnitudes: R={grad_mags[0]:.4f}, G={grad_mags[1]:.4f}, B={grad_mags[2]:.4f}")

        # Update kernels and bias
        for c in range(3):
            self.kernels[c] -= self.learning_rate * d_kernels[c]
        self.bias -= self.learning_rate * d_bias

    def train(self, image, target, epochs=50):
        """Train the CNN to convert RGB to grayscale."""
        for epoch in range(epochs):
            # Forward pass
            output, conv_output = self.forward(image)
            # Compute loss (MSE)
            loss = np.mean((output - target) ** 2)
            # Debug: Print min/max of convolution output, final output, and kernels
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")
            print(f"Conv output range: min={conv_output.min():.4f}, max={conv_output.max():.4f}")
            print(f"Output range: min={output.min():.4f}, max={output.max():.4f}")
            print(f"Kernel sums: R={self.kernels[0].sum():.4f}, G={self.kernels[1].sum():.4f}, B={self.kernels[2].sum():.4f}")
            # Backward pass
            self.backward(image, output, conv_output, target)
        return output

# Load and preprocess image
def load_image(image_path, size=(64, 64)):
    """Load and resize image, normalize to [0, 1]."""
    img = Image.open(image_path).resize(size)
    img_array = np.array(img) / 255.0
    return img_array

def save_image(array, output_path):
    """Save grayscale image with proper scaling."""
    # Normalize to [0, 255] for saving
    array = (array - array.min()) / (array.max() - array.min() + 1e-8) * 255
    array = array.astype(np.uint8)
    Image.fromarray(array, mode='L').save(output_path)

# Main execution
if __name__ == "__main__":
    # Load sample image
    image_path = "images/witch.jpg"  # Replace with your image path
    img = load_image(image_path)
    print(f"Input image shape: {img.shape}")

    # Generate target grayscale image
    target = rgb_to_grayscale(img) / 255.0  # Normalize to [0, 1]
    print(f"Target shape: {target.shape}")

    # Initialize and train CNN
    cnn = SimpleCNN(kernel_size=3, learning_rate=0.00001)
    final_output = cnn.train(img, target, epochs=50)

    # Save output image
    save_image(final_output, "output/output_grayscale2.jpg")
    print(f"Output image shape: {final_output.shape}")