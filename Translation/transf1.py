import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# ----------------------
# Utility Functions
# ----------------------
def softmax(x, axis=-1):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def gelu(x):
    return x * 0.5 * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))

# ----------------------
# Positional Encoding
# ----------------------
class PositionalEncoding:
    def __init__(self, d_model, max_len=5000):
        pe = np.zeros((max_len, d_model))
        position = np.arange(0, max_len).reshape(-1, 1)
        div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = pe

    def get_pe(self, seq_len):
        return self.pe[:seq_len, :]

# ----------------------
# Layer Normalization (Fixed)
# ----------------------
class LayerNorm:
    def __init__(self, d_model, eps=1e-6):
        """Initialize layer normalization."""
        self.eps = eps
        self.gamma = np.ones((1, 1, d_model))  # Fixed shape
        self.beta = np.zeros((1, 1, d_model))  # Fixed shape

    def __call__(self, x):
        """Apply layer normalization."""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta

# ----------------------
# Multi-Head Self-Attention
# ----------------------
class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.W_k = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.W_v = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.W_o = np.random.randn(d_model, d_model) / np.sqrt(d_model)

    def __call__(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        Q = np.matmul(x, self.W_q).reshape(batch_size, seq_len, self.num_heads, self.d_k)
        K = np.matmul(x, self.W_k).reshape(batch_size, seq_len, self.num_heads, self.d_k)
        V = np.matmul(x, self.W_v).reshape(batch_size, seq_len, self.num_heads, self.d_k)
        Q = Q.transpose(0, 2, 1, 3)
        K = K.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)
        if mask is not None:
            scores += mask * -1e9
        attn_weights = softmax(scores, axis=-1)
        attn_output = np.matmul(attn_weights, V)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, d_model)
        output = np.matmul(attn_output, self.W_o)
        return output, attn_weights

# ----------------------
# Feedforward Layer
# ----------------------
class FeedForward:
    def __init__(self, d_model, d_ff):
        self.W_1 = np.random.randn(d_model, d_ff) / np.sqrt(d_model)
        self.b_1 = np.zeros((1, d_ff))
        self.W_2 = np.random.randn(d_ff, d_model) / np.sqrt(d_ff)
        self.b_2 = np.zeros((1, d_model))

    def __call__(self, x):
        x = np.matmul(x, self.W_1) + self.b_1
        x = gelu(x)
        x = np.matmul(x, self.W_2) + self.b_2
        return x

# ----------------------
# Transformer Encoder Layer
# ----------------------
class EncoderLayer:
    def __init__(self, d_model, num_heads, d_ff):
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)

    def __call__(self, x, mask=None):
        attn_output, attn_weights = self.mha(x, mask)
        x = self.norm1(x + attn_output)
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        return x, attn_weights

# ----------------------
# Transformer Encoder
# ----------------------
class TransformerEncoder:
    def __init__(self, num_layers, d_model, num_heads, d_ff):
        self.layers = [EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)]
        self.norm = LayerNorm(d_model)

    def __call__(self, x, mask=None):
        attn_weights = []
        for layer in self.layers:
            x, weights = layer(x, mask)
            attn_weights.append(weights)
        x = self.norm(x)
        return x, attn_weights

# ----------------------
# Transformer Model
# ----------------------
class Transformer:
    def __init__(self, vocab_size, num_layers, d_model, num_heads, d_ff, max_len=5000):
        self.d_model = d_model
        self.embedding = np.random.randn(vocab_size, d_model) / np.sqrt(d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.encoder = TransformerEncoder(num_layers, d_model, num_heads, d_ff)
        self.output_layer = np.random.randn(d_model, vocab_size) / np.sqrt(d_model)
        self.output_bias = np.zeros((1, vocab_size))

    def __call__(self, x, mask=None):
        x = self.embedding[x] * np.sqrt(self.d_model)
        x += self.pos_encoding.get_pe(x.shape[1])[np.newaxis, :, :]
        x, attn_weights = self.encoder(x, mask)
        logits = np.matmul(x, self.output_layer) + self.output_bias
        return logits, attn_weights

# ----------------------
# Training Utilities
# ----------------------
def generate_data(batch_size, seq_len, vocab_size):
    x = np.random.randint(0, vocab_size, (batch_size, seq_len))
    y = x.copy()
    return x, y

def compute_loss(logits, targets):
    batch_size, seq_len, vocab_size = logits.shape
    logits = logits.reshape(-1, vocab_size)
    targets = targets.reshape(-1)
    probs = softmax(logits)
    log_probs = np.log(probs + 1e-9)
    loss = -np.mean(log_probs[np.arange(log_probs.shape[0]), targets])
    return loss

def compute_accuracy(logits, targets):
    preds = np.argmax(logits, axis=-1)
    return np.mean(preds == targets)

# ----------------------
# Training Loop
# ----------------------
def train(model, num_epochs, batch_size, seq_len, vocab_size, lr=0.001):
    losses = []
    accuracies = []
    for epoch in range(num_epochs):
        x, y = generate_data(batch_size, seq_len, vocab_size)
        logits, _ = model(x)
        loss = compute_loss(logits, y)
        acc = compute_accuracy(logits, y)
        grad_logits = softmax(logits) - np.eye(vocab_size)[y].reshape(logits.shape)
        grad_output_layer = np.matmul(
            model.encoder.layers[-1].norm2(model.encoder.layers[-1].ffn(model.encoder.layers[-1].norm1(x)).reshape(-1, model.d_model)).T,
            grad_logits.reshape(-1, vocab_size)
        )
        model.output_layer -= lr * grad_output_layer
        model.output_bias -= lr * np.mean(grad_logits, axis=(0, 1), keepdims=True)
        losses.append(loss)
        accuracies.append(acc)
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss:.4f}, Accuracy: {acc:.4f}")
    return losses, accuracies

# ----------------------
# Plotting
# ----------------------
def plot_metrics(losses, accuracies):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(losses, label='Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(accuracies, label='Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.show()

# ----------------------
# Main Execution
# ----------------------
if __name__ == "__main__":
    vocab_size = 10
    num_layers = 2
    d_model = 64
    num_heads = 4
    d_ff = 128
    seq_len = 10
    batch_size = 32
    num_epochs = 100
    lr = 0.001
    model = Transformer(vocab_size, num_layers, d_model, num_heads, d_ff, max_len=seq_len)
    losses, accuracies = train(model, num_epochs, batch_size, seq_len, vocab_size, lr)
    plot_metrics(losses, accuracies)