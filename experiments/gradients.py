"""Run with python -m experiments.gradients. Both experiments use NumPy only."""
import numpy as np


def linear_regression():
    x = np.linspace(-1, 1, 41)
    y = 2 * x + 1
    w = b = 0.0
    initial = np.mean((w * x + b - y) ** 2)
    for _ in range(200):
        residual = w * x + b - y
        w -= 0.1 * 2 * np.mean(residual * x)
        b -= 0.1 * 2 * np.mean(residual)
    final = np.mean((w * x + b - y) ** 2)
    assert final < 1e-8
    print(f"Linear regression: w={w:.5f}, b={b:.5f}, MSE {initial:.5f} -> {final:.3g}")


def backpropagation():
    x = np.array([[0.1, 0.5], [-0.2, 0.3]])
    y = np.eye(2)
    rng = np.random.default_rng(21)
    w1 = rng.normal(size=(2, 3))
    w2 = rng.normal(size=(3, 2))

    def forward():
        hidden = np.tanh(x @ w1)
        logits = hidden @ w2
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.sum(y * np.log(probabilities)) / len(y)
        return hidden, probabilities, loss

    hidden, probabilities, _ = forward()
    delta = (probabilities - y) / len(y)
    gradients = (x.T @ ((delta @ w2.T) * (1 - hidden ** 2)), hidden.T @ delta)
    errors = []
    for weights, gradient in zip((w1, w2), gradients):
        for index in np.ndindex(weights.shape):
            original = weights[index]
            weights[index] = original + 1e-5
            plus = forward()[2]
            weights[index] = original - 1e-5
            minus = forward()[2]
            weights[index] = original
            errors.append(abs((plus - minus) / 2e-5 - gradient[index]))
    assert max(errors) < 1e-7
    print(f"MLP backpropagation: maximum finite-difference error {max(errors):.3g}")


if __name__ == "__main__":
    linear_regression()
    backpropagation()
