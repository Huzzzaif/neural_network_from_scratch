"""
Look INSIDE the trained network to understand what it actually learned.

Run:  python3 inspect_network.py   (after neural_network.py has saved weights)

Three views:
  1. TRACE     -- follow one image's numbers through every layer.
  2. NEURONS   -- reshape a hidden neuron's weights into a 28x28 image to SEE
                  the pattern it looks for.
  3. THE VOTE  -- how hidden neurons add up to choose the final digit.
"""

import numpy as np

# Reload data and the weights we trained + saved earlier.
with np.load("mnist.npz") as d:
    x_test, y_test = d["x_test"], d["y_test"]
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

w = np.load("model_weights.npz")
W1, b1, W2, b2 = w["W1"], w["b1"], w["W2"], w["b2"]


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def ascii_image(vec28x28, chars=" .:-=+*#%@"):
    """Render a 28x28 array as text. Brighter char = larger value."""
    a = vec28x28.reshape(28, 28)
    lo, hi = a.min(), a.max()
    a = (a - lo) / (hi - lo + 1e-9)          # scale to 0..1
    lines = []
    for row in a:
        lines.append("".join(chars[int(v * (len(chars) - 1))] for v in row))
    return "\n".join(lines)


# Pick one test image to study.
idx = 0
x = x_test[idx]                 # (784,) the flat image, for display
true = y_test[idx]

# Forward pass, keeping every intermediate value. We keep the image 2D as
# (1, 784) -- the same shape training used -- then flatten the results to 1D.
# (The errstate wrapper silences a harmless warning some macOS BLAS libraries
#  emit on small matmuls; the numbers themselves are correct.)
xin = x_test[idx:idx + 1]       # (1, 784)
with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
    z1 = (xin @ W1 + b1).ravel()  # (64,) pre-activation of hidden layer
    a1 = relu(z1)                 # (64,) hidden activations
    z2 = (a1 @ W2 + b2).ravel()   # (10,) output logits (raw scores)
probs = softmax(z2)             # (10,) probabilities
pred = int(np.argmax(probs))

# ===========================================================================
print("=" * 60)
print("VIEW 1: THE TRACE  -- one image flowing through the network")
print("=" * 60)
print(f"\nInput image (true label = {true}):\n")
print(ascii_image(x))

print(f"\n784 pixels  -->  64 hidden neurons  -->  10 outputs\n")
print("Hidden layer: of 64 neurons, how many actually 'fired' (a1 > 0)?")
print(f"   {np.sum(a1 > 0)} active, {np.sum(a1 == 0)} silent (ReLU zeroed them).")
print("   -> the network only uses a SUBSET of neurons for any given image.")

print("\nOutput logits (raw scores) and their softmax probabilities:")
for k in range(10):
    marker = "  <-- PREDICTION" if k == pred else ("  <-- truth" if k == true else "")
    print(f"   digit {k}:  logit {z2[k]:7.2f}   prob {probs[k]:.3f}{marker}")

# ===========================================================================
print("\n" + "=" * 60)
print("VIEW 2: THE NEURONS  -- what does a hidden neuron 'look for'?")
print("=" * 60)
print("""
Each hidden neuron has 784 weights, one per input pixel. Reshaped to 28x28,
those weights ARE a picture of the pattern the neuron responds to. Bright
regions = 'I want to see ink here'. Below are the 3 neurons that fired hardest
for the image above -- i.e. the features THIS digit is built from.
""")
top_neurons = np.argsort(a1)[::-1][:3]      # most active hidden neurons
for n in top_neurons:
    print(f"--- Hidden neuron #{n}  (activation {a1[n]:.2f}) looks for: ---")
    print(ascii_image(W1[:, n]))
    print()

# ===========================================================================
print("=" * 60)
print("VIEW 3: THE VOTE  -- how the winning digit gets chosen")
print("=" * 60)
print(f"""
The output score for digit {pred} is just a weighted vote:
      logit[{pred}] = sum over 64 hidden neurons of  a1[n] * W2[n][{pred}]  + b2[{pred}]
Each active hidden neuron 'votes' for digit {pred}, weighted by how strongly it
fired (a1) and how much it trusts that feature for this digit (W2).
Top 5 hidden neurons contributing to the winning score:
""")
contributions = a1 * W2[:, pred]            # each neuron's push toward digit `pred`
for n in np.argsort(contributions)[::-1][:5]:
    print(f"   neuron #{n:2d}:  fired {a1[n]:5.2f}  x  weight {W2[n, pred]:+.2f}"
          f"  =  {contributions[n]:+.2f} votes")
print(f"\n   (sum of all 64 contributions + bias {b2[pred]:+.2f}  =  logit {z2[pred]:.2f})")
print(f"\nFinal answer: {pred}   (correct answer: {true})")
