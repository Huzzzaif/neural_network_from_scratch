"""
Neural network from scratch (NumPy only) to recognize handwritten digits 0-9.

STEP 1: Load and inspect the data.
Before we can teach a network, we need to understand what we're feeding it.
"""

import numpy as np

# MNIST is 70,000 grayscale images of handwritten digits, each 28x28 pixels.
# The .npz file already splits it into a training set and a test set:
#   - training set: images the network LEARNS from
#   - test set:     images we hold back to check if it actually learned
#                   (rather than just memorizing)
with np.load("mnist.npz") as data:
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]

# Let's look at the shapes to understand exactly what we have.
print("x_train shape:", x_train.shape)  # (60000, 28, 28) -> 60k images, 28x28 each
print("y_train shape:", y_train.shape)  # (60000,)        -> 60k labels (the answer)
print("x_test shape: ", x_test.shape)   # (10000, 28, 28)
print("pixel values range from", x_train.min(), "to", x_train.max())  # 0 (black) to 255 (white)

# Print the very first training image as text so we can SEE it with our own eyes.
# Each pixel is a number 0-255; we print '#' for bright pixels, ' ' for dark ones.
print("\nThis is the first image. Its label says it is a:", y_train[0])
for row in x_train[0]:
    print("".join("#" if pixel > 128 else " " for pixel in row))


# ---------------------------------------------------------------------------
# STEP 2: Prepare the data so the network can use it.
# Three transforms: flatten -> normalize -> one-hot encode.
# ---------------------------------------------------------------------------

# 2a. FLATTEN: turn each 28x28 grid into a flat row of 784 numbers.
#     The network's input layer is just a list of 784 values; it has no idea
#     the pixels were ever a square. reshape(-1, 784) means "keep all images,
#     make each one 784 long" (the -1 tells NumPy to figure out that count).
x_train = x_train.reshape(-1, 784)   # (60000, 28, 28) -> (60000, 784)
x_test = x_test.reshape(-1, 784)     # (10000, 28, 28) -> (10000, 784)

# 2b. NORMALIZE: rescale pixels from 0-255 down to 0.0-1.0.
#     Big input numbers make the training math unstable. Dividing by 255 keeps
#     everything small and well-behaved. astype(float32) so we do real math,
#     not integer math (255/255 as ints would round to 1, but 100/255 -> 0).
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 2c. ONE-HOT ENCODE the labels.
#     A label like 5 becomes [0,0,0,0,0,1,0,0,0,0] -- a 1 in position 5.
#     Why? Our network will output 10 numbers (a score for each digit 0-9),
#     so the "correct answer" also needs to be 10 numbers to compare against.
def one_hot(labels, num_classes=10):
    # Start with a grid of zeros: one row per label, 10 columns.
    encoded = np.zeros((labels.shape[0], num_classes), dtype="float32")
    # For each row i, set the column named by the label to 1.
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded

y_train_oh = one_hot(y_train)
y_test_oh = one_hot(y_test)

# Verify the transforms worked.
print("\n--- After step 2 ---")
print("x_train shape:", x_train.shape, "  min:", x_train.min(), " max:", x_train.max())
print("First label was", y_train[0], "-> one-hot:", y_train_oh[0])


# ---------------------------------------------------------------------------
# STEP 3: Build the network (create its weights).
#
# Our network has 3 layers of numbers:
#     input (784)  ->  hidden (64)  ->  output (10)
#                  W1,b1          W2,b2
#
# A "weight" is just a number that says how strongly one neuron's value
# influences the next neuron. A single neuron computes:
#       output = (input1*w1) + (input2*w2) + ... + bias
# ...then passes that through an activation function. That's the whole idea.
# "Learning" = finding the weight values that make good predictions.
#
# We stack all those weights into MATRICES so we can compute a whole layer
# at once with one matrix multiply instead of millions of Python loops.
# ---------------------------------------------------------------------------

INPUT_SIZE = 784    # one value per pixel
HIDDEN_SIZE = 64    # a design choice: 64 neurons in the middle layer to learn features
OUTPUT_SIZE = 10    # one score per digit (0-9)

# Seed the random generator so we get the SAME "random" numbers every run.
# That makes our experiments reproducible while we're learning.
rng = np.random.default_rng(42)

# W1 connects the 784 inputs to the 64 hidden neurons.
# Shape (784, 64): every input connects to every hidden neuron -> 784*64 weights.
# We start them small and random. Why random? If every weight were identical,
# every neuron would learn the exact same thing -- random breaks that symmetry.
# The * sqrt(2/INPUT_SIZE) scaling keeps the signal from exploding or vanishing
# as it passes through the layer (this is called He initialization).
W1 = rng.standard_normal((INPUT_SIZE, HIDDEN_SIZE)) * np.sqrt(2.0 / INPUT_SIZE)
b1 = np.zeros(HIDDEN_SIZE)   # one bias per hidden neuron; fine to start at zero

# W2 connects the 64 hidden neurons to the 10 output neurons.
W2 = rng.standard_normal((HIDDEN_SIZE, OUTPUT_SIZE)) * np.sqrt(2.0 / HIDDEN_SIZE)
b2 = np.zeros(OUTPUT_SIZE)

print("\n--- After step 3 (network built) ---")
print("W1:", W1.shape, " b1:", b1.shape)
print("W2:", W2.shape, " b2:", b2.shape)
print("Total learnable weights:", W1.size + b1.size + W2.size + b2.size)


# ---------------------------------------------------------------------------
# STEP 4a: The FORWARD PASS -- push an image through the network to get a guess.
#
# Each layer does two things:
#   1. weighted sum:  z = (inputs @ weights) + bias      <- pure linear math
#   2. activation:    a = activation_function(z)         <- adds non-linearity
#
# Without the activation, stacking layers would collapse into one big linear
# equation and the network could only draw straight lines. The activation is
# what lets it learn curves and complex shapes.
# ---------------------------------------------------------------------------

def relu(z):
    # ReLU = "Rectified Linear Unit". Dead simple: keep positives, zero out
    # negatives. This is the activation for our HIDDEN layer. It's popular
    # because it's fast and helps the network learn quickly.
    return np.maximum(0, z)


def softmax(z):
    # Softmax is the activation for our OUTPUT layer. It turns 10 raw scores
    # into 10 probabilities that are all positive and sum to 1.0 -- so we can
    # read the output as "I'm 87% sure it's a 5, 4% sure it's a 3, ...".
    # We subtract the max first for numerical stability (stops exp() from
    # overflowing on large numbers). It doesn't change the result.
    z = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)


def forward(x):
    # x is a batch of images, shape (batch_size, 784).
    # --- Layer 1 (input -> hidden) ---
    z1 = x @ W1 + b1     # weighted sum -> shape (batch_size, 64)
    a1 = relu(z1)        # activation   -> shape (batch_size, 64)
    # --- Layer 2 (hidden -> output) ---
    z2 = a1 @ W2 + b2    # weighted sum -> shape (batch_size, 10)
    a2 = softmax(z2)     # probabilities-> shape (batch_size, 10)
    # We return the intermediate values too; step 4c (backprop) will need them.
    return z1, a1, z2, a2


# Try it on the very first training image (with random, untrained weights).
# We use x_train[0:1] (not x_train[0]) to keep it 2D: shape (1, 784).
_, _, _, probs = forward(x_train[0:1])
print("\n--- After step 4a (first forward pass, UNTRAINED) ---")
print("Output probabilities (should sum to ~1.0):")
for digit, p in enumerate(probs[0]):
    print(f"  digit {digit}: {p:.3f}")
print("Network's guess:", np.argmax(probs[0]), " | true answer:", y_train[0])


# ---------------------------------------------------------------------------
# STEP 4b: The LOSS -- turn "how wrong was the guess?" into one number.
#
# We use CROSS-ENTROPY loss, the standard partner for softmax + classification.
# The idea: look ONLY at the probability the network gave to the CORRECT digit.
#   - If it said 0.99 for the right digit -> loss is tiny  (great!)
#   - If it said 0.02 for the right digit -> loss is huge  (terrible!)
# The -log() turns that probability into that reward/penalty:
#   -log(0.99) = 0.01   (small loss)
#   -log(0.02) = 3.91   (big loss)
# Lower loss = better. Training's entire goal is to push this number down.
# ---------------------------------------------------------------------------

def cross_entropy(probs, y_true_onehot):
    # probs:          network output, shape (batch, 10)
    # y_true_onehot:  correct answers, shape (batch, 10)
    # Multiplying by the one-hot target zeroes out every digit except the
    # correct one, so we're left with just the probability of the true digit.
    # 1e-9 is a tiny cushion so we never take log(0), which is -infinity.
    correct_probs = np.sum(probs * y_true_onehot, axis=1)
    losses = -np.log(correct_probs + 1e-9)
    return np.mean(losses)   # average loss across the whole batch


loss = cross_entropy(probs, y_train_oh[0:1])
print("\n--- After step 4b (loss) ---")
print(f"Probability given to the correct digit ({y_train[0]}): {probs[0][y_train[0]]:.3f}")
print(f"Loss for this image: {loss:.3f}")
# For reference, a network that guessed perfectly random would score
# about -log(1/10) = 2.303. So anything near/above that means "clueless".
print("(random-guessing baseline loss is about 2.303)")


# ---------------------------------------------------------------------------
# STEP 4c: BACKPROPAGATION -- compute the gradient (nudge direction) for every
# weight. We work BACKWARDS: output layer first, then hidden layer.
#
# A "gradient" for a weight = the slope of loss vs. that weight:
#   "if I increase this weight a little, does the loss go up or down?"
# We'll later step each weight in the OPPOSITE direction of its gradient,
# because we want loss to go DOWN.
# ---------------------------------------------------------------------------

def backward(x, y_true_onehot, z1, a1, a2):
    batch_size = x.shape[0]

    # --- Output layer error ---
    # The magic simplification from softmax + cross-entropy:
    # the error is simply (prediction - truth). Positive means the network
    # predicted too high for that digit; negative means too low.
    dz2 = (a2 - y_true_onehot) / batch_size      # shape (batch, 10)

    # Gradients for W2 and b2.
    # dW2: how each hidden->output weight should change. a1.T @ dz2 pairs each
    # hidden neuron's activation with the output error it fed into.
    dW2 = a1.T @ dz2                             # shape (64, 10)
    db2 = np.sum(dz2, axis=0)                    # shape (10,)

    # --- Propagate the error BACK into the hidden layer ---
    # First push the output error back through W2 to see how much each hidden
    # neuron was to blame...
    da1 = dz2 @ W2.T                            # shape (batch, 64)
    # ...then account for the ReLU we applied in the forward pass. ReLU zeroed
    # out negative values, so those neurons had no effect -> their gradient is
    # 0. (z1 > 0) is 1 where the neuron was active, 0 where it was clamped.
    dz1 = da1 * (z1 > 0)                         # shape (batch, 64)

    # Gradients for W1 and b1 (same pattern as the output layer).
    dW1 = x.T @ dz1                             # shape (784, 64)
    db1 = np.sum(dz1, axis=0)                    # shape (64,)

    return dW1, db1, dW2, db2


# Run one backward pass on the first image to see the gradients exist and have
# the right shapes (they must match the weights they'll be used to update).
z1, a1, z2, a2 = forward(x_train[0:1])
dW1, db1, dW2, db2 = backward(x_train[0:1], y_train_oh[0:1], z1, a1, a2)
print("\n--- After step 4c (backprop) ---")
print("dW1:", dW1.shape, "(matches W1", W1.shape, ")")
print("dW2:", dW2.shape, "(matches W2", W2.shape, ")")
print("Example: gradient nudging output weight for the CORRECT digit is negative,")
print("meaning 'increase this weight' ->", dW2[:, y_train[0]].mean() < 0)


# ---------------------------------------------------------------------------
# STEP 4d + 5: THE TRAINING LOOP -- repeat forward -> loss -> backward -> update
# many times so the loss drops and the network actually learns.
# ---------------------------------------------------------------------------

LEARNING_RATE = 0.1   # step size for each weight update
EPOCHS = 10           # how many full passes over the 60,000 training images
BATCH_SIZE = 64       # how many images per weight update


def accuracy(x, y_true_labels):
    # Run a forward pass and see what fraction of guesses are correct.
    _, _, _, probs = forward(x)
    predictions = np.argmax(probs, axis=1)   # the digit with the highest probability
    return np.mean(predictions == y_true_labels)


print("\n--- Training (step 4d + 5) ---")
print(f"Starting test accuracy (untrained): {accuracy(x_test, y_test):.1%}")

num_samples = x_train.shape[0]
for epoch in range(EPOCHS):
    # Shuffle the data each epoch so batches differ -> better, less biased learning.
    order = rng.permutation(num_samples)
    x_shuffled = x_train[order]
    y_shuffled = y_train_oh[order]

    # Walk through the dataset one batch at a time.
    for start in range(0, num_samples, BATCH_SIZE):
        x_batch = x_shuffled[start:start + BATCH_SIZE]
        y_batch = y_shuffled[start:start + BATCH_SIZE]

        # a) FORWARD: get predictions for this batch.
        z1, a1, z2, a2 = forward(x_batch)
        # c) BACKWARD: get the gradients (b, the loss, is implicit in a2 - y_batch).
        dW1, db1, dW2, db2 = backward(x_batch, y_batch, z1, a1, a2)
        # d) UPDATE: roll every weight a little downhill.
        W1 -= LEARNING_RATE * dW1
        b1 -= LEARNING_RATE * db1
        W2 -= LEARNING_RATE * dW2
        b2 -= LEARNING_RATE * db2

    # After each epoch, report loss + accuracy so we can watch it improve.
    _, _, _, train_probs = forward(x_train)
    epoch_loss = cross_entropy(train_probs, y_train_oh)
    print(f"Epoch {epoch + 1:2d}/{EPOCHS}  loss: {epoch_loss:.3f}  "
          f"test accuracy: {accuracy(x_test, y_test):.1%}")

print("\nDone! The network learned to read digits from scratch.")

# Save the trained weights so other programs (like our web front end) can use
# them without retraining. This writes a small file with our 4 arrays inside.
np.savez("model_weights.npz", W1=W1, b1=b1, W2=W2, b2=b2)
print("Saved trained weights to model_weights.npz")
