# Neural Network From Scratch

A neural network that recognizes handwritten digits (0 to 9), built using only NumPy.
No TensorFlow, no PyTorch, no machine learning frameworks. Every part of the network,
including the forward pass and backpropagation, is written by hand so you can read and
understand exactly how it works.

It reaches about 97% accuracy on the MNIST test set (images the network never saw during
training).

## What is inside

The project builds up in clear stages:

1. **Load the data.** 60,000 training images and 10,000 test images of handwritten digits,
   each one a 28 by 28 grid of pixels.
2. **Prepare the data.** Flatten each image into 784 numbers, scale the pixels to the range
   0 to 1, and turn each label into a list of 10 targets.
3. **Build the network.** Two layers of weights (784 to 64 to 10), starting from random values.
4. **Train.** Repeat the loop of forward pass, measure the error, backpropagate, and update
   the weights, thousands of times, until the network learns.
5. **Test.** Check the accuracy on images the network was never trained on.

## The interactive demo

The project also builds a single web page where you can draw a digit with your mouse and
watch the network predict it live. The page runs entirely in your browser with the trained
weights baked in. It shows:

* The predicted digit and the top three guesses.
* The hidden neurons lighting up as you draw, so you can see which feature detectors fire.
* The votes each neuron casts toward every digit.
* A teach mode that lets you train the network on your own drawing and watch the weights change.

## Files

* `neural_network.py` : the network. Trains it and saves the weights.
* `inspect_network.py` : look inside the trained network to see what it learned.
* `build_frontend.py` : bakes the trained weights into the web page.
* `digit_draw.html` : the interactive demo. Open it in any browser.

## How to run it

You only need Python 3 and NumPy.

```
pip3 install numpy
```

Train the network from scratch:

```
python3 neural_network.py
```

Build the interactive web page:

```
python3 build_frontend.py
```

Then open `digit_draw.html` in your browser and start drawing.

## What you learn from this

The whole point is understanding, not just results. By writing every step by hand you can
see that a neural network is not magic. It is a stack of simple ideas: multiply by weights,
add a bias, pass through an activation, measure how wrong the guess is, and nudge every weight
a little in the direction that reduces the error. Repeat that enough times and the network
teaches itself to read digits.
https://huzzzaif.github.io/neural_network_from_scratch/

<img width="1098" height="660" alt="image" src="https://github.com/user-attachments/assets/68752c8f-1aae-4f7a-80e0-2ce3d46a04cd" />

