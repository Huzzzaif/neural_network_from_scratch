# Neural Network From Scratch

A neural network that recognizes handwritten digits (0 to 9), built using only NumPy.
No TensorFlow, no PyTorch, no machine learning frameworks. Every part of the network,
including the forward pass and backpropagation, is written by hand so you can read and
understand exactly how it works.

It reaches about 97% accuracy on the MNIST test set (images the network never saw during
training).

## How it works, explained simply

Imagine you are teaching a little robot to read numbers. That is exactly what this project
does. Here is the whole story, one small piece at a time.

### Section 1: The big box of flashcards (Load the data)

Think of a giant box filled with 60,000 flashcards. Each flashcard has a number written on it
by hand, like a 3 or a 7 or a 0. On the back of every card the correct answer is written down.

We keep another smaller box of 10,000 cards hidden away. The robot is never allowed to practice
on these. We save them for a surprise quiz at the very end, to check if the robot truly learned
or just memorized the answers.

Every card is a tiny picture that is 28 dots wide and 28 dots tall. Each dot is either dark or
bright.

### Section 2: Getting the cards ready for the robot (Prepare the data)

Here is the tricky part. The robot cannot see a picture the way you and I can. The robot only
understands numbers. So we have to translate each flashcard into numbers first. We do three
little jobs.

**Job one: line up the dots.** A picture is a square of 28 by 28 dots. We pick up every dot and
lay them all in one long straight line. That line has 784 dots in it. Now it is just a row of
numbers the robot can read.

**Job two: make the numbers small and friendly.** Each dot has a brightness from 0 (fully dark)
to 255 (fully bright). Big numbers make the robot confused, so we shrink them all down to sit
between 0 and 1. Same picture, gentler numbers.

**Job three: write the answer in boxes.** Instead of writing the answer as the word five, we
draw ten little boxes, one for each number from 0 to 9, and we put a single check mark in the
box for five. Now the answer is also just numbers, so the robot can compare its guess to the
truth.

### Section 3: Building the guessing machine (Build the network)

Now we build the robot brain. Picture a machine with lots of little knobs. Every knob controls
how strongly one thing pushes on another. These knobs are called weights, and this machine has
about 50,000 of them.

When we first build the machine, we set every knob to a random position. So at the start the
robot is terrible. If you show it a 7, it might shout two. It is basically guessing.

The machine has three groups. First the 784 dots go in. They pass to a middle group of 64
helpers that look for little patterns like lines and curves. Those helpers then pass what they
found to a final group of 10, one for each possible number. The number with the loudest voice
is the robot answer.

### Section 4: Practice makes perfect (Train)

This is where the magic happens, and it is really just four steps repeated again and again,
like a kid practicing with flashcards.

**Step one, guess.** Show the robot a card. It looks at the dots and shouts out a number.

**Step two, check.** Flip the card over and see the real answer. How far off was the robot?

**Step three, find the blame.** We figure out which knobs pushed the guess in the wrong
direction. This clever step is called backpropagation. It is like the robot asking which of my
knobs made me mess up, and which way should I turn them.

**Step four, nudge.** We turn each of those knobs a tiny bit in the better direction. Not a big
turn, just a little one.

One nudge does almost nothing. But we do this thousands and thousands of times with thousands of
cards. Slowly the knobs settle into just the right spots, and the robot gets better and better
until it can read almost any handwritten number.

### Section 5: The surprise quiz (Test)

Finally, remember that hidden box of 10,000 cards the robot never practiced on? Now we bring it
out.

We show the robot these brand new cards and count how many it gets right. Our robot gets about
97 out of every 100 correct. Because these cards are new, we know the robot did not just
memorize the answers. It actually learned what numbers look like. That is real learning.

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
