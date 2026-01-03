📘 README - micrograd.py

👑 Overview

This project implements a minimal automatic differentiation engine (micrograd) from scratch in Python and uses it to train a small neural network. The goal is to understand how backpropagation actually works internally, without relying on PyTorch or TensorFlow autograd.

This implementation closely follows the core idea of reverse-mode automatic differentiation, which is the foundation of modern deep learning frameworks.

✨ What is micrograd?

Micrograd is a scalar-based autograd engine where:
Every number is wrapped in a Value object
Each operation builds a computation graph
Gradients are computed by traversing the graph backwards using the chain rule

Unlike PyTorch (which hides this), micrograd makes every step explicit.

File Structure
micrograd.py
├── Value class              # core autograd engine
├── Neuron / Layer / MLP     # tiny neural network built on Value
├── demo_single_expression() # validity check for gradients
├── demo_train_xor()         # training a network using backprop

🌟 The Value class

Each Value object stores:
data: the actual scalar value
grad: gradient of the final output w.r.t this value
_prev: parent nodes in the computation graph
_backward: a function that applies the local derivative
...and a list of basic operations (such as add, mult, div, pow, tanh [for non-linearity]...)

Example:

a = Value(2.0)
b = Value(3.0)
c = a*b


This builds a graph:

a ──┐
    ├─ (*) ──> c
b ──┘

🎯 How backpropagation works here:

Calling:
c.backward()

does three things:
Builds a topological ordering of the computation graph
Initializes gradient of output to 1 (dc/dc = 1)
Traverses the graph in reverse, applying chain rule at each node

Each operation defines how gradients flow locally.

Example for multiplication:

z=x.y => dz/dx=y and dz/dy=x

Implemented as:

self.grad  += other.data * out.grad
other.grad += self.data * out.grad

🎖️ Supported operations
Addition, subtraction
Multiplication, division
Power
tanh activation
ReLU activation

Each operation stores its local derivative, enabling correct gradient flow.

🌠 Neural Network Implementation

A small neural network is built entirely using Value objects.

Components
Neuron: weighted sum + bias + activation
Layer: list of neurons
MLP: stack of layers

Because weights and biases are Values, gradients are computed automatically.

🚀 Training Example: XOR

The XOR problem is used to demonstrate learning.

Training steps
Forward pass: compute predictions
Compute loss (Mean Squared Error)
Backward pass: loss.backward()
Update parameters using gradient descent
p.data -= learning_rate * p.grad

Loss decreases over time, proving that backpropagation works.

✌️ Why this matters

This project demonstrates:
How computation graphs are built
How the chain rule is applied programmatically
What “automatic differentiation” really means
Why neural networks can be trained using gradient descent

This is the conceptual foundation of all modern deep learning frameworks.