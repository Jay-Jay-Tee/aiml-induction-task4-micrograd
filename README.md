# micrograd.py — Minimal Autograd Engine  
**GDSC AI/ML Inductions – Beginner Task 4**

![task](https://img.shields.io/badge/Task-Beginner%204-blue)
![type](https://img.shields.io/badge/Type-Automatic%20Differentiation-brightgreen)
![focus](https://img.shields.io/badge/Focus-Backpropagation-orange)

---

## 👑 Overview

This project implements a minimal automatic differentiation engine (micrograd) from scratch in Python and uses it to train a small neural network.  
The goal is to understand how backpropagation works internally, without relying on PyTorch or TensorFlow autograd.

This implementation follows reverse-mode automatic differentiation, which is the foundation of modern deep learning frameworks.

---

## ✨ What is micrograd?

Micrograd is a scalar-based autograd engine where:

- Every number is wrapped in a Value object  
- Each operation builds a computation graph  
- Gradients are computed by traversing the graph backwards using the chain rule  

Unlike PyTorch (which abstracts this away), micrograd makes every step explicit.

---

## 📁 File Structure

    micrograd.py
    ├── Value class              # core autograd engine
    ├── Neuron / Layer / MLP     # tiny neural network built on Value
    ├── demo_single_expression() # validity check for gradients
    ├── demo_train_xor()         # training a network using backprop

---

## 🌟 The Value Class

Each Value object stores:

- data: the actual scalar value  
- grad: gradient of the final output w.r.t this value  
- _prev: parent nodes in the computation graph  
- _backward: function that applies the local derivative  

It also supports basic operations such as addition, multiplication, division, power, and activation functions.

### Example

    a = Value(2.0)
    b = Value(3.0)
    c = a * b

This builds the following computation graph:

    a ──┐
        ├─ (*) ──> c
    b ──┘

---

## 🎯 How Backpropagation Works

Calling:

    c.backward()

performs the following steps:

1. Builds a topological ordering of the computation graph  
2. Initializes the gradient of the output to 1 (since dc/dc = 1)  
3. Traverses the graph in reverse, applying the chain rule at each node  

Each operation defines how gradients flow locally.

### Example: Multiplication

For:

    z = x * y

The derivatives are:

- ∂z/∂x = y  
- ∂z/∂y = x  

Implemented as:

    self.grad  += other.data * out.grad
    other.grad += self.data * out.grad

---

## 🎖️ Supported Operations

- Addition, subtraction  
- Multiplication, division  
- Power  
- tanh activation  
- ReLU activation  

Each operation stores its local derivative, enabling correct gradient propagation.

---

## 🌠 Neural Network Implementation

A small neural network is built entirely using Value objects.

### Components

- Neuron: weighted sum + bias + activation  
- Layer: list of neurons  
- MLP: stack of layers  

Because weights and biases are Value objects, gradients are computed automatically during backpropagation.

---

## 🚀 Training Example: XOR

The XOR problem is used to demonstrate learning.

### Training Steps

1. Forward pass: compute predictions  
2. Compute loss (Mean Squared Error)  
3. Backward pass: loss.backward()  
4. Update parameters using gradient descent  

    p.data -= learning_rate * p.grad

The loss decreases over time, confirming that backpropagation is working correctly.

---

## ✌️ Why This Matters

This project demonstrates:

- How computation graphs are constructed  
- How the chain rule is applied programmatically  
- What automatic differentiation really means  
- Why neural networks can be trained using gradient descent  

This is the conceptual foundation of all modern deep learning frameworks.
