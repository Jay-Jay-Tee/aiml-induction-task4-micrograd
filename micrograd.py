import math
import random
import time

# -----------------------------
# 1) MICROGRAD ENGINE (Value)
# -----------------------------

class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)          
        self._op = _op                       
        self._backward = lambda: None       

    def __repr__(self):
        return f"Value(data={self.data:.6f}, grad={self.grad:.6f})"

    # --- basic operations ---
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __truediv__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1)

    def __pow__(self, power):
        assert isinstance(power, (int, float)), "power must be int/float"
        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward():
            self.grad += (power * (self.data ** (power - 1))) * out.grad

        out._backward = _backward
        return out

    # --- activations ---
    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # --- backprop ---
    def backward(self):
        topo = []
        visited = set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for p in v._prev:
                    build(p)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# --------------------------------
# 2) BASIC NEURAL NETWORK MODULES
# --------------------------------

class Neuron:
    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        act = self.b
        for wi, xi in zip(self.w, x):
            act = act + wi * xi
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, nonlin=True):
        self.neurons = [Neuron(nin, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        params = []
        for n in self.neurons:
            params.extend(n.parameters())
        return params


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + list(nouts)
        self.layers = []
        for i in range(len(nouts)):
            nonlin = True if i != len(nouts) - 1 else True
            self.layers.append(Layer(sz[i], sz[i + 1], nonlin=nonlin))

    def __call__(self, x):
        vals = [xi if isinstance(xi, Value) else Value(xi) for xi in x]
        for layer in self.layers:
            vals = layer(vals) if isinstance(vals, list) else layer([vals])
        return vals

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


# -----------------------------
# 3) DEMOS / VERIFICATION
# -----------------------------

def demo_single_expression():
    print("\n=== DEMO 1: Single expression gradients===")
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = a*b + c
    e = d.tanh()
    e.backward()

    print("e =", e,'\n')
    print("a =", a)
    print("b =", b)
    print("c =", c)
    print("d =", d)
    
    time.sleep(3)


def demo_train_xor(steps=2000, lr=0.1, seed=1):
    print("\n=== DEMO 2: Train a tiny MLP on XOR via backpropagation ===")
    random.seed(seed)

    # XOR dataset
    X = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    Y = [-1.0, 1.0, 1.0, -1.0]

    model = MLP(2, [4, 4, 1])

    for step in range(steps):
        ypred = [model(x) for x in X] 
        loss = Value(0.0)
        for yp, yt in zip(ypred, Y):
            loss = loss + (yp - yt) ** 2
        loss = loss * (1.0 / len(X))

        model.zero_grad()
        loss.backward()

        for p in model.parameters():
            p.data -= lr * p.grad

        if step % (steps // 10) == 0 or step == steps - 1:
            print(f"step {step:4d} | loss = {loss.data:.6f}")
    
    time.sleep(1.5)

    print("\nPredictions after training:")
    for x, yt in zip(X, Y):
        yp = model(x).data

        pred = 1.0 if yp > 0 else -1.0
        print(f"x={x} | y_true={yt:+.0f} | y_pred_raw={yp:+.4f} | y_pred_class={pred:+.0f}")


if __name__ == "__main__":
    demo_single_expression()
    demo_train_xor(steps=2000, lr=0.1)
