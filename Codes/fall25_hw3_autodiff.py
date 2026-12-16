# -*- coding: utf-8 -*-
"""Homework 3 — Automatic Differentiation (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.

This week, you will be a set of functions to perform automatic differentiation (autodiff) and train a multi-layer perceptron using that framework. The assignment has three key tasks:

1. Complete the "Operation" class, which runs forward and backward pass for input vectors (Section 1.a, Section 2.a).
2. Complete the "Node" class, which forms a logical computation unit in a computation graph (Section 1.b).
3. Train an MLP built using your autodiff framework (Section 2).

Autodiff is the foundation of how modern neural networks are trained. This assignemnet gives you a taste of how it operates under the hood. Let's build it step-by-step!

**Some helpful links** (if you want to familiarize yourself with frameworks implementing autodiff)

* https://www.cs.toronto.edu/~rgrosse/courses/csc421_2019/readings/L06%20Automatic%20Differentiation.pdf
* https://github.com/HIPS/autograd/blob/master/docs/tutorial.md
* https://videolectures.net/videos/deeplearning2017_johnson_automatic_differentiation

**! Do not change the following code**
"""

import random
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.datasets import make_moons
# import networkx as nx
from graphviz import Digraph
import matplotlib.pyplot as plt

"""# Part 1: Autodiff from scratch (4 points)

## 1.a.Build arithmetic operation classes (2 points)
First, we will define a class of functions that compute vector operations and gradients with respect to their inputs. The child classes of Operation -- Add(), Mul(), ReLU(), MatMul() -- implements two key methods:
* **forward()**: performs arithmetic operation on the input vectors.
* **_backward()**: computes the gradients with respect to the input vectors.

The parent Operation class calls **unbroacast()** function during the backward pass. This is necessary because NumPy sometimes "broadcasts" smaller arrays to make their shapes compatible with the larger arrays. For example:

```
A = np.random.randn(3,4)
B = np.random.randn(3,1)
O = A + B  # produces an array of shape (3,4)
```

Here, $B$ is implicitly expanded across 4 columns to match the shape of $A$. When computing the gradient of $O$ with respect of $A$ and $B$, the shapes must match the original inputs:

$$\frac{\partial O}{\partial A} \in R^{3 \times 4}, \frac{\partial O}{\partial B} \in R^{3 \times 1}$$

In case of addition, both gradients are equal to the upstream gradient $\frac{\partial O}{\partial O}$, which has shape 3 x 4. To make the gradient for $B$ match its orginal shape, we must sum across the broadcasted dimension (the 4 columns). The **unbroadcast()** function handles this adjustment; it sums and reshapes gradients to undo broadcasting from the forward pass.
"""

################## DO NOT CHANGE ################
def unbroadcast(grad, target):

    while grad.ndim > target.ndim:
        grad = grad.sum(axis=0)
    for axis, size in enumerate(target.shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad

class Operation:
    def forward(self, *inputs):
        raise NotImplementedError("Needs to be implemented in the child class")

    def backward(self, grad_upstream, *inputs):
        grad = []
        grad_out = self._backward(grad_upstream, *inputs)
        for idx, g in enumerate(grad_out):
            grad.append(unbroadcast(g, inputs[idx]))
        return grad

#################################################

class Add(Operation):

    def __repr__(self):
        return "+"

    def forward(self, x: np.ndarray, y: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the result of the operation’s forward pass
        sol = x + y
        return sol
        #############################################################

    def _backward(self, grad_upstream: np.ndarray, x: np.ndarray, y: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the gradients w.r.t. x, y
        #   HINT: right now, these values are initialized randomly with random size
        sol1 = grad_upstream
        sol2 = grad_upstream
        return [sol1, sol2]
        #############################################################

class Mul(Operation):

    def __repr__(self):
        return "*"

    def forward(self, x: np.ndarray, y: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the result of the operation’s forward pass
        sol = x * y
        return sol
        #############################################################

    def _backward(self, grad_upstream: np.ndarray, x: np.ndarray, y: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the gradients w.r.t. x, y
        sol1 = grad_upstream * y
        sol2 = grad_upstream * x
        return [sol1, sol2]
        #############################################################

class ReLU(Operation):

    def __repr__(self):
        return "ReLU"

    def forward(self, x: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the result of the operation’s forward pass
        sol = np.where(x > 0, x, 0)
        return sol
        #############################################################

    def _backward(self, grad_upstream: np.ndarray, x: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the gradients w.r.t. x
        sol = np.where(x > 0, 1, 0) * grad_upstream
        return [ sol ]
        #############################################################

class MatMul(Operation):

    def __repr__(self):
        return "@"

    def forward(self, x: np.ndarray, y: np.ndarray):
        ######################### YOUR CODE #########################
        ### TODO: Return the result of the operation’s forward pass
        sol = x @ y
        return sol
        #############################################################

    def _backward(self, grad_upstream: np.ndarray, x: np.ndarray, y: np.ndarray):

        ######################### YOUR CODE #########################
        ### TODO: Return the gradients w.r.t. x, y
        sol1 = grad_upstream @ y.T
        sol2 = x.T @ grad_upstream
        return [sol1, sol2]
        #############################################################

x = np.array([[1, 2], [3, 4]])
y = np.array([[10, 20], [30, 40]])
op = Add()         # or any other operation you want to test
out = op.forward(x, y)
expected_value = np.array([[11, 22], [33, 44]])
print(np.allclose(out, expected_value))

"""You can run the sanity check for your code by doing the following:

**Forward**
```
x = np.array(...?) # your input value x
y = np.array(...?) # your input value y
op = Add()         # or any other operation you want to test
out = op.forward(x, y)
print(np.allclose(out, expected_value))
```

**Backward**
```
grad_upstream = np.ones(...?) # what should the shape of the upstream gradient be?
grad1, grad2 = op.backward(grad_upstream, x, y)
print(np.allclose(grad1, expected_value1))
print(np.allclose(grad2, expected_value2))
```

## 1.b Node class (2 points)

With the Operation class set up, the next step is to complete the Node class. At a high-level, the Node class works as follows:

* A **Node** represents a logical unit of computation in the computation graph.
* Every Node stores a value (array).
* An input Node (or value Node) only stores its value. Any other Node produced as a result of Operation stores the 1. Operation used to create the Node and 2. the reference to its parent Nodes (inputs to the Operation).
* Except for the input Node, the value of a Node is computed only when **forward()** method is called (see Note #1 below).
* The **backward()** method applies the chain rule to propagate and accumulate gradients for each Node (self.grad).
* **topo_sort()** traverses the set of Nodes and sorts them in topological order. This ordering is necessary for both forward() and backward() functions to process the Nodes in a correct sequence.

**NOTE**

1. The apporach that delays the computation of the forward values is called *lazy evaluation*, which was used in frameworks like Theano and Tensorflow 1.x. In contrast, modern PyTorch and Tensorflow 2.x implement *eager execution*, which computes the values immediately as they are created. Lazy evaluation can still be beneficial, as it allows for global graph-level optimizations.
2. You can visualize the computation graph formed by the Nodes using visualize_computation_graph() function provided below.
"""

def topo_sort(node):
    ######################### YOUR CODE #########################
    # TODO: Use a graph traversal algorithm to generate a topological
    #       ordering of the nodes, following the dependencies in the
    #       computation graph.
    ## DFS based sort: visited the parents first, then the node itself
    visited = set()
    topo_order = []
    def dfs(node):
        if node in visited:
            return
        visited.add(node)
        for parent in node.parents:
            dfs(parent)
        topo_order.append(node)
    dfs(node)
    return topo_order
    ##############################################################

class Node:
    def __init__(self, name=None, value=None):
        self.name = name
        self.value = np.array(value)
        self.op = None
        self.parents = []
        self.grad = 0

    def __repr__(self):
        return f"(value {self.value}, op {self.op}, parents {self.parents})"

    def forward(self):

        # Perform topological sort of the nodes
        topo_order = topo_sort(self)
        # Iterate through the sorted nodes to compute and store each node’s forward value.
        for node in topo_order:
            if node.op is not None:
                #################### YOUR CODE ####################
                # TODO: Compute the forward value of the Node in the graph
                # Evaluate op.forward on parents' values
                parent_vals = [p.value for p in node.parents]
                node.value = node.op.forward(*parent_vals)
                ###################################################

    def backward(self):
        # Topological order
        topo_order = topo_sort(self)

        # 0) Initialize every node's grad to float zeros matching its value's shape
        for node in topo_order:
            node.grad = np.zeros_like(node.value, dtype=float)

        # 1) Seed gradient at the output node (dL/dL = 1), make sure it's float
        self.grad = np.ones_like(self.value, dtype=float)

        # 2) Backpropagate in reverse topo order
        for node in topo_order[::-1]:
            if node.op is not None:
                # Get parents' values and compute grads wrt parents
                parent_vals = [p.value for p in node.parents]
                parent_grads = node.op.backward(node.grad, *parent_vals)

                # Accumulate into parents (now p.grad is float array, so += is safe)
                for p, g in zip(node.parents, parent_grads):
                    p.grad += g


def get_node(parents, op, name=None, value=None):
    n = Node(name=name, value=value)
    n.parents=parents
    n.op=op
    return n

"""As a sanity check, you can try creating a computation graph and run forward and backward passes on them:

```
node_a = get_node(name='node_a', value=np.random.randn(2,2), parents=[], op=None)
node_b = get_node(name='node_b', value=inp.random.randn(2,2), parents=[], op=None)
node_c = get_node(name='node_c', parents=[node_a, node_b], op = Add())
final_node = get_node(name='final_node', parents=[node_c, node_a], op = Some other operation)

final_node.foward()
np.allclose(node_c.value, expected_value)
np.allclose(final_node.value, expected_value)

final_node.backward()
np.allclose(node_c.grad, expected_value)
np.allclose(final_node.grad, expected_value)

```
Also, you can check the comptuation graph formed by these Nodes using visualize_computation_graph(final_node)
"""

def visualize_computation_graph(node):
    dot = Digraph(format="png", graph_attr={"rankdir": "LR"})
    visited = set()

    def add_nodes(n):
        if n in visited:
            return
        visited.add(n)

        # Add current node
        dot.node(str(id(n)), label=f"{str(n.name)}\nop: {str(n.op)}\nshape: {n.value.shape}")

        # Add edges to parents
        if hasattr(n, "parents"):
            for p in n.parents:
                dot.edge(str(id(p)), str(id(n)))
                add_nodes(p)

    add_nodes(node)
    return dot

from graphviz import Digraph

# Input nodes
x = Node(name="x", value=np.array([[1.0, -2.0], [3.0, -4.0]]))
y = Node(name="y", value=np.array([[2.0, 2.0], [2.0, 2.0]]))
b = Node(name="b", value=np.array([[1.0, 1.0], [1.0, 1.0]]))

# z1 = x * y
z1 = get_node([x, y], Mul(), name="z1")

# z2 = z1 + b
z2 = get_node([z1, b], Add(), name="z2")

# z3 = ReLU(z2)
z3 = get_node([z2], ReLU(), name="z3")



visualize_computation_graph(z3)

"""# Part 2: Build MLP with autodiff (2.5 points)

Now you will use the autodiff framework you built to train an MLP model. In week 2, you trained an MLP by explicitly applying the derived partial derivatives. This time, you will rely on your autodiff framework to automatically compute and propagate the gradients through the network!

For initializing the weights and biases of the layer, use the same initialization that has been provided to you in week 2 homework.

## 2.a Build a basic MLP model (0.5 point)
"""

class Layer:
    def __init__(self, input_dim, output_dim):
        ############### YOUR CODE ################
        # TODO: use the Node() class to produce
        #       weights and biases of the layer
        #       Implement the same initialization that has been used
        #       from week 2 homework.
        W_init = np.random.randn(output_dim, input_dim) * np.sqrt(2.0 / input_dim)
        b_init = np.zeros((output_dim, 1))

        # Wrap as Nodes so autodiff tracks them
        self.weights = Node(name="W", value=W_init)
        self.biases = Node(name="b", value=b_init)
        ###########################################

    def __call__(self, X: Node) -> Node:
        ############### YOUR CODE ################
        ## TODO: Use get_node() to compute (Wx + b)
        #        then apply ReLU to the output
        # Linear transformation: W @ X: matrix multiplication
        z_linear = get_node([self.weights, X], MatMul(), name="WX")
        # Add bias
        z_bias = get_node([z_linear, self.biases], Add(), name="WX_plus_b")
        # Apply ReLU activation
        out = get_node([z_bias], ReLU(), name="ReLU")
        return out
        ###########################################

    def parameters(self):
        return [self.weights, self.biases]

class LinearMLP:
    def __init__(self, layer_widths):
        self.layers = []
        ############### YOUR CODE ################
        ## TODO: Create the layers of MLP
        for in_dim, out_dim in zip(layer_widths[:-1], layer_widths[1:]):
            self.layers.append(Layer(in_dim, out_dim))


        ##########################################

    def __call__(self, inputs: Node) -> Node:
        a = inputs
        ############### YOUR CODE ################
        ## TODO: Implement forward pass of the MLP
        for layer in self.layers:
            a = layer(a)
        return a
        ##########################################


    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        ################## YOUR CODE ####################
        # TODO: Set gradients of all the nodes to zero
        #       This function is called during training
        #       to empty accumulated gradients
        for param in self.parameters():
            param.grad = np.zeros_like(param.grad, dtype=float)
        #################################################

# dims
dim1 = 4          # input_dim
dim2 = 3          # output_dim
batch_size = 5

layer = Layer(dim1, dim2)

# make an input Node (you can use Node(...) or get_node([], None, value=...))
x_val = np.random.randn(dim1, batch_size)     # shape (input_dim, batch)
x_input = Node(name="x", value=x_val)         # or: x_input = get_node([], None, name="x", value=x_val)

# run the layer
out_node = layer(x_input)
out_node.forward()

# manual expected: ReLU(W @ X + b)
W = layer.weights.value        # (output_dim, input_dim)
b = layer.biases.value         # (output_dim, 1)
expected_value = np.maximum(0, W @ x_val + b)   # broadcasts b across columns

print("Matches expected?", np.allclose(out_node.value, expected_value))

"""You can test your Layer code by building a simple layer to begin with:

```
layer = Layer(dim1, dim2)
x_input = get_node(value=np.random.randn(dim, dim), parents=[], op=None)
out_node = layer(x_input)
out_node.forward()
print(np.allclose(out_node.value, expected_value))
```

Similarly, for MLP code, you can build a mini model:

```
model = LinearMLP([2, 4, 2]) # 2 layer MLP, input dim=2, output dim=2
x_input = get_node(value=np.random.randn(2,4), parents=[], op=None)
out = model(x_input)
out.forward()
out.backward()

print(np.allclose(model.parameters()[0].grad, expected_value))
print(np.allclose(model.parameters()[1].grad, expected_value))

```
"""

# visualize_computation_graph(out_node)

"""## 2.b Implement Softmax, cross-entropy loss operations (1 point)

Before training an MLP, we need to implement additional operations for softmax and cross-entropy loss. There are two possible approaches:
* Implement Softmax() and CrossEntropyLoss() separately, then call them in order during training.
* Implement SoftmaxCrossEntropyLoss() as a single Operation, which combines both steps and simplifies the gradient computation.

Softmax and CrossEntropyLoss operations are atomic, but in practice, many deep learning grameworks combine them as a single operation (second version) for efficiency and numerical stability. Here, you will implement both versions to see they produce the same output. You can do the math to derive separate backpropagations for each approach, and see that they return the same values.
"""

class Softmax(Operation):
    def __repr__(self):
        return "Softmax"

    def forward(self, x: np.ndarray):
        # Stable softmax over classes (rows), per column (sample)
        shift = x - np.max(x, axis=0, keepdims=True)
        exp = np.exp(shift)
        s = exp / np.sum(exp, axis=0, keepdims=True)
        self._last_softmax = s  # cache for backward
        return s

    def _backward(self, grad_upstream: np.ndarray, x: np.ndarray):
        ############### YOUR CODE ###########################
        ### TODO: Return the gradients w.r.t. x
        s = getattr(self, "_last_softmax", None)
        if s is None:
            # Fallback (shouldn't happen if forward() was called)
            shift = x - np.max(x, axis=0, keepdims=True)
            exp = np.exp(shift)
            s = exp / np.sum(exp, axis=0, keepdims=True)

        # Column-wise Jacobian-vector product:
        # dL/dx = s * (g - sum(g * s)), where g = dL/ds
        gs = np.sum(grad_upstream * s, axis=0, keepdims=True)  # (1, N)
        sol = s * (grad_upstream - gs)                         # (C, N)
        return [sol]
        #####################################################


class CrossEntropyLoss(Operation):
    def __repr__(self):
        return "CrossEntropyLoss"

    def forward(self, pred: np.ndarray, target: np.ndarray):
        # pred: probs (softmax output), target: one-hot; average over batch
        N = target.shape[1]
        loss = -np.sum(target * np.log(pred + 1e-8)) / N
        return loss

    def _backward(self, grad_upstream: np.ndarray, pred: np.ndarray, target: np.ndarray):
        ############### YOUR CODE ###########################
        ### TODO: Return the gradients w.r.t. pred, target
        N = target.shape[1]
        dpred = -(target / (pred + 1e-8)) / N            # (C, N)
        dtarget = -(np.log(pred + 1e-8)) / N             # (C, N)

        sol1 = grad_upstream * dpred                     # chain with upstream
        sol2 = grad_upstream * dtarget
        return [sol1, sol2]
        #####################################################


class SoftmaxCrossEntropyLoss(Operation):
    def __repr__(self):
        return "Softmax+CE"

    def forward(self, logit: np.ndarray, target: np.ndarray):
        ############### YOUR CODE ###########################
        # TODO: Implement softmax, and then cross entropy loss
        #       Return the cross entropy loss of the logit and target
        shift = logit - np.max(logit, axis=0, keepdims=True)
        exp = np.exp(shift)
        s = exp / np.sum(exp, axis=0, keepdims=True)
        self._last_softmax = s  # cache for backward
        N = target.shape[1]
        loss = -np.sum(target * np.log(s + 1e-8)) / N
        return loss
        #####################################################

    def _backward(self, grad_upstream: np.ndarray, logit: np.ndarray, target: np.ndarray):
        ############### YOUR CODE ###########################
        ### TODO: Return the gradients w.r.t. logit, target
        s = getattr(self, "_last_softmax", None)
        if s is None:
            shift = logit - np.max(logit, axis=0, keepdims=True)
            exp = np.exp(shift)
            s = exp / np.sum(exp, axis=0, keepdims=True)

        N = target.shape[1]
        dlogit = (s - target) / N                        # (C, N) — standard fused gradient
        dtarget = -(np.log(s + 1e-8)) / N                # (C, N)

        sol1 = grad_upstream * dlogit
        sol2 = grad_upstream * dtarget
        return [sol1, sol2]
        #####################################################

# minimal setup for the test
# classes x batch (C, N)
some_fixed_value  = np.array([
    [ 1.0, -1.0,  0.5,  2.0],
    [ 0.0,  0.5, -0.5,  1.0],
    [-1.0,  2.0,  1.5, -0.5],
], dtype=float)

# one-hot targets for columns: [0, 2, 1, 1]
some_target_value = np.zeros_like(some_fixed_value)
some_target_value[0, 0] = 1
some_target_value[2, 1] = 1
some_target_value[1, 2] = 1
some_target_value[1, 3] = 1

# expected gradient wrt logits for CE(softmax(logit), target)
shift = some_fixed_value - np.max(some_fixed_value, axis=0, keepdims=True)
exp = np.exp(shift)
soft = exp / np.sum(exp, axis=0, keepdims=True)
N = some_fixed_value.shape[1]
expected_value = (soft - some_target_value) / N

# ---------------- your snippet (minimal changes) ----------------
logit1 = Node(value=some_fixed_value)
target1 = Node(value=some_target_value)
softmax_logit = get_node(parents=[logit1], op=Softmax())
final_loss1 =  get_node(parents=[softmax_logit, target1], op=CrossEntropyLoss())
final_loss1.forward()
final_loss1.backward()
print(np.allclose(logit1.grad, expected_value))

logit2 = Node(value=some_fixed_value.copy())
target2 = Node(value=some_target_value.copy())
final_loss2 = get_node(parents=[logit2, target2], op=SoftmaxCrossEntropyLoss())
final_loss2.forward()
final_loss2.backward()
print(np.allclose(final_loss2.value, final_loss1.value))
print(np.allclose(logit2.grad, logit1.grad))

"""When you implement them correctly, you should see that the two approaches return the same forward and backward values:

```
logit1 = Node(value=some_fixed_value)
target1 = Node(value=some_target_value)
softmax_logit = get_node(parents=[logit1], op=Softmax())
final_loss1 =  get_node(parents=[softmax_logit, target1], op=CrossEntropyLoss())
final_loss1.forward()
final_loss1.backward()
print(np.allclose(logit1.grad, expected_value))
```

```
logit2 = Node(value=same_value_as_logit1)
target2 = Node(value=same_value_as_target1)
final_loss2 = get_node(parents=[logit2, target2], op=SoftmaxCrossEntropyLoss())
final_loss2.forward()
final_loss2.backward()
print(np.allclose(final_loss2.value, final_loss1.value))
print(np.allclose(logit2.grad, logit1.grad))
```

## 2.c Train the MLP (1 point)

Finally, we can train the autodiff-based MLP model! Complete the step_network() function below. As you train, check whether your model can reach 90%+ accuracy within 500 steps (it should given the random seed provided, if every operation is implemented correctly). Once the training is complete, you can visualize the convergence by running the visualize_convergence() function below.
"""

#################### DO NOT MODIFY ####################

def visualize_convergence(model, X, y):

    h = 0.25
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                        np.arange(y_min, y_max, h))
    Xmesh = np.c_[xx.ravel(), yy.ravel()]

    model_inputs = Node(value=Xmesh.T)
    out = model(model_inputs)
    out.forward()
    pred = np.argmax(out.value, axis=0)

    Z = np.where(pred > 0, 1, -1).astype(int)
    Z = Z.reshape(xx.shape)

    fig = plt.figure()
    plt.contourf(xx, yy, Z, levels=[-1,0,2],alpha=0.8, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.coolwarm)
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())

#################### DO NOT MODIFY ####################
X, y = make_moons(n_samples=100, noise=0.1)
y = y*2 - 1 # make y be -1 or 1
plt.figure(figsize=(5,5))
plt.scatter(X[:,0], X[:,1], c=y, s=20, cmap='jet')

#################### DO NOT MODIFY ####################
model = LinearMLP([2, 16, 2]) # 2 layer MLP
X_node = get_node(name='X', value=X.T, op=None, parents=[])
y_onehot = OneHotEncoder().fit_transform(y.reshape(-1,1)).toarray()
y_node = get_node(name='y', value=y_onehot.T, op=None, parents=[])

# Before training
layer_output = model(X_node)
loss = get_node(name='loss', op=SoftmaxCrossEntropyLoss(), parents=[layer_output, y_node])
loss.forward()
loss.backward()

print(loss.value)

def step_network(network, inputs, targets, learning_rate):

    #################### YOUR CODE ############################
    # TODO: Complete the training code using the Node() class,
    #       and operations (if needed) we built earlier.
    #       This function should return the loss from that step.
    #       Hint: refer to the week2 homework code to implement
    #             a new version of the step_network using the Node
    #             and Operations we built

    def _unwrap_value(x):
        """Return a raw ndarray (unwrap Node and any nested .value)."""
        v = x.value if hasattr(x, "value") else x
        while hasattr(v, "value"):
            v = v.value
        return v

    def _to_2d_float(a):
        a = np.asarray(a, dtype=float)
        if a.ndim == 1:
            a = a[:, None]   # (d,) -> (d,1)
        return a

    # Inputs: ensure Node with 2D float value (in_dim, batch)
    if hasattr(inputs, "value"):
        x_node = inputs
        x_node.value = _to_2d_float(_unwrap_value(inputs))
    else:
        x_node = Node(name="X", value=_to_2d_float(inputs))

    # Targets: ensure Node with 2D float value (num_classes, batch)
    if hasattr(targets, "value"):
        t_node = targets
        t_node.value = _to_2d_float(_unwrap_value(targets))
    else:
        t_node = Node(name="Y", value=_to_2d_float(targets))

    # Forward through the network to get logits (last layer should be linear)
    logits = network(x_node)

    # Softmax + Cross-Entropy loss as a single op
    loss_node = get_node(parents=[logits, t_node], op=SoftmaxCrossEntropyLoss(), name="loss")

    # Compute loss value
    loss_node.forward()
    loss = float(loss_node.value)

    # Backprop + SGD update
    network.zero_grad()
    loss_node.backward()
    for p in network.parameters():
        p.value -= learning_rate * p.grad

    return loss
    ##########################################################



def train_linear_mlp(mlp, learning_rate, n_iterations, inputs, targets):
    losses = []
    acc = []
    for _ in range(n_iterations):
        loss = step_network(mlp, inputs, targets, learning_rate)
        losses.append(loss)

    return losses

############### SANITY CHECK ###############
SEED = 123
np.random.seed(SEED)

model = LinearMLP([2, 16, 2]) # one layer MLP, input_dim=2, hidden_dim=16, output_dim=2
X_node = get_node(name='X', value=X.T, op=None, parents=[])
y_onehot = OneHotEncoder().fit_transform(y.reshape(-1,1)).toarray()
y_node = get_node(name='y', value=y_onehot.T, op=None, parents=[])
losses = train_linear_mlp(model, 0.2, 500, X_node, y_node)

# accuracy on the train set
out = model(X_node)
out.forward()

print("Accuracy: ", (np.argmax(out.value, axis=0) == ((y > 0) * 1)).mean())
visualize_convergence(model, X, y)
