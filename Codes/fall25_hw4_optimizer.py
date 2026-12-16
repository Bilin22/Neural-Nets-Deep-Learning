# -*- coding: utf-8 -*-
"""Homework 4 — Optimizers and Initialization (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.
"""

import numpy as np
import matplotlib.pyplot as plt
import numpy as np

"""# Part 1: Adaptive gradient methods (4 points)

In the past problem sets, we explored different approaches to implementing gradient descent (hand-written backpropagation, autodiff). In this assignment, we will shift our focus to optimization methods—specifically, algorithms that use gradients to update model weights.

You will implement the following optimizers:

* Stochastic Gradient Descent (SGD)
* SGD with Momentum
* Adam
* AdamW

We are optimizing the following function:

$$f(x, y) = x^2 + 10y^2$$

A [contour plot](https://en.wikipedia.org/wiki/Contour_line) of this function is shown below.
"""

def plot_contour():
    x, y = np.meshgrid(np.linspace(-2, 2, 100), np.linspace(-2, 2, 100))
    plt.contour(x, y, x**2 + 10*y**2, levels=15)
    plt.plot(0, 0, 'rx', ms=20)
plot_contour()

"""As you can see, the minimum is at (0, 0), and the curve is much steeper in the y direction than in the x direction.

Minimize this function using gradient descent. Use the initial point $x = 2, y = 1$. Find one learning rate where optimization diverges and one "good" learning rate that reaches the minimum. For your solution, you should plot the steps taken by your optimizer on top of the contour plot. If you have an array `x` and another `y` which represent the x and y values followed over the course of minimization, you can plot them on top of the contor plot by doing:

```Python
plot_contour()
plt.plot(x, y, '-')
```

<!-- 1. Show that minimizing this function using [Newton's Method](http://d2l.ai/chapter_optimization/gd.html#newtons-method) will converge to the minimum in a single step.

1. Minimize this function using the momentum optimizer. Set the momentum hyperparameter to $0.9$. Can you find a learning rate that allows momentum to converge in less than 20 steps? Now, try optimizing for 100 steps. What is the largest and smallest learning rate you can use when optimizing for 100 steps and still converge near the minumum?

1. Implement the Adam optimizer. Use the standard values for all hyperparameters $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-6}, \eta = 0.001$. How many steps does it take for Adam to converge with these hyperparameters? Now, change $\eta$ to the largest value you found that worked for Momentum with 100 steps. Does Adam converge in 100 steps with this value of $\eta$? -->
"""

def f(x):
    return x[0]**2 + 10*x[1]**2

def get_gradient(x): # df()
    return np.array([2, 20])*x

def minimize(initial, optimizer, N=100):
    x = np.zeros((N, len(initial)))
    x[0, :] = initial
    for n in range(1, N):
        g = get_gradient(x[n-1])
        x[n] = optimizer.step(g, x[n - 1], n)
    return x

"""## 1.a. SGD (1 point)

1. Complete the step function in SGD class.
2. Find one "good" learning rate that minimizes the function until the solution is within a tolerance of 1e-3 from (0,0), using 50 steps.
3. (not graded) Also, try finding one learning rate where optimization diverges (not graded)!

You can visualize the convergence by doing
```
your_output = minimize([2, 1], SGD(eta=your_eta), num_steps)
plot_contour()
plt.plot(your_output[:, 0], out[:, 1], '-')

```
"""

class SGD:
    def __init__(self, eta):
        self.eta = eta

    def step(self, gradient: np.array, x: np.array, t: int):
        new_x = []
        ############ TODO: Complete the step function ############
        # Return the updated value (array) of x

        new_x = x - self.eta * gradient
        ##########################################################

        return new_x

############ FOR YOUR INFORMATION ############
plot_contour()

out = minimize([2,1], SGD(0.0909), 50)
plt.plot(out[:, 0], out[:, 1], '-')

##################### FOR ANSWER FOR SGD HYPERPARAMETER #####################
PART1_SGD_HYPERPARAMETER = {
    # 'eta': np.random.rand(1)[0]
    'eta':0.0909
}
#############################################################################

"""## 1.b SGD with momentum (1 point)

1. Complete the step function in SGDMomentum class.
2. Experiment with learning rate and beta parameters that minimizes the function until the solution is within a tolerance of 1e-3 from (0,0), using under 100 steps.
3. (not graded) What is the largest and the smallest learning rate you can find when optimizing for 100 steps and still converge near the minumum?
"""

class SGDMomentum:
    def __init__(self, eta, beta):
        self.eta = eta
        self.beta = beta
        self.state = {}

    def step(self, gradient:np.array, x:np.array, t:int):
        new_x = []
        ############ TODO: Complete the step function ############
        # get the current v
        # Use the shape of x to create a unique key for the state
        state_key = str(x.shape)
        v = self.state.get(state_key, np.zeros_like(gradient, dtype=float))
        new_v = self.beta * v + gradient
        self.state[state_key] = new_v
        new_x = x - self.eta * new_v
        ##########################################################
        return new_x

plot_contour()

out = minimize([2,1], SGDMomentum(eta=0.11, beta=0.22), 100)
plt.plot(out[:, 0], out[:, 1], '-')
np.sqrt(np.sum(np.square(out - np.array([0,0]))))

##################### YOUR ANSWER FOR SGDMOMENTUM HYPERPARAMETER #############
PART1_SGDMOMENTUM_HYPERPARAMETER = {
    'eta': 0.11,
    'beta': 0.22,
}
#############################################################################

"""## 1.c Adam (1 point)

1. Implement the step function in Adam class.
2. Try changing the learning rate to the largest value you found that worked for Momentum with 100 steps. Does Adam find the solution in 100 steps with this value? Experiment with learning rate, beta parameters, and epsilon to minimizes the function until the solution is within a tolerance of 1e-3 from (0,0), using 100 steps.
"""

class Adam:
    def __init__(self, eta, beta1, beta2, epsilon):
        self.eta = eta
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.state = {}

    def step(self, gradient:np.array, x:np.array, t:np.array):
        new_x = []
        ################### TODO: Complete the function below  ###################
        # get the v and s, if cannot find, initialized as 0
        state_key = str(x.shape)
        v = self.state.get(f"{state_key}_v", np.zeros_like(gradient, dtype=float))
        s = self.state.get(f"{state_key}_s", np.zeros_like(gradient, dtype=float))

        new_v = self.beta1 * v + (1 - self.beta1) * gradient
        new_s = self.beta2 * s + (1 - self.beta2) * gradient**2

        # bias-corrected moment estimates (using timestep t)
        v_hat = new_v / (1 - self.beta1**t)
        s_hat = new_s / (1 - self.beta2**t)


        new_x = x - self.eta * v_hat / (np.sqrt(s_hat) + self.epsilon)

        self.state[f"{state_key}_v"] = new_v
        self.state[f"{state_key}_s"] = new_s
        ##########################################################################
        return new_x

plot_contour()

out = minimize([2,1], Adam(eta=0.82, beta1=0.7, beta2=0.999, epsilon=1e-8), 100)
plt.plot(out[:, 0], out[:, 1], '-')
np.sqrt(np.sum(np.square(out - np.array([0,0]))))

##################### FOR Grading #####################
PART1_ADAM_HYPERPARAMETER = {
    'eta': 0.82,
    'beta1': 0.7,
    'beta2': 0.999,
    'epsilon': 1e-8
}
#######################################################

"""## 1.d AdamW (1 points)

While the implementation is similar to Adam, it differs in one key aspect: AdamW applies weight decay in the final parameter update (one line of change!):

$$
\theta_{t+1} = \theta_t - \eta \cdot \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t \right)
$$

Where
$$
\theta_t \text{ : current parameters at step } t \\
\eta \text{ : learning rate} \\
\hat{m}_t \text{ : bias-corrected first moment estimate (mean of gradients)} \\
\hat{v}_t \text{ : bias-corrected second moment estimate (uncentered variance of gradients)} \\
\epsilon \text{ : small constant for numerical stability} \\
\lambda \text{ : weight decay coefficient (used only in AdamW)}
$$

Experiment with learning rate, beta parameters, and epsilon to minimizes the function until the solution is within a tolerance of 1e-3 from (0,0), using 100 steps.

1. Complete the step function in AdamW class.
2. Experiment with learning rate, beta parameters, and epsilon to reach the desired minimum value.
"""

class AdamW:
    def __init__(self, eta, beta1, beta2, epsilon, weight_decay):
        self.eta = eta
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.weight_decay = weight_decay
        self.state = {}

    def step(self, gradient:np.array, x:np.array, t:np.array):
        new_x = []
        ################### TODO: Complete the function below  ###################
        state_key = str(x.shape)
        v = self.state.get(f"{state_key}_v", np.zeros_like(gradient, dtype=float))
        s = self.state.get(f"{state_key}_s", np.zeros_like(gradient, dtype=float))

        new_v = self.beta1 * v + (1 - self.beta1) * gradient
        new_s = self.beta2 * s + (1 - self.beta2) * gradient**2

        # apply bias correction
        v_hat = new_v / (1 - self.beta1**t)
        s_hat = new_s / (1 - self.beta2**t)

        # AdamW applies weight decay *after* the Adam-style update
        new_x = x - self.eta * (v_hat / (np.sqrt(s_hat) + self.epsilon) + self.weight_decay * x)
        ############################################################################
        self.state[f"{state_key}_v"] = new_v
        self.state[f"{state_key}_s"] = new_s
        return new_x

plot_contour()

out = minimize([2,1], AdamW(eta=0.9, beta1=0.7,
                            beta2=0.999, epsilon=1e-8, weight_decay=0.01), 100)
plt.plot(out[:, 0], out[:, 1], '-')
np.sqrt(np.sum(np.square(out - np.array([0,0]))))

##################### FOR Grading #####################
PART1_ADAMW_HYPERPARAMETER = {
    'eta': 0.9,
    'beta1': 0.7,
    'beta2': 0.999,
    'epsilon':1e-8,
    'weight_decay':0.01
}
#######################################################

"""# Part 2: Optimization on MLP (Point 1.5)

In this section, we will reimplement the MLP model from week 2 and train it using the optimizers you have just built. You will observe how different optimizers behave under various weight initializations. We provide the default functions from week 2, as well as the helper functions **step_relu_network_with_optimizer** and **train_relu_mlp_with_optimizer**.

You should redefine the following functions from week 2:
* relu
* relu_derivatives
* Layer
* ReLUMLP
* compute_relu_mlp_forward_passes
* compute_relu_mlp_parameter_updates
* compute_relu_mlp_partial_derivatives

TODOs:
* Redefine the **update_parameters** function in this notebook to use the optimizer you implemented.
* Then, experiment with different hyperparameter settings for each optimizer to achieve a final loss < 1 within 100 training steps.

"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
from sklearn.utils import shuffle
from sklearn.preprocessing import OneHotEncoder
SEED = 42
np.random.seed(SEED)

# Helpers reused from Homework 2 (Fall25_HW2_MLP.py)

def generate_flower_data(
    n_samples: int = 1000, noise: float = 0.1, num_classes: int = 3, seed: int = 42
):
    rand = np.random.default_rng(seed)
    t = rand.uniform(0, 2 * np.pi, n_samples)

    # Petal shape: radius varies with class count
    r = 1 + 0.3 * np.sin(num_classes * t)

    x = r * np.cos(t) + noise * rand.standard_normal(n_samples)
    y = r * np.sin(t) + noise * rand.standard_normal(n_samples)

    X = np.stack([x, y], axis=1)

    # Assign class based on petal angle region
    labels = ((t % (2 * np.pi)) / (2 * np.pi) * num_classes * 2).astype(
        int
    ) % num_classes
    y = labels.reshape(-1, 1)

    return shuffle(X, y, random_state=seed)


def visualize_classification_data(features, labels, title: str = "Flower Dataset"):
    fig, ax = plt.subplots()
    ax.scatter(x=features[:, 0], y=features[:, 1], c=labels, cmap="viridis")
    plt.title(title)
    return fig, ax


def softmax(logits: np.array) -> np.array:
    ## Softmax function slightly modified from Homework 1 since data is d_features x N_samples
    logits = logits - np.max(logits, axis=0, keepdims=True)
    exp = np.exp(logits)
    res = exp / np.sum(exp, axis=0, keepdims=True)
    # Remember softmax outputs a vector with same dimensions as the logits
    assert logits.shape == res.shape
    return res


def cross_entropy_loss(probs: np.array, targets: np.array) -> float:
    #  Cross-entropy loss: -1/N * sum y log p (See homework 1)
    n = targets.shape[1]
    loss = -np.sum(targets * np.log(probs + 1e-8)) / n
    return loss


######################## YOUR (COMPLETED) CODE FROM WEEK 2########################

def relu(x: np.array) -> np.array:
    ##########################################
    ## TODO: Compute ReLU activation,
    res = np.maximum(0, x)
    ##########################################
    assert res.shape == x.shape
    return res

def relu_derivative(x: np.array) -> np.array:
    ##########################################
    ## TODO: Compute the gradient of ReLU with respect to its inputs
    # res = ...
    res = (x > 0).astype(int) # true -> 1, false -> 0
    ##########################################
    assert res.shape == x.shape
    return res


class Layer:
    def __init__(self, input_dim, output_dim):
        # Don't change this!
        self.weights = np.random.randn(
            output_dim, input_dim
        ) * np.sqrt(2.0 / input_dim)
        self.biases = np.zeros((output_dim, 1))

    def __call__(self, X):
        ##########################################
        ## TODO: Compute the forward pass of the MLP
        ## Your Code
        # Compute (Wx + b)
        return self.weights @ X + self.biases

        ###########################################

class ReLUMLP:
    def __init__(self, layer_widths):
        self.layers = []
        ##########################################
        ## TODO: Create the layers of MLP
        for input_dim, output_dim in zip(layer_widths[:-1], layer_widths[1:]):
          self.layers.append(Layer(input_dim, output_dim))
        ##########################################

    def __call__(self, X):
        res = X
        ##########################################
        ## TODO: Implement forward pass of the ReLU MLP
        ## Hint: Don't forget to apply ReLU after each layer except the last
        if res.ndim == 1:
          res = res.reshape(-1, 1)
        L = len(self.layers)
        for i, layer in enumerate(self.layers): # index, layer
            h = layer(res)                    # pre-activation
            res= h if i == L - 1 else relu(h)  # apply ReLU except on last layer
        ##########################################
        return res

def compute_relu_mlp_forward_passes(network: ReLUMLP, inputs: np.array) -> Tuple[List[np.array], List[np.array]]:
    layer_outputs = [inputs]
    pre_activations = [inputs]
    ##########################################
    ## TODO: Forward pass - compute each layer's pre-activations (h_l) and activations (z_l, after ReLU)
    # and store them for later use
    L = len(network.layers)
    a = inputs
    for i, layer in enumerate(network.layers):
        h = layer(a)                           # h_l
        pre_activations.append(h)
        a = h if i == L - 1 else relu(h)       # z_l (identity on last layer)
        layer_outputs.append(a)
    ##########################################
    assert len(layer_outputs) == len(network.layers) + 1, (
        "Layer outputs should match number of layers"
    )
    assert len(pre_activations) == len(network.layers) + 1, (
        "Pre-activations should match number of layers"
    )
    return layer_outputs, pre_activations

def compute_relu_mlp_partial_derivatives(
    network: ReLUMLP, cost_partials: List[np.array], pre_activations
):
    for ind, (layer, pre_activation) in enumerate(
        zip(reversed(network.layers), reversed(pre_activations))
    ):
        ##########################################
        ## TODO: Compute the error signal propagated to each layer
        ## Hint: Cost partials: d z_l / d z_{l-1} = d z_l / d h_l * d h_l / d z_{l-1}
        delta_z_l = cost_partials[-1]          # dL/dz_l (current layer output)
        h_l = pre_activation                   # (d_l, N)
        # last layer (ind==0 in reversed order) is linear; hidden layers have ReLU
        if ind == 0:
            delta_h_l = delta_z_l              # no activation on last layer
        else:
            delta_h_l = delta_z_l * relu_derivative(h_l)

        delta_prev = layer.weights.T @ delta_h_l   # dL/dz_{l-1}
        cost_partials.append(delta_prev)
    ##########################################
    cost_partials.reverse()
    assert len(cost_partials) == len(network.layers) + 1, (
        "Cost partials should have one more element than layers"
    )

def compute_relu_mlp_parameter_updates(
    cost_partials: List[np.array],
    pre_activations: List[np.array],
    layer_outputs: List[np.array],
    inputs: np.array,
) -> Tuple[List[np.array], List[np.array]]:
    weight_gradients = []
    bias_gradients = []
    ##########################################
    ## TODO: Compute weight gradient
    # for cost_partial, layer_output, pre_activation in zip(
    #     cost_partials[1:], layer_outputs[:-1], pre_activations[:-1]
    # ):
    #     pass
    L = len(pre_activations) - 1  # number of layers
    for l in range(1, L + 1):
        h_l = pre_activations[l]                 # (d_l, N)
        # z_{l-1}: inputs for first layer, ReLU(h_{l-1}) for others (matches forward)
        z_prev = pre_activations[0] if l == 1 else relu(pre_activations[l - 1])

        # delta at pre-activation: hidden layers multiply by ReLU', last layer linear
        delta_z_l = cost_partials[l]             # dL/dz_l, (d_l, N)
        delta_h_l = delta_z_l if l == L else (delta_z_l * relu_derivative(h_l))

        # gradients
        dW = delta_h_l @ z_prev.T                # (d_l, d_{l-1})
        db = np.sum(delta_h_l, axis=1, keepdims=True)  # (d_l, 1)

        weight_gradients.append(dW)
        bias_gradients.append(db)
    ##########################################
    ## TODO: Compute bias gradient
    ##########################################
    assert len(weight_gradients) == len(layer_outputs) - 1, (
        "Weight gradients should match number of layers"
    )
    assert len(bias_gradients) == len(layer_outputs) - 1, (
        "Bias gradients should match number of layers"
    )
    return weight_gradients, bias_gradients


##################################################################################

################ DO NOT MODIFY ################
NUM_CLASSES = 2
N_FEATURES = 2
NUM_SAMPLES = 100
np.random.seed(SEED)

flower_X, flower_y = generate_flower_data(
    num_classes=NUM_CLASSES, n_samples=NUM_SAMPLES, noise=0
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
flower_X = scaler.fit_transform(flower_X)

visualize_classification_data(flower_X, flower_y)

############ DO NOT MODIFY ############
np.random.seed(SEED)
inputs = flower_X.T
targets = flower_y
targets = OneHotEncoder().fit_transform(targets).toarray().T

def update_parameters(
    network: ReLUMLP,
    weight_gradients: List[np.array],
    bias_gradients: List[np.array],
    optimizer,
    timestep
) -> None:

    ## TODO: Perform gradient descent by applying updates to the parameters
    ##########################################
    # Hint: call the optimizer step function, and then update the parameters.
    for layer, weight_gradient, bias_gradient in zip(network.layers, weight_gradients, bias_gradients):
        layer.weights = optimizer.step(weight_gradient, layer.weights, timestep)
        layer.biases = optimizer.step(bias_gradient, layer.biases, timestep)



    ##########################################

def get_optimizer(optimizer_class, **kwargs):
    return optimizer_class(**kwargs)

def step_relu_network_with_optimizer(network, inputs, targets, optimizer, timestep) -> float:
    layer_outputs, pre_activations = compute_relu_mlp_forward_passes(network, inputs)
    probs = softmax(layer_outputs[-1])
    ### Compute loss
    # Number of examples in the dataset
    n = targets.shape[1]
    ##  Cross-entropy: -1/N * sum y log p (See homework 1)
    loss = cross_entropy_loss(probs, targets)

    # backpropagation
    weight_gradients = []
    bias_gradients = []
    cost_partials = [1.0 / n * (probs - targets)]
    compute_relu_mlp_partial_derivatives(network, cost_partials, pre_activations)

    weight_gradients, bias_gradients = compute_relu_mlp_parameter_updates(
        cost_partials, pre_activations, layer_outputs, inputs
    )

    update_parameters(network, weight_gradients, bias_gradients, optimizer, timestep)
    return loss

def train_relu_mlp_with_optimizer(mlp, n_iterations: int, inputs, targets, optimizer):
    losses = []
    for i in range(n_iterations):
        loss = step_relu_network_with_optimizer(mlp, inputs, targets, optimizer, i+1)
        losses.append(loss)
    return losses

NUM_STEPS=100
NUM_CLASSES=2
################## YOUR HYPERPARAMETER SETTING HERE ########################
BEST_OPTIMIZER_SETTING_CASE1 = {
    'SGD': SGD(eta=PART1_SGD_HYPERPARAMETER['eta']),
    'SGDMomentum': SGDMomentum(eta=PART1_SGDMOMENTUM_HYPERPARAMETER['eta'],
                               beta=PART1_SGDMOMENTUM_HYPERPARAMETER['beta']),
    'Adam': Adam(eta=PART1_ADAM_HYPERPARAMETER['eta'],
                 beta1=PART1_ADAM_HYPERPARAMETER['beta1'],
                 beta2=PART1_ADAM_HYPERPARAMETER['beta2'],
                 epsilon=PART1_ADAM_HYPERPARAMETER['epsilon']),
    'AdamW': AdamW(eta=PART1_ADAMW_HYPERPARAMETER['eta'],
                   beta1=PART1_ADAMW_HYPERPARAMETER['beta1'],
                   beta2=PART1_ADAMW_HYPERPARAMETER['beta2'],
                   epsilon=PART1_ADAMW_HYPERPARAMETER['epsilon'],
                   weight_decay=PART1_ADAMW_HYPERPARAMETER['weight_decay'])
}
############################################################################

f, ax = plt.subplots(figsize=(8,5))
for opt in BEST_OPTIMIZER_SETTING_CASE1:
    np.random.seed(SEED)
    relu_mlp = ReLUMLP([2, 16, NUM_CLASSES])
    myoptimizer = BEST_OPTIMIZER_SETTING_CASE1[opt]
    losses = train_relu_mlp_with_optimizer(mlp=relu_mlp, n_iterations=NUM_STEPS, inputs=inputs, targets=targets, optimizer=myoptimizer)
    print(f"{myoptimizer.__class__.__name__} final loss: {losses[-1]:.4f} Variance of loss: {np.var(losses)}")
    ax.plot(losses, label=myoptimizer.__class__.__name__)
    ax.set_xlabel("Steps")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.set_title("Loss by optimizer")

"""# Part 3: Impact of network initialization on convergence behavior (1 point)


In this section, experiment with different hyperparameter settings to observe how sensitive the model can be under poor network initialization. Then, implement Glorot initialization to see how a more stable weight initialization improves convergence and helps the model train more reliably.

Essentially, Glorot initialization chooses the range of the weights so that the variance of activations and gradients is roughly the same across layers. This helps prevent common ussies of vanishing gradients or exploding gradients.

**TODOs:**

* Implement Glorot initialization:
$$
W_{ij} \sim \text{Uniform}\Big[-\text{limit}, \text{limit}\Big], \quad \text{limit} = \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}
$$

* Initialize the bias to be 0.

"""

def init_mlp(seed, init_method, num_classes=NUM_CLASSES):
    """Builds an MLP with all weights = 1 (bad initialization)."""
    np.random.seed(seed)
    relu_mlp = ReLUMLP([2, 16, 16, num_classes])
    relu_mlp = init_method(relu_mlp)
    return relu_mlp

def init_ones(mlp):
    for l in mlp.layers:
        l.weights = np.ones_like(l.weights)
    return mlp

def init_large(mlp):
    for l in mlp.layers:
        l.weights *= 100
    return mlp

def init_glorot(mlp, SEED=42):
    np.random.seed(SEED) ## DO NOT MODIFY THE SEED
    for l in mlp.layers:
    ################## YOUR CODE ##################
        fan_in = l.weights.shape[1]
        fan_out = l.weights.shape[0]
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        l.weights = np.random.uniform(-limit, limit, size=l.weights.shape)
        l.biases = np.zeros_like(l.biases)

    ###############################################
    return mlp

NUM_STEPS=100
############################## YOUR HYPERPAREMTER HERE (not graded) ##############################
BEST_OPTIMIZER_SETTING_CASE2={
    'SGD': SGD(eta=0.01),
    'SGDMomentum': SGDMomentum(eta=0.01, beta=0.9),
    'Adam': Adam(eta=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8),
    'AdamW': AdamW(eta=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.01)
}
######################################################################################

### CONSTANT INIT
plt.figure(figsize=(8,5))
for opt in BEST_OPTIMIZER_SETTING_CASE2:
    myoptimizer = BEST_OPTIMIZER_SETTING_CASE2[opt]
    model = init_mlp(SEED, init_ones)
    losses = train_relu_mlp_with_optimizer(model, NUM_STEPS, inputs, targets, myoptimizer)
    print(f"{myoptimizer.__class__.__name__} final loss: {losses[-1]:.4f} Variance of loss: {np.var(losses)}")
    plt.plot(losses, label=myoptimizer.__class__.__name__)

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss by optimizer | Constant weight")
plt.show()

### LARGE INIT
plt.figure(figsize=(8,5))
for opt in BEST_OPTIMIZER_SETTING_CASE2:
    myoptimizer = BEST_OPTIMIZER_SETTING_CASE2[opt]
    model = init_mlp(SEED, init_large)
    losses = train_relu_mlp_with_optimizer(model, NUM_STEPS, inputs, targets, myoptimizer)
    print(f"{myoptimizer.__class__.__name__} final loss: {losses[-1]:.4f} Variance of loss: {np.var(losses)}")
    plt.plot(losses, label=myoptimizer.__class__.__name__)

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss by optimizer | Large weight")
plt.show()

### Glorot INIT
for opt in BEST_OPTIMIZER_SETTING_CASE2:
    myoptimizer = BEST_OPTIMIZER_SETTING_CASE2[opt]
    model = init_mlp(SEED, init_glorot)
    losses = train_relu_mlp_with_optimizer(model, NUM_STEPS, inputs, targets, myoptimizer)
    print(f"{myoptimizer.__class__.__name__} final loss: {losses[-1]:.4f} Variance of loss: {np.var(losses)}")
    plt.plot(losses, label=myoptimizer.__class__.__name__)

plt.xlabel("Steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss by optimizer | Glorot initialization")
plt.show()
