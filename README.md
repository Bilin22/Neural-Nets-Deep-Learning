# Neural Nets and Deep Learning

My notes and homework from **CSC413/2516: Neural Networks and Deep Learning** (University of Toronto, Fall 2025). The course runs from linear regression to transformers, LoRA and distributed training. Most of the core pieces are built from scratch in NumPy or PyTorch. This README is a guide to the repo: each week pairs the key ideas from my handwritten notes with the code I wrote.

> **Academic integrity:** this repo is a personal learning record and portfolio. If you are taking CSC413/2516 or a similar course, follow your course's collaboration policy and don't copy these solutions. The problem scaffolding and tests in each homework were written by the course staff.

## At a glance

| Week | Topic | Notes | Code | Highlight |
|---|---|---|---|---|
| 1 | [Prerequisites: Linear & Softmax Regression](#week-1--prerequisites-linear--softmax-regression) | [PDF](Notes/Week%231-prereq.pdf) | [`Fall25_HW1_Regression.py`](Codes/Fall25_HW1_Regression.py) | Linear, L1 and softmax regression from scratch |
| 2 | [Multilayer Perceptrons & Backpropagation](#week-2--multilayer-perceptrons--backpropagation) | [PDF](Notes/Week%232MLP.pdf) | [`Fall25_HW2_MLP.py`](Codes/Fall25_HW2_MLP.py) | Hand-derived backprop for ReLU MLPs |
| 3 | [Autodiff & Regularization](#week-3--autodiff--regularization) | [PDF](Notes/Week%233Autodiff+Regularization.pdf) | [`fall25_hw3_autodiff.py`](Codes/fall25_hw3_autodiff.py) | Reverse-mode autodiff engine from scratch |
| 4 | [Optimizers & Initialization](#week-4--optimizers--initialization) | [PDF](Notes/Week%234optimizer.pdf) | [`fall25_hw4_optimizer.py`](Codes/fall25_hw4_optimizer.py) | SGD, Momentum, Adam, AdamW in NumPy |
| 5 | [Convolutional Neural Networks](#week-5--convolutional-neural-networks) | [PDF](Notes/Week%235CNN.pdf) | [`Hw5_CNNs.py`](Codes/Hw5_CNNs.py) | Strided, padded convolution from scratch in NumPy |
| 6 | [Recurrent Neural Networks](#week-6--recurrent-neural-networks) | [PDF](Notes/Week%236RNN.pdf) | [`fall25_hw6_rnn.py`](Codes/fall25_hw6_rnn.py) | Char-level RNN/GRU language model from scratch |
| 7 | [Attention](#week-7--attention) | [PDF](Notes/Week%237Attention.pdf) | [`Fall25_Hw7_Attention.py`](Codes/Fall25_Hw7_Attention.py) | Additive, scaled-dot and multi-head attention pooling |
| 8 | [Transformers](#week-8--transformers) | [PDF](Notes/Week%238Transformer.pdf) | [`fall25_hw8_transformer_part1.py`](Codes/fall25_hw8_transformer_part1.py) | Fine-tuned TinyBERT on AG News |
| 9 | [Decoder-only Transformers & Modern Variants](#week-9--decoder-only-transformers--modern-variants) | [PDF](Notes/Week%239Decoder-only-transformer.pdf) | [`Fall25_Hw9_Transformer2.py`](Codes/Fall25_Hw9_Transformer2.py) | RoPE, ALiBi, T5 biases, RMSNorm from scratch |
| 10 | [LoRA, GNNs & Mixture-of-Experts](#week-10--lora-gnns--mixture-of-experts) | [PDF](Notes/Week%2310LoRA.pdf) | [`fall25_hw10_lora.py`](Codes/fall25_hw10_lora.py) | LoRA from scratch on SmolLM2-135M |
| 11 | [Autoencoders & VAEs](#week-11--autoencoders--vaes) | [PDF](Notes/Week%2311VAE.pdf) | [`Fall25_Hw11_VAE.py`](Codes/Fall25_Hw11_VAE.py) | Convolutional β-VAE with closed-form KL |
| 12 | [Deep Learning Engineering](#week-12--deep-learning-engineering) | [PDF](Notes/Week%2312Deep-Learning-Engineering%20.pdf) | [`fall25_hw12_distributedtraining.py`](Codes/fall25_hw12_distributedtraining.py) | Simulated data and tensor parallelism |

**Built from scratch:** linear/softmax regression and MLP backprop (NumPy) · a reverse-mode autodiff engine · SGD/Momentum/Adam/AdamW · 2-D convolution · RNN/GRU language model · Bahdanau and multi-head attention · RoPE, ALiBi, T5 relative bias, RMSNorm, pre/post-norm transformer layer · LoRA · convolutional β-VAE · data and tensor parallelism with hand-written collectives.

**Tools:** NumPy · PyTorch · Hugging Face Transformers / Datasets / Sentence-Transformers · scikit-learn · Matplotlib

## Part 1 · Foundations

### Week 1 — Prerequisites: Linear & Softmax Regression
📓 [Notes](Notes/Week%231-prereq.pdf) · 💻 [Code](Codes/Fall25_HW1_Regression.py)

**Key ideas (from my notes)**
- Classic ML means hand-designed features plus a simple model with a convex loss. Deep learning learns the features end to end with gradient descent, so the loss is non-convex and training may end in a local minimum.
- Linear regression: $\hat y = w^\top x + b$ with squared error $\mathcal L = \tfrac12(\hat y - y)^2$. The closed form $w^* = (X^\top X)^{-1}X^\top y$ is expensive to compute and sometimes doesn't exist, so we use gradient descent $\theta \leftarrow \theta - \eta\nabla_\theta\mathcal L$ with $\partial\mathcal L/\partial w = (\hat y - y)\,x$ and $\partial\mathcal L/\partial b = \hat y - y$.
- SGD uses one example per step. Mini-batch GD uses $w \leftarrow w - \frac{\eta}{|B|}\sum_{i\in B}\nabla_w\mathcal L_i$. The hyperparameters are $\eta$, batch size, stopping criterion and initialization scheme.
- Softmax regression: $\hat y = \mathrm{softmax}(Wx + b)$ with $\mathrm{softmax}(o)_j = \dfrac{\exp(o_j)}{\sum_k \exp(o_k)}$. Maximizing the log-likelihood is the same as minimizing the cross-entropy $-\sum_j y_j \log \hat y_j$.
- The gradient with respect to the logits simplifies to $\dfrac{\partial \mathcal L}{\partial o_j} = \mathrm{softmax}(o)_j - y_j = \hat y_j - y_j$.

**What I built**
- [Linear regression by gradient descent](Codes/Fall25_HW1_Regression.py#L77-L139): MSE loss and hand-derived weight and bias gradients, vectorized in NumPy.
- [Robust (L1) regression](Codes/Fall25_HW1_Regression.py#L202-L221): mean absolute error with a subgradient of $|\cdot|$ that is 0 at exact ties.
- [Softmax regression](Codes/Fall25_HW1_Regression.py#L394-L468): `softmax`, cross-entropy, and batched $\hat y - y$ gradients for $W$ and $b$.

<details>
<summary>Code highlight: softmax-regression gradients</summary>

```python
def dloss_dlogits(predicted_probs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # ...
    n = predicted_probs.shape[0]
    grad = (predicted_probs - targets) / n
    # ...
    return grad


def logistic_reg_weight_update(predicted_probs: np.ndarray, inputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # ...
    dW = dloss_dlogits(predicted_probs, targets).T @ inputs
    # ...
    return dW


def logistic_reg_bias_update(predicted_probs: np.ndarray, inputs: np.ndarray, targets: np.ndarray) -> np.ndarray:
    # ...
    db = np.sum(dloss_dlogits(predicted_probs, targets), axis=0)
    # ...
    return db
```
</details>

### Week 2 — Multilayer Perceptrons & Backpropagation
📓 [Notes](Notes/Week%232MLP.pdf) · 💻 [Code](Codes/Fall25_HW2_MLP.py)

**Key ideas (from my notes)**
- Stacked linear layers collapse into one: $O = XW_1W_2 = XW$. An elementwise nonlinearity breaks this: $H = \sigma(XW_1 + b_1)$, $O = HW_2 + b_2$.
- Common activations:
  - sigmoid, with $\sigma'(x) = \sigma(x)(1-\sigma(x))$ (at most $\tfrac14$)
  - ReLU $= \max(0, x)$, whose derivative is a step function
  - $\tanh(x) = 2\,\mathrm{sigmoid}(2x) - 1$
  - ELU
- Backprop notation: $z^m = W^m a^{m-1} + b^m$ and $a^m = \sigma^m(z^m)$. Backprop then runs this recursion from the output layer down:
  $$\frac{\partial C}{\partial z^m} = \Big(W^{m+1\,\top}\frac{\partial C}{\partial z^{m+1}}\Big)\odot\frac{\partial a^m}{\partial z^m},\qquad \frac{\partial C}{\partial W^m} = \frac{\partial C}{\partial z^m}\,a^{m-1\,\top}$$
- Universal approximation theorem: an MLP with one hidden layer, if wide enough, can approximate any continuous function on a compact domain arbitrarily well. The critiques are that this means it can overfit, the weights may be huge, and the theorem doesn't tell us how to find them.

**What I built**
- [Backprop for a linear MLP](Codes/Fall25_HW2_MLP.py#L258-L325): error signals propagated with $W^\top\delta$, plus weight and bias gradients and the SGD update.
- [Activations and their derivatives](Codes/Fall25_HW2_MLP.py#L397-L515): ReLU, sigmoid, ELU, tanh built from sigmoid, and SqueLU $=\sqrt{\mathrm{ReLU}(x)}$. SqueLU's derivative evaluates $0^{-1/2}\cdot 0$ for $x \le 0$, which produces the NaNs the homework asks about.
- [ReLU MLP forward pass and backprop](Codes/Fall25_HW2_MLP.py#L578-L671): caches the pre-activations, applies the ReLU mask in the delta recursion, and keeps the output layer linear.

<details>
<summary>Code highlight: delta recursion through ReLU layers</summary>

```python
def compute_relu_mlp_partial_derivatives(
    network: LinearMLP, cost_partials: List[np.typing.ArrayLike], pre_activations
):
    for ind, (layer, pre_activation) in enumerate(
        zip(reversed(network.layers), reversed(pre_activations))
    ):
        # ...
        delta_z_l = cost_partials[-1]          # dL/dz_l (current layer output)
        h_l = pre_activation                   # (d_l, N)
        # last layer (ind==0 in reversed order) is linear; hidden layers have ReLU
        if ind == 0:
            delta_h_l = delta_z_l              # no activation on last layer
        else:
            delta_h_l = delta_z_l * relu_derivative(h_l)

        delta_prev = layer.weights.T @ delta_h_l   # dL/dz_{l-1}
        cost_partials.append(delta_prev)

    # ...
    cost_partials.reverse()
```
</details>

### Week 3 — Autodiff & Regularization
📓 [Notes](Notes/Week%233Autodiff+Regularization.pdf) · 💻 [Code](Codes/fall25_hw3_autodiff.py)

**Key ideas (from my notes)**
- Cost of backprop: the forward pass is about $|\theta|$ and the backward pass about $2|\theta|$, for a total of about $3|\theta|$. The recursion multiplies by $W^{m+1\,\top}$ and by $\sigma'$ (at most $\tfrac14$ for sigmoid) at every layer, so gradients can **vanish** or **explode**. ReLU behaves better here.
- Glorot initialization: take $o = Wx$ with $x_j \sim \mathcal N(0,1)$ and $w_{ij} \sim \mathcal N(0,\sigma^2)$, so $\mathrm{Var}[o_i] = n_{in}\sigma^2$.
  - The forward pass wants $n_{in}\sigma^2 = 1$ and the backward pass wants $n_{out}\sigma^2 = 1$.
  - Averaging the two gives $\sigma = \sqrt{2/(n_{in}+n_{out})}$.
- Autodiff has three steps:
  1. Break the computation into simple operations.
  2. Define the derivative of each operation.
  3. Record the operations in a computational graph (a DAG).

  A gradient is then the product of local derivatives along the path from the loss to the parameter.
- L2 regularization adds $\lambda\Vert w\Vert_2^2$ to the loss, which turns the update into **weight decay**: $w \leftarrow (1 - 2\eta\lambda)\,w - \eta\nabla_w\mathcal L$.
- **Dropout:** $x_i' = 0$ with probability $p$, otherwise $x_i' = x_i/(1-p)$, so $\mathbb E[x_i'] = x_i$.

**What I built**
- [Operations with forward and backward passes](Codes/fall25_hw3_autodiff.py#L76-L154): `Add`, `Mul`, `ReLU`, `MatMul` (e.g. $\partial/\partial X = G\,Y^\top$, $\partial/\partial Y = X^\top G$).
- [`topo_sort` and `Node`](Codes/fall25_hw3_autodiff.py#L200-L264): DFS topological sort and lazy forward evaluation. Gradients are accumulated in reverse topological order.
- [`Softmax`, `CrossEntropyLoss`, fused `SoftmaxCrossEntropyLoss`](Codes/fall25_hw3_autodiff.py#L465-L550): numerically stable softmax. Its backward pass is the Jacobian-vector product $s\odot(g - \langle g, s\rangle)$, and the fused operation's gradient is $(s - y)/N$.
- [MLP trained on my own autodiff](Codes/fall25_hw3_autodiff.py#L664-L717): builds the graph, then runs forward, `backward()` and the SGD update on `Node` parameters.

<details>
<summary>Code highlight: reverse-mode backward pass</summary>

```python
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
```
</details>

### Week 4 — Optimizers & Initialization
📓 [Notes](Notes/Week%234optimizer.pdf) · 💻 [Code](Codes/fall25_hw4_optimizer.py)

**Key ideas (from my notes)**
- Gradient descent follows from a first-order Taylor expansion: $f(x - \eta f'(x)) = f(x) - \eta f'(x)^2 + O(\eta^2 f'(x)^2) \le f(x)$ when $\eta$ is small. If $\eta$ is too small, progress is slow; if it is too big, the iterates bounce around.
- Batch GD uses $\nabla\mathcal L = \frac1n\sum_i \nabla\mathcal L_i$. SGD's gradient is unbiased ($\mathbb E[\nabla\mathcal L_i] = \nabla\mathcal L$), but each step optimizes a different function, so progress can stall near the minimum. Mini-batch GD sits between the two.
- Learning-rate schedules can be constant, piecewise, or exponential ($\eta_0 e^{-\lambda t}$).
- Momentum: $v_t \leftarrow \beta v_{t-1} + g_t$ and $\theta_t \leftarrow \theta_{t-1} - \eta v_t$. With $\beta = 0$ this is plain GD; the default is $\beta \approx 0.9$. Steps get bigger when the gradient points the same way each time and smaller when it doesn't.
- Adaptive methods give each parameter its own effective step size. In Adam:
  - Moment estimates: $v_t = \beta_1 v_{t-1} + (1-\beta_1)g_t$ and $s_t = \beta_2 s_{t-1} + (1-\beta_2)g_t^2$.
  - Bias correction: with $v_0 = 0$, the weights in $v_t$ sum to $1-\beta_1^t$, so the estimates are corrected to $\hat v_t = v_t/(1-\beta_1^t)$ and $\hat s_t = s_t/(1-\beta_2^t)$.
  - Update: $\theta_t = \theta_{t-1} - \eta\,\hat v_t/(\sqrt{\hat s_t}+\epsilon)$.
  - Defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\eta = 10^{-3}$, $\epsilon = 10^{-8}$. The cost is storing $v_t$ and $s_t$.

**What I built**
- NumPy optimizers, each a `step` function: [`SGD`](Codes/fall25_hw4_optimizer.py#L80-L92), [`SGDMomentum`](Codes/fall25_hw4_optimizer.py#L114-L131), [`Adam`](Codes/fall25_hw4_optimizer.py#L152-L181) with bias correction, and [`AdamW`](Codes/fall25_hw4_optimizer.py#L222-L250) with decoupled weight decay. Each was tuned to reach the minimum of a 2-D test function to within $10^{-3}$ in 100 steps or fewer.
- [ReLU MLP trained with these optimizers](Codes/fall25_hw4_optimizer.py#L518-L567): connects the Week 2 backprop to them and compares their loss curves.
- [`init_glorot`](Codes/fall25_hw4_optimizer.py#L636-L647): Glorot-uniform weights $\mathcal U[\pm\sqrt{6/(n_{in}+n_{out})}]$, compared against all-ones and ×100 initializations.

<details>
<summary>Code highlight: Adam.step</summary>

```python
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
```
</details>

## Part 2 · Architectures

### Week 5 — Convolutional Neural Networks
📓 [Notes](Notes/Week%235CNN.pdf) · 💻 [Code](Codes/Hw5_CNNs.py)

**Key ideas (from my notes)**
- **Translation invariance** and **locality** reduce a dense layer $H_{ij} = U_{ij} + \sum_{k,l} W_{ij,kl}X_{kl}$ to a convolution $H_{ij} = u + \sum_{a=-\Delta}^{\Delta}\sum_{b=-\Delta}^{\Delta} V_{ab}\,X_{i+a,j+b}$.
- Output size is $\lfloor (n - k + 2p)/s \rfloor + 1$. "Same" padding (odd $k$, stride 1) adds $(k-1)/2$ zeros on each edge, and stride greater than 1 downsamples.
- Receptive field: $RF_n = RF_{n-1} + (k_n - 1)\prod_{i<n} s_i$. For example, three 3×3 convolutions with stride 2×3 give a 15×27 receptive field.
- Parameter counts are $k_h k_w C_{in} C_{out} + C_{out}$ for a Conv2D layer and $2C_{out}$ ($\gamma, \beta$) for BatchNorm. Max or average pooling aggregates spatial information.
- BatchNorm computes $\gamma\odot\frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} + \beta$ and uses running averages of the statistics at inference time. Residual blocks compute $f(x) + x$, adding a 1×1 conv on the skip path when the shapes differ. ResNet ends with **global average pooling**.

**What I built**
- [`convolution` from scratch](Codes/Hw5_CNNs.py#L57-L102): true convolution (flipped kernel) with padding and stride, plus [`output_shape_of_conv`](Codes/Hw5_CNNs.py#L40-L54) and a hand-designed "+" detector kernel.
- [Convolution as a matrix–vector product](Codes/Hw5_CNNs.py#L286-L343): Toeplitz-style matrices for 1-D and 2-D (stride 2) convolutions.
- [Parameter counts and receptive fields](Codes/Hw5_CNNs.py#L145-L272) for three CNNs, including strided and BatchNorm variants.
- [PyTorch `CNN`](Codes/Hw5_CNNs.py#L404-L463) (two Conv→BN→ReLU→MaxPool blocks, then a fully connected layer) with its [training step](Codes/Hw5_CNNs.py#L575-L611), trained on a 5-class CIFAR-10 subset with flip and crop augmentation.

<details>
<summary>Code highlight: convolution with padding & stride</summary>

```python
def convolution(
    image: np.typing.ArrayLike,
    kernel: np.typing.ArrayLike,
    padding: int = 0,
    stride: int = 1,
) -> np.typing.ArrayLike:
    # ...
    res = np.zeros((out_height, out_width))
    # ...
    padded_image = np.pad(image, padding, mode='constant')
    # ...
    kernel_height, kernel_width = kernel.shape
    for i in range(out_height):
        for j in range(out_width):
            # Extract the image patch
            h_start = i * stride
            h_end = h_start + kernel_height
            w_start = j * stride
            w_end = w_start + kernel_width
            image_patch = padded_image[h_start:h_end, w_start:w_end]
            # ...
            res[i, j] = np.sum(image_patch * np.flip(kernel))
    # ...
    return res
```
</details>

### Week 6 — Recurrent Neural Networks
📓 [Notes](Notes/Week%236RNN.pdf) · 💻 [Code](Codes/fall25_hw6_rnn.py)

**Key ideas (from my notes)**
- Sequences have a natural autoregressive factorization, $p(x_1,\dots,x_T) = \prod_t p(x_t \mid x_{t-1},\dots,x_1)$. A single model handles prefixes of any length, so next-token prediction is $|V|$-way classification. Tokens are one-hot vectors, and multiplying by the embedding matrix selects one column.
- Vanilla RNN: $h_t = \sigma(W_x x_t + W_h h_{t-1} + b_h)$ and $o_t = W_o h_t + b_o$. The number of parameters doesn't depend on sequence length.
- Backprop through time: $\frac{dh_t}{dW_h}$ has a direct term and an indirect term through $h_{t-1}$. Unrolling the recurrence $a_t = b_t + c_t a_{t-1}$ gives $a_t = b_t + \sum_{i=1}^{t-1}\big(\prod_{j=i+1}^{t} c_j\big) b_i$. These are repeated products of the same Jacobians, so gradients explode or vanish.
- LSTM: the gates are $I_t, F_t, O_t = \sigma(W_{x\cdot}x_t + W_{h\cdot}h_{t-1} + b_\cdot)$ and the candidate is $\tilde C_t = \tanh(\cdot)$. The cell updates as $C_t = F_t\odot C_{t-1} + I_t\odot\tilde C_t$, with $h_t = O_t\odot\tanh(C_t)$.
- Variants and training:
  - Deep and bidirectional RNNs.
  - Teacher forcing: feed the ground-truth prefix and predict the next token.
  - Seq2seq: the encoder produces $c = h_T$ and the decoder computes $s_{t'} = g(y_{t'-1}, s_{t'-1}, c)$.
  - Parameter counting: an LSTM with input size 3 and hidden size 2 has $4(3\cdot2 + 2\cdot2 + 2) = 48$ parameters.

**What I built**
- [`Vocab`](Codes/fall25_hw6_rnn.py#L82-L125) and [`CharDataset`](Codes/fall25_hw6_rnn.py#L159-L198): character-level tokenizer with `<unk>` and `min_freq`, producing (X, Y) windows where Y is X shifted by one position.
- [`RNNScratch`](Codes/fall25_hw6_rnn.py#L225-L271): tanh RNN built from `nn.Parameter`s with Glorot-normal initialization ($\sigma=\sqrt{2/(n_{in}+n_{out})}$).
- [`GRUScratch`](Codes/fall25_hw6_rnn.py#L316-L357): update gate, reset gate and candidate state written from scratch.
- [`RNNLMScratch`](Codes/fall25_hw6_rnn.py#L378-L438): language-model wrapper that warms up on a prefix and then generates greedily, token by token. It is trained with [`Trainer.fit`](Codes/fall25_hw6_rnn.py#L473-L514), which uses gradient-norm clipping.

<details>
<summary>Code highlight: GRUScratch.forward</summary>

```python
    def forward(self, inputs, state=None):
        outputs=[]
        ########################## YOUR CODE ##########################
        if state is None:
        # Initial state with shape: (batch_size, num_hiddens)
        # The batch size is the second dimension of inputs
          state = torch.zeros((inputs.shape[1], self.num_hiddens),
                      device=inputs.device)

        for X in inputs:
            # X shape is (batch_size, num_inputs)
            # state shape is (batch_size, num_hiddens)
            # W_x* shapes are (num_hiddens, num_inputs); W_h* shapes are (num_hiddens, num_hiddens)
            # so the products are X @ W_x*.T and state @ W_h*.T
            Z = torch.sigmoid(torch.matmul(X, self.W_xz.T) +
                            torch.matmul(state, self.W_hz.T) + self.b_z)
            R = torch.sigmoid(torch.matmul(X, self.W_xr.T) +
                            torch.matmul(state, self.W_hr.T) + self.b_r)
            H_tilde = torch.tanh(torch.matmul(X, self.W_xh.T) +
                              torch.matmul(R * state, self.W_hh.T) + self.b_h)
            state = Z * H_tilde + (1 - Z) * state
            outputs.append(state)
        return outputs, state
```
</details>

### Week 7 — Attention
📓 [Notes](Notes/Week%237Attention.pdf) · 💻 [Code](Codes/Fall25_Hw7_Attention.py)

**Key ideas (from my notes)**
- Attention is a soft key–value lookup: score every key against the query, $a_i=\alpha(q,k_i)$, turn the scores into weights with a softmax, and return the weighted sum of the values.
- Seq2seq bottleneck: instead of squeezing the whole input into $c=h_T$, the decoder builds a new context at every step, $c_{t'}=\sum_t \mathrm{softmax}(a)_t\,h_t$, with additive (Bahdanau) scoring $\alpha(q,k)=w_v^\top\tanh(W_q q+W_k k)$.
- Self-attention with $Q=XW_Q,\ K=XW_K,\ V=XW_V$:
  $$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  Dividing by $\sqrt{d_k}$ keeps the variance of the dot products near 1, so the softmax doesn't saturate.
- Maximum path length is $O(T/k)$ for a CNN with kernel size $k$, $O(T)$ for an RNN and $O(1)$ for self-attention, and self-attention computes every position in parallel. The attention matrix has size $T_\mathrm{out}\times T_\mathrm{in}$.

**What I built**
- [`BahdanauAttention`](Codes/Fall25_Hw7_Attention.py#L224-L281): additive scoring $q^\top\tanh(Wh_t+b)$ against a learned query. Padding is masked with `masked_fill(-inf)` before the softmax over the sequence.
- [`ScaledDotProductAttention`](Codes/Fall25_Hw7_Attention.py#L283-L335) and [`MultiplicativeAttention`](Codes/Fall25_Hw7_Attention.py#L338-L397): the $1/\sqrt{d}$ and Luong variants. The scaled version sets the weights of fully masked rows to 0 when the softmax returns NaN.
- [`MultiHeadScaledDotProductAttention`](Codes/Fall25_Hw7_Attention.py#L771-L848): one learned query per head, scores for all heads in a single `einsum`, and a learned matrix that combines the heads.
- [`AttentionNetwork`](Codes/Fall25_Hw7_Attention.py#L399-L479) (Dense → attention pooling → Dense), trained on padded, variable-length "find the k marked positions" tasks: [add / multiply / average](Codes/Fall25_Hw7_Attention.py#L59-L105).

<details>
<summary>Code highlight: multi-head attention pooling with einsum</summary>

```python
        energies = torch.einsum('bsd,nd->bns', x, self.queries.squeeze(-1))
        energies = energies / self.scale

        # Apply mask if provided
        if attention_mask is not None:
            # Ensure mask sequence length matches energies sequence length
            current_seq_len = energies.shape[2] # Mask is applied across seq_len
            if attention_mask.shape[1] != current_seq_len:
                 attention_mask = attention_mask[:, :current_seq_len]
            # ...
            expanded_mask = attention_mask.unsqueeze(1).expand_as(energies)
            energies = energies.masked_fill(expanded_mask, float('-inf'))

        # Apply softmax
        attention_weights = F.softmax(energies, dim=-1)

        # ...
        res_heads = torch.einsum('bnh,bhd->bnd', attention_weights, values)
        # Reshape for aggregation: (bs, num_heads, hidden_dim) -> (bs, num_heads * hidden_dim)
        res_heads_flat = res_heads.view(bs, self.num_heads * hidden_dim)

        # Aggregate from multi-heads back to hidden_dim
        res = torch.matmul(res_heads_flat, self.head_aggregator.T)
```
</details>

## Part 3 · Transformers & LLMs

### Week 8 — Transformers
📓 [Notes](Notes/Week%238Transformer.pdf) · 💻 [Code](Codes/fall25_hw8_transformer_part1.py)

**Key ideas (from my notes)**
- A transformer block is multi-head self-attention plus a position-wise FFN $W_2\,\phi(W_1x+b_1)+b_2$. Each sublayer has a residual connection and LayerNorm $\gamma\,(h-\mu)/\sigma+\beta$. Token embeddings and positional encodings go in at the bottom and a classifier sits on top.
- Post-LN normalizes after the residual add; pre-LN normalizes inside the residual branch. Modern variants use RMSNorm, drop the biases, and use a SwiGLU FFN $W_3\big(\phi(W_2x)\odot W_1x\big)$ with swish $\phi(x)=x\,\sigma(x)$.
- Efficient attention: FlashAttention and local attention. Multi-head (MHSA), multi-query (MQA) and grouped-query (GQA) attention differ in how many key/value heads the query heads share.
- Encoder-only models (BERT) handle classification through a [CLS] token, span extraction and token tagging. They are pretrained with masked language modelling (MLM), not the left-to-right LM objective.

**What I built**
- [TinyBERT fine-tuning](Codes/fall25_hw8_transformer_part1.py#L101-L180): fine-tuned `huawei-noah/TinyBERT_General_4L_312D` for 4-class AG News with the HF `Trainer`. Unlabelled test rows are mapped to `-100` and left out of the accuracy metric.
- [Second BERT-style model](Codes/fall25_hw8_transformer_part1.py#L199-L286): the same pipeline on a model I picked from the Hub (`Intel/bert-mini-sst2-distilled-sparse-90-1X4-block`).
- [`encode_data`](Codes/fall25_hw8_transformer_part1.py#L318-L336) + [logistic regression](Codes/fall25_hw8_transformer_part1.py#L366-L371): frozen `all-MiniLM-L6-v2` sentence embeddings with a linear classifier on top, compared against full fine-tuning.
- The from-scratch transformer block for these notes is in Week 9 ([`TransformerLayer`](Codes/Fall25_Hw9_Transformer2.py#L469-L588)).

<details>
<summary>Code highlight: TinyBERT fine-tuning with HF Trainer</summary>

```python
    # Replace -1 labels with -100 in the test set for evaluation
    test_dataset = test_dataset.map(lambda examples: {'labels': [label if label != -1 else -100 for label in examples['labels']]}, batched=True)
    # ...
    metric = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        # Exclude ignored labels (-100) from accuracy calculation
        true_labels = labels[labels != -100]
        true_predictions = predictions[labels != -100]
        return metric.compute(predictions=true_predictions, references=true_labels)


    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        # We evaluate on a small sample during training for monitoring, but predict on the full test set later
        eval_dataset=test_dataset.shuffle(seed=42).select(range(1000)),
        compute_metrics=compute_metrics,
        data_collator=data_collator, # Pass the data collator to the Trainer
    )
```
</details>

### Week 9 — Decoder-only Transformers & Modern Variants
📓 [Notes](Notes/Week%239Decoder-only-transformer.pdf) · 💻 [Code](Codes/Fall25_Hw9_Transformer2.py)

**Key ideas (from my notes)**
- Generation is autoregressive. A causal mask lets training compute every position in parallel, and a KV cache reuses past keys and values at inference.
- Scaling laws; prompting, few-shot in-context learning and instruction tuning.
- In an encoder–decoder model, cross-attention takes $Q$ from the decoder and $K,V$ from the encoder. T5 is pretrained with span corruption. Usual sizes are $d_\mathrm{ff}=4\,d_\mathrm{model}$ and $H\cdot d_\mathrm{kv}=d_\mathrm{model}$.
- Vision Transformer: cut the image into $m=hw/p^2$ patches, flatten each to $cp^2$ values, project it to $d_\mathrm{model}$, and prepend a [CLS] token.

**What I built** (the code also covers Week 8's RMSNorm, pre/post-norm and GQA)
- Positional schemes: [`sinusoidal_position_encoding`](Codes/Fall25_Hw9_Transformer2.py#L117-L130), [`t5_relative_position_bucket`](Codes/Fall25_Hw9_Transformer2.py#L153-L206) (exact buckets near zero, log-spaced buckets for long distances, bidirectional split), [`alibi_bias`](Codes/Fall25_Hw9_Transformer2.py#L261-L287) (per-head slopes $2^{-8(h+1)/H}$) and [`apply_rotary_position_embedding`](Codes/Fall25_Hw9_Transformer2.py#L289-L339) (RoPE).
- [`RMSNorm`](Codes/Fall25_Hw9_Transformer2.py#L348-L364) and [`LayerNorm`](Codes/Fall25_Hw9_Transformer2.py#L367-L395) written by hand.
- [`TransformerLayer`](Codes/Fall25_Hw9_Transformer2.py#L469-L588): causal multi-head self-attention where RoPE, ALiBi or learned T5 biases can be swapped in, with a pre-norm or post-norm switch and a 4× GELU FFN. It is wrapped in [`TinyTransformer`](Codes/Fall25_Hw9_Transformer2.py#L402-L466) and compared across shift, reversal and sorting tasks.
- [Architecture detective](Codes/Fall25_Hw9_Transformer2.py#L1119-L1200): read five mystery models' state dicts to find vocabulary and model size, FFN width, depth, norm type, MHA vs GQA, gated FFN, tied embeddings, and decoder-only vs encoder–decoder.

<details>
<summary>Code highlight: rotary position embedding (RoPE)</summary>

```python
    theta = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)).to(x.device) # (dim/2,)

    # 2. Compute angles
    # Reshape positions to (seq_len, 1) to broadcast with theta
    angles = positions.unsqueeze(-1) * theta # (seq_len, dim/2)

    # Create complex numbers for rotation
    # Reshape angles to (1, seq_len, dim/2) to broadcast with x
    angles = angles.unsqueeze(0)
    cos_angles = torch.cos(angles)
    sin_angles = torch.sin(angles)

    # Reshape x into pairs (..., seq_len, dim/2, 2)
    x_reshaped = x.reshape(*batch_dims, seq_len, dim // 2, 2)

    # Apply rotation matrix to each pair
    # [cos(m*theta) -sin(m*theta)] [q_2i  ] = [q_2i*cos - q_{2i+1}*sin]
    # [sin(m*theta)  cos(m*theta)] [q_{2i+1}]   [q_2i*sin + q_{2i+1}*cos]
    rotated_x = torch.stack([
        x_reshaped[..., 0] * cos_angles - x_reshaped[..., 1] * sin_angles,
        x_reshaped[..., 0] * sin_angles + x_reshaped[..., 1] * cos_angles,
    ], dim=-1)

    # Reshape back to original shape
    res = rotated_x.reshape(*batch_dims, seq_len, dim)
```
</details>

### Week 10 — LoRA, GNNs & Mixture-of-Experts
📓 [Notes](Notes/Week%2310LoRA.pdf) · 💻 [Code](Codes/fall25_hw10_lora.py)

**Key ideas (from my notes)**
- LoRA freezes $W_\mathrm{pre}$ and learns a low-rank update, $W=W_\mathrm{pre}+BA$ with $B\in\mathbb{R}^{n_\mathrm{out}\times r}$, $A\in\mathbb{R}^{r\times n_\mathrm{in}}$ and $r\ll\min(n_\mathrm{in},n_\mathrm{out})$. $B$ starts at 0, so $BA=0$ at initialization. Each task's adapter needs only a small fraction of the storage (my notes: ~1–10%), and merging the update into $W$ adds no inference cost.
- GNNs aggregate over neighbours, $`(AX)_i=\sum_{j\sim i}x_j`$, normalized with $D^{-1}A$ or $D^{-1/2}AD^{-1/2}$. GCN: $H=\sigma(\hat{D}^{-1/2}\hat{A}\hat{D}^{-1/2}XW)$ with $\hat{A}=A+I$ and $\hat{D}$ its degree matrix.
- GAT learns the neighbour weights: scores $e_{ij}=\mathrm{LeakyReLU}\big(v^\top[Wh_i \Vert Wh_j]\big)$, normalized with a softmax over the neighbours $j$ of $i$.
- Mixture-of-Experts: router $p=\mathrm{softmax}(Wx)$ and $\mathrm{MoE}(x)=\sum_{i\in\mathrm{top}\text{-}k}p_i\,E_i(x)$. The parameter count grows with the number of experts $n$, but compute grows only with $k$. A load-balancing loss keeps the router from favouring a few experts.

**What I built**
- [`reconstruction_err`](Codes/fall25_hw10_lora.py#L450-L475): a rank-$r$ SVD approximation of $\Delta W$ between base and fully fine-tuned SmolLM2-135M, used to test the low-rank assumption for each module (q/k/v/o/up/gate).
- [`LoRALinear`](Codes/fall25_hw10_lora.py#L550-L579): wraps a frozen `nn.Linear`. $A$ is random, $B$ starts at zero, and the output is scaled by $\alpha/r$.
- [`replace_target_with_lora_layer`](Codes/fall25_hw10_lora.py#L590-L614) + [`set_requires_grad_for_lora`](Codes/fall25_hw10_lora.py#L659-L668): find target layers by name, swap them in through `get_submodule` + `setattr`, and freeze everything except `A` and `B`.
- [LoRA training loop](Codes/fall25_hw10_lora.py#L806-L875): $r=32$, $\alpha=32$ on the attention and MLP projections ([config](Codes/fall25_hw10_lora.py#L687-L696)), AdamW with linear warmup and gradient clipping. It keeps the adapters with the best validation loss.

<details>
<summary>Code highlight: LoRALinear</summary>

```python
class LoRALinear(nn.Module):
    def __init__(self,
                 base_layer: nn.Linear,
                 in_features: int,
                 out_features: int,
                 r: int, alpha: int):
        super().__init__()
        self.base_layer = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = self.alpha / self.r

        # ...
        self.A = nn.Parameter(torch.randn(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        # ...

    def forward(self, x):
        # ...
        # Calculate the LoRA update: (x @ A.T @ B.T) * scaling
        lora_update = (x @ self.A.T @ self.B.T) * self.scaling

        return self.base_layer(x) + lora_update
```
</details>

## Part 4 · Generative Models & Systems

### Week 11 — Autoencoders & VAEs
📓 [Notes](Notes/Week%2311VAE.pdf) · 💻 [Code](Codes/Fall25_Hw11_VAE.py)

**Key ideas (from my notes)**
- An autoencoder passes $x$ through a low-dimensional bottleneck. A VAE makes the code probabilistic: a diagonal-Gaussian encoder $q(z\mid x)=\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))$ and a prior $p(z)=\mathcal{N}(0,I)$.
- Training maximizes the ELBO:
  $$\log p(x)\ \ge\ \mathbb{E}_q\big[\log p(x\mid z)\big]-\mathrm{KL}\big(q(z\mid x)\,\Vert\,p(z)\big)$$
  With a Gaussian likelihood, the reconstruction term becomes an MSE loss.
- The KL term has a closed form, $\mathrm{KL}=-\tfrac12\sum_j\big(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\big)$. Reparameterizing as $z=\mu+\sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal{N}(0,I)$ lets gradients flow through the sampling step.
- A transposed convolution multiplies by $C^\top$, the transpose of the convolution matrix. You can also see it as inserting zeros between input entries, padding, and running a stride-1 convolution, which upsamples the decoder's feature maps as in U-Net.

**What I built**
- [`reparameterize`](Codes/Fall25_Hw11_VAE.py#L232-L242) and [`loss_fn`](Codes/Fall25_Hw11_VAE.py#L249-L274): summed-pixel MSE averaged over the batch plus the analytic KL, weighted by $\beta$ (β-VAE).
- [`SimpleVAE`](Codes/Fall25_Hw11_VAE.py#L276-L323): an MLP encoder with separate $\mu$ and $\log\sigma^2$ heads and a sigmoid decoder output.
- [`ConvVAE`](Codes/Fall25_Hw11_VAE.py#L575-L651): three stride-2 `Conv2d` layers (32→16→8→4) feed the latent heads, and a mirrored `ConvTranspose2d` decoder rebuilds the 3×32×32 image. It is tuned with $\beta=0.1$ to favour reconstruction ([config](Codes/Fall25_Hw11_VAE.py#L654-L662)).

<details>
<summary>Code highlight: reparameterization trick + ELBO loss</summary>

```python
    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        # ...
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        # ...
    @staticmethod
    def loss_fn(
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ...
        recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.size(0)

        # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        # Sum over latent dimensions, then mean over batch dimension
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

        total_loss = recon_loss + beta * kl_loss
        # ...
        return total_loss, recon_loss, kl_loss
```
</details>

### Week 12 — Deep Learning Engineering
📓 [Notes](Notes/Week%2312Deep-Learning-Engineering%20.pdf) · 💻 [Code](Codes/fall25_hw12_distributedtraining.py)

**Key ideas (from my notes)**
- Training memory has four parts: parameters, activations saved for the backward pass, optimizer state, and the batch itself.
- Data parallelism replicates the model and all-reduces gradients. Tensor parallelism shards weight matrices and exchanges activations. Pipeline parallelism splits the layers across devices and leaves some devices idle (the pipeline "bubble"). Each trades memory against communication differently.
- Number formats: float32 has 8 exponent and 23 mantissa bits. float16 has 5 and 10, so its range is narrow. bfloat16 has 8 and 7, giving fp32's range with less precision. Related techniques are mixed precision, gradient accumulation for larger effective batches, and activation checkpointing (recompute activations instead of storing them).
- Responsible AI: where fairness and bias problems come from; privacy, consent and copyright of training data; and alignment as helpful, harmless and honest.

**What I built**
- [`DistributedContext.all_gather` / `all_reduce`](Codes/fall25_hw12_distributedtraining.py#L76-L140): a thread-and-barrier simulation of `torch.distributed` collectives, with per-group buffers and sum/mean reduction.
- [`split_batch`](Codes/fall25_hw12_distributedtraining.py#L179-L206) + [`dp_step`](Codes/fall25_hw12_distributedtraining.py#L209-L252): splits uneven batches without dropping examples, flattens the gradients, all-reduces and averages them, then writes them back before `optimizer.step()`. Checked against a single-worker reference run.
- [`ColumnParallelLinear`](Codes/fall25_hw12_distributedtraining.py#L387-L438) / [`RowParallelLinear`](Codes/fall25_hw12_distributedtraining.py#L486-L539): tensor-parallel layers with hand-written forward and backward passes. The column shard all-gathers its outputs and all-reduces the input gradients; the row shard all-reduces partial outputs and all-gathers the input gradients. Together they form a column→row MLP ([setup](Codes/fall25_hw12_distributedtraining.py#L659-L677)).

<details>
<summary>Code highlight: ColumnParallelLinear forward/backward</summary>

```python
    def forward(self, x: np.ndarray) -> np.ndarray:
        # ...
        self.input_cache = x
        local_output = x @ self.weight
        # ...
        if self.world_size > 1:
            all_outputs_list = self.dist_context.all_gather(local_output, self.rank, f'col_parallel_forward_{self.forward_counter}')
            output = torch.cat(all_outputs_list, dim=-1)
        else:
            output = local_output

        self.forward_counter += 1
        return output
        # ...
    def backward(self, grad_upstream):
        # ...
        grad_slice = grad_upstream[:, self.rank * self.output_size_per_partition : (self.rank + 1) * self.output_size_per_partition]
        # ...
        self.weight.grad = self.input_cache.T @ grad_slice
        # ...
        grad_input_local = grad_slice @ self.weight.T
        grad_input = self.dist_context.all_reduce(grad_input_local, self.rank, f'col_parallel_backward_{self.backward_counter}', 'sum')

        self.backward_counter += 1
        return grad_input
```
</details>

---

## Repo structure

```
.
├── Notes/          # handwritten lecture notes, one PDF per week
└── Codes/          # my homework solutions (Colab notebooks exported to .py)
```

### Running the code
Each homework started as a Google Colab notebook and was exported to a `.py` script with its explanation cells kept as strings, so the file reads top to bottom like the notebook. To run one locally:

```bash
pip install numpy matplotlib scikit-learn torch torchvision datasets transformers evaluate sentence-transformers
python Codes/fall25_hw3_autodiff.py
```

Weeks 1–4 need only NumPy, scikit-learn and Matplotlib. Weeks 8–11 download Hugging Face datasets and models and are easiest to run on a GPU, such as Colab. Week 3 also uses `graphviz` to draw computational graphs.

## Textbook
- [Dive in Deep Learning](https://d2l.ai/index.html)

## Resources
- [CNN Cheatsheet](https://stanford.edu/~shervine/teaching/cs-230/cheatsheet-convolutional-neural-networks)
- [The Unreasonable Effectiveness of Recurrent Neural Networks (blog)](https://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
- [Seq2Seq and Attention](https://lena-voita.github.io/nlp_course/seq2seq_and_attention.html)
