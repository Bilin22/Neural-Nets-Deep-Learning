# Neural Nets and Deep Learning

My notes and homework for CSC413 (Neural Networks & Deep Learning), Fall 2025. Handwritten lecture notes are in `Notes/`, and homework solutions (Colab notebooks exported to `.py`) are in `Codes/`.

| Week | Topic | Notes | Code |
|---|---|---|---|
| 1 | [Linear & Softmax Regression](#week-1--linear--softmax-regression) | [PDF](Notes/Week%231-prereq.pdf) | [HW1](Codes/Fall25_HW1_Regression.py) |
| 2 | [Multilayer Perceptrons & Backpropagation](#week-2--multilayer-perceptrons--backpropagation) | [PDF](Notes/Week%232MLP.pdf) | [HW2](Codes/Fall25_HW2_MLP.py) |
| 3 | [Autodiff & Regularization](#week-3--autodiff--regularization) | [PDF](Notes/Week%233Autodiff+Regularization.pdf) | [HW3](Codes/fall25_hw3_autodiff.py) |
| 4 | [Optimizers & Initialization](#week-4--optimizers--initialization) | [PDF](Notes/Week%234optimizer.pdf) | [HW4](Codes/fall25_hw4_optimizer.py) |
| 5 | [Convolutional Neural Networks](#week-5--convolutional-neural-networks) | [PDF](Notes/Week%235CNN.pdf) | [HW5](Codes/Hw5_CNNs.py) |
| 6 | [Recurrent Neural Networks](#week-6--recurrent-neural-networks) | [PDF](Notes/Week%236RNN.pdf) | [HW6](Codes/fall25_hw6_rnn.py) |
| 7 | [Attention](#week-7--attention) | [PDF](Notes/Week%237Attention.pdf) | [HW7](Codes/Fall25_Hw7_Attention.py) |
| 8 | [Transformers](#week-8--transformers) | [PDF](Notes/Week%238Transformer.pdf) | [HW8](Codes/fall25_hw8_transformer_part1.py) |
| 9 | [Decoder-only Transformers & Modern Variants](#week-9--decoder-only-transformers--modern-variants) | [PDF](Notes/Week%239Decoder-only-transformer.pdf) | [HW9](Codes/Fall25_Hw9_Transformer2.py) |
| 10 | [LoRA, GNNs & Mixture-of-Experts](#week-10--lora-gnns--mixture-of-experts) | [PDF](Notes/Week%2310LoRA.pdf) | [HW10](Codes/fall25_hw10_lora.py) |
| 11 | [Autoencoders & VAEs](#week-11--autoencoders--vaes) | [PDF](Notes/Week%2311VAE.pdf) | [HW11](Codes/Fall25_Hw11_VAE.py) |
| 12 | [Deep Learning Engineering](#week-12--deep-learning-engineering) | [PDF](Notes/Week%2312Deep-Learning-Engineering%20.pdf) | [HW12](Codes/fall25_hw12_distributedtraining.py) |

## Part 1 · Foundations

### Week 1 — Linear & Softmax Regression
- 📝 [Notes](Notes/Week%231-prereq.pdf)
- 💻 [Code](Codes/Fall25_HW1_Regression.py)

- **Gradient descent:** training by repeatedly moving the parameters a small step against the gradient of the loss.
- **Linear regression:** predicts a number as a weighted sum of the inputs plus a bias: $\hat y = w^\top x + b$, loss $\tfrac12(\hat y - y)^2$, closed form $w^* = (X^\top X)^{-1}X^\top y$.
- **Mini-batch SGD:** $w \leftarrow w - \frac{\eta}{|B|}\sum_{i\in B}\nabla_w\mathcal L_i$ (SGD is $|B| = 1$).
- **Softmax regression:** a linear model for multi-class classification that turns one score per class into probabilities: $\hat y = \mathrm{softmax}(Wx + b)$, with $\mathrm{softmax}(o)_j = e^{o_j}/\sum_k e^{o_k}$.
- **Cross-entropy:** $\mathcal L = -\sum_j y_j \log \hat y_j$ (= negative log-likelihood), with gradient $\partial\mathcal L/\partial o = \hat y - y$.

> [!NOTE]
> The course starts from the simplest learnable models. Linear regression fits a weighted sum with squared loss, and softmax regression extends this to classification with cross-entropy. Because closed-form solutions are expensive, both are trained with (mini-batch) gradient descent, which is the training loop used for the rest of the course.

**Codes:** Linear regression, robust (L1) regression and softmax regression from scratch in NumPy, with hand-derived gradients.

---

### Week 2 — Multilayer Perceptrons & Backpropagation
- 📝 [Notes](Notes/Week%232MLP.pdf)
- 💻 [Code](Codes/Fall25_HW2_MLP.py)

- **MLP:** a multilayer perceptron: fully connected layers with a nonlinear activation between them, e.g. $\hat y = W_2\,\phi(W_1x + b_1) + b_2$.
- **Why nonlinearity:** stacked linear layers collapse, $XW_1W_2 = XW$.
- **Activations:** sigmoid $\sigma(x) = 1/(1+e^{-x})$ with $\sigma' = \sigma(1-\sigma) \le \tfrac14$; $\mathrm{ReLU}(x) = \max(0, x)$; $\tanh(x) = 2\sigma(2x) - 1$.
- **Backpropagation:** the chain rule applied from the loss backward, layer by layer, to get the gradient of every parameter in one backward pass:
  $$\frac{\partial C}{\partial z^m} = \Big(W^{m+1\,\top}\frac{\partial C}{\partial z^{m+1}}\Big)\odot\frac{\partial a^m}{\partial z^m},\qquad \frac{\partial C}{\partial W^m} = \frac{\partial C}{\partial z^m}\,a^{m-1\,\top}$$
- **Universal approximation:** one wide enough hidden layer can approximate any continuous function on a compact set.

> [!NOTE]
> Linear layers alone can't go beyond a linear function, so the MLP adds nonlinear activations between them, and universal approximation says one wide hidden layer is already enough in principle. The lecture then derives backpropagation, a layer-by-layer chain-rule recursion that gives every weight's gradient.

**Codes:** Backprop for linear and ReLU MLPs, plus activations and their derivatives (including SqueLU $=\sqrt{\mathrm{ReLU}(x)}$, whose derivative gives NaN at $x \le 0$).

---

### Week 3 — Autodiff & Regularization
- 📝 [Notes](Notes/Week%233Autodiff+Regularization.pdf)
- 💻 [Code](Codes/fall25_hw3_autodiff.py)

- **Automatic differentiation:** computing exact derivatives of a program by splitting it into simple operations, each with a known local derivative, and chaining them. Reverse mode is backprop.
- **Regularization:** anything that reduces overfitting (the gap between training and test error), such as weight penalties or dropout.
- **Backprop cost:** about $3|\theta|$ (forward $|\theta|$, backward $2|\theta|$).
- **Vanishing / exploding gradients:** repeated products of $W$ and $\sigma'$ shrink or blow up.
- **Glorot initialization:** $\sigma = \sqrt{2/(n_{in}+n_{out})}$.
- **Reverse-mode autodiff:** record operations in a DAG, then multiply local derivatives from the loss back to each parameter.
- **L2 / weight decay:** $w \leftarrow (1 - 2\eta\lambda)\,w - \eta\nabla_w\mathcal L$.
- **Dropout:** $x_i \to 0$ with probability $p$, otherwise $x_i/(1-p)$, so $\mathbb E[x_i]$ is unchanged.

> [!NOTE]
> Backprop is generalized into automatic differentiation: record a computation graph of simple operations and run the chain rule backward through it. Deep networks bring vanishing and exploding gradients, which Glorot initialization addresses, and overfitting, which L2 weight decay and dropout address.

**Codes:** A reverse-mode autodiff engine (`Node`, `topo_sort`, and the `Add`, `Mul`, `ReLU`, `MatMul` and `Softmax` operations, plus a fused softmax cross-entropy), and an MLP trained with it.

---

### Week 4 — Optimizers & Initialization
- 📝 [Notes](Notes/Week%234optimizer.pdf)
- 💻 [Code](Codes/fall25_hw4_optimizer.py)

- **Optimizer:** the rule that turns gradients into parameter updates (SGD, momentum, Adam, …).
- **Initialization:** the choice of starting weights. A good one keeps activation and gradient variance stable across layers.
- **Learning-rate schedules:** constant, piecewise, exponential $\eta_t = \eta_0 e^{-\lambda t}$.
- **Momentum:** $v_t = \beta v_{t-1} + g_t$, $\theta_t = \theta_{t-1} - \eta v_t$, with $\beta \approx 0.9$.
- **Adam:**
  $$v_t = \beta_1 v_{t-1} + (1-\beta_1)g_t,\quad s_t = \beta_2 s_{t-1} + (1-\beta_2)g_t^2,\quad \hat v_t = \frac{v_t}{1-\beta_1^t},\quad \hat s_t = \frac{s_t}{1-\beta_2^t}$$
  $$\theta_t = \theta_{t-1} - \eta\,\frac{\hat v_t}{\sqrt{\hat s_t}+\epsilon}$$
  Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\eta = 10^{-3}$, $\epsilon = 10^{-8}$.

> [!NOTE]
> This lecture is about how gradients become updates. It compares full-batch, stochastic and mini-batch gradient descent and learning-rate schedules, then builds up to momentum and Adam, which adapts each parameter's step using running moments of the gradient.

**Codes:** `SGD`, `SGDMomentum`, `Adam` and `AdamW` in NumPy, used to train a ReLU MLP and compared on its loss curves, plus a comparison of Glorot initialization against bad initializations.

---

## Part 2 · Architectures

### Week 5 — Convolutional Neural Networks
- 📝 [Notes](Notes/Week%235CNN.pdf)
- 💻 [Code](Codes/Hw5_CNNs.py)

- **CNN:** a network built from convolution layers, which slide small learned filters over the input and share the same weights at every position, usually with pooling to downsample.
- **Pooling:** summarizing each local window by its max or average, which shrinks the feature map and adds some translation invariance.
- **Convolution:** a small shared kernel, from translation invariance + locality.
- **Output size:** $\lfloor (n - k + 2p)/s \rfloor + 1$.
- **Receptive field:** $RF_n = RF_{n-1} + (k_n - 1)\prod_{i<n} s_i$.
- **Parameter count:** Conv2D $k_h k_w C_{in} C_{out} + C_{out}$; BatchNorm $2C_{out}$.
- **BatchNorm:** batch statistics in training, running averages at inference.
- **Residual block:** $y = f(x) + x$.

> [!NOTE]
> Building locality and translation invariance into a dense layer turns it into a convolution: a small kernel shared across the image. The lecture covers output-size, receptive-field and parameter-count arithmetic, then BatchNorm and residual connections, which make very deep CNNs like ResNet trainable.

**Codes:** Convolution with padding and stride from scratch, convolution written as a matrix–vector product, parameter and receptive-field counts, and a PyTorch CNN trained on a 5-class subset of CIFAR-10.

---

### Week 6 — Recurrent Neural Networks
- 📝 [Notes](Notes/Week%236RNN.pdf)
- 💻 [Code](Codes/fall25_hw6_rnn.py)

- **RNN:** a network that reads a sequence one step at a time and carries a hidden state $h_t$ that summarizes everything seen so far.
- **LSTM / GRU:** gated RNNs: learned gates decide what to keep, forget and output, which helps gradients survive over long sequences.
- **Language model:** $p(x_1,\dots,x_T) = \prod_t p(x_t \mid x_{<t})$.
- **RNN:** $h_t = \sigma(W_x x_t + W_h h_{t-1} + b_h)$.
- **BPTT:** repeated Jacobian products cause exploding/vanishing gradients; fix exploding with gradient clipping.
- **LSTM:** $C_t = F_t\odot C_{t-1} + I_t\odot\tilde C_t$, $h_t = O_t\odot\tanh(C_t)$, with $4(d_{in}d_h + d_h^2 + d_h)$ parameters.

> [!NOTE]
> Language modelling is framed as next-token prediction. RNNs handle sequences by reusing the same weights at every step and carrying a hidden state. Backprop through time makes gradients explode or vanish, so the lecture introduces gradient clipping and gated cells (LSTM, GRU) that keep information over long ranges.

**Codes:** A character-level tokenizer and dataset, `RNNScratch` and `GRUScratch` written from scratch, and a language model that generates text greedily.

---

### Week 7 — Attention
- 📝 [Notes](Notes/Week%237Attention.pdf)
- 💻 [Code](Codes/Fall25_Hw7_Attention.py)

- **Attention:** each output is a weighted average of values, where the weights come from how well a query matches each key.
- **Self-attention:** attention where $Q$, $K$ and $V$ all come from the same sequence, so every position can look at every other position.
- **Multi-head attention:** several attentions run in parallel on different learned projections, and their outputs are concatenated.
- **Attention pooling:** $\sum_i \alpha(q, k_i)\,v_i$ with $\alpha = \mathrm{softmax}(a(q, k_i))$.
- **Scaled dot-product attention:**
  $$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  ($\sqrt{d_k}$ keeps score variance near 1.)
- **Self-attention vs RNN:** maximum path length $O(1)$ vs $O(T)$.

> [!NOTE]
> The fixed-size context in seq2seq is a bottleneck, so attention lets the decoder build a fresh context at every step as a softmax-weighted average of values. The lecture develops scoring functions up to scaled dot-product and multi-head self-attention, which connects any two positions in one step and runs in parallel.

**Codes:** Bahdanau, scaled dot-product, multiplicative and multi-head attention pooling, all with padding masks, tested on variable-length toy tasks.

---

## Part 3 · Transformers & LLMs

### Week 8 — Transformers
- 📝 [Notes](Notes/Week%238Transformer.pdf)
- 💻 [Code](Codes/fall25_hw8_transformer_part1.py)

- **Transformer:** a sequence model made of stacked self-attention + feed-forward blocks with no recurrence. Word order comes from positional encodings.
- **Encoder vs decoder:** an encoder sees the whole input (bidirectional), and a decoder sees only past tokens (causal) and generates output.
- **Transformer block:** MHSA → FFN, each with residual + LayerNorm.
- **Post-LN vs pre-LN:** $\mathrm{LN}(x + f(x))$ vs $x + f(\mathrm{LN}(x))$.
- **MHSA / MQA / GQA:** one K/V head per query head / one shared K/V head / one K/V head per group.
- **BERT:** encoder-only, pretrained with masked language modelling, classifies via [CLS].

> [!NOTE]
> The Transformer stacks multi-head self-attention and feed-forward blocks with residuals and normalization, with no recurrence. The lecture compares post-LN and pre-LN, modern choices (RMSNorm, SwiGLU, MQA/GQA), and encoder-only models like BERT, which are pretrained with masked language modelling and fine-tuned for classification.

**Codes:** Fine-tuning TinyBERT and a second BERT-style model on AG News with the Hugging Face `Trainer`, compared against frozen sentence embeddings with logistic regression.

---

### Week 9 — Decoder-only Transformers & Modern Variants
- 📝 [Notes](Notes/Week%239Decoder-only-transformer.pdf)
- 💻 [Code](Codes/Fall25_Hw9_Transformer2.py)

- **Decoder-only Transformer:** a stack of causally masked Transformer blocks trained to predict the next token (GPT-style LLMs).
- **Positional encoding:** a way to inject token order, since attention by itself ignores order (absolute: sinusoidal; relative: T5, ALiBi, RoPE).
- **Causal mask:** position $t$ attends only to $\le t$.
- **KV cache:** reuse past $K, V$ during generation.
- **Cross-attention:** $Q$ from decoder, $K, V$ from encoder.
- **FFN width:** $d_\mathrm{ff} = 4\,d_\mathrm{model}$.
- **ViT:** $hw/p^2$ patches, each projected to $d_\mathrm{model}$, plus a [CLS] token.

> [!NOTE]
> This lecture turns to generation. Decoder-only Transformers predict the next token under a causal mask, which allows parallel training, and use a KV cache to speed up inference. It also covers encoder–decoder cross-attention, ways of encoding position, and Vision Transformers, which treat image patches as tokens.

**Codes:** Sinusoidal, T5 relative, ALiBi and RoPE position schemes, `RMSNorm` and `LayerNorm`, and a configurable causal `TransformerLayer` compared on toy sequence tasks. Also an "architecture detective" exercise that infers a model's design from its state dict.

---

### Week 10 — LoRA, GNNs & Mixture-of-Experts
- 📝 [Notes](Notes/Week%2310LoRA.pdf)
- 💻 [Code](Codes/fall25_hw10_lora.py)

- **Parameter-efficient fine-tuning:** adapting a pretrained model by training only a small number of extra parameters while the original weights stay frozen.
- **GNN:** a graph neural network: each node updates its features by aggregating its neighbours' features.
- **LoRA:** $W = W_\mathrm{pre} + BA$, $r \ll \min(n_\mathrm{in}, n_\mathrm{out})$, $W_\mathrm{pre}$ frozen, $B$ initialized to 0.
- **GCN:** $H = \sigma(\hat{D}^{-1/2}\hat{A}\hat{D}^{-1/2}XW)$, $\hat{A} = A + I$.
- **GAT:** neighbour weights learned by attention.
- **Mixture-of-Experts (MoE):** a layer of many expert FFNs where a router sends each token to only a few of them: $\mathrm{MoE}(x) = \sum_{i\in\mathrm{top}\text{-}k} p_i\,E_i(x)$, plus a load-balancing loss.

> [!NOTE]
> Three ways to extend or adapt large models. LoRA fine-tunes through a low-rank update $BA$ on frozen weights. GNNs (GCN, GAT) apply neural layers to graph-structured data by aggregating over neighbours. Mixture-of-Experts adds capacity by routing each token to only a few expert FFNs.

**Codes:** An SVD test of the low-rank assumption on SmolLM2-135M, `LoRALinear` from scratch, swapped into the model's attention and MLP layers, and fine-tuned with $r=\alpha=32$.

---

## Part 4 · Generative Models & Systems

### Week 11 — Autoencoders & VAEs
- 📝 [Notes](Notes/Week%2311VAE.pdf)
- 💻 [Code](Codes/Fall25_Hw11_VAE.py)

- **Autoencoder:** an encoder compresses $x$ into a low-dimensional code $z$, and a decoder reconstructs $x$ from $z$. It is trained on reconstruction loss.
- **VAE:** a probabilistic autoencoder whose code is a distribution pushed towards a simple prior, so sampling $z \sim p(z)$ and decoding generates new data. Encoder $q(z\mid x) = \mathcal{N}(\mu, \mathrm{diag}(\sigma^2))$, prior $p(z) = \mathcal{N}(0, I)$.
- **ELBO:**
  $$\log p(x)\ \ge\ \mathbb{E}_q\big[\log p(x\mid z)\big]-\mathrm{KL}\big(q(z\mid x)\,\Vert\,p(z)\big)$$
- **Gaussian KL:** $-\tfrac12\sum_j\big(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\big)$.
- **Reparameterization:** $z = \mu + \sigma\odot\varepsilon$, $\varepsilon\sim\mathcal{N}(0, I)$.
- **Transposed convolution:** multiply by $C^\top$; upsamples in the decoder.

> [!NOTE]
> Autoencoders learn a compressed code by reconstructing their input. VAEs make that code probabilistic and maximize the ELBO, which is reconstruction minus a KL term towards a Gaussian prior, using the reparameterization trick so sampling can be backpropagated. Transposed convolutions are introduced for upsampling in the decoder.

**Codes:** An MLP VAE and a convolutional β-VAE (`ConvVAE`, using `ConvTranspose2d` in the decoder), trained with MSE plus $\beta\cdot$KL.

---

### Week 12 — Deep Learning Engineering
- 📝 [Notes](Notes/Week%2312Deep-Learning-Engineering%20.pdf)
- 💻 [Code](Codes/fall25_hw12_distributedtraining.py)

- **Distributed training:** splitting training across many devices to fit larger models or train faster.
- **Mixed precision:** computing in fp16/bf16 to save memory and time while keeping an fp32 master copy of the weights.
- **Training memory:** parameters + activations + optimizer state + batch.
- **Parallelism:** data (all-reduce gradients), tensor (shard weight matrices), pipeline (split layers; idle "bubble").
- **Number formats:** fp16 = 5 exponent / 10 mantissa bits; bf16 = 8 / 7 (fp32's range, less precision).
- **Memory–compute trade-offs:** mixed precision, gradient accumulation, activation checkpointing.
- **Alignment (HHH):** helpful, harmless, honest.

> [!NOTE]
> The final lecture is about training at scale. It breaks training memory into its components, then covers data, tensor and pipeline parallelism, low-precision formats (fp16, bf16) with mixed precision, and techniques such as gradient accumulation and activation checkpointing. It closes with responsible AI: data bias, privacy, copyright and alignment.

**Codes:** Simulated `all_gather` and `all_reduce`, a data-parallel training step checked against a single-worker run, and `ColumnParallelLinear` and `RowParallelLinear` with hand-written forward and backward passes.
