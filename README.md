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
[Notes](Notes/Week%231-prereq.pdf) · [Code](Codes/Fall25_HW1_Regression.py)

- Linear regression: $\hat y = w^\top x + b$ with loss $\tfrac12(\hat y - y)^2$. The closed form $(X^\top X)^{-1}X^\top y$ is expensive and may not exist, so we use gradient descent instead.
- SGD uses one example per step, and mini-batch GD averages the gradient over a batch: $w \leftarrow w - \frac{\eta}{|B|}\sum_{i\in B}\nabla_w\mathcal L_i$.
- Softmax regression: $\hat y = \mathrm{softmax}(Wx + b)$, trained with cross-entropy $-\sum_j y_j \log \hat y_j$, which is the same as maximizing the log-likelihood.
- The gradient with respect to the logits is simply $\hat y - y$.

**Codes:** Linear regression, robust (L1) regression and softmax regression from scratch in NumPy, with hand-derived gradients.

### Week 2 — Multilayer Perceptrons & Backpropagation
[Notes](Notes/Week%232MLP.pdf) · [Code](Codes/Fall25_HW2_MLP.py)

- Stacked linear layers collapse into one ($XW_1W_2 = XW$). A nonlinearity between them is what adds expressive power.
- Common activations: sigmoid ($\sigma' = \sigma(1-\sigma) \le \tfrac14$), ReLU, $\tanh(x) = 2\,\mathrm{sigmoid}(2x) - 1$, and ELU.
- Backprop runs this recursion from the output layer down:
  $$\frac{\partial C}{\partial z^m} = \Big(W^{m+1\,\top}\frac{\partial C}{\partial z^{m+1}}\Big)\odot\frac{\partial a^m}{\partial z^m},\qquad \frac{\partial C}{\partial W^m} = \frac{\partial C}{\partial z^m}\,a^{m-1\,\top}$$
- Universal approximation: one wide enough hidden layer can approximate any continuous function on a compact domain. It does not say how to find the weights, and the weights may be huge.

**Codes:** Backprop for linear and ReLU MLPs, plus activations and their derivatives (including SqueLU $=\sqrt{\mathrm{ReLU}(x)}$, whose derivative gives NaN at $x \le 0$).

### Week 3 — Autodiff & Regularization
[Notes](Notes/Week%233Autodiff+Regularization.pdf) · [Code](Codes/fall25_hw3_autodiff.py)

- Backprop costs about $3|\theta|$ (forward pass $|\theta|$, backward pass $2|\theta|$). Repeated products of weights and $\sigma'$ make gradients vanish or explode.
- Glorot initialization keeps the variance stable in both directions: $\sigma = \sqrt{2/(n_{in}+n_{out})}$.
- Autodiff splits the computation into simple operations, records them in a DAG, and multiplies local derivatives along the path from the loss back to each parameter.
- L2 regularization becomes weight decay: $w \leftarrow (1 - 2\eta\lambda)\,w - \eta\nabla_w\mathcal L$. Dropout zeroes $x_i$ with probability $p$ and otherwise scales it by $1/(1-p)$, so the expected value is unchanged.

**Codes:** A reverse-mode autodiff engine (`Node`, `topo_sort`, and the `Add`, `Mul`, `ReLU`, `MatMul` and `Softmax` operations, plus a fused softmax cross-entropy), and an MLP trained with it.

### Week 4 — Optimizers & Initialization
[Notes](Notes/Week%234optimizer.pdf) · [Code](Codes/fall25_hw4_optimizer.py)

- If the learning rate is too small, progress is slow; if it is too large, the iterates bounce around. Learning-rate schedules can be constant, piecewise or exponential ($\eta_0 e^{-\lambda t}$).
- SGD's gradient is unbiased but noisy, so it can stall near the minimum. Mini-batch GD sits between SGD and full-batch GD.
- Momentum: $v_t = \beta v_{t-1} + g_t$, $\theta_t = \theta_{t-1} - \eta v_t$, usually with $\beta \approx 0.9$.
- Adam keeps moment estimates $v_t$ and $s_t$ (of $g$ and $g^2$), bias-corrects them by dividing by $1-\beta^t$, and updates $\theta_t = \theta_{t-1} - \eta\,\hat v_t/(\sqrt{\hat s_t}+\epsilon)$. Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\eta = 10^{-3}$, $\epsilon = 10^{-8}$.

**Codes:** `SGD`, `SGDMomentum`, `Adam` and `AdamW` in NumPy, used to train a ReLU MLP and compared on its loss curves, plus a comparison of Glorot initialization against bad initializations.

## Part 2 · Architectures

### Week 5 — Convolutional Neural Networks
[Notes](Notes/Week%235CNN.pdf) · [Code](Codes/Hw5_CNNs.py)

- Translation invariance and locality reduce a dense layer to a small shared kernel, which is a convolution.
- Output size is $\lfloor (n - k + 2p)/s \rfloor + 1$, and the receptive field grows as $RF_n = RF_{n-1} + (k_n - 1)\prod_{i<n} s_i$.
- A Conv2D layer has $k_h k_w C_{in} C_{out} + C_{out}$ parameters, and BatchNorm has $2C_{out}$.
- BatchNorm normalizes with batch statistics during training and uses running averages at inference. A residual block computes $f(x) + x$, and ResNet ends with global average pooling.

**Codes:** Convolution with padding and stride from scratch, convolution written as a matrix–vector product, parameter and receptive-field counts, and a PyTorch CNN trained on a 5-class subset of CIFAR-10.

### Week 6 — Recurrent Neural Networks
[Notes](Notes/Week%236RNN.pdf) · [Code](Codes/fall25_hw6_rnn.py)

- Language modelling factorizes $p(x_1,\dots,x_T) = \prod_t p(x_t \mid x_{<t})$, so next-token prediction is $|V|$-way classification.
- RNN: $h_t = \sigma(W_x x_t + W_h h_{t-1} + b_h)$. The number of parameters doesn't depend on sequence length.
- Backprop through time multiplies the same Jacobians over and over, so gradients explode or vanish. Gradient clipping helps with exploding gradients.
- LSTM: $C_t = F_t\odot C_{t-1} + I_t\odot\tilde C_t$ and $h_t = O_t\odot\tanh(C_t)$. It has $4(d_{in}d_h + d_h^2 + d_h)$ parameters.

**Codes:** A character-level tokenizer and dataset, `RNNScratch` and `GRUScratch` written from scratch, and a language model that generates text greedily.

### Week 7 — Attention
[Notes](Notes/Week%237Attention.pdf) · [Code](Codes/Fall25_Hw7_Attention.py)

- Attention is a soft key–value lookup: score each key against the query, apply a softmax, and take the weighted sum of the values.
- It removes the seq2seq bottleneck: the decoder builds a new context $c_{t'}$ at every step instead of relying on $h_T$ alone.
- Scaled dot-product attention:
  $$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  Dividing by $\sqrt{d_k}$ keeps the variance of the scores near 1, so the softmax doesn't saturate.
- Self-attention has $O(1)$ maximum path length (RNN: $O(T)$) and computes all positions in parallel.

**Codes:** Bahdanau, scaled dot-product, multiplicative and multi-head attention pooling, all with padding masks, tested on variable-length toy tasks.

## Part 3 · Transformers & LLMs

### Week 8 — Transformers
[Notes](Notes/Week%238Transformer.pdf) · [Code](Codes/fall25_hw8_transformer_part1.py)

- A transformer block is multi-head self-attention followed by an FFN, with a residual connection and LayerNorm around each.
- Post-LN normalizes after the residual add, and pre-LN normalizes inside the branch. Modern models use RMSNorm, no biases, and a SwiGLU FFN.
- MHSA, MQA and GQA differ in how many key/value heads the query heads share.
- Encoder-only models (BERT) are pretrained with masked language modelling and classify through the [CLS] token.

**Codes:** Fine-tuning TinyBERT and a second BERT-style model on AG News with the Hugging Face `Trainer`, compared against frozen sentence embeddings with logistic regression.

### Week 9 — Decoder-only Transformers & Modern Variants
[Notes](Notes/Week%239Decoder-only-transformer.pdf) · [Code](Codes/Fall25_Hw9_Transformer2.py)

- Generation is autoregressive. A causal mask lets training run in parallel, and a KV cache speeds up inference.
- Cross-attention takes $Q$ from the decoder and $K,V$ from the encoder. Usual sizes: $d_\mathrm{ff}=4\,d_\mathrm{model}$.
- A Vision Transformer splits the image into $hw/p^2$ patches, projects each to $d_\mathrm{model}$, and prepends a [CLS] token.

**Codes:** Sinusoidal, T5 relative, ALiBi and RoPE position schemes, `RMSNorm` and `LayerNorm`, and a configurable causal `TransformerLayer` compared on toy sequence tasks. Also an "architecture detective" exercise that infers a model's design from its state dict.

### Week 10 — LoRA, GNNs & Mixture-of-Experts
[Notes](Notes/Week%2310LoRA.pdf) · [Code](Codes/fall25_hw10_lora.py)

- LoRA: freeze $W_\mathrm{pre}$ and learn $W=W_\mathrm{pre}+BA$ with rank $r\ll\min(n_\mathrm{in},n_\mathrm{out})$. $B$ starts at 0, so training starts from the pretrained model. Merging $BA$ into $W$ adds no inference cost.
- GCN: $H=\sigma(\hat{D}^{-1/2}\hat{A}\hat{D}^{-1/2}XW)$ with $\hat{A}=A+I$. GAT learns the neighbour weights with attention.
- Mixture-of-Experts: $\mathrm{MoE}(x)=\sum_{i\in\mathrm{top}\text{-}k}p_i\,E_i(x)$. Parameters grow with the number of experts, but compute grows only with $k$. A load-balancing loss keeps the router from favouring a few experts.

**Codes:** An SVD test of the low-rank assumption on SmolLM2-135M, `LoRALinear` from scratch, swapped into the model's attention and MLP layers, and fine-tuned with $r=\alpha=32$.

## Part 4 · Generative Models & Systems

### Week 11 — Autoencoders & VAEs
[Notes](Notes/Week%2311VAE.pdf) · [Code](Codes/Fall25_Hw11_VAE.py)

- A VAE uses a Gaussian encoder $q(z\mid x)=\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))$ and a prior $p(z)=\mathcal{N}(0,I)$, and maximizes the ELBO:
  $$\log p(x)\ \ge\ \mathbb{E}_q\big[\log p(x\mid z)\big]-\mathrm{KL}\big(q(z\mid x)\,\Vert\,p(z)\big)$$
- The KL term has a closed form: $-\tfrac12\sum_j\big(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\big)$.
- The reparameterization $z=\mu+\sigma\odot\varepsilon$ with $\varepsilon\sim\mathcal{N}(0,I)$ lets gradients flow through the sampling step.
- A transposed convolution multiplies by $C^\top$ and is used to upsample in the decoder.

**Codes:** An MLP VAE and a convolutional β-VAE (`ConvVAE`, using `ConvTranspose2d` in the decoder), trained with MSE plus $\beta\cdot$KL.

### Week 12 — Deep Learning Engineering
[Notes](Notes/Week%2312Deep-Learning-Engineering%20.pdf) · [Code](Codes/fall25_hw12_distributedtraining.py)

- Training memory has four parts: parameters, saved activations, optimizer state, and the batch itself.
- Data parallelism all-reduces gradients, tensor parallelism shards weight matrices, and pipeline parallelism splits the layers across devices but leaves some idle (the pipeline "bubble").
- Number formats: fp16 has 5 exponent and 10 mantissa bits, so its range is narrow. bf16 has 8 and 7, giving fp32's range with less precision. Mixed precision, gradient accumulation and activation checkpointing all trade compute against memory.
- Responsible AI: bias, privacy and copyright of training data, and alignment as helpful, harmless and honest.

**Codes:** Simulated `all_gather` and `all_reduce`, a data-parallel training step checked against a single-worker run, and `ColumnParallelLinear` and `RowParallelLinear` with hand-written forward and backward passes.
