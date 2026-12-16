# -*- coding: utf-8 -*-
"""Homework 10 — LoRA: Parameter-Efficient Fine-Tuning (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.

Pre-trained large language models (LLMs) compress knowledge from vast amounts of text, but in practice they often need additional fine-tuning to perform well on specific downstream tasks. Fine-tuning can be done by updating all of a model’s parameters (full-model fine-tuning) or by modifying only a small subset, a strategy known as parameter-efficient fine-tuning (PEFT), which is typically preferred for its computational and memory savings.

Low-Rank Adaptation (LoRA) is a popular option for PEFT, because it introduces small trainable matrices (A and B) that adjust a model’s generation without altering most existing parameters. In this homework, we will fine-tune a pretrained LLM, HuggingFace’s SmolLM2, on a downstream dataset using both full-model training and LoRA. After evaluating the full-model version in Part 1, we will implement our own LoRA-based fine-tuning in Part 2. For more background on LoRA, you may find it helpful to review the original paper: https://arxiv.org/pdf/2106.09685


Training-related code (anything that is not a function definition) is placed under the `__name__ == '__main__'` block so that it does not run when the script is imported.
"""

import torch
import numpy as np
import torch.nn as nn
from typing import List

if __name__ == '__main__':

    # !pip install datasets # comment out when submitting
    # !pip install evaluate # comment out when submitting

    import os
    import torch
    import random
    import evaluate
    import requests
    import numpy as np
    import pandas as pd
    import torch.nn as nn
    from io import BytesIO
    from typing import List

    from tqdm.auto import tqdm
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers import get_scheduler
    from datasets import load_dataset
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, login

if __name__ == '__main__':
    def in_colab():
        try:
            import google.colab
            return True
        except ImportError:
            return False

    if in_colab():
        from google.colab import drive
        drive.mount('/content/drive')
        MODEL_SAVE_PATH = '/content/drive/MyDrive'
    else:
        MODEL_SAVE_PATH = '.'

"""# Setting up

HuggingFace’s **SmolLM2-135M** is a pretrained language model with 135 million parameters, trained using a next-token prediction objective in which the model learns to generate the next tokens in a sequence given some input text.  However, as you will soon observe, the base model is not yet capable of producing clean, well-structured answers in response to user prompts.

To adapt the model to engage in multi-turn dialogue and better follow instructions, we will fine-tune it on a subset of **SmolTalk**, a synthetic dataset created specifically to improve the model's instruction following ability (fine-tuning an LLM on such dataset is often referred to as "instruction-tuning" in practice). SmolTalk is the same dataset used to produce SmolLM2’s Instruct variants, and our fine-tuning will demonstrate how instruction tuning improves conversational and response generation ability.

Finally, you will **load your fine-tuned models to HuggingFace**. To do this, you should [sign up](https://huggingface.co/join) if you don't have an account already, and [set up an access token](https://huggingface.co/docs/hub/en/security-tokens). While this is not the only approach, one way you can easily push your trained model on Colab:

```
if __name__ == '__main__':
    !huggingface-cli login # paste your token when prompted
    your_finetuned_model.push_to_hub('your_username/model_repo_name_you_choose')
    tokenizer.push_to_hub('your_username/model_repo_name_you_choose')
```
"""

######################## DO NOT MODIFY ########################
# Download the model and tokenizer
if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.pad_token = '<|pad_token|>'
    print(tokenizer.eos_token)
    print(tokenizer.bos_token)
    print(tokenizer.pad_token)

    model_full = AutoModelForCausalLM.from_pretrained(checkpoint).to(device)
    print(model_full)

    inputs = tokenizer.encode("Gravity is", return_tensors="pt").to(device)
    outputs = model_full.generate(inputs)
    print(tokenizer.decode(outputs[0]))

######################## DO NOT MODIFY ########################
# Download the dataset
if __name__ == '__main__':
    ds = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations")
    print(ds['train'][0])

############ paste your HuggingFace access token here! ############
if __name__ == '__main__':
    login()

"""# Part 1: Full-model fine-tuning on instruction dataset

Before we implement the LoRA fine-tuning workflow, we will first establish a baseline using **full-model fine-tuning**. During instruction fine-tuning, it is common to apply a template to the dataset to format inputs and outputs into a consistent conversational structure that the model can learn from. This templated dataset is then used to fine-tune the LLM.

The base-model is trained to predict the next token and may not inherently understand what a “user message” or an “assistant response” is. Templates impose a conversation structure to the text, from whcih the model is trained to predict when the assistant's turn is and what style of output to produce. For instance:

```
<|user|>: What is 1+1?
<|assistant|>: It is 2.
```

In this section, you will write your own functions required to fine-tune the model (e.g. processing the original dataset, creating the training loop or using a Trainer), similar to what you have implemented in previous assignments.

We will fine-tune the model on the *everydata-conversation* split of the SmolTalk dataset, which contains multi-turn conversations between a user and an assistant across a wide range of topics (sports, fashion, health, entertainment, and more). After fine-tuning, you will see how even a simple instruction-tuning approach can significantly improve generation quality.

## 1.a Convert the dataset to chat template

**TODO**
* Complete the apply_my_chat_template() function to convert a raw text data into a chat-templated format. You can define your own chat template, or look up any common chat templates used in practice.

Given a list of user-assistant messages, your function should convert it into a single formatted string. For instance:
```
user_input = [{'content': 'how are you?', 'role': 'user'},
              {'content': 'I'm good, thanks! And you?', 'role': 'assistant'}
]
templated_output = apply_my_chat_template(user_input)
print(templated_output)
-----------------------------------------
<|user|> How are you?
<|assistant|> I'm good, thanks! And you?
-----------------------------------------
```
"""

def apply_my_chat_template(messages: List) -> str:

    formatted = ""
    ################ YOUR CODE ################
    # TODO: given a list user-assistant interactions, create a formatted string
    #       with "user" and "assistant" headers
    # List of dictionary
    for message in messages:
      formatted += f"<|{message['role']}|> {message['content']}\n"

    return formatted
    ###########################################

if __name__ == '__main__':
    ############ TESTING THE TEMPLATE CODE ############
    formatted_input = apply_my_chat_template([{'content': 'hi there!', 'role': 'user'},
                                              {'content': 'hi, how is it going?', 'role':'assistant'}])
    print(formatted_input)

"""## 1.b Fine-tuning the model

Unlike LLMs with a classification head, which output one of a fixed set of labels (such as the model used in Homework 8), SmolLM2 generates open-ended text responses. There are multiple ways to evaluate the quality of such generative models. In this assignment we will use the validation loss after fine-tuning as the quantitative measure of model quality. In addition, you will design a set of custom prompts to qualitatively compare the model’s responses before and after fine-tuning.

Your fine-tuned model will be evaluated using the check_validation_loss() function. The function takes your fine-tuned model, apply_my_template() function, and the original dataset.

**TODO**
* Define your **custom prompts (10 total)** used evaluate the model generation quality.
* Complete the **count_trainable_parameter()** function to count the number of tunable parameters.
* Set up your own **training function** to run training. Achieve validation loss < 0.5
"""

##################### DO NOT MODIFY THE CODE! #####################
def check_validation_loss(model, tokenizer, my_template_function, dataset):

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenized_dataset = dataset.map(lambda x: tokenizer(my_template_function(x['messages'])))
    tokenized_dataset = tokenized_dataset.map(lambda x: {"labels": x['input_ids']})

    tokenized_dataset = tokenized_dataset.select_columns(['input_ids','labels','attention_mask'])
    tokenized_dataset.set_format("torch")

    valid_dataloader = DataLoader(tokenized_dataset['test'],
                                  batch_size=1)

    model.to(device)
    batch_loss = []
    with torch.no_grad():
        for batch in valid_dataloader:
            out = model(**{k:v.to(device) for k, v in batch.items()})
            batch_loss.append(out.loss)

    avg_loss = sum(batch_loss) / len(batch_loss)

    return avg_loss

def count_trainable_parameters(model):
    ########################### YOUR CODE ###########################
    # TODO: count the total number of tunable parameters
    # HINT: for the default SmolLM2-135M, the function returns around ~135M.
    #       for LoRA training, this value is much smaller.
    total_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            total_params += param.numel()
    return total_params
    #############################################################

########################### YOUR PROMPTS ###########################
# TODO: define 10 user prompts to assess the model quality
YOUR_PROMPTS = [
                [{'role':'user', 'content': 'Who is Mitch Marner?'}],
                [{'role':'user', 'content': 'Can you tell me a short story about a brave knight and a dragon?'}],
                [{'role':'user', 'content': 'What are the main differences between a puffer fish and a shark?'}],
                [{'role':'user', 'content': 'Give me a recipe for making muffin.'}],
                [{'role':'user', 'content': 'Explain the concept of real analysis.'}],
                [{'role':'user', 'content': 'What is the defintion of integers?'}],
                [{'role':'user', 'content': 'If you could travel anywhere in the world, where would you go and why?'}],
                [{'role':'user', 'content': 'What is the capital of France and what is it famous for?'}],
                [{'role':'user', 'content': 'Write a short poem about the coffee and books.'}],
                [{'role':'user', 'content': 'How to implement a priority queue using array?'}]
               ]

"""Here, write any training code necessary to run full model fine-tuning of SmolLM2 on the instruction dataset. Make sure to put your code block under `if __name__ == '__main__': `."""

if __name__ == '__main__':
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup

    # ================== Setup ==================
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    # Make sure we have a pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = '<|pad_token|>'
    print("EOS:", tokenizer.eos_token)
    print("BOS:", tokenizer.bos_token)
    print("PAD:", tokenizer.pad_token)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    # Resize embeddings in case we just added a new special token
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    # Count trainable parameters BEFORE training
    print("Trainable parameters:", count_trainable_parameters(model))

    # ================== Load dataset ==================
    ds = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations")
    print("Example from train:", ds["train"][0])

    # ================== Preprocessing ==================
    max_length = 256  # you can increase if you have more GPU memory

    def format_and_tokenize(example):
        # Apply your chat template to the list of messages
        text = apply_my_chat_template(example["messages"])
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        # For causal LM, labels are just the input_ids (next-token prediction)
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized_ds = ds.map(format_and_tokenize)

    # Keep only the columns we need and set PyTorch format
    tokenized_ds = tokenized_ds.remove_columns(
        [c for c in tokenized_ds["train"].column_names
         if c not in ["input_ids", "attention_mask", "labels"]]
    )
    tokenized_ds.set_format(type="torch")

    train_dataset = tokenized_ds["train"]
    valid_dataset = tokenized_ds["test"]

    # ================== DataLoaders ==================
    train_batch_size = 4
    eval_batch_size = 4

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=eval_batch_size)

    # ================== Optimizer & Scheduler ==================
    num_epochs = 3
    learning_rate = 5e-5

    optimizer = AdamW(model.parameters(), lr=learning_rate)

    num_training_steps = num_epochs * len(train_loader)
    num_warmup_steps = int(0.1 * num_training_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    # ================== Training Loop ==================
    model.train()
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch + 1}/{num_epochs} =====")
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()

            if (step + 1) % 50 == 0:
                avg_step_loss = running_loss / 50
                print(f"  Step {step + 1}/{len(train_loader)} - loss: {avg_step_loss:.4f}")
                running_loss = 0.0

        # ================== Validation (using helper) ==================
        model.eval()
        with torch.no_grad():
            val_loss = check_validation_loss(model, tokenizer, apply_my_chat_template, ds)
        print(f"Validation loss after epoch {epoch + 1}: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print("  New best model, saving...")
            model.save_pretrained("smollm2_finetuned_full")
            tokenizer.save_pretrained("smollm2_finetuned_full")


        model_full = model.train()
        model_full.to(device)

    print("\nTraining finished.")
    print("Best validation loss:", best_val_loss)

################### CHECK THE VALIDATION LOSS ###################
if __name__ == '__main__':
    full_valid_loss = check_validation_loss(model_full, tokenizer, apply_my_chat_template, ds)
    print(full_valid_loss)

#################### CHECK MODEL GENERATION QUALITY BEFORE/AFTER FINE-TUNING ####################
if __name__ == '__main__':
    for idx, p in enumerate(YOUR_PROMPTS):
        templated_ipnut = apply_my_chat_template(p) + '\n<|im_start|><|assistant|>: '
        tokenized_input = tokenizer(templated_ipnut, return_tensors='pt')
        out = model_full.generate(**{k:v.to(device) for k, v in tokenized_input.items()}, max_new_tokens=50)

        print(f"{idx}")
        print(">>> Raw input text: ", p)
        print(">>> Templated output: ", templated_ipnut)
        print(">>> Model full output: \n" , tokenizer.decode(out[0]))
        print('\n')

############### TO SUBMIT ###############
YOUR_HF_USER_NAME = "Bilin22"
YOUR_FULL_MODEL_REPO_NAME = "smollm2-135m-full-ft"
#########################################

######### SAVE THE MODEL WEIGHTS #########
if __name__ == '__main__':

    # first, save locally
    model_full.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}")
    tokenizer.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}")

    # then upload to huggingface
    api = HfApi()
    api.create_repo(YOUR_FULL_MODEL_REPO_NAME, exist_ok=True, repo_type="model")
    api.upload_folder(
        folder_path=f"{MODEL_SAVE_PATH}/{YOUR_FULL_MODEL_REPO_NAME}",
        repo_id=f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}"
    )

"""**!!IMPORTANT!!**
* Make sure the model you uploaded can be downloaded without error as expected:

```
model_loaded = AutoModelForCausalLM.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")
tokenizer_loaded = AutoTokenizer.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")

model_loaded.to(device)
check_validation_loss(model_loaded, apply_my_chat_template, ds) # check this value matches the validation loss for your finetuned model
```
"""

# model_loaded = AutoModelForCausalLM.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")
# tokenizer_loaded = AutoTokenizer.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")

# model_loaded.to(device)
# check_validation_loss(model_loaded, tokenizer_loaded, my_template_function=apply_my_chat_template, dataset=ds) # check this value matches the validation loss for your finetuned model

"""# Part 2: Motivating low-rank adaptation (LoRA) training

When we fine-tune a pretrained model, we are effectively learning an update to the model’s weight matrices:
$$W' = W + \Delta W$$
where $W$ is the pretrained weights (frozen) and $\Delta W $ is the learned task-specific update.

Instead of learning a full matrix $\Delta W \in \mathbb{R}^{d \times k}$,
LoRA assumes that this update has low intrinsic rank.
That is, we can approximate:

$$\Delta W = B A$$

where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and $r \ll \min(d, k)$ (the *rank* of the update).
The model’s forward pass becomes:
   $
   y = (W + s \cdot B A) x
   $,
where $s$ is a scaling factor ($\alpha$ / r) that balances the LoRA update magnitude.

In this section, you will check if this assumption indeed holds by analyzing the $\Delta W$ between the base model and its fine-tuned version.

**TODO**
* Implement the reconstruction_err() function, which computes the reconstruction error of a matrix when it is approximated using its top-rank components. This helps us analyze whether the LoRA's low-rank assumption always holds. If it does not, what does this implies for the performance of LoRA fine-tuning?
"""

################## DO NOT CHANGE ##################
def plot_reconstruction_error(df):
    ncols=3
    nrows=2
    f, axes = plt.subplots(ncols=ncols, nrows=nrows, figsize=(10,6))

    num_lines = 30
    cmap = cm.get_cmap("viridis")

    for idx, target_module in enumerate(['k_proj','q_proj','o_proj','v_proj','up_proj','gate_proj']):
        for i, col in enumerate([c for c in df.columns if target_module in c]):
            color = cmap(i / (num_lines - 1))
            axes[idx//3][idx%3].plot(df['rank'], df[col], color=color, label=col, marker='.')
        axes[idx//3][idx%3].set_title(target_module)

    plt.show()

def reconstruction_err(W, r):

    reconstruction_error = None

    ############### YOUR CODE ###############
    # TODO:
    # 1. Perform SVD on the matrix W and compute its best rank-r approximation
    #    by reconstructing W' using the top-r singular values and corresponding vectors.
    # 2. Return the reconstruction error as the Frobenius norm between W and W', ||W - W'||_F
    # NOTE: 1. Use torch instead of numpy to perform svd
    #       2. When given r > rank of the matrix, use r=matrix rank to approximate W' !

    U, S, Vh = torch.linalg.svd(W, full_matrices=False)

    # Cap r at the actual rank of the matrix
    effective_rank = min(r, S.shape[0])

    # Reconstruct W' using the top-r singular values and vectors
    W_prime = U[:, :effective_rank] @ torch.diag(S[:effective_rank]) @ Vh[:effective_rank, :]

    # Compute the reconstruction error as the Frobenius norm between W and W'
    reconstruction_error = torch.linalg.norm(W - W_prime, ord='fro')

    #########################################

    return reconstruction_error

"""We are now going to load the base model and the model you have just fine-tuned to compute the $\Delta W$ between the two models. Then, you will analyze whether $\Delta W$ indeed has low intrinsic dimensionality by

1. computing the reconstruction error of $\Delta W$ when it is approximated using its top-r components, and
2. plotting how the error converges towards 0 as r increases.

Does the plot imply that some modules / layers have higher rank than others?
"""

if __name__ == '__main__':

    # load the base model and the model we trained!
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model1 = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    model2 = AutoModelForCausalLM.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_FULL_MODEL_REPO_NAME}")

################ VISUALIZATION CODE (could take a few minutes to run) ################
if __name__ == '__main__':
    # To visualize the reconstruction error
    d = {}
    for name, p in model1.named_parameters():
        if 'self_attn' in name or 'mlp' in name:
            w1 = model1.state_dict()[name]
            w2 = model2.state_dict()[name]
            d[name] = {}
            for r in [1, 8, 32, 64, 128, 256, 576]:
                w_delta = w1 - w2
                d[name][r] = reconstruction_err(w_delta, r)

    # create a dataframe
    df = pd.DataFrame(d).reset_index().rename(columns={'index':'rank'})

    # plot; earlier layers (close to 0) have darker colors
    plot_reconstruction_error(df)

"""# Part 3: LoRA fine-tuning


In this section, you will implement parameter-efficient training using LoRA. You will define a custom LoRA layer and attach it to each target module in the model. During training, only the LoRA parameters will be updated while the original model weights remain frozen. The choice of rank (*r*) plays an important role in both performance and efficiency.

How does the number of trainable parameters change as we vary the rank? Is the model performance affected? To explore this trade-off, you can perform a hyperparameter sweep over different values of *r* to determine which setting offers the best balance between performance and efficiency.

## 3.a Create a LoRA model by injecting a custom LoRA layer


When we fine-tune a pretrained model, we are effectively learning an update to the model’s weight matrices:
$$W' = W + \Delta W$$
where $W$ is the pretrained weights (frozen) and $\Delta W $ is the learned task-specific update.

Instead of learning a full matrix $\Delta W \in \mathbb{R}^{d \times k}$,
LoRA assumes that this update has low intrinsic rank.
That is, we can approximate:

$$\Delta W = B A$$

where $A \in \mathbb{R}^{r \times k}$, $B \in \mathbb{R}^{d \times r}$, and $r \ll \min(d, k)$ (the *rank* of the update).
The model’s forward pass becomes:
   $
   y = (W + s \cdot B A) x
   $,
where $s$ is a scaling factor ($\alpha$ / r) that balances the LoRA update magnitude.


In this section, define a custom linear layer for LoRA. It should 1. initialize the A and B matrices, and 2. implement a forward pass that applies the LoRA update to the original layer output.


**TODO**
* Complete the LoRALinear class, which creates low-rank A and B matrices and  added the LoRA weights applied output to the original linear layer’s output.
"""

if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    model_lora  = AutoModelForCausalLM.from_pretrained(checkpoint)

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

        ################# YOUR CODE #################
        # TODO: LoRA parameters
        #       randomly initialize A matrix
        #       then initialize B matrix as 0 matrix
        self.A = nn.Parameter(torch.randn(r, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, r))
        #############################################

    def forward(self, x):

        ################# YOUR CODE #################
        # NOTE: LoRALinear(x) shape should be the same as
        #       base_layer(x) shape

        # Calculate the LoRA update: (x @ A.T @ B.T) * scaling
        lora_update = (x @ self.A.T @ self.B.T) * self.scaling

        return self.base_layer(x) + lora_update
        #############################################

"""## 3.b Inject the custom layer into the base model

Inject the custom LoRA layer into the base model by iterating over its modules and replacing each target linear layer with a LoRALinear module.

**TODO**
* Complete **replace_target_with_lora_layer()** to  locate each target module and replace it with a LoRALinear instance containing the LoRA A and B matrices.
"""

def replace_target_with_lora_layer(model,
                                   r: int,
                                   alpha: int,
                                   target_modules=['q_proj','k_proj','v_proj','o_proj']) -> None:

    for name, m in model.named_modules():
        layer_name = name.split('.')[-1]
        if layer_name in target_modules:
            ####################### YOUR CODE #######################
            # TODO: iterate through the model modules to find the target modules
            #       then replace it with the LoRALinear
            # HINT: Once you find the target module and its parent module,
            #       you can replace target module using setattr(parent_module, target_module_name, your_LoRALinear)
            if isinstance(m, nn.Linear):
                parent_name = name.rsplit('.', 1)[0]
                parent_module = model.get_submodule(parent_name)
                # Create LoRALinear instance
                lora_layer = LoRALinear(
                    base_layer=m,
                    in_features=m.in_features,
                    out_features=m.out_features,
                    r=r,
                    alpha=alpha
                )
                setattr(parent_module, layer_name, lora_layer)

# LoRA Hyperparameters
# RANK = 32
# ALPHA = 32
# TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj']

# replace_target_with_lora_layer(model_lora,
#                                 r=RANK,
#                                 alpha=ALPHA,
#                                 target_modules=TARGET_MODULES)


# for name, m in model_lora.named_modules():
#     layer_name = name.split('.')[-1]
#     if layer_name in TARGET_MODULES:
#         if not isinstance(dict(model_lora.named_modules())[name], LoRALinear):
#           print("Incorrect!")
#           break

"""After injecting the LoRALinear layer to the target modules, the following for loop should run without an error:

```
replace_target_with_lora_layer(model_lora,
                                r=RANK,
                                alpha=ALPHA,
                                target_modules=TARGET_MODULES)


for name, m in model_lora.named_modules():
    layer_name = name.split('.')[-1]
    if layer_name in TARGET_MODULES:
        if not isinstance(dict(model_lora.named_modules())[name], LoRALinear):
          print("Incorrect!")
          break
```

## 3.c Freeze the base model weights for parameter-efficient fine-tuning

Finally, ensure that only the LoRA A and B matrices remain trainable by freezing all other model parameters.

**TODO**
* Complete **set_requires_grad_for_lora()** so that only the LoRA parameters require gradients, while all base model weights are frozen.
"""

def set_requires_grad_for_lora(model):

    for name, p in model.named_parameters():
        ####################### YOUR CODE #######################
        # TODO: Freeze the base model weight, and only set requires_grad=True
        #       for A and B matrices
        if ".A" in name or ".B" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False
        ##########################################################

"""## 3.d Train LoRA model

Fine-tune the LoRA model on the dataset. Do the same learning rate and number of epochs used for full-model fine-tuning still work here? If not, consider varying the learning rates and LoRA ranks to find the best configuration.

**TODO**
* **Fine-tune the LoRA model** on the everyday-chat dataset. Achieve validation loss < 0.5.
* Compare the LoRA-fine-tuned model with the full fine-tuned model. Which one achieves lower validation loss? Which produces better generations?
* After fine-tuning, upload the adapters to HuggingFace.
"""

# TODO: Put your final hyperparameter values here (TO SUBMIT)
# LORA_HYPERPARM = {
#     'rank': 8,
#     'alpha': 16,
#     'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']
# }
LORA_HYPERPARM = {
    "rank": 32,   # or 64 if your GPU can handle it
    "alpha": 32,
    "target_modules": [
        # attention projections
        "q_proj", "k_proj", "v_proj", "o_proj",
        # non-attention / gating / MLP
        "gate_proj", "up_proj", "down_proj"
    ],
}

############ TO PREPARE FOR LORA TRAINING ############
if __name__ == '__main__':
    print("Before setting the LoRA: ", count_trainable_parameters(model_lora))
    replace_target_with_lora_layer(model_lora,
                                   r=LORA_HYPERPARM['rank'],
                                   alpha=LORA_HYPERPARM['alpha'],
                                   target_modules=LORA_HYPERPARM['target_modules']
                                   )
    set_requires_grad_for_lora(model_lora)
    print("After setting the LoRA: ", count_trainable_parameters(model_lora))
    model_lora.to(device)

#################### CHECK THE MODEL GENERATION BEFOER/AFTER FINE-TUNING ####################
if __name__ == '__main__':
    final_val_loss = check_validation_loss(model_lora, tokenizer, apply_my_chat_template, ds)
    print("Validation loss: ", final_val_loss)

    for idx, p in enumerate(YOUR_PROMPTS):
        templated_ipnut = apply_my_chat_template(p) + '\n<|im_start|><|assistant|>: '
        tokenized_input = tokenizer(templated_ipnut, return_tensors='pt')
        out = model_lora.generate(**{k:v.to(device) for k, v in tokenized_input.items()},
                                  max_new_tokens=50,
                                  eos_token_id=tokenizer.eos_token_id)
        print(f"{idx}")
        print(">>> Raw input text: ", p)
        print(">>> Templated output: ", templated_ipnut)
        print(">>> Model full output: \n" , tokenizer.decode(out[0]))
        print('\n')

############### TO SUBMIT ###############
YOUR_LORA_ADAPTER_REPO_NAME = "smollm2-finetuned-chat-instruct-lora-adapters"
#########################################

if __name__ == '__main__':
    import os
    import torch
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup

    # ================== Setup ==================
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)

    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|pad_token|>"
    print("EOS:", tokenizer.eos_token)
    print("BOS:", tokenizer.bos_token)
    print("PAD:", tokenizer.pad_token)

    model_lora = AutoModelForCausalLM.from_pretrained(checkpoint)
    model_lora.resize_token_embeddings(len(tokenizer))

    print("Before setting LoRA parameters:", count_trainable_parameters(model_lora))

    # ===== LoRA hyperparameters (updated) =====


    # Apply LoRA layers and set trainable parameters
    replace_target_with_lora_layer(
        model_lora,
        r=LORA_HYPERPARM['rank'],
        alpha=LORA_HYPERPARM['alpha'],
        target_modules=LORA_HYPERPARM['target_modules'],
    )
    set_requires_grad_for_lora(model_lora)
    model_lora.to(device)

    print("After setting LoRA parameters:", count_trainable_parameters(model_lora))

    ######################## LOAD DATASET ##########################
    ds = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations")

    max_length = 256  # keep this consistent with full-model training

    def format_and_tokenize(example):
        text = apply_my_chat_template(example["messages"])
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized_ds = ds.map(format_and_tokenize)

    tokenized_ds = tokenized_ds.remove_columns(
        [c for c in tokenized_ds["train"].column_names
         if c not in ["input_ids", "attention_mask", "labels"]]
    )
    tokenized_ds.set_format(type="torch")

    train_dataset = tokenized_ds["train"]
    valid_dataset = tokenized_ds["test"]

    # ================== DataLoaders ==================
    train_batch_size = 4
    eval_batch_size = 4

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=eval_batch_size)

    # ================== Optimizer & Scheduler (tuned) ==================
    num_epochs = 5              # a bit more training, but not huge
    learning_rate = 5e-5        # gentler LR for stability
    weight_decay = 0.01         # mild regularization
    warmup_ratio = 0.1          # smoother warmup

    lora_params = [p for p in model_lora.parameters() if p.requires_grad]
    optimizer = AdamW(lora_params, lr=learning_rate, weight_decay=weight_decay)

    num_training_steps = num_epochs * len(train_loader)
    num_warmup_steps = int(warmup_ratio * num_training_steps)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    # ================== Training Loop ==================
    model_lora.train()
    best_val_loss = float("inf")
    model_lora_best = None  # To store the best model's adapters

    print("Starting LoRA model training...")
    for epoch in range(num_epochs):
        print(f"\n===== Epoch {epoch + 1}/{num_epochs} =====")
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model_lora(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_lora.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running_loss += loss.item()

            if (step + 1) % 50 == 0:
                avg_step_loss = running_loss / 50
                print(f"  Step {step + 1}/{len(train_loader)} - loss: {avg_step_loss:.4f}")
                running_loss = 0.0

        # ================== Validation (using helper) ==================
        model_lora.eval()
        with torch.no_grad():
            val_loss = check_validation_loss(model_lora, tokenizer, apply_my_chat_template, ds)
        print(f"Validation loss after epoch {epoch + 1}: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print("  New best model (adapters only), saving...")
            model_lora_best = {
                k: v.cpu().clone()
                for k, v in model_lora.state_dict().items()
                if ".A" in k or ".B" in k
            }

        model_lora.train()

    print("\nLoRA model training finished.")
    print("Best validation loss:", best_val_loss)

    # Load the best adapters back to model_lora for subsequent use
    if model_lora_best is not None:
        model_lora.load_state_dict(model_lora_best, strict=False)
        model_lora.to(device)

    ################## VALIDATION LOSS (HOMEWORK HELPER) ##########
    print("Computing final validation loss with helper over full dataset...")
    lora_valid_loss = check_validation_loss(model_lora, tokenizer, apply_my_chat_template, ds)
    print("Final Validation loss (LoRA helper):", lora_valid_loss)

    # Save fine-tuned weights locally (adapters only) for upload
    save_dir_lora = "smollm2_finetuned_lora_adapters"
    os.makedirs(save_dir_lora, exist_ok=True)
    if model_lora_best is not None:
        torch.save(model_lora_best, f"{save_dir_lora}/lora_adapters.pt")
    tokenizer.save_pretrained(save_dir_lora)
    print(f"LoRA adapters and tokenizer saved to {save_dir_lora}")

"""Again, write any training code necessary to run the model fine-tuning. Make sure to put your code block under `if __name__ == '__main__': `."""

######### SAVE THE LORA ADAPTER WEIGHTS ONLY AND UPLOAD TO HUB #########
if __name__ == '__main__':

    # first, save the adapter (trained A,B matrices) and the tokenizer locally
    # model_lora_best should be available from the previous training block
    if 'model_lora_best' in locals() and model_lora_best is not None:
        adapters = model_lora_best
    else:
        # Fallback in case the training block was not executed or model_lora_best not set
        # This would typically load the last state of model_lora
        print("Warning: 'model_lora_best' not found, using current state of model_lora.")
        adapters = {k: v.cpu() for k, v in model_lora.state_dict().items() if ".A" in k or ".B" in k}

    os.makedirs(f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}", exist_ok=True)
    torch.save(adapters, f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}/lora_adapters.pt")
    tokenizer.save_pretrained(f"{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}")

    # then push the folder to hub
    api = HfApi()
    api.create_repo(YOUR_LORA_ADAPTER_REPO_NAME, exist_ok=True, repo_type='model')
    api.upload_folder(
        folder_path = f'{MODEL_SAVE_PATH}/{YOUR_LORA_ADAPTER_REPO_NAME}',
        repo_id=f'{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}'
    )

"""To load your trained adapter to the base model, we can reconstruct the model by:"""

if __name__ == '__main__':
    checkpoint = "HuggingFaceTB/SmolLM2-135M"
    model_loaded  = AutoModelForCausalLM.from_pretrained(checkpoint)

    # attach default lora adapters
    replace_target_with_lora_layer(model_loaded,
                                   r=LORA_HYPERPARM['rank'],
                                   alpha=LORA_HYPERPARM['alpha'],
                                   target_modules=LORA_HYPERPARM['target_modules'],
                                   )

    # load the trained adapter from Hub
    url = hf_hub_url(repo_id=f"{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}",
                    filename="lora_adapters.pt")
    tokenizer_loaded = AutoTokenizer.from_pretrained(f"{YOUR_HF_USER_NAME}/{YOUR_LORA_ADAPTER_REPO_NAME}")
    response = requests.get(url)
    response.raise_for_status()
    adapter_bytes = BytesIO(response.content)
    adapter_state_dict = torch.load(adapter_bytes)

    # load the trained adapter to the model, replacing the default weights
    model_loaded.load_state_dict(adapter_state_dict, strict=False)

    # check the validation loss
    valid_loss_loaded = check_validation_loss(model_loaded, tokenizer_loaded, apply_my_chat_template, ds)
    print(valid_loss_loaded)
