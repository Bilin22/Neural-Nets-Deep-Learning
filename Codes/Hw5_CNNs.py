# -*- coding: utf-8 -*-
"""Homework 5 — Convolutional Neural Networks (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.

In this homework you will implement the convolution operation from scratch, do convolution arithmetic (receptive field, number of parameters), and implement a convolutional neural network in PyTorch. While you are not allowed to use PyTorch in the first section, you are allowed to use it in the third part of the homework.
- Convolution from scratch
- Convolution arithmetic
- Convolutional neural network in PyTorch

A GPU is recommended for the training part.
"""

import importlib.util

packages = ['torch', 'torchvision', 'datasets']
missing = [pkg for pkg in packages if importlib.util.find_spec(pkg) is None]

if missing:
    import subprocess
    import sys
    print(f"Installing missing packages: {', '.join(missing)}")
    subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)

import numpy as np
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from datasets import load_dataset

"""## Implement the convolution operation from scratch"""

def output_shape_of_conv(
    image_height: int,
    image_width: int,
    kernel_height: int,
    kernel_width: int,
    padding: int,
    stride: int,
) -> tuple[int, int]:
    """Compute the output shape of a convolutional layer given the input shape and the kernel shape."""
    ##########################################
    ## TODO: Implement the output shape computation, 0.2 points
    out_height = (image_height - kernel_height + 2 * padding) // stride + 1
    out_width = (image_width - kernel_width + 2 * padding) // stride + 1
    ##########################################
    return out_height, out_width


def convolution(
    image: np.typing.ArrayLike,
    kernel: np.typing.ArrayLike,
    padding: int = 0,
    stride: int = 1,
) -> np.typing.ArrayLike:
    """Perform a convolution operation on the image with the kernel using padding and stride. Use the traditional definition of convolution (not cross-correlation).
    Images are grayscale and of shape  (H, W), H=height, W=width."""
    out_height, out_width = output_shape_of_conv(
        image.shape[0],
        image.shape[1],
        kernel.shape[0],
        kernel.shape[1],
        padding,
        stride,
    )
    res = np.zeros((out_height, out_width))
    ##########################################
    ## TODO: Implement the convolution operation, 0.6 points
    ## Your code will be tested with different padding and stride values
    ## 1. Apply padding to the image
    ## Hint: You can use np.pad

    padded_image = np.pad(image, padding, mode='constant')


    ## 2. Implement the convolution operation on the padded image
    ## Hint: Either use np.flip or carefully select the indices

    kernel_height, kernel_width = kernel.shape
    for i in range(out_height):
        for j in range(out_width):
            # Extract the image patch
            h_start = i * stride
            h_end = h_start + kernel_height
            w_start = j * stride
            w_end = w_start + kernel_width
            image_patch = padded_image[h_start:h_end, w_start:w_end]

            # Perform element-wise multiplication and sum (convolution)
            # Note: For convolution, the kernel is flipped. For cross-correlation, it's not.
            # We are implementing convolution here, so we flip the kernel.
            res[i, j] = np.sum(image_patch * np.flip(kernel))

    ##########################################
    return res

"""### Plus Detector
Implement a 3x3 kernel that detects a "+" shape (bright cross on dark background). You will receive full points if your kernel outputs the maximum response at the center of the plus(es).
"""

# Create a test image with a plus sign
test_image = np.array(
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1],
        [0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
)
## TODO: Implement the plus detector, 0.2 points
plus_detector = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.float32,
)

if __name__ == "__main__":
    result = convolution(test_image, plus_detector, padding=1, stride=1)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(test_image, cmap="gray")
    axs[0].set_title("Test Image")
    axs[1].imshow(result, cmap="gray")
    axs[1].set_title("Result")
    plt.show()

"""## Convolutional Neural Network

## Warm-up
In this section, you will be asked to compute the parameter count and the receptive field of a given convolutional neural network.
"""

def conv_layer_num_weights(
    k1: int, k2: int, in_channels: int, out_channels: int
) -> int:

    ##########################################
    ## TODO: Implement the parameter count (for weights) computation for a given convolutional layer, 0.05 points
    params = k1 * k2 * in_channels * out_channels

    ##########################################
    return params

def conv_layer_num_biases(
    k1: int, k2: int, in_channels: int, out_channels: int
) -> int:
    params = 0
    ##########################################
    ## TODO: Implement the parameter count (for biases) computation for a given convolutional layer, 0.05 points
    params = out_channels

    ##########################################
    return params

"""In the following cell, we will ask you to compute the receptive field and parameter count for three networks. For the parameter count, you are free to use the `conv_layer_num_weights` and `conv_layer_num_biases` functions. When computing the receptive field, you are free to come up with a general formula or compute it by hand, we will only test the final answer.

$RF_n = RF_{n-1} + (k_n - 1) \times \prod_{i=1}^{n-1} s_i$$RF_n = RF_{n-1} + (k_n - 1) \times \prod_{i=1}^{n-1} s_i$


- $RF_n$$RF_n$ is the receptive field size after layer $n$$n$.
- $RF_{n-1}$$RF_{n-1}$ is the receptive field size after the previous layer (Layer $n-1$$n-1$).
- $k_n$$k_n$ is the kernel size of layer $n$$n$.
- $s_i$$s_i$ is the stride of layer $i$$i$.
"""

########################################################
#### Network 1
########################################################
# Imagine you have a 3-layer CNN, with the following architecture:
## Layer 1: Conv2d(3, 16, 3, 1), i.e.  out_channels=16, in_channels=3, kernel_size=3, stride=1, padding=0
## Layer 2: Conv2d(16, 32, 3, 1), i.e. out_channels=32, in_channels=16, kernel_size=3, stride=1, padding=0
## Layer 3: Conv2d(32, 64, 3, 1), i.e. out_channels=64, in_channels=32, kernel_size=3, stride=1, padding=0
def get_parameters_of_network1() -> Dict[str, int]:
    ## TODO: Compute the number of parameters in the network above, assume we don't use batch normalization or dropout.
    ## 0.25 points
    parameters = {
        "layer_1_weights": conv_layer_num_weights(3, 3, 3, 16),
        "layer_1_biases": conv_layer_num_biases(3, 3, 3, 16),
        "layer_2_weights": conv_layer_num_weights(3, 3,16, 32),
        "layer_2_biases": conv_layer_num_biases(3, 3, 16, 32),
        "layer_3_weights": conv_layer_num_weights(3, 3, 32, 64),
        "layer_3_biases": conv_layer_num_biases(3, 3, 32, 64)
    }
    return parameters


def get_receptive_field_for_network1() -> Dict[str, Tuple[int, int]]:
    ## TODO: Change the following values to reflect the receptive field of the network above, provide it in the form of (height, width) of the receptive field
    receptive_fields = {
        "after_layer_1": (3,3),
        "after_layer_2": (5,5),
        "after_layer_3": (7,7)
    }
    return receptive_fields


########################################################
#### Network 2
########################################################
## TODO: What if the stride is 2x3 at each layer in the above network?
## Layer 1: Conv2d(3, 16, 3, (2, 3)), i.e. kernel_size=3, stride=(2, 3), padding=0
## Layer 2: Conv2d(16, 32, 3, (2, 3)), i.e. kernel_size=3, stride=(2, 3), padding=0
## Layer 3: Conv2d(32, 64, 3, (2, 3)), i.e. kernel_size=3, stride=(2, 3), padding=0
def get_receptive_field_for_network1_with_stride_2x3() -> Dict[str, Tuple[int, int]]:
    ## TODO: Change the following values
    receptive_fields = {
        "after_layer_1": (3, 3),
        "after_layer_2": (7, 9),
        "after_layer_3": (15, 27),
    }
    return receptive_fields


def get_parameters_of_network1_with_stride_2x3() -> Dict[str, int]:
    ## TODO: Compute the number of parameters in the network above, assume we don't use batch normalization or dropout.
    parameters = {
        "layer_1_weights": conv_layer_num_weights(3, 3, 3, 16),
        "layer_1_biases": conv_layer_num_biases(3, 3, 3, 16),
        "layer_2_weights": conv_layer_num_weights(3, 3, 16, 32),
        "layer_2_biases": conv_layer_num_biases(3, 3, 16, 32),
        "layer_3_weights": conv_layer_num_weights(3, 3, 32, 64),
        "layer_3_biases": conv_layer_num_biases(3, 3, 32, 64),
    }
    return parameters


########################################################
#### Network 3
########################################################
# Imagine you have a 3-layer CNN, with the following architecture:
## Layer 1: Conv2d(3, 16, 5, 1) -> ReLU -> BN, i.e. kernel_size=5, stride=1, padding=1
## Layer 2: Conv2d(16, 32, 3, 2) -> ReLU -> BN, i.e. kernel_size=3, stride=2, padding=1
## Layer 3: Conv2d(32, 64, 3, 1) , i.e. kernel_size=3, stride=1, padding=1
def get_parameters_of_network3() -> Dict[str, int]:
    ## TODO: Compute the number of parameters in the network above
    parameters = {
        "layer_1_conv_weights": conv_layer_num_weights(5, 5, 3, 16),
        "layer_1_conv_biases": conv_layer_num_biases(5, 5, 3, 16),
        "layer_1_bn_weights": 16,  # gamma for each of the 16 channels
        "layer_1_bn_biases": 16, # beta for each of the 16 channels
        "layer_1_relu": 0,
        "layer_2_conv_weights": conv_layer_num_weights(3, 3, 16, 32),
        "layer_2_conv_biases": conv_layer_num_biases(3, 3, 16, 32),
        "layer_2_bn_weights": 32, # gamma for each of the 32 channels
        "layer_2_bn_biases": 32, # beta for each of the 32 channels
        "layer_2_relu": 0,
        "layer_3_conv_weights": conv_layer_num_weights(3, 3, 32, 64),
        "layer_3_conv_biases": conv_layer_num_biases(3, 3, 32, 64),
    }
    return parameters


def get_receptive_field_for_network3() -> Dict[str, Tuple[int, int]]:
    ## TODO: Change the following values
    receptive_fields = {
        "after_layer_1": (5, 5),
        "after_layer_2": (7, 7),
        "after_layer_3": (11, 11),
    }
    return receptive_fields

"""#### Convolution as a Matrix-Vector Product

We can also implement the convolution operation as a matrix product. This alternative view is useful for understanding how convolutions work mathematically and connects to how they're implemented efficiently in deep learning frameworks.

In this formulation, we reshape the input image into a column vector and construct a special matrix (called a Toeplitz matrix) where each row extracts the pixels that the kernel would multiply at one output position. The matrix-vector product then computes all output values simultaneously.


"""

########################################################
#### 1D Convolution as Matrix-Vector Product
########################################################
def convolution_1d_as_matrix_vector() -> np.ndarray:
    """
    Input: x = [x1, x2, x3, x4]
    Kernel: k = [1, 0.5]
    No padding, stride=1
    """
    ## TODO: Write the convolution kernel as a matrix, 0.15 points
    # Input size N = 4
    # Kernel size K = 2
    # Output size O = N - K + 1 = 4 - 2 + 1 = 3
    # The matrix will be of shape (O, N) = (3, 4)
    # The kernel is [1, 0.5]. For convolution, we flip the kernel: [0.5, 1]
    matrix = np.array([
        [0.5, 1, 0, 0],
        [0, 0.5, 1, 0],
        [0, 0, 0.5, 1],
    ])
    return matrix


########################################################
#### 2D Convolution as Matrix-Vector Product
########################################################
def convolution_2d_as_matrix_vector() -> np.ndarray:
    """
    Input: 4x4 image (Hint: flattened to 16x1 vector)
    Kernel: [[1, 1], [1, 1]]
    No padding, stride=2
    """
    ## TODO: Write the convolution kernel as a matrix, 0.3 points
    # Input image size: 4x4 (flattened to 16x1)
    # Kernel size: 2x2 (flattened to 4x1)
    # Stride: 2
    # Output size: ((4 - 2) / 2 + 1) x ((4 - 2) / 2 + 1) = 2x2 (flattened to 4x1)
    # Matrix shape: (output_size, input_size) = (4, 16)

    # Flipped kernel for convolution: [[1, 1], [1, 1]] remains [[1, 1], [1, 1]] when flipped

    matrix = np.zeros((4, 16))

    # Row 0: Corresponds to the top-left output pixel. Kernel is at the top-left of the image.
    matrix[0, 0:2] = [1, 1]  # Top row of kernel
    matrix[0, 4:6] = [1, 1]  # Bottom row of kernel (shifted by image width 4)

    # Row 1: Corresponds to the top-right output pixel. Kernel is shifted right by 2 (stride).
    matrix[1, 2:4] = [1, 1]
    matrix[1, 6:8] = [1, 1]

    # Row 2: Corresponds to the bottom-left output pixel. Kernel is shifted down by 2 (stride).
    matrix[2, 8:10] = [1, 1]
    matrix[2, 12:14] = [1, 1]

    # Row 3: Corresponds to the bottom-right output pixel. Kernel is shifted right by 2 and down by 2.
    matrix[3, 10:12] = [1, 1]
    matrix[3, 14:16] = [1, 1]


    return matrix

"""## Implement a CNN for the subset of CIFAR-10 dataset
In this section, you will implement a convolutional neural network using PyTorch. One of the famous datasets in the computer vision community is the CIFAR-10 dataset, and it was developed here at UofT! It consists of 60000 32x32 color images in 10 classes, with 6000 images per class. For this assignment, we will use a small subset of the CIFAR-10 Dataset with only 5 classes, available [here](https://huggingface.co/datasets/r-three/cifar10-5class-5k).

### Your Task
Build a CNN that achieves **>60% validation accuracy**. You'll implement:
1. CNN architecture (convolutional layers, batch norm, pooling, FC layer)
2. Forward pass
3. Optimizer setup
4. Training and evaluation functions

### Set-up
"""

## don't change this cell
class CIFAR5Dataset(Dataset):
    """Custom Dataset wrapper for CIFAR-5 (downsampled from CIFAR-10)"""

    class_names = ["airplane", "automobile", "bird", "cat", "deer"]

    def __init__(self, hf_dataset, transform=None):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item["img"]
        label = item["label"]

        # Convert to RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def visualize_cifar5(loader, num_samples=16):
    """
    Visualize samples from CIFAR5 dataset
    """
    dataiter = iter(loader)
    images, labels = next(dataiter)

    # make_grid expects CHW, returns CHW, so permute after
    grid = torchvision.utils.make_grid(images[:num_samples])
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.show()

"""### Implement CNN
When implementing your CNN, you'll define layers in `__init__()` and use them in `forward()`. PyTorch handles the backward pass automatically

"""

class CNN(nn.Module):
    def __init__(self, num_classes=5):
        super(CNN, self).__init__()
        ##########################################
        ## TODO: Define your CNN architecture, 0.4 points
        ## The input tensor is of shape (batch_size, 3, 32, 32)
        ## For all conv layers assume k=3, s=1, p=1
        ## Use k=2 and s=2 for pooling layers
        ##
        ## Suggested structure:
        ## - Conv layer 1: 3 -> 16 channels
        ## - BN + ReLU + MaxPool
        ## - Conv layer 2: 16 -> 32 channels
        ## - BN + ReLU + MaxPool
        ## - Flatten
        ## - FC layer: ? -> num_classes
        ##########################################
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Calculate the input features for the fully connected layer
        # After two conv and pooling layers with k=3, s=1, p=1 for conv and k=2, s=2 for pool on a 32x32 input:
        # Input: 32x32
        # Conv1 (k=3, s=1, p=1): output size = (32 - 3 + 2*1)/1 + 1 = 32x32
        # Pool1 (k=2, s=2): output size = (32 - 2)/2 + 1 = 16x16
        # Conv2 (k=3, s=1, p=1): output size = (16 - 3 + 2*1)/1 + 1 = 16x16
        # Pool2 (k=2, s=2): output size = (16 - 2)/2 + 1 = 8x8
        # The output has 32 channels, so the flattened size is 32 * 8 * 8
        self.fc = nn.Linear(32 * 8 * 8, num_classes)

        self.flatten = nn.Flatten()
        self.relu = nn.ReLU()
        ##########################################

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        ##########################################
        ## TODO: Implement the forward pass, 0.45 points
        ## Input tensor of shape (batch_size, 3, 32, 32)
        ## PyTorch will build the computational graph and keep track of the operations

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)

        x = self.flatten(x)
        res = self.fc(x)
        ##########################################
        return res

"""## Training and Optimization
Make sure to optimize your args and "num_epochs" is less than or equal to 10. Training test case will timeout after 5 minutes, which is more than enough to achieve 65+% accuracy on this dataset.
"""

args = {
    "batch_size": 64,
    "learning_rate": 0.001,
    "num_epochs": 10,  # at most 10 epochs allowed
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "optimizer": "Adam",
    "momentum": 0.9,  # only used by SGD
    "weight_decay": 1e-5,  # L2 regularization
    "eval_interval": 100,
    "num_classes": 5,
}

def setup_optimizer(model, args):
    optimizer = None
    ##########################################
    ## TODO: Create the optimizer setup based on your args, 0.15 points
    ## Hint: You can use torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW,
    ## torch.optim.RMSprop, etc.
    ## You are free to use any optimizer you want, with any hyperparameters you want,
    ## make sure to update `args` accordingly.

    if args["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args["learning_rate"],
            momentum=args["momentum"],
            weight_decay=args["weight_decay"],
        )
    elif args["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args["learning_rate"],
            weight_decay=args["weight_decay"],
        )
    # Add other optimizers here if needed

    ##########################################
    return optimizer


def accuracy(output, target):
    acc = 0
    ##########################################
    ## TODO: Compute the accuracy of the model, should be between 0 and 1, 0.25 points
    ## Hint: output shape is (bs, n_classes)
    ## target shape: (bs, 1) or (bs, )
    ## Note: This funcion is just for you to practice, it will not be used again

    # Get the index of the maximum log-probability
    pred = output.argmax(dim=1, keepdim=True)
    # Compare with the target and sum up the correct predictions
    correct_predictions = pred.eq(target.view_as(pred)).sum().item()
    # Calculate accuracy
    acc = correct_predictions / target.shape[0]

    # ##########################################
    return acc

@torch.no_grad()
def eval(model, test_loader, args):
    """
    Evaluate the model on the test set.

    Key PyTorch concepts used here:
    - @torch.no_grad(): Disables gradient computation to save memory and speed up evaluation.
      Since we're not training, we don't need gradients. This is more efficient than computing
      gradients and just not using them. And we should never train on the test/validation set!
    - model.eval(): Sets the model to evaluation mode. This affects layers like BatchNorm and
      Dropout (though we don't use Dropout here). In eval mode, BatchNorm uses running statistics
      instead of batch statistics.
    """
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss(reduction='sum') # Define the loss function with reduction='sum'

    for batch_idx, (data, target) in enumerate(test_loader):
        ## When using a gpu, we need to make sure inputs are on the same device as the model
        data, target = data.to(args["device"]), target.to(args["device"])
        loss = torch.tensor([0])
        ##########################################
        ## 0.8 points
        ## TODO: Compute the loss of the model
        ## (Hint: you first need to compute the output of the model)

        ## TODO: Keep track of the accuracy of the model
        ## (Hint: use `correct` variable to keep track of the total number of
        ## correctly predicted data points), should be similar to your `accuracy` implementation

        output = model(data) # Compute model output
        loss = criterion(output, target) # Compute the loss


        # Keep track of accuracy
        pred = output.argmax(dim=1, keepdim=True) # Get the index of the max log-probability
        correct += pred.eq(target.view_as(pred)).sum().item() # Sum up correct predictions


        ##########################################
        test_loss += loss.item()
    test_loss /= len(test_loader.dataset) # Divide by dataset length for average loss
    test_accuracy = correct / len(test_loader.dataset)
    return test_loss, test_accuracy



def torch_step(model, batch_data, batch_target, optimizer):
    """
    Perform one training step (forward pass + backward pass + parameter update).

    Key PyTorch concepts:
    - model.train(): Sets model to training mode (opposite of model.eval()). BatchNorm
      will compute statistics from the current batch.
    - optimizer.zero_grad(): Clears gradients from the previous step. PyTorch accumulates gradients
      by default, so you need to zero them out at the start of each training step.
    - loss.backward(): Computes gradients of the loss with respect to all learnable parameters
      in the model. These gradients are stored in the .grad attribute of each parameter.
    - optimizer.step(): Updates the model parameters based on the computed gradients and the
      optimizer's update rule (e.g., SGD, Adam).
    """
    loss = torch.tensor([0])
    ##########################################
    ## 0.5 points
    ## TODO: Implement the training step
    ## (Hint: you first need to compute the output of the model)
    ## (Hint: you then need to compute the loss)
    ## (Hint: you then need to perform the backward pass)
    ## (Hint: you then need to update the model parameters)

    model.train()  # Set the model to training mode
    optimizer.zero_grad()  # Clear gradients

    # Forward pass
    output = model(batch_data)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(output, batch_target)

    # Backward pass and optimize
    loss.backward()
    optimizer.step()

    ##########################################
    return loss.item()

def train(model, train_loader, validation_loader, args) -> Tuple[List[float], float, float]:
    model.train()
    optimizer = setup_optimizer(model, args)
    train_losses = []

    current_step = 0
    for epoch in range(args["num_epochs"]):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(args["device"]), target.to(args["device"])
            loss = torch_step(model, data, target, optimizer)
            train_losses.append(loss)

            if batch_idx % 10 == 0:
                print(
                    f"Epoch {epoch} [{batch_idx}/{len(train_loader)}] Loss: {loss:.4f}"
                )

            current_step += 1
            if current_step % args["eval_interval"] == 0:
                val_loss, val_accuracy = eval(model, validation_loader, args)
                print(
                    f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}"
                )

    return train_losses, val_loss, val_accuracy

"""## Train and achieve >60% accuracy on the validation set (1 point)
Make sure to optimize your `args` above.

### Data Augmentation and Preprocessing

Before training, we need to preprocess our images. **Data augmentations** create variations of training images (flips, crops) to help the model generalize better and prevent overfitting. We only augment training data - test data remains unchanged for consistent evaluation.

**Why normalize?** Neural networks train better when inputs are centered around 0.

"""

# Training transforms: augmentation + normalization
transform_train = transforms.Compose(
    [
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]
)

# Test transforms: only normalization (no augmentation)
transform_test = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]
)
## Don't change the remaining code
if __name__ == "__main__":
    # Load the downsampled CIFAR-10 dataset
    print("Loading dataset...")
    dataset = load_dataset("r-three/cifar10-5class-5k")

    # Class names
    class_names = ["airplane", "automobile", "bird", "cat", "deer"]
    num_classes = len(class_names)

    print(f"\nDataset Info:")
    print(f"Train samples: {len(dataset['train'])}")
    print(f"Test samples: {len(dataset['test'])}")
    print(f"Classes: {class_names}")

    # Create datasets
    train_dataset = CIFAR5Dataset(dataset["train"], transform=transform_train)
    test_dataset = CIFAR5Dataset(dataset["test"], transform=transform_test)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=args["batch_size"], shuffle=True
    )
    test_loader = DataLoader(test_dataset, batch_size=args["batch_size"], shuffle=False)
    visualize_cifar5(test_loader)

    print("Creating model...")
    model = CNN(num_classes=args["num_classes"])
    # Move the model to the device
    model = model.to(args["device"])

    train_losses, val_loss, val_acc = train(model, train_loader, test_loader, args)
    # plt.plot(train_losses)
    plt.plot([loss.cpu().detach().numpy() for loss in train_losses])

"""### Reflection Questions
 (Not graded)

After implementing convolutions from scratch and as matrix operations, consider these questions:

**Efficiency and Parameters:**
1. A fully connected layer connecting a 32 $\times$ 32 RGB image to 64 output features has how many parameters? Compare this to a Conv2d(3, 64, 3) layer. Why is the convolutional layer so much more parameter-efficient?

2. What makes convolutional layers "translation equivariant"? Why is this property useful for image tasks but might be less relevant for other types of data?

**Storage and Memory:**

3. Consider storing intermediate activations during backpropagation. For a 224 $\times$ 224 input image passing through a Conv2d(3, 64, 3) versus a fully connected layer with 64 outputs - which requires more memory to store activations?

5. When implementing convolution as a matrix-vector product, the matrix is very sparse (mostly zeros). Modern implementations don't actually create this full matrix. Why not? What memory savings does this provide for a 1000 $\times$ 1000 image with a 3 $\times$ 3 kernel?

**Architecture Design:**

6. Why do CNNs typically use small kernels (3 $\times$ 3, 5 $\times$ 5) stacked in multiple layers rather than one large kernel (e.g., 11 $\times$ 11) in a single layer? Consider both receptive field and parameter count.
"""
