# -*- coding: utf-8 -*-
"""Homework 11 — Variational Autoencoders (CSC413/2516 Neural Networks and Deep Learning, University of Toronto, Fall 2025).

My solutions to the course homework; problem scaffolding and tests by the course staff.

In this homework you will implement and train a Beta-Variational Autoencoder ($\beta$-VAE) on a synthetic dataset we created
1. Implement and train a SimpleVAE (that has Linear layers only)
2. Implement Convolutional $\beta$-VAE (ConvVAE).


The training loop and the `Trainer` class are there as initial guidance. Make use of a GPU on Colab.

# Set-up
"""

import random
from typing import Literal, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple

from datasets import load_dataset

SEED = 42


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


set_seed()

################## HELPER CODE FOR SAVING RELEVANT FILES ##################
if __name__ == "__main__":

    def in_colab():
        try:
            import google.colab

            return True
        except ImportError:
            return False

    if in_colab():
        from google.colab import drive

        drive.mount("/content/drive")
        SAVE_PATH = "/content/drive/MyDrive"
    else:
        SAVE_PATH = "."

"""## Explore the Dataset
don't change
"""

class ParametricShapesDataset(Dataset):
    def __init__(
        self, dataset_path, split: Literal["train", "test", "validation"] = "train"
    ):
        self.dataset = load_dataset(dataset_path)[split]

    def __len__(self):
        return len(self.dataset)

    @property
    def input_dim(self):
        return self.dataset[0]["image"].size[0]

    def __getitem__(self, idx):
        item = self.dataset[idx]
        # 2. Permute to PyTorch standard (Channels, Height, Width)
        image_np = np.array(item["image"])
        image = torch.tensor(image_np).permute(2, 0, 1).float() / 255.0
        return {
            "inputs": image,
            "targets": item["shape_type"],
            "shape_name": item["shape_name"],
            "pos_x": item["pos_x"],
            "pos_y": item["pos_y"],
            "size": item["size"],
            "rotation": item["rotation"],
            "id": item["id"],
        }

def visualize_samples(
    dataloader, num_samples: int = 16, figsize: Tuple[int, int] = (12, 12)
):
    """Visualize random samples from the dataset."""
    rows = int(np.sqrt(num_samples))
    cols = (num_samples + rows - 1) // rows

    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten() if num_samples > 1 else [axes]

    # Collect enough samples from the dataloader
    collected_samples = []
    data_iter = iter(dataloader)

    while len(collected_samples) < num_samples:
        try:
            batch = next(data_iter)
            batch_size = batch["inputs"].shape[0]

            # Unpack the batch into individual items
            for i in range(batch_size):
                if len(collected_samples) >= num_samples:
                    break

                sample = {
                    "img": batch["inputs"][i],
                    "shape_name": batch["shape_name"][i],
                    "pos_x": batch["pos_x"][i],
                    "pos_y": batch["pos_y"][i],
                    "size": batch["size"][i],
                    "rotation": batch["rotation"][i],
                }
                collected_samples.append(sample)
        except StopIteration:
            break

    # Plotting Loop
    for i, sample in enumerate(collected_samples):
        img = sample["img"]

        # Convert tensor (C, H, W) to (H, W, C)
        img_display = img.permute(1, 2, 0).numpy()

        axes[i].imshow(img_display)
        axes[i].axis("off")

        s_name = sample["shape_name"]

        title = f"{s_name}\n"
        title += f"Pos:({sample['pos_x']:.2f}, {sample['pos_y']:.2f})\n"
        title += f"Size:{sample['size']:.2f}, Rot:{sample['rotation']:.2f}"
        axes[i].set_title(title, fontsize=8)

    # Hide unused subplots
    for i in range(len(collected_samples), len(axes)):
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dl = DataLoader(
        ParametricShapesDataset("r-three/parametric-shapes", split="train"),
        batch_size=8,
        shuffle=True,
    )

    visualize_samples(dl, num_samples=16)

@torch.no_grad()
def visualize_reconstructions(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_images: int = 10,
    figsize: Tuple[int, int] = (15, 4),
):
    """
    Takes a batch of data, runs it through the VAE, and visualizes the
    original inputs next to their reconstructions.
    """
    model.eval()

    # 1. Get a single batch of data
    data = next(iter(dataloader))["inputs"]
    # Ensure we don't try to plot more images than are in the batch
    num_to_plot = min(num_images, data.size(0))
    data = data.to(device)[:num_to_plot]

    # 2. Forward Pass: Get Reconstruction
    recon, _, _ = model(data)
    #  (N, H, W, C) for plotting
    original_images = data.cpu().permute(0, 2, 3, 1).numpy()
    reconstructed_images = recon.cpu().permute(0, 2, 3, 1).numpy()

    # 3. Setup Plot Grid (2 rows: Original\\ Reconstruction)
    fig, axes = plt.subplots(2, num_to_plot, figsize=figsize)
    fig.suptitle(
        f"Originals vs. Reconstructions (VAE Latent Dim: {model.fc_mu.out_features})",
        fontsize=14,
    )

    for i in range(num_to_plot):
        # Plot Originals
        ax_orig = axes[0, i]
        ax_orig.imshow(original_images[i], cmap="gray")
        ax_orig.set_title(f"Original {i + 1}", fontsize=9)
        ax_orig.axis("off")

        # Plot Reconstructions
        ax_recon = axes[1, i]
        ax_recon.imshow(reconstructed_images[i], cmap="gray")
        ax_recon.set_title(f"Recon {i + 1}", fontsize=9)
        ax_recon.axis("off")

    # plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to make space for suptitle
    plt.show()

"""# Implement the VAE
Here implement the reparameterization trick and the VAE loss function. If you wish to play around with the loss function for training, please do so in the subclasses, we will test the `BaseVAE.loss_fn`.

- Reconstruction loss: $$\frac 1 N \sum_i^N \lVert X_i - \hat X_i\rVert_F^2$$
- Unscaled KL divergence penalty: $$KL(q || p)$$, again average per instance
"""

class BaseVAE(nn.Module):
    def __init__(self):
        super(BaseVAE, self).__init__()

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick to sample from N(mu, var) from
        N(0,1)."""
        ########################### YOUR CODE ###################################
        ## TODO: Implement the reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        #########################################################################
        return z

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @staticmethod
    def loss_fn(
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes the VAE loss function.
        The Evidence Lower Bound (ELBO) Loss for VAE.
        Loss = Reconstruction Loss + KL Divergence Loss
        Should return total_loss, recon_loss, kl_loss"""
        ########################### YOUR CODE ###################################
        # TODO: 1. Compute reconstruction Loss (MSE), should be averaged over batch dimension (no pixel-level averaging)
        # TODO: 2. KL Divergence Loss (Unscaled), Hint: make sure your KL term includes the negative here
        # HINT: Use the analytical formula, averaged over batch dimension

        recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.size(0)

        # KL divergence: -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        # Sum over latent dimensions, then mean over batch dimension
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

        total_loss = recon_loss + beta * kl_loss
        #########################################################################
        return total_loss, recon_loss, kl_loss

class SimpleVAE(BaseVAE):
    def __init__(self, input_dim: int, hidden_dim, latent_dim):
        super(SimpleVAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.input_dim = input_dim

        ########################### YOUR CODE ###################################
        # ----- Encoder -----
        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.act1 = nn.LeakyReLU()
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # ----- Decoder -----
        self.decoder_1 = nn.Linear(latent_dim, hidden_dim)
        self.act2 = nn.LeakyReLU()
        self.decoder_2 = nn.Linear(hidden_dim, input_dim)
        #########################################################################

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes the input by passing through the encoder network
        and returns the latent codes (mean and log variance of q(z|X))."""
        h = self.act1(self.encoder(x))   # (B, hidden_dim)
        mu = self.fc_mu(h)               # (B, latent_dim)
        logvar = self.fc_logvar(h)       # (B, latent_dim)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Maps the given latent codes onto the image space (still flattened)."""
        h = self.act2(self.decoder_1(z))     # (B, hidden_dim)
        x_recon = self.decoder_2(h)          # (B, input_dim), unbounded
        x_recon = torch.sigmoid(x_recon)     # clamp to [0, 1] to satisfy assertion
        return x_recon

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the network. Returns the reconstructed
        image along with the latent codes."""
        orig_shape = x.shape
        x = x.flatten(start_dim=1)  # (B, input_dim)

        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        x_recon = x_recon.view(orig_shape)
        return x_recon, mu, logvar

"""## Implement the Trainer Class
Implement the trainer.fit function, this should be quite similar to Hw 6, 7, and 9 trainer with a small tweak for loss calculation. You are free to change inner functionality, loss computation, etc.

"""

class Trainer:
    def __init__(
        self,
        max_epochs,
        batch_size,
        gradient_clip_val=1,
        device="cpu",
        print_every: int = 1,
    ):
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.gradient_clip_val = gradient_clip_val
        self.device = device
        self.train_metrics = {"total_loss": [], "recon_loss": [], "kl_loss": []}
        self.valid_metrics = {"total_loss": [], "recon_loss": [], "kl_loss": []}
        self.print_every = print_every

    @staticmethod
    def clip_gradients(model, max_norm):
        if not max_norm:
            return
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    def get_dataloader(self, data, batch_size=None, shuffle=True):
        g = torch.Generator()
        g.manual_seed(SEED)
        if batch_size is None:
            batch_size = self.batch_size
        loader = DataLoader(data, batch_size=batch_size, shuffle=shuffle, generator=g)
        return loader

    def fit(self, model, train_data, val_data, optimizer=None, beta=1.0):
        print("Starting training...")
        print(
            f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f} million trainable parameters."
        )
        model.to(self.device)
        if optimizer is None:
            optimizer = torch.optim.SGD(model.parameters(), lr=model.lr)
        train_loader, valid_loader = (
            self.get_dataloader(train_data),
            self.get_dataloader(val_data),
        )

        for epoch in range(self.max_epochs):
            model.train()
            train_loss = 0
            train_mse_loss, train_kl_loss = 0, 0
            valid_loss = 0
            val_mse_loss, val_kl_loss = 0, 0
            ########################### YOUR CODE ###################################
            # TODO: Train the model for max_epochs
            # Complete a single forward and backward pass on a given training batch
            # Record the training losses
            for batch in train_loader:
                inputs = batch["inputs"].to(self.device)
                optimizer.zero_grad()
                x_recon, mu, logvar = model(inputs)
                total_batch_loss, recon_batch_loss, kl_batch_loss = model.loss_fn(
                    inputs, x_recon, mu, logvar, beta=beta
                )
                total_batch_loss.backward()
                self.clip_gradients(model, self.gradient_clip_val)
                optimizer.step()

                train_loss += total_batch_loss.item()
                train_mse_loss += recon_batch_loss.item()
                train_kl_loss += kl_batch_loss.item()
            ########################################################################
            self.train_metrics["total_loss"].append(train_loss / len(train_loader))
            self.train_metrics["recon_loss"].append(train_mse_loss / len(train_loader))
            self.train_metrics["kl_loss"].append(train_kl_loss / len(train_loader))

            model.eval()
            with torch.no_grad():
                ########################### YOUR CODE ###################################
                # TODO: at the end of each epoch, evaluate the model on the validation set.
                # Complete a single forward pass on a given validation batch
                # Record the validation loss
                for batch in valid_loader:
                    inputs = batch["inputs"].to(self.device)
                    x_recon, mu, logvar = model(inputs)
                    total_batch_loss, recon_batch_loss, kl_batch_loss = model.loss_fn(
                        inputs, x_recon, mu, logvar, beta=beta
                    )
                    valid_loss += total_batch_loss.item()
                    val_mse_loss += recon_batch_loss.item()
                    val_kl_loss += kl_batch_loss.item()
                ########################################################################
            self.valid_metrics["total_loss"].append(valid_loss / len(valid_loader))
            self.valid_metrics["recon_loss"].append(val_mse_loss / len(valid_loader))
            self.valid_metrics["kl_loss"].append(val_kl_loss / len(valid_loader))

            if (epoch + 1) % self.print_every == 0:
                print(
                    f"Epoch {epoch + 1} train loss: {self.train_metrics['total_loss'][-1]:.5f},\t train recon loss: {self.train_metrics['recon_loss'][-1]:.5f}, train kl loss: {self.train_metrics['kl_loss'][-1]:.5f}\n\tvalidation loss {self.valid_metrics['total_loss'][-1]:.5f}, val recon loss: {self.valid_metrics['recon_loss'][-1]:.5f}, val kl loss: {self.valid_metrics['kl_loss'][-1]:.5f} "
                )

    def plot_metrics(self):
        """Plot training and validation metrics."""
        epochs = range(1, len(self.train_metrics["total_loss"])+1)

        plt.figure(figsize=(15, 5))

        # Total Loss
        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.train_metrics["total_loss"], label="Train Total Loss")
        plt.plot(epochs, self.valid_metrics["total_loss"], label="Valid Total Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Total Loss")
        plt.title("Total Loss over Epochs")
        plt.legend()

        # Reconstruction Loss
        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.train_metrics["recon_loss"], label="Train Recon Loss")
        plt.plot(epochs, self.valid_metrics["recon_loss"], label="Valid Recon Loss")
        plt.xlabel("Epochs")
        plt.ylabel("Reconstruction Loss")
        plt.title("Reconstruction Loss over Epochs")
        plt.legend()

        # KL Divergence Loss
        plt.subplot(1, 3, 3)
        plt.plot(epochs, self.train_metrics["kl_loss"], label="Train KL Loss")
        plt.plot(epochs, self.valid_metrics["kl_loss"], label="Valid KL Loss")
        plt.xlabel("Epochs")
        plt.ylabel("KL Divergence Loss")
        plt.title("KL Divergence Loss over Epochs")
        plt.legend()

        plt.tight_layout()
        plt.show()

    @torch.no_grad()
    def predict_and_dump(self, model, dataloader, output_path: str):
        """
        Generate predictions on a dataset and dump them to a file.
        Don't change this function.
        """
        model.to(self.device)
        model.eval()

        records = dict()
        for batch in dataloader:
            # Extract batch data
            X = batch["inputs"].to(self.device)
            idx = batch["id"]

            # Get predictions
            x_reconstructed, mu, logvar = model(X)
            for i in range(X.size(0)):
                record = {
                    "id": idx[i].item(),
                    "x_reconstructed": x_reconstructed[i].cpu(),
                    "mu": mu[i].cpu(),
                    "logvar": logvar[i].cpu(),
                }
                records[idx[i].item()] = record
        with open(output_path, "wb") as f:
            torch.save(records, f)
        return records

"""# Train SimpleVAE
Your goal is to achieve <26 MSE reconstruction error on the validation set. You are free to change any args, use another optimizer, add additional tricks, etc.
"""

## TODO: Optimize args

# args = {
#     "hidden_dim": 512,
#     "latent_dim": 8,      # 8 usually enough here
#     "lr": 1e-3,
#     "batch_size": 128,
#     "num_epochs": 60,     # a bit longer
#     "gradient_clip_val": 5.0,
#     "beta": 0.05,         # very small KL weight
# }
args = {
    "hidden_dim": 256,
    "latent_dim": 8,      # 8 usually enough here
    "lr": 1e-3,
    "batch_size": 64,
    "num_epochs": 20,
    "gradient_clip_val": 5.0,
    "beta": 0.001,         # very small KL weight
}






if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Configuration
    train_data = ParametricShapesDataset("r-three/parametric-shapes", split="train")
    val_data = ParametricShapesDataset("r-three/parametric-shapes", split="validation")

    set_seed()
    model = SimpleVAE(
        input_dim=3 * train_data.input_dim * train_data.input_dim,
        hidden_dim=args["hidden_dim"],
        latent_dim=args["latent_dim"],
    )
    # optimizer = torch.optim.Adam(model.parameters(), lr=args["lr"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args['lr'],
        weight_decay=1e-5
    )

    trainer = Trainer(
        batch_size=args["batch_size"],
        max_epochs=args["num_epochs"],
        gradient_clip_val=args["gradient_clip_val"],
        device=device,
    )

    trainer.fit(model, train_data, val_data, optimizer)
    trainer.plot_metrics()

# if you are happy with the trained model, save it
if __name__ == "__main__":
    torch.save(model.state_dict(), f"{SAVE_PATH}/simple_vae.pth")

if __name__ == "__main__":
    val_loader = trainer.get_dataloader(val_data, batch_size=16, shuffle=False)
    visualize_reconstructions(model, val_loader, device, num_images=10)
    set_seed()
    trainer.predict_and_dump(model, val_loader, f"{SAVE_PATH}/simple-val_predictions.pth")

"""- Does your VAE learn to reconstruct input images?
- Why do we need the reparameterization trick?
- Are there specific classes or input features that the model is struggling with?

## Conv-VAE
In this part of the homework you will implement a U-NET-like VAE architecture without skip connections, the center of the network is a **stochastic bottleneck** defined by the latent distribution. This architecture is composed of a convolutional encoder and a deconvolutional decoder.

We don't enforce a certain architectural scaffolding, hence you are free to use any architecture (no. of conv layers, non-linearity, etc.), but we will enforce that the architecture contains and calls `nn.Conv2d` and `nn.ConvTranspose2d` layers.

Your goal is to come up with an architecture and optimize hyper-parameters to reach <26 reconstruction loss on the validation set.
"""

class ConvVAE(BaseVAE):
    def __init__(self, hidden_dim, latent_dim):
        super(ConvVAE, self).__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        ########################### YOUR CODE ###################################
        # 32x32 -> 16x16 -> 8x8 -> 4x4 (stride=2 three times)
        # Encoder: Conv2d stack
        # Your images are RGB -> in_channels=3
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1),  # 3x32x32 -> 32x16x16
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1), # 32x16x16 -> 64x8x8
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels=64, out_channels=hidden_dim, kernel_size=4, stride=2, padding=1), # 64x8x8 -> hidden_dim x4x4
            nn.LeakyReLU(0.2, inplace=True),
        )

        # After 3 conv layers with stride 2 on 32x32 input: spatial size is 4x4
        self.output_dim = 4  # spatial width/height after encoder convs
        flat_dim = hidden_dim * self.output_dim * self.output_dim

        # Linear layers for mu and logvar
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        # ------------------- DECODER p(x|z) -------------------
        # Map latent vector back to conv feature map
        self.fc_decode = nn.Linear(latent_dim, flat_dim)
        self.act_decode = nn.LeakyReLU(0.2, inplace=True)

        # Decoder: ConvTranspose2d stack (mirror of encoder)
        # hidden_dim x4x4 -> 64x8x8 -> 32x16x16 -> 3x32x32
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(in_channels=hidden_dim, out_channels=64,
                               kernel_size=4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=64, out_channels=32,
                               kernel_size=4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=32, out_channels=3,
                               kernel_size=4, stride=2, padding=1),  # 16x16 -> 32x32 (3 channels)
            nn.Sigmoid(),  # assuming inputs are normalized to [0, 1]
        )
        #########################################################################

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes the input image to latent codes (mu and log variance)."""
        # Pass through conv encoder
        h = self.encoder(x)                      # shape: (B, hidden_dim, 4, 4)
        # Flatten feature map
        h = h.view(h.size(0), -1)                # shape: (B, hidden_dim * 4 * 4)
        # Map to latent distribution parameters
        mu = self.fc_mu(h)                       # shape: (B, latent_dim)
        logvar = self.fc_logvar(h)               # shape: (B, latent_dim)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Maps the latent code z back to the image space."""
        # Map latent vector to flattened conv feature map
        h = self.fc_decode(z)                    # shape: (B, hidden_dim * 4 * 4)
        h = self.act_decode(h)
        # Reshape back to conv feature map
        h = h.view(z.size(0), self.hidden_dim, self.output_dim, self.output_dim)  # (B, hidden_dim, 4, 4)
        # Pass through deconv decoder to reconstruct image
        x_recon = self.decoder(h)                # shape: (B, 3, 32, 32)
        return x_recon

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through the network."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar

## TODO: Optimize conv args
conv_args = {
    "hidden_dim": 128,     # channels at the bottleneck (Conv feature dim)
    "latent_dim": 32,      # latent vector size
    "lr": 3e-4,            # Adam learning rate
    "batch_size": 128,     # stable gradients
    "num_epochs": 40,      # they said ~20 is possible; 40 is safe
    "gradient_clip_val": 5.0,
    "beta": 0.1,           # lower KL weight to favor reconstruction
}


if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Configuration
    set_seed()
    train_data = ParametricShapesDataset("r-three/parametric-shapes", split="train")
    val_data = ParametricShapesDataset("r-three/parametric-shapes", split="validation")
    set_seed()
    model = ConvVAE(
        hidden_dim=conv_args["hidden_dim"],
        latent_dim=conv_args["latent_dim"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=conv_args["lr"],weight_decay=1e-5)

    trainer = Trainer(
        batch_size=conv_args["batch_size"],
        max_epochs=conv_args["num_epochs"],
        gradient_clip_val=conv_args["gradient_clip_val"],
        device=device,
    )

    trainer.fit(model, train_data, val_data, optimizer, beta=conv_args["beta"])
    trainer.plot_metrics()

# if you are happy with the trained model, save it
if __name__ == "__main__":
    torch.save(model.state_dict(), f"{SAVE_PATH}/conv_vae.pth")

# don't change
if __name__ == "__main__":
    val_loader = trainer.get_dataloader(val_data, batch_size=10, shuffle=False)
    visualize_reconstructions(model, val_loader, device, num_images=10)
    set_seed()
    trainer.predict_and_dump(model, val_loader, f"{SAVE_PATH}/conv-val_predictions.pth")

"""In the following part, you can look more closely into the latent space of your model. The function below interpolates between the embeddings of two data points in the latent space. Think about the implications of this. Would you have expected it in a vanilla autoencoder setting as well?"""

@torch.no_grad()
def visualize_interpolation(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    idx_start: int = 0,
    idx_end: int = 1,
    num_steps: int = 8,
    figsize: Tuple[int, int] = (15, 2),
):
    """
    Visualizes the interpolation between the latent codes of two input images.
    """
    model.eval()
    num_to_plot = num_steps + 2  # Start image, num_steps interpolations, End image

    # 1. Get a batch and select the two endpoints
    data = next(iter(dataloader))["inputs"]

    # Select the two images for interpolation
    img_start = data[idx_start].unsqueeze(0).to(device)
    img_end = data[idx_end].unsqueeze(0).to(device)

    # 2. Encode to get latent means (mu)
    mu_start, _ = model.encode(img_start)
    mu_end, _ = model.encode(img_end)

    # 3. Create interpolation path in latent space
    alphas = torch.linspace(0, 1, num_to_plot).to(device).unsqueeze(1)
    # Linear interpolation: z_interp = (1 - alpha) * mu_start + alpha * mu_end
    latent_interpolations = (1 - alphas) * mu_start + alphas * mu_end

    # 4. Decode all interpolated latent vectors
    decoded_images = model.decode(latent_interpolations)
    images_to_plot = decoded_images.permute(0, 2, 3, 1).cpu().numpy()
    # 5. Plotting
    fig, axes = plt.subplots(1, num_to_plot, figsize=figsize)
    fig.suptitle(
        f"Latent Interpolation: $\mathbf{{\mu}}_{{{idx_start}}}$ to $\mathbf{{\mu}}_{{{idx_end}}}$ (Steps={num_steps})",
        fontsize=14,
    )

    for i in range(num_to_plot):
        ax = axes[i]

        ax.imshow(images_to_plot[i].squeeze())
        ax.axis("off")

        if i == 0:
            ax.set_title("Start", fontsize=10)
        elif i == num_to_plot - 1:
            ax.set_title("End", fontsize=10)

    plt.show()

if __name__ == "__main__":
    visualize_interpolation(
        model, val_loader, device, idx_start=0, idx_end=5, num_steps=10, figsize=(18, 3)
    )
