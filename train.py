import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import os

from generator import Generator
from discriminator import Discriminator
from utils import save_generated_images, plot_losses, weights_init, FlatDirectoryDataset

# Hyperparameters
image_size = 64
batch_size = 128
latent_dim = 100
epochs_to_run = 30  # How many MORE epochs to run
lr = 0.0002
beta1 = 0.5

# LOCAL DATASET PATH
dataset_path = r"c:\Users\Avin\Desktop\GAN\img_align_celeba"

# CHECKPOINT PATHS (Set to None if starting from scratch)
# Example: load_epoch = 29  (loads netG_epoch_29.pth and netD_epoch_29.pth)
load_epoch = None 

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create directories
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Data transformation
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    # Dataset loading (Local Flat Directory)
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset path {dataset_path} does not exist.")
        return

    print(f"Loading dataset from {dataset_path}...")
    dataset = FlatDirectoryDataset(root_dir=dataset_path, transform=transform)
    
    if len(dataset) == 0:
        print("Error: No images found in dataset directory.")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    # Initialize models
    netG = Generator().to(device)
    netD = Discriminator().to(device)

    # Initialize weights
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Loss and Optimizers
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # RESUME FROM CHECKPOINT
    start_epoch = 0
    if load_epoch is not None:
        path_G = f"models/netG_epoch_{load_epoch}.pth"
        path_D = f"models/netD_epoch_{load_epoch}.pth"
        if os.path.exists(path_G) and os.path.exists(path_D):
            print(f"Resuming from epoch {load_epoch}...")
            netG.load_state_dict(torch.load(path_G, map_location=device))
            netD.load_state_dict(torch.load(path_D, map_location=device))
            start_epoch = load_epoch + 1
        else:
            print(f"Warning: Checkpoint files for epoch {load_epoch} not found. Starting from scratch.")

    # For tracking progress
    G_losses = []
    D_losses = []

    print(f"Starting Training Loop on {len(dataset)} images (Epoch {start_epoch} to {start_epoch + epochs_to_run})...")
    for epoch in range(start_epoch, start_epoch + epochs_to_run):
        for i, (data, _) in enumerate(dataloader):
            # 1. Update Discriminator: maximize log(D(x)) + log(1 - D(G(z)))
            netD.zero_grad()
            real_cpu = data.to(device)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), 1.0, dtype=torch.float, device=device)
            
            output = netD(real_cpu).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            
            noise = torch.randn(b_size, latent_dim, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            errD = errD_real + errD_fake
            optimizerD.step()

            # 2. Update Generator: maximize log(D(G(z)))
            netG.zero_grad()
            label.fill_(1.0) 
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()

            if i % 100 == 0:
                print(f"[{epoch}/{start_epoch + epochs_to_run}][{i}/{len(dataloader)}] Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

            G_losses.append(errG.item())
            D_losses.append(errD.item())

        # Save progress every epoch
        save_generated_images(netG, device, epoch)
        
        # Save models
        torch.save(netG.state_dict(), f"models/netG_epoch_{epoch}.pth")
        torch.save(netD.state_dict(), f"models/netD_epoch_{epoch}.pth") # Added saving D too

    # Final Plotting
    plot_losses(G_losses, D_losses)
    print("Training finished.")

if __name__ == "__main__":
    train()
