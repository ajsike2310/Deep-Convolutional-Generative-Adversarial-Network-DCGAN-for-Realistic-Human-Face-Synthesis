import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import os

from generator import Generator
from discriminator import Discriminator
from utils import save_generated_images, plot_losses, weights_init

# Mock Dataset for testing without CelebA download
class MockDataset(Dataset):
    def __init__(self, num_samples=100, image_size=64):
        self.num_samples = num_samples
        self.image_size = image_size
    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        # Return a random image-like tensor and a dummy label
        return torch.randn(3, self.image_size, self.image_size), 0

def mock_train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (Mock Mode)")

    os.makedirs("outputs_mock", exist_ok=True)
    
    # Use few samples for a quick demonstration
    dataset = MockDataset(num_samples=10, image_size=64)
    dataloader = DataLoader(dataset, batch_size=5, shuffle=True)

    netG = Generator().to(device)
    netD = Discriminator().to(device)
    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=0.0002, betas=(0.5, 0.999))

    print("Running 2 mock epochs...")
    for epoch in range(2):
        for i, (data, _) in enumerate(dataloader):
            netD.zero_grad()
            real = data.to(device)
            b_size = real.size(0)
            label = torch.full((b_size,), 1.0, device=device)
            
            output = netD(real).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            
            noise = torch.randn(b_size, 100, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(0.0)
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            optimizerD.step()

            netG.zero_grad()
            label.fill_(1.0)
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            optimizerG.step()
            
            print(f"Epoch [{epoch}/2] Batch [{i}/{len(dataloader)}] Loss_D: {errD_real.item()+errD_fake.item():.4f} Loss_G: {errG.item():.4f}")

    save_generated_images(netG, device, "mock", output_dir="outputs_mock")
    print("Mock training successful! Training loop is fully functional.")

if __name__ == "__main__":
    mock_train()
