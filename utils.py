import torch
import matplotlib.pyplot as plt
from torchvision.utils import save_image, make_grid
from torch.utils.data import Dataset
from PIL import Image
import os

class FlatDirectoryDataset(Dataset):
    """
    Custom Dataset for loading images from a flat directory (no subfolders).
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_name).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, 0  # Return a dummy label

def save_generated_images(generator, device, epoch, output_dir="outputs", latent_dim=100, num_images=64):
    """
    Generates and saves a grid of images from the generator.
    """
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, 1, 1, device=device)
        fake_images = generator(noise)
        save_path = f"{output_dir}/epoch_{epoch}.png"
        save_image(fake_images, save_path, normalize=True, nrow=8)
    generator.train()
    print(f"Saved generated images to {save_path}")

def plot_losses(g_losses, d_losses, save_path="outputs/loss_plot.png"):
    """
    Plots the training losses for the Generator and Discriminator.
    """
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(g_losses, label="G")
    plt.plot(d_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(save_path)
    plt.close()

def weights_init(m):
    """
    Custom weights initialization called on netG and netD.
    """
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0)
