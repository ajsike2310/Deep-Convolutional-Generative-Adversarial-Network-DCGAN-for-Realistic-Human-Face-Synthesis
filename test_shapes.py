import torch
from generator import Generator
from discriminator import Discriminator

def test_model_shapes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on {device}")
    
    # Test Generator
    dummy_noise = torch.randn(8, 100, 1, 1).to(device)
    netG = Generator().to(device)
    fake_images = netG(dummy_noise)
    print(f"Generator output shape: {fake_images.shape}")
    assert fake_images.shape == (8, 3, 64, 64), f"Unexpected shape {fake_images.shape}"
    
    # Test Discriminator
    netD = Discriminator().to(device)
    decision = netD(fake_images)
    print(f"Discriminator decision shape: {decision.shape}")
    assert decision.shape == (8, 1, 1, 1), f"Unexpected shape {decision.shape}"
    
    print("Shape verification successful!")

if __name__ == "__main__":
    test_model_shapes()
