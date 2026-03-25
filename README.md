# DCGAN Face Generator Project

This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) using PyTorch for generating human faces.

## Project Structure
```
dcgan-face-generator/
├── dataset/         # CelebA dataset storage
├── outputs/         # Generated images and loss plots
├── models/          # Saved model checkpoints (.pth)
├── train.py         # Main training script
├── generator.py     # Generator model architecture
├── discriminator.py # Discriminator model architecture
├── utils.py         # Utility functions (saving, plotting, weight init)
└── test_shapes.py   # Verification script for model architecture
```

## How to Run
1. **Install Dependencies**:
   ```bash
   pip install torch torchvision matplotlib tqdm
   ```
2. **Train the Model**:
   ```bash
   python train.py
   ```
   *Note: The script is configured to use your local dataset at `c:\Users\Avin\Desktop\GAN\img_align_celeba`.*

3. **Verify Model**:
   ```bash
   python test_shapes.py
   ```

## Model Architecture
- **Generator**: Uses Transposed Convolution layers to upsample a 100-dimensional noise vector to a 64x64 RGB image.
- **Discriminator**: Uses Convolutional layers with LeakyReLU and Batch Normalization to classify images as real or fake.

## Expected Results
After 30 epochs of training on CelebA, the model should produce recognizable (though potentially blurry) human faces. Training progress can be monitored via images saved in the `outputs/` folder.
