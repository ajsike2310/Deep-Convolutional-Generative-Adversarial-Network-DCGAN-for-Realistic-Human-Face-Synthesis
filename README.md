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

## Dataset Setup

The project is designed to work with the **CelebA (CelebFaces Attributes)** dataset.

### 1. Download the Dataset
You can download the dataset from the following sources:
- **Kaggle**: [CelebA Dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
- **Official Site**: [MMLAB CelebA](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

### 2. File Organization
Extract the images into a folder named `img_align_celeba`. This project uses a "flat" directory structure, meaning all images should be directly inside the `img_align_celeba` folder without subdirectories.

The expected structure is:
```
c:\Users\Avin\Desktop\GAN\img_align_celeba\
    ├── 000001.jpg
    ├── 000002.jpg
    └── ...
```

### 3. Loading the Dataset
The dataset is loaded using the `FlatDirectoryDataset` class in `utils.py`, which is a custom PyTorch `Dataset`. It handles reading the image files and applying transformations (Resizing to 64x64, Center Cropping, and Normalization).

In `train.py`, the path is set as:
`dataset_path = r"c:\Users\Avin\Desktop\GAN\img_align_celeba"`

## How to Run
1. **Install Dependencies**:
   ```bash
   pip install torch torchvision matplotlib tqdm pillow
   ```
2. **Train the Model**:
   ```bash
   python train.py
   ```
3. **Verify Model Architecture**:
   ```bash
   python test_shapes.py
   ```

## Model Architecture
- **Generator**: Uses Transposed Convolution layers to upsample a 100-dimensional noise vector to a 64x64 RGB image.
- **Discriminator**: Uses Convolutional layers with LeakyReLU and Batch Normalization to classify images as real or fake.

## Expected Results
After training, the model should produce recognizable human faces. Training progress can be monitored via images saved in the `outputs/` folder.
