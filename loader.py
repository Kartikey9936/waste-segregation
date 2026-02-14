import torch
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder
from torch.utils.data import random_split
import matplotlib.pyplot as plt
import numpy as np



def load_data(data_dir, transform = None, target_transform=None, random_split_ratio=0.2, batch_size=32, img_size=(224, 224)):

    
    dataset = ImageFolder(root=data_dir, transform=transform, target_transform=target_transform)
    train_size = int((1 - random_split_ratio) * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataloader, val_dataloader



IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
transform = v2.Compose([
        v2.Resize((IMG_WIDTH, IMG_HEIGHT)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

"""
train_dataloader, _ = load_data(data_dir='RealWaste', transform=transform, batch_size=BATCH_SIZE, img_size=(IMG_WIDTH, IMG_HEIGHT))

images, labels = next(iter(train_dataloader))
print(f"Batch of images shape: {images.shape}")
print(f"Batch of labels shape: {labels.shape}")

plt.figure(figsize=(12, 8))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    img = images[i].permute(1, 2, 0).numpy()
    img = (img * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
    img = np.clip(img, 0, 1)
    plt.imshow(img)
    plt.title(f"Label: {labels[i].item()}")
    plt.axis('off')

plt.tight_layout()
plt.show()
"""