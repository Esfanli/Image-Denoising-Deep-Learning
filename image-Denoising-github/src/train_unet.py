import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.unet_model import UNet
from tqdm import tqdm

def train_unet():
    # ۱. تعیین دستگاه (GPU در صورت وجود)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU Model: {torch.cuda.get_device_name(0)}")

    # 🌟 تنظیمات نهایی
    BATCH_SIZE = 128 
    EPOCHS = 50      
    LR = 0.001
    
    print("Loading full clean data (60,000 images)...")
    data_02 = torch.load("data/processed/train_noisy_std0.2.pt", weights_only=False)
    
    clean_imgs = data_02["clean"].float() 
    
    train_dataset = TensorDataset(clean_imgs)
    
    # 2. Optimizing the DataLoader for GPU
    # pin_memory=True enables faster transfer to GPU
    # num_workers=4 parallelizes data loading (set it to 0 if your system has issues)
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        pin_memory=True if device.type == 'cuda' else False,
        num_workers=4 
    )

    # Building the UNet model and moving it to GPU
    model = UNet(in_channels=1, out_channels=1).to(device)
    
    # Moving the loss function to GPU (just to be safe)
    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"Starting UNet Training on {len(clean_imgs)} images for {EPOCHS} epochs...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]", leave=False)
        
        for batch_idx, (clean_batch,) in enumerate(pbar):
            # Transferring the data to GPU
            clean_batch = clean_batch.to(device, non_blocking=True)
            # 5. Optimized Data Augmentation (fully on GPU)
            # Generating a random number between 0.1 and 0.5
            random_std = torch.empty(1, device=device).uniform_(0.1, 0.5).item()
            
            # Generating the noise and applying it
            noise = torch.randn_like(clean_batch) * random_std
            noisy_batch = torch.clamp(clean_batch + noise, 0.0, 1.0)

            # Training steps
            optimizer.zero_grad()
            outputs = model(noisy_batch)
            loss = criterion(outputs, clean_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            # Updating the progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Average loss over the entire epoch
        avg_loss = running_loss / len(train_loader)
        print(f"✅ Epoch [{epoch+1}/{EPOCHS}] Completed | Average Loss: {avg_loss:.6f}")

    # saving model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/unet_augmented.pth")
    print("🎉 UNet Model saved successfully to models/unet_augmented.pth")

    # Freeing up GPU memory
    if device.type == 'cuda':
        torch.cuda.empty_cache()

if __name__ == "__main__":
    train_unet()