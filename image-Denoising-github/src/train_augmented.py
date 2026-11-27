import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.model import Autoencoder

def train_augmented():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    BATCH_SIZE = 128
    EPOCHS = 60
    LR = 0.0005
    
    # loading the clean data
    print("Loading clean data...")
    data_02 = torch.load("data/processed/train_noisy_std0.2.pt", weights_only=False)
    clean_imgs = data_02["clean"].float() 
    
    train_dataset = TensorDataset(clean_imgs)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Building the loss, and optimizer  model 
    model = Autoencoder(latent_dim=128).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # training loop
    print("Starting Augmented Training (Noise std between 0.1 and 0.5)...")
    loss_history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (clean_batch,) in enumerate(train_loader):
            clean_batch = clean_batch.to(device)

        
            random_std = torch.empty(1).uniform_(0.1, 0.5).item()
            
            # We add Gaussian noise to the clean image
            noise = torch.randn_like(clean_batch) * random_std
            noisy_batch = torch.clamp(clean_batch + noise, 0.0, 1.0)

            # Zeroing the gradients
            optimizer.zero_grad()

            # Forward propagation (input: noisy, target: clean)
            outputs = model(noisy_batch)
            
            # Computing the loss
            loss = criterion(outputs, clean_batch)
            
            # Backpropagation and update
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        loss_history.append(avg_loss)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.6f}")

    # saving model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/autoencoder_augmented.pth")
    print("✅ Model saved to models/autoencoder_augmented.pth")

if __name__ == "__main__":
    train_augmented()