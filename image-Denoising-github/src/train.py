import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.model import Autoencoder
import os

import argparse

# 
parser = argparse.ArgumentParser()
parser.add_argument("--std", type=float, default=0.2, help="Noise standard deviation")
args = parser.parse_args()

def train_model():
    # settings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    BATCH_SIZE = 128
    EPOCHS = 35
    LR = 0.001
    NOISE_STD = args.std # noisy = .02
    
    # loading data
    print("Loading data...")
    
    train_data = torch.load(f"data/processed/train_noisy_std{NOISE_STD}.pt", weights_only=False)
    
    # Setting the command-line arguments
    # input: noisy , target: clean
    train_dataset = TensorDataset(
    train_data["noisy"].float(),  
    train_data["clean"].float()  
    )
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Building the model, loss, and optimizer
    model = Autoencoder(latent_dim=128).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # training loop
    print("Starting training...")
    loss_history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (noisy_imgs, clean_imgs) in enumerate(train_loader):
         
            noisy_imgs = noisy_imgs.to(device)
            clean_imgs = clean_imgs.to(device)

            optimizer.zero_grad()

            # forward
            outputs = model(noisy_imgs)
            
            # computing the loss
            loss = criterion(outputs, clean_imgs)
            
            # Backpropagation and update
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        #Average loss for this epoch
        avg_loss = running_loss / len(train_loader)
        loss_history.append(avg_loss)
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.6f}")

    # saving the model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), f"models/autoencoder_std{NOISE_STD}.pth")
    print(f"✅ Model saved to models/autoencoder_std{NOISE_STD}.pth")

    return loss_history

if __name__ == "__main__":
    train_model()