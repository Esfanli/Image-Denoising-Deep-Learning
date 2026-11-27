import sys
import os
# Adding the project root path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib.pyplot as plt
from src.model import Autoencoder
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--std", type=float, default=0.2, help="Noise standard deviation")
args = parser.parse_args()

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NOISE_STD = args.std
    
    # loading data
    print("Loading model...")
    model = Autoencoder(latent_dim=128).to(device)
    model.load_state_dict(torch.load(f"models/autoencoder_std{NOISE_STD}.pth", map_location=device))
    model.eval() # Evaluation mode (turning off Dropout and BatchNorm, if any)

    # 2. loading test data
    print("Loading test data...")
    test_data = torch.load(f"data/processed/test_noisy_std{NOISE_STD}.pt", weights_only=False)
    # We only take 1,000 samples for testing to keep it fast
    noisy_test = test_data["noisy"][:10000].float().to(device)
    clean_test = test_data["clean"][:10000].float().to(device)

    # Getting the output from the model
    with torch.no_grad():
        denoised_test = model(noisy_test)

    # Calculating PSNR and SSIM
    print("Calculating metrics...")
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    
    psnr_score = psnr(denoised_test, clean_test)
    ssim_score = ssim(denoised_test, clean_test)
    
    print(f"✅ PSNR: {psnr_score.item():.2f} dB")
    print(f"✅ SSIM: {ssim_score.item():.4f}")

    # Plotting the images
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle(f"Reconstruction Results (std={NOISE_STD})", fontsize=16)
    
    for i in range(5):
        # noisy
        axes[0, i].imshow(noisy_test[i].cpu().squeeze(), cmap="gray")
        axes[0, i].set_title("Noisy Input")
        axes[0, i].axis("off")
        
        # model output
        axes[1, i].imshow(denoised_test[i].cpu().squeeze(), cmap="gray")
        axes[1, i].set_title("Denoised Output")
        axes[1, i].axis("off")
        
        # clean
        axes[2, i].imshow(clean_test[i].cpu().squeeze(), cmap="gray")
        axes[2, i].set_title("Clean Target")
        axes[2, i].axis("off")
        
    plt.tight_layout()
    plt.savefig("outputs/evaluation_plot.png")
    print("📊 Plot saved to outputs/evaluation_plot.png")
    plt.show()

if __name__ == "__main__":
    evaluate_model()