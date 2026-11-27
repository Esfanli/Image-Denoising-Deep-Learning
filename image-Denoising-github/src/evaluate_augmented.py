import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib.pyplot as plt
from src.model import Autoencoder
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

def evaluate_augmented():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # loading the data augmented model
    print("Loading Augmented Model...")
    model = Autoencoder(latent_dim=128).to(device)
    model.load_state_dict(torch.load("models/autoencoder_augmented.pth", map_location=device))
    model.eval()

    # pnsr and ssim
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    fig.suptitle("Augmented Model Evaluation on Different Noise Levels", fontsize=16)

    # testing on 5 images
    num_samples = 5
    test_data_02 = torch.load("data/processed/test_noisy_std0.2.pt", weights_only=False)
    test_data_05 = torch.load("data/processed/test_noisy_std0.5.pt", weights_only=False)

    clean = test_data_02["clean"][:num_samples].float().to(device)
    noisy_02 = test_data_02["noisy"][:num_samples].float().to(device)
    noisy_05 = test_data_05["noisy"][:num_samples].float().to(device)

    with torch.no_grad():
        out_02 = model(noisy_02)
        out_05 = model(noisy_05)

    # Calculating the metrics
    score_psnr_02 = psnr(out_02, clean).item()
    score_ssim_02 = ssim(out_02, clean).item()
    score_psnr_05 = psnr(out_05, clean).item()
    score_ssim_05 = ssim(out_05, clean).item()

    print(f"\n--- Results on std=0.2 ---")
    print(f"✅ PSNR: {score_psnr_02:.2f} dB | SSIM: {score_ssim_02:.4f}")
    print(f"\n--- Results on std=0.5 ---")
    print(f"✅ PSNR: {score_psnr_05:.2f} dB | SSIM: {score_ssim_05:.4f}\n")

    #Plotting the figure (first row: inputs, second row: outputs at 0.2, third row: outputs at 0.5)
    for i in range(num_samples):
        axes[0, i].imshow(noisy_02[i].cpu().squeeze(), cmap="gray")
        axes[0, i].set_title("Input (std=0.2)")
        axes[0, i].axis("off")
        
        axes[1, i].imshow(out_02[i].cpu().squeeze(), cmap="gray")
        axes[1, i].set_title("Output (std=0.2)")
        axes[1, i].axis("off")
        
        axes[2, i].imshow(out_05[i].cpu().squeeze(), cmap="gray")
        axes[2, i].set_title("Output (std=0.5)")
        axes[2, i].axis("off")

    # Last column: clean image for reference
    axes[0, -1].imshow(clean[0].cpu().squeeze(), cmap="gray")
    axes[0, -1].set_title("Clean Target")
    axes[0, -1].axis("off")
    axes[1, -1].imshow(clean[1].cpu().squeeze(), cmap="gray")
    axes[1, -1].set_title("Clean Target")
    axes[1, -1].axis("off")
    axes[2, -1].imshow(clean[2].cpu().squeeze(), cmap="gray")
    axes[2, -1].set_title("Clean Target")
    axes[2, -1].axis("off")

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/augmented_evaluation_plot.png")
    print("📊 Plot saved to outputs/augmented_evaluation_plot.png")
    plt.show()

if __name__ == "__main__":
    evaluate_augmented()