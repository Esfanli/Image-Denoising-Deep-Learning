import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib.pyplot as plt
from src.unet_model import UNet
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

def evaluate_unet():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # loading the UNet model
    print("Loading UNet Model...")
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load("models/unet_augmented.pth", map_location=device))
    model.eval()

    # Metrics (transferring to GPU for faster speed)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    # Creating a figure with 6 rows and 5 columns
    num_samples = 5
    fig, axes = plt.subplots(6, num_samples, figsize=(15, 16))
    
    # Main title with appropriate spacing
    fig.suptitle("UNet Model Evaluation on Noise Levels (std=0.2 vs std=0.5)", fontsize=18, y=0.98)

    # loading  the data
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

    print(f"\n--- UNet Results on std=0.2 ---")
    print(f"✅ PSNR: {score_psnr_02:.2f} dB | SSIM: {score_ssim_02:.4f}")
    print(f"\n--- UNet Results on std=0.5 ---")
    print(f"✅ PSNR: {score_psnr_05:.2f} dB | SSIM: {score_ssim_05:.4f}\n")

    # Transferring to CPU for plotting
    clean_np = clean.cpu().numpy()
    noisy_02_np = noisy_02.cpu().numpy()
    out_02_np = out_02.cpu().numpy()
    noisy_05_np = noisy_05.cpu().numpy()
    out_05_np = out_05.cpu().numpy()

    for i in range(num_samples):
        # First block: noise 0.2
        axes[0, i].imshow(noisy_02_np[i].squeeze(), cmap="gray")
        axes[0, i].set_title("Input (std=0.2)")
        axes[0, i].axis("off")

        axes[1, i].imshow(out_02_np[i].squeeze(), cmap="gray")
        axes[1, i].set_title("Output (std=0.2)")
        axes[1, i].axis("off")

        axes[2, i].imshow(clean_np[i].squeeze(), cmap="gray")
        axes[2, i].set_title("Target (Clean)")
        axes[2, i].axis("off")

        # Second block: noise 0.5
        axes[3, i].imshow(noisy_05_np[i].squeeze(), cmap="gray")
        axes[3, i].set_title("Input (std=0.5)")
        axes[3, i].axis("off")

        axes[4, i].imshow(out_05_np[i].squeeze(), cmap="gray")
        axes[4, i].set_title("Output (std=0.5)")
        axes[4, i].axis("off")

        axes[5, i].imshow(clean_np[i].squeeze(), cmap="gray")
        axes[5, i].set_title("Target (Clean)")
        axes[5, i].axis("off")

    # Adjusting the spacing to prevent text overlap
    plt.tight_layout()
    
    # Adding top spacing for the main title and spacing between rows
    plt.subplots_adjust(top=0.92, hspace=0.3) 
    
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/unet_evaluation_plot.png", bbox_inches='tight')
    print("📊 Plot saved to outputs/unet_evaluation_plot.png")
    plt.show()

if __name__ == "__main__":
    evaluate_unet()