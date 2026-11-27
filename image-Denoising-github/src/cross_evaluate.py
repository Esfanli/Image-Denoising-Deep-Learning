import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib.pyplot as plt
from src.model import Autoencoder
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure

def cross_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    MODEL_STD = 0.5  # train noisy 
    DATA_STD = 0.2   # test noisy
    
    print(f"Evaluating Model (std={MODEL_STD}) on Data (std={DATA_STD})...")
    
    #loading model
    model = Autoencoder(latent_dim=128).to(device)
    model.load_state_dict(torch.load(f"models/autoencoder_std{MODEL_STD}.pth", map_location=device))
    model.eval()

    #loading test data
    test_data = torch.load(f"data/processed/test_noisy_std{DATA_STD}.pt", weights_only=False)
    noisy_test = test_data["noisy"][:1000].float().to(device)
    clean_test = test_data["clean"][:1000].float().to(device)

    #output model
    with torch.no_grad():
        denoised_test = model(noisy_test)

    # psnr and
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    
    psnr_score = psnr(denoised_test, clean_test)
    ssim_score = ssim(denoised_test, clean_test)
    
    print(f"✅ PSNR: {psnr_score.item():.2f} dB")
    print(f"✅ SSIM: {ssim_score.item():.4f}")

    #image
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    fig.suptitle(f"Model Trained on std={MODEL_STD} | Tested on std={DATA_STD}", fontsize=16)
    
    for i in range(5):
        axes[0, i].imshow(noisy_test[i].cpu().squeeze(), cmap="gray")
        axes[0, i].set_title("Noisy Input (0.2)")
        axes[0, i].axis("off")
        
        axes[1, i].imshow(denoised_test[i].cpu().squeeze(), cmap="gray")
        axes[1, i].set_title("Denoised Output")
        axes[1, i].axis("off")
        
        axes[2, i].imshow(clean_test[i].cpu().squeeze(), cmap="gray")
        axes[2, i].set_title("Clean Target")
        axes[2, i].axis("off")
        
    plt.tight_layout()
    # new name
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/cross_evaluation_plot.png")
    print("📊 Plot saved to outputs/cross_evaluation_plot.png")
    plt.show()

if __name__ == "__main__":
    cross_evaluate()