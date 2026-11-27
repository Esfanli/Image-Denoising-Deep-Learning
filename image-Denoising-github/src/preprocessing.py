from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---- Paths & Config ----
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 512
SEED = 42
NOISE_STDS = [0.2, 0.5]  

torch.manual_seed(SEED)

# ---- Load clean data ----
transform = transforms.ToTensor()

print("Loading clean data...")
train_clean = datasets.FashionMNIST(root=RAW_DIR, train=True, download=False, transform=transform)
test_clean  = datasets.FashionMNIST(root=RAW_DIR, train=False, download=False, transform=transform)

def add_noise_tensor(images, std):
    noise = torch.randn_like(images) * std
    noisy = images + noise
    return torch.clamp(noisy, 0.0, 1.0)

def create_noisy_tensors(dataset):
    # Converting the entire dataset into three tensors: noisy, clean, and labels
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    noisy_list, clean_list, label_list = [], [], []
    
    for imgs, labels in loader:
        clean_list.append(imgs)
        label_list.append(labels)
    
    return (
        torch.cat(clean_list),
        torch.cat(label_list),
    )

# ---- Extract clean tensors once ----
print("Extracting clean train tensors...")
train_clean_t, train_labels = create_noisy_tensors(train_clean)

print("Extracting clean test tensors...")
test_clean_t, test_labels = create_noisy_tensors(test_clean)

# ---- Generate & save for each noise level ----
for std in NOISE_STDS:
    print(f"\nGenerating noisy data with std={std}...")
    
    # Train
    train_noisy = add_noise_tensor(train_clean_t, std).to(torch.float16)
    torch.save(
        {
            "noisy": train_noisy,
            "clean": train_clean_t.to(torch.float16),
            "labels": train_labels,
        },
        PROCESSED_DIR / f"train_noisy_std{std}.pt"
    )
    
    # Test
    test_noisy = add_noise_tensor(test_clean_t, std).to(torch.float16)
    torch.save(
        {
            "noisy": test_noisy,
            "clean": test_clean_t.to(torch.float16),
            "labels": test_labels,
        },
        PROCESSED_DIR / f"test_noisy_std{std}.pt"
    )
    
    print(f"✅ Saved std={std}")

print("\n🎉 All done!")
print(f"Files saved in: {PROCESSED_DIR.resolve()}")