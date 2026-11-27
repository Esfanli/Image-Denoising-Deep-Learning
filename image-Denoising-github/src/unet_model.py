import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    """(Conv2d => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super().__init__()
        # --- Encoder (Downsampling) ---
        self.down1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)  # 28 -> 14
        self.down2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)  # 14 -> 7
        
        # --- Bottleneck ---
        self.bottleneck = DoubleConv(64, 128)
        
        # --- Decoder (Upsampling) ---
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2) # 7 -> 14
        self.conv_up1 = DoubleConv(128, 64) # 64 + 64 = 128
        
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)  # 14 -> 28
        self.conv_up2 = DoubleConv(64, 32) # 32 + 32 = 64
        
        # --- Final Layer ---
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.down1(x)       # (Batch, 32, 28, 28)
        x2 = self.pool1(x1)
        x3 = self.down2(x2)      # (Batch, 64, 14, 14)
        x4 = self.pool2(x3)
        
        # Bottleneck
        x5 = self.bottleneck(x4) # (Batch, 128, 7, 7)
        
        # Decoder + Skip Connections
        x6 = self.up1(x5)        # (Batch, 64, 14, 14)
        x6 = torch.cat([x3, x6], dim=1) # Skip Connection 1
        x7 = self.conv_up1(x6)   
        
        x8 = self.up2(x7)        # (Batch, 32, 28, 28)
        x8 = torch.cat([x1, x8], dim=1) # Skip Connection 2
        x9 = self.conv_up2(x8)   
        
        return torch.sigmoid(self.final_conv(x9)) # 0<outout<1