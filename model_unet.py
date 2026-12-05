import torch
import torch.nn as nn


class UNetBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet1DModel(nn.Module):
    def __init__(self, in_channels=18, top_k_samples=256):
        super().__init__()
        self.top_k_samples = top_k_samples
        self.pool = nn.MaxPool1d(2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')

        self.enc1 = UNetBlock(in_channels, 32)
        self.enc2 = UNetBlock(32, 64)
        self.enc3 = UNetBlock(64, 128)
        self.enc4 = UNetBlock(128, 256)

        self.bottleneck = UNetBlock(256, 512)

        self.dec4 = UNetBlock(512 + 256, 256)
        self.dec3 = UNetBlock(256 + 128, 128)
        self.dec2 = UNetBlock(128 + 64, 64)
        self.dec1 = UNetBlock(64 + 32, 32)

        self.final = nn.Conv1d(32, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward_map(self, x):
        """Return per-sample seizure probabilities of shape (B, T)."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))

        return self.sigmoid(self.final(d1)).squeeze(1)

    def forward(self, x, return_map=False):
        sample_probs = self.forward_map(x)
        if return_map:
            return sample_probs
        # Pool top-k samples (default 256 = 1.0s @ 256Hz), matching >= 1s overlap rule
        k = min(self.top_k_samples, sample_probs.size(1))
        win_prob = torch.topk(sample_probs, k=k, dim=1).values.mean(dim=1)
        return win_prob
