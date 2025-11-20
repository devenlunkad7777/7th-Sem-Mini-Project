import torch
import torch.nn as nn

class NoisyChannel(nn.Module):
    def __init__(self, noise_type='awgn', packet_loss_prob=0.0):
        super().__init__()
        self.noise_type = noise_type
        self.packet_loss_prob = packet_loss_prob

    def forward(self, seg_map):
        # seg_map is a LongTensor of class IDs
        noisy_map = seg_map.float() / (seg_map.max() + 1e-6) # Normalize to [0, 1]

        if self.noise_type == 'awgn':
            # Additive White Gaussian Noise
            noise = torch.randn_like(noisy_map) * 0.1 # 0.1 is noise strength
            noisy_map = noisy_map + noise
        
        # Clip back to [0, 1] and convert back to integer class IDs
        noisy_map = torch.clamp(noisy_map, 0, 1)
        noisy_map = (noisy_map * (seg_map.max() + 1e-6)).long()

        # Simulate packet loss by setting random pixels to a "background" class (e.g., 0)
        if self.packet_loss_prob > 0:
            mask = torch.rand_like(noisy_map.float()) < self.packet_loss_prob
            noisy_map[mask] = 0

        return noisy_map