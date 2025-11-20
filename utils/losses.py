import torch
import torch.nn.functional as F

def segmentation_loss(pred, target):
    return F.cross_entropy(pred, target)

def gan_loss(pred_fake, pred_real):
    # Least-Squares GAN Loss
    loss_fake = torch.mean((pred_fake - 0)**2)
    loss_real = torch.mean((pred_real - 1)**2)
    return loss_fake + loss_real

def feature_matching_loss(fake_features, real_features):
    loss = 0
    for fake, real in zip(fake_features, real_features):
        loss += torch.mean(torch.abs(fake - real))
    return loss