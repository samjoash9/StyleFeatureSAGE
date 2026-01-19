"""
Identity Loss using ArcFace
Place this in: criteria/id_loss.py
"""
import torch
from torch import nn
import torch.nn.functional as F

try:
    from models.encoders.model_irse import Backbone
except:
    # Fallback import
    from .model_irse import Backbone


class IDLoss(nn.Module):
    """
    Identity loss using pretrained ArcFace (IR-SE50)
    Ensures generated faces maintain the same identity as input
    """
    def __init__(self, irse_path=None):
        super(IDLoss, self).__init__()
        print('[INFO] Loading ArcFace model for ID loss...')
        
        # Default path - adjust if needed
        if irse_path is None:
            irse_path = 'pretrained_models/model_ir_se50.pth'
        
        self.facenet = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode='ir_se')
        
        try:
            self.facenet.load_state_dict(torch.load(irse_path, map_location='cpu'))
            print(f'[INFO] Loaded ArcFace from {irse_path}')
        except Exception as e:
            print(f'[WARNING] Could not load ArcFace model: {e}')
            print('[WARNING] ID loss will not work properly!')
        
        self.face_pool = torch.nn.AdaptiveAvgPool2d((112, 112))
        self.facenet.eval()
        
        # Freeze the network
        for param in self.facenet.parameters():
            param.requires_grad = False

    def extract_feats(self, x):
        """
        Extract identity features from face image
        x: [B, 3, H, W] in range [-1, 1] or [0, 1]
        """
        # Ensure input is in range [-1, 1]
        if x.min() >= 0:
            x = x * 2 - 1
        
        # Resize to 112x112 for ArcFace
        x = self.face_pool(x)
        x_feats = self.facenet(x)
        return x_feats

    def forward(self, y_hat, y, x=None):
        """
        Calculate identity loss
        y_hat: generated image [B, 3, H, W]
        y: target image [B, 3, H, W]
        x: optional source image for additional loss
        
        Returns: (loss, similarity) tuple
        """
        n_samples = y.shape[0]
        
        # Extract features
        y_feats = self.extract_feats(y)  # Target identity
        y_hat_feats = self.extract_feats(y_hat)  # Generated identity
        
        # Cosine similarity loss (1 - similarity)
        # Higher similarity = lower loss
        loss = 0
        sim_improvement = 0
        count = 0
        
        # Loss between generated and target
        y_loss = 1 - F.cosine_similarity(y_hat_feats, y_feats, dim=1)
        loss += y_loss.mean()
        count += 1
        
        # Optional: additional loss with source image
        if x is not None:
            x_feats = self.extract_feats(x)
            x_loss = 1 - F.cosine_similarity(y_hat_feats, x_feats, dim=1)
            loss += x_loss.mean()
            count += 1
            
            # Track improvement (for logging)
            sim_improvement = F.cosine_similarity(y_hat_feats, x_feats, dim=1).mean()
        
        return loss / count, sim_improvement


class AdvancedIDLoss(IDLoss):
    """
    Advanced ID loss with additional perceptual constraints
    """
    def __init__(self, irse_path=None):
        super().__init__(irse_path)
        
    def forward(self, y_hat, y, x=None, margin=0.1):
        """
        margin: acceptable identity deviation (0.0 = strict, 0.2 = relaxed)
        """
        base_loss, sim = super().forward(y_hat, y, x)
        
        # Only penalize if similarity drops below threshold
        # This allows some variation while maintaining identity
        threshold_loss = F.relu(base_loss - margin)
        
        return threshold_loss, sim