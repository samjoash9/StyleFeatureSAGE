"""
AGE Model with FSE Inverter and Feature Editing - IMPROVED VERSION
Adds amplification networks to make Ax edits more visible
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from models.stylegan2.model import Generator
from models.sfe import FSEInverter, FSEFull


class EqualLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(EqualLinear, self).__init__()
        self.out_dim = out_dim
        self.flat = nn.Flatten()
        self.fc1 = nn.Linear(in_dim*3, in_dim*2)
        self.fc2 = nn.Linear(in_dim*2, in_dim*2)
        self.fc3 = nn.Linear(in_dim*2, in_dim)
        self.fc4 = nn.Linear(in_dim, out_dim)
        self.fc5 = nn.Linear(out_dim, out_dim)
        self.nonlinearity = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input):
        out = self.flat(input)
        out = self.fc1(out)
        out = self.nonlinearity(out)
        out = self.fc2(out)
        out = self.nonlinearity(out)
        out = self.fc3(out)
        out = self.nonlinearity(out)
        out = self.fc4(out)
        out = self.nonlinearity(out)
        out = self.fc5(out)
        return out


class EditAmplifier(nn.Module):
    """Amplifies attribute edits in latent space"""
    def __init__(self, latent_dim=512):
        super().__init__()
        self.amplify = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh()  # Bounded amplification [-1, 1]
        )
        # Learnable per-layer scaling
        self.layer_scales = nn.Parameter(torch.ones(6) * 2.0)
        
    def forward(self, delta_w, base_scale=1.0):
        """
        delta_w: [batch, 6, 512] - edits from Ax
        base_scale: global scaling factor
        Returns: amplified deltas
        """
        batch_size, num_layers, dim = delta_w.shape
        
        # Apply neural amplification per layer
        amplified = []
        for i in range(num_layers):
            layer_delta = delta_w[:, i, :]  # [batch, 512]
            amp = self.amplify(layer_delta)  # Neural transform
            # Combine original + amplified with learnable scaling
            combined = layer_delta + self.layer_scales[i] * amp
            amplified.append(combined)
        
        amplified = torch.stack(amplified, dim=1)  # [batch, 6, 512]
        return base_scale * amplified


class AdaptiveScaler(nn.Module):
    """Learns optimal scaling for Ax based on input latent and attributes"""
    def __init__(self, latent_dim=512, num_attributes=100):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + num_attributes * 2, 256),  # x0 + x1 combined
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self.base_scale = nn.Parameter(torch.tensor(3.0))
        
    def forward(self, w_latent, x_factors):
        """
        w_latent: [batch, 512] - mean of first few layers
        x_factors: list of [x0, x1] where each is [batch, 1, num_attr] or [batch, num_attr]
        Returns: [batch, 1] scaling factor
        """
        # x_factors is a list: [x0, x1]
        # Each element might be [batch, 1, num_attr] or [batch, num_attr]
        if isinstance(x_factors, list):
            # Squeeze to remove extra dimensions
            x0 = x_factors[0].squeeze(1) if x_factors[0].dim() == 3 else x_factors[0]
            x1 = x_factors[1].squeeze(1) if x_factors[1].dim() == 3 else x_factors[1]
            x_combined = torch.cat([x0, x1], dim=1)  # [batch, num_attr*2]
        else:
            x_combined = x_factors.squeeze(1) if x_factors.dim() == 3 else x_factors
            
        combined = torch.cat([w_latent, x_combined], dim=1)
        scale = self.fc(combined) * self.base_scale
        return scale


class ProgressiveAxEditor(nn.Module):
    """Progressive editing at different style layers"""
    def __init__(self, A_length=100, n_styles=18):
        super().__init__()
        # Coarse layers (0-7): global structure
        self.coarse_transform = nn.Sequential(
            nn.Linear(A_length * 2, 256),  # x0 + x1 combined
            nn.LeakyReLU(0.2),
            nn.Linear(256, 8 * 512)
        )
        # Fine layers (8-17): details
        self.fine_transform = nn.Sequential(
            nn.Linear(A_length * 2, 256),  # x0 + x1 combined
            nn.LeakyReLU(0.2),
            nn.Linear(256, 10 * 512)
        )
        self.coarse_scale = nn.Parameter(torch.ones(1) * 1.5)
        self.fine_scale = nn.Parameter(torch.ones(1) * 1.0)
        
    def forward(self, x_factors, n_styles=18):
        """
        x_factors: list of [x0, x1] where each is [batch, 1, A_length] or [batch, A_length]
        Returns: [batch, n_styles, 512] progressive edits
        """
        # Combine x_factors
        if isinstance(x_factors, list):
            # Squeeze to remove extra dimensions
            x0 = x_factors[0].squeeze(1) if x_factors[0].dim() == 3 else x_factors[0]
            x1 = x_factors[1].squeeze(1) if x_factors[1].dim() == 3 else x_factors[1]
            attribute_vector = torch.cat([x0, x1], dim=1)  # [batch, A_length*2]
        else:
            attribute_vector = x_factors.squeeze(1) if x_factors.dim() == 3 else x_factors
            
        batch_size = attribute_vector.shape[0]
        
        coarse = self.coarse_transform(attribute_vector).reshape(batch_size, 8, 512)
        fine = self.fine_transform(attribute_vector).reshape(batch_size, 10, 512)
        
        # Pad to full n_styles
        if n_styles > 18:
            padding = torch.zeros(batch_size, n_styles - 18, 512, device=attribute_vector.device)
            progressive = torch.cat([
                self.coarse_scale * coarse, 
                self.fine_scale * fine,
                padding
            ], dim=1)
        else:
            progressive = torch.cat([
                self.coarse_scale * coarse[:, :min(8, n_styles)], 
                self.fine_scale * fine[:, :min(10, n_styles-8)] if n_styles > 8 else torch.tensor([])
            ], dim=1)
        
        return progressive[:, :n_styles]


class Ax(nn.Module):
    def __init__(self, dim):
        super(Ax, self).__init__()
        self.A = nn.Parameter(torch.randn(6, 512, dim), requires_grad=True)
        self.encoder0 = EqualLinear(512, dim)
        self.encoder1 = EqualLinear(512, dim)
    
    def forward(self, dw):
        x0 = self.encoder0(dw[:, :3])
        x0 = x0.unsqueeze(-1).unsqueeze(1)
        x1 = self.encoder1(dw[:, 3:6])
        x1 = x1.unsqueeze(-1).unsqueeze(1)
        x = [x0.squeeze(-1), x1.squeeze(-1)]
        
        output_dw0 = torch.matmul(self.A[:3], x0).squeeze(-1)
        output_dw1 = torch.matmul(self.A[3:6], x1).squeeze(-1)
        output_dw = torch.cat((output_dw0, output_dw1), dim=1)
        return output_dw, self.A, x


def get_keys(d, name):
    if 'state_dict' in d:
        d = d['state_dict']
    d_filt = {k[len(name) + 1:]: v for k, v in d.items() if k[:len(name)] == name}
    return d_filt


class AGEWithFSE(nn.Module):
    def __init__(self, opts):
        super(AGEWithFSE, self).__init__()
        self.set_opts(opts)
        self.opts.n_styles = int(math.log(self.opts.output_size, 2)) * 2 - 2
        
        # Initialize FSE Inverter
        if hasattr(opts, 'use_fse_full') and opts.use_fse_full:
            self.encoder = FSEFull(
                device=opts.device,
                checkpoint_path=opts.fse_checkpoint_path,
                inverter_pth=opts.fse_inverter_path if hasattr(opts, 'fse_inverter_path') else None
            )
        else:
            self.encoder = FSEInverter(
                device=opts.device,
                checkpoint_path=opts.fse_checkpoint_path
            )
        
        # Attribute factorization module
        self.ax = Ax(self.opts.A_length)
        
        # NEW: Amplification modules
        self.use_amplifier = getattr(opts, 'use_edit_amplifier', True)
        self.use_adaptive_scaler = getattr(opts, 'use_adaptive_scaler', True)
        self.use_progressive_editor = getattr(opts, 'use_progressive_editor', False)
        
        if self.use_amplifier:
            self.edit_amplifier = EditAmplifier(latent_dim=512)
        
        if self.use_adaptive_scaler:
            self.adaptive_scaler = AdaptiveScaler(
                latent_dim=512, 
                num_attributes=self.opts.A_length  # Will receive x0 + x1
            )
        
        if self.use_progressive_editor:
            self.progressive_editor = ProgressiveAxEditor(
                A_length=self.opts.A_length,
                n_styles=self.opts.n_styles
            )
        
        # Use decoder from FSE
        self.decoder = self.encoder.decoder
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
        
        # Freeze or unfreeze components based on training mode
        self._setup_training_mode()
        
        self.load_weights()

    def _setup_training_mode(self):
        """Setup which components are trainable"""
        # ALWAYS freeze FSE encoder unless explicitly training it
        if not getattr(self.opts, 'train_fse_encoder', False):
            self._freeze_fse_encoder()
        
        # Always train Ax module
        for param in self.ax.parameters():
            param.requires_grad = True
        
        # Train amplification modules
        if self.use_amplifier:
            for param in self.edit_amplifier.parameters():
                param.requires_grad = True
        
        if self.use_adaptive_scaler:
            for param in self.adaptive_scaler.parameters():
                param.requires_grad = True
        
        if self.use_progressive_editor:
            for param in self.progressive_editor.parameters():
                param.requires_grad = True

    def _freeze_fse_encoder(self):
        """Freeze entire FSE encoder"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

    def load_weights(self):
        if self.opts.checkpoint_path is not None:
            print('Loading AGE from checkpoint: {}'.format(self.opts.checkpoint_path))
            ckpt = torch.load(self.opts.checkpoint_path, map_location=torch.device('cpu'))
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in ckpt['state_dict'].items():
                name = k.replace('module.', '') 
                new_state_dict[name] = v
            ckpt['state_dict'] = new_state_dict
            
            # Load Ax
            self.ax.load_state_dict(get_keys(ckpt, 'ax'), strict=True)
            
            # Try to load amplification modules
            if self.use_amplifier and 'edit_amplifier' in str(ckpt['state_dict'].keys()):
                self.edit_amplifier.load_state_dict(get_keys(ckpt, 'edit_amplifier'), strict=True)
            
            if self.use_adaptive_scaler and 'adaptive_scaler' in str(ckpt['state_dict'].keys()):
                self.adaptive_scaler.load_state_dict(get_keys(ckpt, 'adaptive_scaler'), strict=True)
            
            if self.use_progressive_editor and 'progressive_editor' in str(ckpt['state_dict'].keys()):
                self.progressive_editor.load_state_dict(get_keys(ckpt, 'progressive_editor'), strict=True)
            
            self.__load_latent_avg(ckpt)
        else:
            print('Using FSE with checkpoint: {}'.format(self.opts.fse_checkpoint_path))
            self.latent_avg = self.encoder.latent_avg

    def forward(
        self, x, av_codes, resize=True, latent_mask=None, input_code=False,
        randomize_noise=True, inject_latent=None, return_latents=False,
        alpha=None, feature_scale=None
    ):
        # =========================
        # 1) Encode (FSE Inverter)
        # =========================
        if input_code:
            ocodes = x
            fused_feat = None
        else:
            # Always use no_grad for FSE unless explicitly training it
            with torch.set_grad_enabled(getattr(self.opts, 'train_fse_encoder', False)):
                if hasattr(self.encoder, 'encoder'):  # FSEFull
                    _, ocodes, fused_feat, _ = self.encoder(x, return_latents=True)
                else:  # FSEInverter
                    _, ocodes, fused_feat, _ = self.encoder(x, return_latents=True)

        # =========================
        # 2) Ax — IMPROVED WITH AMPLIFICATION
        # =========================
        # Don't detach! Let gradients flow
        odw = ocodes[:, :6] - av_codes[:, :6]
        
        dw, A, x_factors = self.ax(odw)  # [batch, 6, 512]

        # Get base scaling factor
        ax_alpha = alpha if alpha is not None else getattr(self.opts, 'ax_alpha', 1.0)
        
        # Option 1: Amplify edits
        if self.use_amplifier:
            amplifier_scale = getattr(self.opts, 'amplifier_scale', 1.0)
            dw = self.edit_amplifier(dw, base_scale=amplifier_scale)
        
        # Option 2: Adaptive per-sample scaling
        if self.use_adaptive_scaler:
            # x_factors is a list [x0, x1], each [batch, A_length]
            w_mean = ocodes[:, :6].mean(dim=1)  # [batch, 512]
            adaptive_scale = self.adaptive_scaler(w_mean, x_factors)  # [batch, 1]
            dw = dw * adaptive_scale.unsqueeze(-1)  # Broadcast to [batch, 6, 512]
        
        codes = ocodes.clone()
        
        # Option 3: Progressive editing across all layers
        if self.use_progressive_editor:
            progressive_edits = self.progressive_editor(x_factors, n_styles=codes.shape[1])
            codes = codes + ax_alpha * progressive_edits
        else:
            # Standard: only edit first 6 layers
            codes[:, :6] = ocodes[:, :6] + ax_alpha * dw

        # =========================
        # 3) Latent masking (optional)
        # =========================
        if latent_mask is not None:
            for i in latent_mask:
                if inject_latent is not None:
                    if alpha is not None:
                        codes[:, i] = alpha * inject_latent[:, i] + (1 - alpha) * codes[:, i]
                    else:
                        codes[:, i] = inject_latent[:, i]
                else:
                    codes[:, i] = 0

        # =========================
        # 4) Decode (with optional feature editing)
        # =========================
        current_feature_scale = (
            feature_scale if feature_scale is not None
            else getattr(self.opts, 'feature_scale', 0.3)  # REDUCED default
        )
        
        # Reduce feature editing strength when using amplification
        if self.use_amplifier or self.use_progressive_editor:
            current_feature_scale *= 0.5  # Halve feature editing when amplifying Ax

        if getattr(self.opts, 'apply_feature_editing', False) and fused_feat is not None:
            feats = [None] * 9 + [fused_feat] + [None] * (17 - 9)

            images, result_latent = self.decoder(
                [codes],
                input_is_latent=True,
                return_features=True,
                new_features=feats,
                feature_scale=current_feature_scale,
                randomize_noise=randomize_noise,
                return_latents=return_latents
            )
        else:
            images, result_latent = self.decoder(
                [codes],
                input_is_latent=True,
                randomize_noise=randomize_noise,
                return_latents=return_latents
            )

        # =========================
        # 5) Resize
        # =========================
        if resize:
            images = self.face_pool(images)

        # =========================
        # 6) Return
        # =========================
        if return_latents:
            return {
                'y_hat': images,
                'latent': result_latent,
                'dw': dw,
                'A': A,
                'x': x_factors,
                'ocodes': ocodes
            }
        else:
            return {
                'y_hat': images,
                'dw': dw,
                'A': A,
                'x': x_factors,
                'ocodes': ocodes
            }

    def get_code(self, x, av_codes, resize=True, latent_mask=None, return_latents=False):
        """
        Get codes from input image (for backward compatibility with SAGE inference)
        Returns codes with Ax applied
        """
        with torch.no_grad():
            outputs = self.forward(
                x, av_codes, 
                resize=resize, 
                latent_mask=latent_mask,
                return_latents=True,
                alpha=0.0  # Don't apply Ax by default
            )
        
        return {
            'codes': outputs['latent'],
            'dw': outputs['dw'],
            'x': outputs['x'],
            'ocodes': outputs['ocodes']
        }

    def set_opts(self, opts):
        self.opts = opts

    def __load_latent_avg(self, ckpt, repeat=None):
        if 'latent_avg' in ckpt:
            self.latent_avg = ckpt['latent_avg'].to(self.opts.device)
            if repeat is not None:
                self.latent_avg = self.latent_avg.repeat(repeat, 1)
        else:
            self.latent_avg = self.encoder.latent_avg