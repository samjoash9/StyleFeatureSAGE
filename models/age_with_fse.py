"""
AGE Model with FSE Inverter and Feature Editing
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
        
        # Use decoder from FSE
        self.decoder = self.encoder.decoder
        self.face_pool = torch.nn.AdaptiveAvgPool2d((256, 256))
        
        # Freeze or unfreeze components based on training mode
        self._setup_training_mode()
        
        self.load_weights()

    def _setup_training_mode(self):
        """Setup which components are trainable"""
        if hasattr(self.opts, 'train_feature_editor') and self.opts.train_feature_editor:
            self._unfreeze_feature_editor()
        else:
            self._freeze_fse_encoder()
            
        # Always train Ax module
        for param in self.ax.parameters():
            param.requires_grad = True

    def _freeze_fse_encoder(self):
        """Freeze entire FSE encoder"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()

    def _unfreeze_feature_editor(self):
        """Unfreeze only the feature editor part of FSE"""
        if hasattr(self.encoder, 'encoder'):  # FSEFull case
            for param in self.encoder.encoder.parameters():
                param.requires_grad = True
            for name, param in self.encoder.named_parameters():
                if 'encoder' not in name:
                    param.requires_grad = False
        else:  # FSEInverter case
            for name, param in self.encoder.named_parameters():
                if 'fuser' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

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
            self.ax.load_state_dict(get_keys(ckpt, 'ax'), strict=True)
            self.__load_latent_avg(ckpt)
        else:
            print('Using FSEInverter with checkpoint: {}'.format(self.opts.fse_checkpoint_path))
            self.latent_avg = self.encoder.latent_avg

    # ---------- New dynamic forward with residual Ax ---------- #
    def apply_ax_with_residual(self, ocodes, av_codes, ax_layers=None):
        """
        Apply Ax edits with residual addition, dynamically mapping Ax outputs to latent layers.
        ocodes: original latent codes from FSE
        av_codes: average codes (for subtraction)
        ax_layers: list of latent layers to modify (default all)
        """
        odw = ocodes[:, :6] - av_codes[:, :6]  # Ax edits only first 6 layers
        dw, A, x_factors = self.ax(odw)

        codes = ocodes.clone()
        num_ax_layers = dw.shape[1]

        # If no specific mapping, just map Ax outputs to first num_ax_layers
        if ax_layers is None:
            ax_layers = list(range(num_ax_layers))
        else:
            # Clip layers so we don't go out of bounds
            ax_layers = [min(l, codes.shape[1]-1) for l in ax_layers]

        # Apply Ax residuals
        for idx, layer in enumerate(ax_layers):
            if idx < num_ax_layers:
                codes[:, layer, :] += dw[:, idx, :]

        return codes, A, x_factors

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
            with torch.set_grad_enabled(self.encoder.training):
                if hasattr(self.encoder, 'encoder'):  # FSEFull
                    _, ocodes, fused_feat, _ = self.encoder(x, return_latents=True)
                else:  # FSEInverter
                    _, ocodes, fused_feat, _ = self.encoder(x, return_latents=True)

        # =========================
        # 2) Ax — RESIDUAL ONLY
        # =========================
        # Detach so Ax cannot collapse into the inverter
        odw = (ocodes[:, :6] - av_codes[:, :6]).detach()

        dw, A, x_factors = self.ax(odw)

        codes = ocodes.clone()

        ax_alpha = (
            alpha if alpha is not None
            else getattr(self.opts, 'ax_alpha', 0.5)
        )

        # Residual edit (SAGE-style)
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
        if getattr(self.opts, 'apply_feature_editing', False):
            current_feature_scale = (
                feature_scale if feature_scale is not None
                else getattr(self.opts, 'feature_scale', 1.0)
            )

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
        with torch.no_grad():
            if hasattr(self.encoder, 'encoder'):
                _, ocodes, _, _ = self.encoder(x, return_latents=True)
            else:
                _, ocodes, _, _ = self.encoder(x, return_latents=True)
        
        codes, dw, x_factors = self.apply_ax_with_residual(ocodes, av_codes)
        return {
            'codes': codes,
            'dw': dw,
            'x': x_factors,
            'ocodes': ocodes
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
