# ================================================================
# INR (Implicit Neural Representation) - 2D Image Reconstruction
# - 2D image fitting (coords -> RGB) with SIREN / Fourier MLP
# - Uses E. Philips Circle Pattern as default image
# - PSNR metrics and visualization
# ================================================================

# -------- installs (safe to re-run) --------
# pip install requests matplotlib pillow torch numpy scipy

# -------- imports --------
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import requests
import matplotlib.pyplot as plt
from scipy import ndimage

# -------- user paths (EDIT THESE) ----------
# Update the URL for a reliable test image 
CIRCLE_PATTERN_URL = "https://images-wixmp-ed30a86b8c4ca887773594c2.wixmp.com/f/35a64e4d-c2aa-4d6a-a78b-0550fe1f4355/dgicmz5-22316ae3-2cdf-4c44-80fc-c94c3c9cf2ce.png?token=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1cm46YXBwOjdlMGQxODg5ODIyNjQzNzNhNWYwZDQxNWVhMGQyNmUwIiwiaXNzIjoidXJuOmFwcDo3ZTBkMTg4OTgyMjY0MzczYTVmMGQ0MTVlYTBkMjZlMCIsIm9iaiI6W1t7InBhdGgiOiIvZi8zNWE2NGU0ZC1jMmFhLTRkNmEtYTc4Yi0wNTUwZmUxZjQzNTUvZGdpY216NS0yMjMxNmFlMy0yY2RmLTRjNDQtODBmYy1jOTRjM2M5Y2YyY2UucG5nIn1dXSwiYXVkIjpbInVybjpzZXJ2aWNlOmZpbGUuZG93bmxvYWQiXX0.NrPj8d_lfL3bfQ5Q8tXNsjcf362EgLPhBX1tHSEWf3o"
IMAGE_PATH = "phil2.jpg"  # Update the file name to match the downloaded file

# -------- utilities --------   
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def ensure_tensor_device(tensor, device):
    """Helper function to ensure tensor is on the correct device"""
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device)
    return tensor

def compute_psnr(pred, target, max_val=1.0):
    """Compute Peak Signal-to-Noise Ratio for image reconstruction"""
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))
    return psnr.item()

def _create_gaussian_kernel(window_size, sigma, channels, device, dtype):
    """Create a 2D Gaussian kernel expanded for depthwise convolution."""
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss = gauss / gauss.sum()
    kernel_2d = gauss[:, None] * gauss[None, :]
    kernel_2d = kernel_2d / kernel_2d.sum()
    kernel = kernel_2d.view(1, 1, window_size, window_size)
    return kernel.repeat(channels, 1, 1, 1)

def compute_ssim_torch(img1, img2, data_range=1.0, window_size=11, window_sigma=1.5):
    """
    Compute Structural Similarity (SSIM) between two batched images using torch.

    Args:
        img1, img2: tensors shaped [B, C, H, W] with values in [0, data_range]
        data_range: dynamic range of the input (default assumes 0..1)
        window_size: size of the Gaussian window
        window_sigma: standard deviation of the Gaussian window
    Returns:
        SSIM score (float)
    """
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same shape for SSIM computation.")

    B, C, H, W = img1.shape
    device = img1.device
    dtype = img1.dtype
    window = _create_gaussian_kernel(window_size, window_sigma, C, device, dtype)
    padding = window_size // 2

    mu1 = F.conv2d(img1, window, padding=padding, groups=C)
    mu2 = F.conv2d(img2, window, padding=padding, groups=C)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padding, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padding, groups=C) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padding, groups=C) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    eps = 1e-12

    sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
    sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / (denominator + eps)
    return ssim_map.mean().item()

def compute_ssim_from_flat(pred, target, shape, max_val=1.0):
    """Compute SSIM from flattened predictions/targets given target shape."""
    if shape is None:
        raise ValueError("Target shape must be provided for SSIM computation.")
    H, W = shape
    channels = pred.shape[-1]
    pred_img = pred.reshape(H, W, channels).permute(2, 0, 1).unsqueeze(0)
    target_img = target.reshape(H, W, channels).permute(2, 0, 1).unsqueeze(0)
    return compute_ssim_torch(pred_img, target_img, data_range=max_val)

def total_variation_loss(outputs, coords):
    """Compute total variation loss - penalizes large gradients for smoothness regularization."""
    if outputs.ndim < 2:
        raise ValueError("TV loss expects outputs with shape [N, C].")
    if not coords.requires_grad:
        raise RuntimeError("Coordinate tensor must require gradients for TV loss.")
    
    # Compute gradients of outputs w.r.t. coordinates
    grad_outputs = torch.autograd.grad(
        outputs.sum(),
        coords,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    
    # Sum of absolute gradients (L1 norm of gradient)
    tv_loss = torch.abs(grad_outputs).sum(dim=-1).mean()
    return tv_loss

def batch_indices(N, bs=8192, shuffle=True, device=None):
    idx = torch.randperm(N, device=device) if shuffle else torch.arange(N, device=device)
    for i in range(0, N, bs):
        yield idx[i:i+bs]

def download_file(url, dest_path):
    """Download a file from a URL and save it to the destination path."""
    if os.path.exists(dest_path):
        print(f"File already exists: {dest_path}")
        return

    print(f"Downloading {url} to {dest_path}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()

    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Downloaded and saved to {dest_path}")

# -------- per-weight LR multipliers (exclude PEMLP) --------
import torch.nn as nn

def compute_lr_multipliers(
    layer: nn.Linear,
    omega_0: float = 1.0,
    lr_clamp_min: float = 0.001,
    eps: float = 1e-8,
):
    """Compute per-weight LR multipliers (inverse proportional to ||w|| * omega_0).

    Steps:
    1. Row-wise L2 norms (per output neuron)
    2. Invert & normalize so max = 1
    3. Clamp to [lr_clamp_min, 1]
    4. Broadcast to full weight matrix shape
    Safe for complex weights (will return real multipliers; grad cast handles).
    """
    with torch.no_grad():
        weight = layer.weight.detach()
        norms = torch.norm(weight, dim=1, keepdim=True)            # [out, 1]
        mult = 1.0 / (norms * omega_0 + eps)                       # inverse scaling
        mult = mult / mult.max()                                   # normalize
        mult = torch.clamp(mult, lr_clamp_min, 1.0)                # clamp
        mult = mult.expand_as(weight).to(weight.device)            # [out, in]
    return mult * 0.001

def attach_lr_multiplier_hook(param: torch.nn.Parameter, multiplier: torch.Tensor):
    """Register a gradient hook that scales gradients element-wise.
    Keeps optimizer behavior (Adam, momentum, etc.) intact.
    Returns the handle so it can be removed later if needed.
    """
    assert multiplier.shape == param.shape, "Multiplier shape must match parameter shape"
    mult = multiplier.detach()
    if mult.dtype != param.dtype:
        mult = mult.to(param.dtype)
    def _scale_grad(grad):
        return grad * mult
    return param.register_hook(_scale_grad)

# -------- positional encodings / models --------
## H-SIREN sin(w0 * sinh(x))
class HSirenLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30, first_bias_scale=None, fm=False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.fm = fm  # Frequency Modulation flag (per-neuron w0 vector for first layer)
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        # Per-neuron omega vector only for first FM layer
        if self.fm and self.is_first:
            # k from 1..out_features so max multiplier equals omega_0
            omega_vec = torch.arange(1, out_features + 1, dtype=torch.float32) / out_features * omega_0
            self.register_buffer('omega_vec', omega_vec)
        else:
            self.register_buffer('omega_vec', torch.tensor([], dtype=torch.float32))
        self.init_weights()
        self.first_bias_scale = first_bias_scale
        if self.first_bias_scale is not None:
            self.init_first_bias()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def init_first_bias(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.bias.uniform_(-self.first_bias_scale, self.first_bias_scale)

    def forward(self, input):
        x = self.linear(input)
        if self.fm and self.is_first and self.omega_vec.numel() > 0:
            # Hadamard product with per-neuron omega vector
            out = torch.sin(self.omega_vec * torch.sinh(x))
        else:
            out = torch.sin(self.omega_0 * torch.sinh(x))
        return out

class HSiren(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, first_omega_0=30, hidden_omega_0=30.0, bias=True, first_bias_scale=None, FM=False):
        """H-SIREN with optional Frequency Modulation (FM) on first layer.

        If FM=True, the first layer uses a per-neuron omega vector: omega_k = (k/N)*first_omega_0.
        """
        super().__init__()
        self.net = []
        self.net.append(HSirenLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0, first_bias_scale=first_bias_scale, fm=FM))

        for i in range(hidden_layers):
            self.net.append(HSirenLayer(hidden_features, hidden_features, omega_0=hidden_omega_0, fm=False))

        final_linear = torch.nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                        np.sqrt(6 / hidden_features) / hidden_omega_0)
        self.net.append(final_linear)
        self.net = torch.nn.Sequential(*self.net)
        self.FM = FM

    def forward(self, coords):
        output = self.net(coords)
        return output

class HarmonizedHSiren(torch.nn.Module):
    """HSIREN variant with coordinate-driven modulation applied to the second hidden layer activations."""

    def __init__(
        self,
        in_features,
        hidden_features,
        hidden_layers,
        out_features,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
        first_bias_scale=None,
        modulator_hidden_features=256,
        modulator_layers=3,
        modulation_activation=None,
        modulator_sparsity_lambda=1e-3,
    ):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be >= 1 for HarmonizedHSiren (needs a modulated layer).")

        self.in_features = in_features
        self.hidden_features = hidden_features
        self.hidden_omega_0 = hidden_omega_0
        self.modulation_activation = (modulation_activation or "tanh").lower()
        self.modulator_sparsity_lambda = float(modulator_sparsity_lambda)
        self._last_modulation = None

        self.first_layer = self._build_first_layer(first_omega_0, first_bias_scale)
        self.second_linear = self._build_second_linear()
        self.modulator = self._build_modulator(
            modulator_hidden_features=modulator_hidden_features,
            modulator_layers=modulator_layers,
        )
        self.remaining_layers = self._build_remaining_layers(hidden_layers - 1)
        self.final_linear = self._build_final_linear(out_features)

        # Lightweight handle so trainer hooks can still access first layer like other models
        self.net = torch.nn.ModuleList([self.first_layer, self.second_linear, *self.remaining_layers, self.final_linear])

    def _build_first_layer(self, first_omega_0, first_bias_scale):
        return HSirenLayer(
            self.in_features,
            self.hidden_features,
            is_first=True,
            omega_0=first_omega_0,
            first_bias_scale=first_bias_scale,
        )

    def _build_second_linear(self):
        layer = torch.nn.Linear(self.hidden_features, self.hidden_features, bias=True)
        with torch.no_grad():
            layer.weight.uniform_(
                -np.sqrt(6 / self.hidden_features) / self.hidden_omega_0,
                np.sqrt(6 / self.hidden_features) / self.hidden_omega_0,
            )
            if layer.bias is not None:
                layer.bias.zero_()
        return layer

    def _build_modulator(self, modulator_hidden_features, modulator_layers):
        layers = []
        last_dim = self.in_features
        for _ in range(modulator_layers):
            layers.append(torch.nn.Linear(last_dim, modulator_hidden_features))
            layers.append(torch.nn.ReLU(inplace=True))
            last_dim = modulator_hidden_features
        layers.append(torch.nn.Linear(last_dim, self.hidden_features))
        modulator = torch.nn.Sequential(*layers)
        return modulator

    def _build_remaining_layers(self, num_layers):
        layers = torch.nn.ModuleList()
        for _ in range(num_layers):
            layers.append(HSirenLayer(self.hidden_features, self.hidden_features, omega_0=self.hidden_omega_0))
        return layers

    def _build_final_linear(self, out_features):
        layer = torch.nn.Linear(self.hidden_features, out_features)
        with torch.no_grad():
            layer.weight.uniform_(
                -np.sqrt(6 / self.hidden_features) / self.hidden_omega_0,
                np.sqrt(6 / self.hidden_features) / self.hidden_omega_0,
            )
            if layer.bias is not None:
                layer.bias.zero_()
        return layer

    def _apply_modulation_activation(self, logits):
        act = self.modulation_activation
        if act == "sigmoid":
            return torch.sigmoid(logits)
        if act == "softmax":
            return torch.softmax(logits, dim=-1)
        if act == "relu":
            return torch.relu(logits)
        if act == "tanh":
            return torch.tanh(logits)
        if act in {"identity", "none"}:
            return logits
        return logits

    def _compute_modulation(self, coords: torch.Tensor) -> torch.Tensor:
        modulation_logits = self.modulator(coords)
        modulation = self._apply_modulation_activation(modulation_logits)
        self._last_modulation = modulation
        return modulation

    def _forward_modulated_layer(self, activations: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
        linear_out = self.second_linear(activations)
        gated = torch.sin(self.hidden_omega_0 * torch.sinh(linear_out))
        return modulation * gated

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        x = self.first_layer(coords)
        modulation = self._compute_modulation(coords)
        x = self._forward_modulated_layer(x, modulation)
        for layer in self.remaining_layers:
            x = layer(x)
        return self.final_linear(x)

    def regularization_loss(self):
        if self.modulator_sparsity_lambda <= 0 or not self.training:
            return None
        modulation = self._last_modulation
        if modulation is None:
            return None
        return self.modulator_sparsity_lambda * modulation.abs().mean()
## SIREN
class SineLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30, fm: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.fm = fm  # Frequency Modulation flag (per-neuron w0 vector for first layer)
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        # Per-neuron omega vector only for first FM layer
        if self.fm and self.is_first:
            # k from 1..out_features so max multiplier equals omega_0
            omega_vec = torch.arange(1, out_features + 1, dtype=torch.float32) / out_features * omega_0
            self.register_buffer('omega_vec', omega_vec)
        else:
            self.register_buffer('omega_vec', torch.tensor([], dtype=torch.float32))
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                            1 / self.in_features)    
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def forward(self, input):
        lin = self.linear(input)
        if self.fm and self.is_first and self.omega_vec.numel() > 0:
            # Hadamard product with per-neuron omega vector
            out = torch.sin(self.omega_vec * lin)
        else:
            out = torch.sin(self.omega_0 * lin)
        return out

class Siren(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, first_omega_0=30, hidden_omega_0=30.0, bias=True, FM: bool = False):
        """SIREN with optional Frequency Modulation (FM) on first layer.

        If FM=True, the first layer uses a per-neuron omega vector: omega_k = (k/N)*first_omega_0.
        """
        super().__init__()

        self.net = []
        self.net.append(SineLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0, bias=bias, fm=FM))

        for i in range(hidden_layers):
            self.net.append(SineLayer(hidden_features, hidden_features, is_first=False, omega_0=hidden_omega_0, fm=False))

        final_linear = torch.nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                        np.sqrt(6 / hidden_features) / hidden_omega_0)
        self.net.append(final_linear)

        self.net = torch.nn.Sequential(*self.net)
        self.FM = FM

    def forward(self, coords):
        output = self.net(coords)
        return output

######################## WINNER (SIREN2) INIT ########################
# Paper: "Improving Accuracy and Efficiency of Implicit Neural Representations: Making SIREN a WINNER" (arXiv:2509.12980)
# Target-aware noise injection for first two SIREN layers.
# Spectral centroid (psi) and scales:
#   psi = 2 * sum_k k * |Y_fft(k)| / sum_k |Y_fft(k)|
#   s0 = s0_max * (1 - exp(-a * psi / C))
#   s1 = b * (psi / C)
# Image fitting hyper-parameters: [s0_max, a, b] = [50, 5, 0.4]
# Noise: W <- W + eta, eta ~ N(0, s * omega_0) applied to weights of layers 1 & 2.
def compute_spectral_centroid_image(rgb_img: torch.Tensor, shape):
    """
    Compute spectral centroid psi for an RGB image using per-channel row-wise FFT.

    Args:
        rgb_img: Tensor (N,3) flattened image with values in [0,1].
        shape: (H, W)
    Returns:
        psi (float)
    """
    H, W = shape
    img = rgb_img.reshape(H, W, 3).detach().cpu().numpy()
    num_channels = img.shape[-1]
    centroids = []

    for c in range(num_channels):
        data_c = img[..., c]  # Extract channel c
        # Compute row-wise FFT magnitude
        spectrum = np.abs(np.fft.rfft(data_c, axis=1))
        freq_bins = np.fft.rfftfreq(data_c.shape[1], d=1)
        weighted_sum = np.sum(spectrum * freq_bins, axis=1)
        sum_of_weights = np.sum(spectrum, axis=1)
        row_centroids = np.divide(weighted_sum, sum_of_weights, out=np.zeros_like(weighted_sum), where=sum_of_weights != 0)
        centroid = np.mean(row_centroids)
        centroids.append(centroid)

    # Average across channels and normalize to [0, 1]
    psi = (np.mean(centroids) * 2) / num_channels
    return float(psi)

def compute_winner_scales(rgb_img: torch.Tensor, shape, C: int, s0_max=50.0, a=5.0, b=0.4):
    """Compute target-aware WINNER noise scales s0, s1.

    Args:
        rgb_img: flattened RGB tensor (N,3).
        shape: (H,W)
        C: number of output channels (3 for RGB).
        s0_max, a, b: hyper-parameters.
    Returns:
        (s0, s1, psi)
    """
    psi = compute_spectral_centroid_image(rgb_img, shape)
    s0 = s0_max * (1.0 - math.exp(-a * psi / C))
    s1 = b * (psi / C)
    return s0, s1, psi

def apply_winner_initialization(siren_model: Siren, s0: float, s1: float):
    """Apply WINNER noise to first two SineLayer weights in-place.

    Args:
        siren_model: Siren instance.
        s0, s1: noise scales.
    Notes:
        Standard deviation of Gaussian noise: std = s * omega_0 for each layer.
    """
    sine_layers = [m for m in siren_model.net if isinstance(m, SineLayer)]
    if len(sine_layers) < 2:
        return
    with torch.no_grad():
        first = sine_layers[0].linear
        std0 = s0 / sine_layers[0].omega_0 * 10
        first.weight.add_(torch.randn_like(first.weight) * std0)
        second = sine_layers[1].linear
        std1 = s1 / sine_layers[1].omega_0 * 10
        second.weight.add_(torch.randn_like(second.weight) * std1)
    print(f"[WINNER] Applied noise: std0={std0:.4f} (s0={s0:.4f}), std1={std1:.4f} (s1={s1:.4f})")
    
    
## FINER sin⁡(𝑜𝑚𝑒𝑔𝑎∗𝑠𝑐𝑎𝑙𝑒∗(𝑊𝑥+𝑏𝑖𝑎𝑠)) 𝑠𝑐𝑎𝑙𝑒=|𝑊𝑥+𝑏𝑖𝑎𝑠|+1
class FinerLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30, first_bias_scale=None, scale_req_grad=False, fm: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()
        self.scale_req_grad = scale_req_grad
        self.first_bias_scale = first_bias_scale
        self.fm = fm
        if self.fm and self.is_first:
            omega_vec = 0.66 * torch.arange(1, out_features + 1, dtype=torch.float32) / out_features * omega_0
            self.register_buffer('omega_vec', omega_vec)
        else:
            self.register_buffer('omega_vec', torch.tensor([], dtype=torch.float32))
        if self.first_bias_scale != None:
            self.init_first_bias()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                            1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)

    def init_first_bias(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.bias.uniform_(-self.first_bias_scale, self.first_bias_scale)

    def generate_scale(self, x):
        if self.scale_req_grad: 
            scale = torch.abs(x) + 1
        else:
            with torch.no_grad():
                scale = torch.abs(x) + 1
        return scale
        
    def forward(self, input):
        x = self.linear(input)
        scale = self.generate_scale(x)
        if self.fm and self.is_first and self.omega_vec.numel() > 0:
            out = torch.sin(self.omega_vec * scale * x)
        else:
            out = torch.sin(self.omega_0 * scale * x)
        return out
    

class Finer(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, first_omega_0=30, hidden_omega_0=30.0, bias=True,
                 first_bias_scale=None, scale_req_grad=False, FM: bool = False):
        """FINER with optional Frequency Modulation (FM) on first layer.

        If FM=True, the first layer uses a per-neuron omega vector: omega_k = (k/N)*first_omega_0.
        """
        super().__init__()
        self.net = []
        self.net.append(FinerLayer(in_features, hidden_features, is_first=True, omega_0=first_omega_0,
                                   first_bias_scale=first_bias_scale, scale_req_grad=scale_req_grad, fm=FM))

        for i in range(hidden_layers):
            self.net.append(FinerLayer(hidden_features, hidden_features, omega_0=hidden_omega_0, scale_req_grad=scale_req_grad, fm=False))

        final_linear = torch.nn.Linear(hidden_features, out_features)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                        np.sqrt(6 / hidden_features) / hidden_omega_0)
        self.net.append(final_linear)
        self.net = torch.nn.Sequential(*self.net)
        self.FM = FM

    def forward(self, coords):
        output = self.net(coords)
        return output        
    

## Gauss
class GaussLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, scale=30.0):
        super().__init__()
        self.in_features = in_features
        self.scale = scale
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)
        
    def forward(self, input):
        return torch.exp(-(self.scale * self.linear(input))**2)
    
class Gauss(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, scale=10.0):
        super().__init__()
        self.nonlin = GaussLayer
            
        self.net = []
        self.net.append(self.nonlin(in_features, hidden_features, scale=scale))

        for i in range(hidden_layers):
            self.net.append(self.nonlin(hidden_features, hidden_features, scale=scale))

        final_linear = torch.nn.Linear(hidden_features, out_features)                
        self.net.append(final_linear)
        self.net = torch.nn.Sequential(*self.net)
    
    def forward(self, coords):
        output = self.net(coords)
        return output

        

## WIRE Ref：https://github.com/vishwa91/wire
class ComplexGaborLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega0=10.0, sigma0=40.0, trainable=False):
        super().__init__()
        self.omega_0 = omega0
        self.scale_0 = sigma0
        self.is_first = is_first
        self.in_features = in_features
        
        if self.is_first:
            dtype = torch.float
        else:
            dtype = torch.cfloat
            
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
        with torch.no_grad():
            self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0,
                                            np.sqrt(6 / self.in_features) / self.omega_0)
        
        # Set trainable parameters if they are to be simultaneously optimized
        self.omega_0_p = torch.nn.Parameter(self.omega_0*torch.ones(1), trainable)
        self.scale_0_p = torch.nn.Parameter(self.scale_0*torch.ones(1), trainable)
        

    def forward(self, input):
        lin = self.linear(input)
        omega = self.omega_0_p * lin
        scale = self.scale_0_p * lin
        return torch.exp(1j*omega - scale.abs().square())
    
class Wire(torch.nn.Module):
    def __init__(self, in_features, out_features, hidden_features, hidden_layers, first_omega_0=20, hidden_omega_0=30, scale=0.1):
        super().__init__()
        # All results in the paper were with the default complex 'gabor' nonlinearity
        self.nonlin = ComplexGaborLayer
        
        # Since complex numbers are two real numbers, reduce the number of hidden parameters by 2
        hidden_features = int(hidden_features / 2)
        dtype = torch.cfloat
        self.complex = True
        
        self.net = []
        self.net.append(self.nonlin(in_features, hidden_features, is_first=True, omega0=first_omega_0, sigma0=scale))
        with torch.no_grad():
            self.net[-1].linear.weight.uniform_(-1 / in_features, 1 / in_features)
        for i in range(hidden_layers):
            self.net.append(self.nonlin(hidden_features, hidden_features, omega0=hidden_omega_0, sigma0=scale))
   

        final_linear = torch.nn.Linear(hidden_features, out_features, dtype=dtype)       
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_features) / hidden_omega_0,
                                                    np.sqrt(6 / hidden_features) / hidden_omega_0)     
        self.net.append(final_linear)
        self.net = torch.nn.Sequential(*self.net)

        
    
    def forward(self, coords):
        output = self.net(coords)
        return output.real
    

## PEMLP
class PositionalEncoding(torch.nn.Module):
    def __init__(self, in_channels, N_freqs, logscale=True):
        super().__init__()
        self.N_freqs = N_freqs
        self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = in_channels * (len(self.funcs) * N_freqs + 1)

        if logscale:
            self.freq_bands = 2**torch.linspace(0, N_freqs-1, N_freqs) 
        else:
            self.freq_bands = torch.linspace(1, 2**(N_freqs-1), N_freqs)

    def forward(self, x):
        out = [x]
        for freq in self.freq_bands:
            for func in self.funcs:
                out += [func(freq * x)]
        return torch.cat(out, -1)
    

class PEMLP(torch.nn.Module):
    def __init__(self, in_features, hidden_features, hidden_layers, out_features, N_freqs=10):
        super().__init__()
        self.enconding = PositionalEncoding(in_channels=in_features, N_freqs=N_freqs)
        
        self.net = []
        self.net.append(torch.nn.Linear(self.enconding.out_channels, hidden_features))
        self.net.append(torch.nn.ReLU(True))

        for i in range(hidden_layers):
            self.net.append(torch.nn.Linear(hidden_features, hidden_features))
            self.net.append(torch.nn.ReLU(True))

        final_linear = torch.nn.Linear(hidden_features, out_features)                
        self.net.append(final_linear)
        self.net = torch.nn.Sequential(*self.net)
    
    def forward(self, coords):
        output = self.net(self.enconding(coords))
        return output


## KAN-RBF (Kolmogorov-Arnold Network with Radial Basis Functions)
class RBFKANLayer(torch.nn.Module):
    """
    RBF-KAN Layer using Gaussian Radial Basis Functions.
    
    This layer implements a Kolmogorov-Arnold representation using RBF kernels
    instead of B-splines, providing faster computation and better handling of
    high-frequency features.
    
    :param input_dim: Number of input features.
    :param output_dim: Number of output features.
    :param num_centers: Number of RBF centers (controls expressiveness).
    :param alpha: Shape parameter for Gaussian RBF (default=1.0).
    
    :references:
        - Kolmogorov, A. N. (1957). On the representation of continuous functions.
        - Sid2690/RBF-KAN: https://github.com/Sid2690/RBF-KAN
    
    **Usage Example (Kaggle-ready snippet):**
    
    .. code-block:: python
    
        import torch
        from inr_2d import RBFKANLayer
        
        # Create layer: 2D coords -> 64 features, 128 RBF centers
        layer = RBFKANLayer(input_dim=2, output_dim=64, num_centers=128, alpha=1.0)
        coords = torch.randn(1000, 2)  # Batch of 1000 2D coordinates
        output = layer(coords)  # Shape: (1000, 64)
    """
    def __init__(self, input_dim, output_dim, num_centers, alpha=1.0):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_centers = num_centers
        self.alpha = alpha
        
        # RBF centers: learnable positions in input space
        self.centers = torch.nn.Parameter(torch.empty(num_centers, input_dim))
        torch.nn.init.xavier_uniform_(self.centers)
        
        # Weights: how each RBF basis contributes to each output dimension
        self.weights = torch.nn.Parameter(torch.empty(num_centers, output_dim))
        torch.nn.init.xavier_uniform_(self.weights)
    
    def gaussian_rbf(self, distances):
        """
        Gaussian RBF kernel: exp(-alpha * d^2).
        
        :param distances: Pairwise distances between inputs and centers.
        :returns: RBF activations.
        """
        return torch.exp(-self.alpha * distances ** 2)
    
    def forward(self, x):
        """
        Forward pass through RBF-KAN layer.
        
        :param x: Input tensor of shape ``(batch_size, input_dim)``.
        :returns: Output tensor of shape ``(batch_size, output_dim)``.
        """
        # Compute pairwise distances: (batch_size, num_centers)
        distances = torch.cdist(x, self.centers)
        
        # Apply Gaussian RBF kernel
        basis_values = self.gaussian_rbf(distances)
        
        # Weighted sum: (batch_size, num_centers) @ (num_centers, output_dim)
        output = torch.matmul(basis_values, self.weights)
        return output


class KAN_RBF(torch.nn.Module):
    """
    Kolmogorov-Arnold Network with RBF kernels for 2D implicit neural representations.
    
    Implements a KAN architecture using Gaussian RBF kernels instead of B-splines,
    providing faster computation and different spectral characteristics for
    image reconstruction and super-resolution tasks.
    
    :param in_features: Input dimension (2 for 2D coordinates).
    :param out_features: Output dimension (3 for RGB).
    :param hidden_features: Number of hidden features (width of network).
    :param hidden_layers: Number of hidden RBF-KAN layers.
    :param num_centers: Number of RBF centers per layer (controls capacity, default=128).
    :param alpha: Gaussian RBF shape parameter (higher = narrower basis, default=1.0).
    
    :notes:
        - Uses Xavier uniform initialization for stability.
        - Compatible with existing INRTrainer2D interface.
        - Coordinates expected in ``[-1, 1]`` normalized range.
        - RBF-KAN may require more training epochs than SIREN-based models.
        - Hyperparameters (num_centers, alpha) significantly affect performance.
        - Recommended: num_centers in [128, 512], alpha in [0.1, 2.0].
    
    :references:
        - Kolmogorov-Arnold Networks: https://arxiv.org/abs/2404.19756
        - RBF-KAN implementation: https://github.com/Sid2690/RBF-KAN
    
    **Usage Example (Kaggle-ready snippet):**
    
    .. code-block:: python
    
        import torch
        from inr_2d import KAN_RBF, INRTrainer2D, load_image_as_dataset
        
        # Load image as coordinate-RGB pairs
        coords, rgb, shape = load_image_as_dataset("image.jpg", resize_to=(256, 256))
        
        # Create KAN-RBF model: 2D coords -> 3 RGB channels
        model = KAN_RBF(
            in_features=2,
            out_features=3,
            hidden_features=256,
            hidden_layers=3,
            num_centers=256,    # More centers for better capacity
            alpha=0.5           # Wider RBF kernels for smoother features
        )
        
        # Train with existing trainer (may need more epochs than SIREN)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        trainer = INRTrainer2D(model, lr=5e-4, device=device, target_shape=shape)
        
        for epoch in range(200):  # RBF-KAN may need more epochs
            loss = trainer.train_epoch(coords, rgb, bs=8192)
            if epoch % 20 == 0:
                metrics = trainer.compute_metrics(coords, rgb)
                print(f"Epoch {epoch}: PSNR={metrics['psnr']:.2f} dB")
    """
    def __init__(self, in_features, out_features, hidden_features, hidden_layers, 
                 num_centers=128, alpha=1.0):
        super().__init__()
        
        # Build network with RBF-KAN layers
        self.net = torch.nn.ModuleList()
        
        # First RBF-KAN layer: input -> hidden
        self.net.append(RBFKANLayer(in_features, hidden_features, num_centers, alpha))
        
        # Hidden RBF-KAN layers
        for _ in range(hidden_layers):
            self.net.append(RBFKANLayer(hidden_features, hidden_features, num_centers, alpha))
        
        # Final linear layer: hidden -> output
        final_linear = torch.nn.Linear(hidden_features, out_features)
        torch.nn.init.xavier_uniform_(final_linear.weight)
        if final_linear.bias is not None:
            torch.nn.init.zeros_(final_linear.bias)
        self.net.append(final_linear)
    
    def forward(self, coords):
        """
        Forward pass: map 2D coordinates to RGB values.
        
        :param coords: Input coordinates of shape ``(N, 2)`` normalized to ``[-1, 1]``.
        :returns: RGB values of shape ``(N, 3)`` in range ``[0, 1]`` (apply sigmoid/clamp externally).
        """
        x = coords
        for layer in self.net:
            x = layer(x)
        return x


# -------- INR Trainer for 2D --------
class INRTrainer2D:
    def __init__(self, model, lr=1e-4, loss="mse", device=None, use_tv=False, alpha=5e-4, target_shape=None):
        self.model = model
        self.device = device or torch.device("cpu")
        for param in self.model.net[0].parameters():
            param.requires_grad = True
        self.model.to(self.device)
        # Build optimizer (Adam). We'll preserve adaptive moments and momentum.
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        # Attach gradient hook for first layer (exclude PEMLP)
        self.lr_hook_handle = None
        if self.model.__class__.__name__ != 'PEMLP':
            first_block = getattr(self.model, 'net', None)
            if first_block is not None and len(first_block) > 0:
                first_layer = first_block[0]
                # Identify underlying nn.Linear
                candidate_linear = None
                if isinstance(first_layer, nn.Linear):
                    candidate_linear = first_layer
                elif hasattr(first_layer, 'linear') and isinstance(first_layer.linear, nn.Linear):
                    candidate_linear = first_layer.linear
                if candidate_linear is not None:
                    omega_0 = getattr(first_layer, 'omega_0', 1.0)
                    mult = compute_lr_multipliers(candidate_linear, omega_0=omega_0, lr_clamp_min=0.01)
                    # Optionally attach per-weight learning rate multipliers
                    # self.lr_hook_handle = attach_lr_multiplier_hook(candidate_linear.weight, mult)
        self.loss_fn = torch.nn.MSELoss() if loss == "mse" else torch.nn.L1Loss()
        self.use_tv = use_tv
        self.alpha = alpha
        self.target_shape = target_shape

    def train_epoch(self, x, y, bs=8192):
        self.model.train()
        total, n = 0.0, 0
        N = x.shape[0]
        x = x.to(self.device)
        y = y.to(self.device)
        for idx in batch_indices(N, bs=bs, shuffle=True, device=self.device):
            idx = idx.to(self.device)
            xb = x[idx]
            yb = y[idx]
            if self.use_tv:
                xb = xb.detach().clone().requires_grad_(True)
            self.opt.zero_grad(set_to_none=True)
            pred = self.model(xb)
            loss = self.loss_fn(pred, yb)
            if self.use_tv:
                tv = total_variation_loss(pred, xb)
                loss = loss + self.alpha * tv
            if hasattr(self.model, "regularization_loss"):
                reg_loss = self.model.regularization_loss()
                if reg_loss is not None:
                    loss = loss + reg_loss
            loss.backward()
            self.opt.step()
            total += loss.item()
            n += 1

            if self.device.type == 'cuda' and n % 100 == 0:
                torch.cuda.empty_cache()
        return total / max(n, 1)

    @torch.no_grad()
    def compute_metrics(self, x, y, max_val=1.0):
        """Compute reconstruction metrics (PSNR, SSIM) for 2D reconstruction."""
        self.model.eval()
        x = x.to(self.device)
        y = y.to(self.device)
        chunk_size = 32768
        all_preds = []
        for i in range(0, x.shape[0], chunk_size):
            end_idx = min(i + chunk_size, x.shape[0])
            x_chunk = x[i:end_idx]
            pred_chunk = self.model(x_chunk)
            all_preds.append(pred_chunk)
        pred = torch.cat(all_preds, dim=0)
        psnr = compute_psnr(pred, y, max_val=max_val)
        metrics = {"psnr": psnr}
        if self.target_shape is not None:
            ssim = compute_ssim_from_flat(pred, y, self.target_shape, max_val=max_val)
            metrics["ssim"] = ssim
        return metrics

# -------- 2D dataset (image -> coord/RGB) --------
def load_image_as_dataset(path, resize_to=(256,256)):
    if not os.path.exists(path):
        # Fallback: generate a simple gradient image (so the demo still runs)
        W, H = resize_to
        x = np.linspace(0, 1, W, dtype=np.float32)[None, :].repeat(H, 0)
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None].repeat(W, 1)
        img_np = np.stack([x, y, 0.5*(1-x)+0.5*(1-y)], axis=-1)
        print("Using fallback gradient image")
    else:
        img = Image.open(path).convert("RGB")
        if resize_to is not None:
            img = img.resize(resize_to, Image.LANCZOS)
        img_np = np.array(img).astype(np.float32) / 255.0
        print(f"Loaded image from {path}")

    H, W, _ = img_np.shape
    ys = np.linspace(-1, 1, H, dtype=np.float32)
    xs = np.linspace(-1, 1, W, dtype=np.float32)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    coords = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
    rgb = img_np.reshape(-1, 3)
    return (torch.from_numpy(coords), torch.from_numpy(rgb), (H, W))

# -------- Model Comparison Function --------
def compare_inr_methods(coords2d, rgb2d, shape2d, device, epochs=300):
    """Compare INR methods including WINNER-initialized SIREN2.

    Adds target-aware WINNER initialization for SIREN2 using image hyper-parameters.
    """
    print("\n" + "="*60)
    print("COMPARING INR METHODS: SIREN vs FM-SIREN vs SIREN2(WINNER) vs FINER vs FM-FINER vs HSIREN vs FM-HSIREN vs H-HSIREN vs GUASS vs WIRE vs PEMLP vs KAN-RBF")
    print("="*60)

    # Compute WINNER target-aware scales
    C = 3  # RGB channels
    s0, s1, psi = compute_winner_scales(rgb2d, shape2d, C=C, s0_max=80.0, a=2.0, b=0.8)
    print(f"[WINNER] Spectral centroid psi={psi:.4f} | s0={s0:.4f}, s1={s1:.4f}")

    # Initialize models
    models = {
        'SIREN': Siren(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=30.0, hidden_omega_0=20, FM=False),
        'FM-SIREN': Siren(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=30.0, hidden_omega_0=20, FM=True),
        'SIREN2': Siren(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=30.0, hidden_omega_0=20, FM=False),
        'FINER': Finer(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=20.0, first_bias_scale=6, hidden_omega_0=20, FM=False),
        'FM-FINER': Finer(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=20.0, first_bias_scale=6, hidden_omega_0=20, FM=True),
        'HSIREN': HSiren(in_features=2, hidden_features=256, hidden_layers=4, out_features=3, first_omega_0=20.0, first_bias_scale=3.5, hidden_omega_0=20, FM=False),
        'FM-HSIREN': HSiren(in_features=2, hidden_features=256, hidden_layers=4, out_features=3, first_omega_0=20.0, first_bias_scale=4, hidden_omega_0=20, FM=True),
        'H-HSIREN': HarmonizedHSiren(
            in_features=2,
            hidden_features=256,
            hidden_layers=4,
            out_features=3,
            first_omega_0=20.0,
            first_bias_scale=3.5,
            hidden_omega_0=20,
            modulator_hidden_features=256,
            modulator_layers=2,
        ),
        'GUASS': Gauss(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, scale=6),
        'WIRE': Wire(in_features=2, out_features=3, hidden_features=256, hidden_layers=4, first_omega_0=35.0, scale=6, hidden_omega_0=4),
        'PEMLP': PEMLP(in_features=2, out_features=3, hidden_features=256, hidden_layers=4),
        'KAN-RBF': KAN_RBF(in_features=2, out_features=3, hidden_features=256, hidden_layers=3, num_centers=256, alpha=0.5)
    }

    # Apply WINNER to SIREN2
    apply_winner_initialization(models['SIREN2'], s0, s1)

    # Initialize trainers
    trainers = {}
    for name, model in models.items():
        trainers[name] = INRTrainer2D(model, lr=7e-5, loss="mse", device=device, target_shape=shape2d)

    # Training history
    training_history = {name: {'losses': [], 'psnrs': [], 'ssims': []} for name in models.keys()}
    # Model weights history
    model_weights_history = {name: [] for name in models.keys()}

    print(f"Training all models for {epochs} epochs...")
    print("Image shape:", shape2d, "| Total pixels:", coords2d.shape[0])

    # Training loop
    for e in range(1, epochs+1):
        epoch_results = {}

        for name, trainer in trainers.items():
            loss = trainer.train_epoch(coords2d, rgb2d, bs=8192)
            training_history[name]['losses'].append(loss)
            epoch_results[name] = loss

        # Log progress every 50 epochs
        if e % 50 == 0:
            print(f"\nEpoch {e:04d}:")
            for name, trainer in trainers.items():
                metrics = trainer.compute_metrics(coords2d, rgb2d, max_val=1.0)
                psnr = metrics["psnr"]
                training_history[name]['psnrs'].append(psnr)
                ssim = metrics.get("ssim")
                if ssim is not None:
                    training_history[name]['ssims'].append(ssim)
                loss = epoch_results[name]
                if ssim is not None:
                    print(f"  {name:6s}: loss={loss:.6f} | PSNR={psnr:.2f} dB | SSIM={ssim:.4f}")
                else:
                    print(f"  {name:6s}: loss={loss:.6f} | PSNR={psnr:.2f} dB")
                
                # Save model state dict at checkpoint
                model_weights_history[name].append({
                    'epoch': e,
                    'state_dict': {k: v.cpu().clone() for k, v in trainer.model.state_dict().items()}
                })

            # Clear CUDA cache
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # Final evaluation
    print(f"\n{'='*60}")
    print("FINAL RESULTS:")
    print(f"{'='*60}")

    final_results = {}
    reconstructions = {}

    for name, trainer in trainers.items():
        # Compute final metrics
        final_metrics = trainer.compute_metrics(coords2d, rgb2d, max_val=1.0)
        final_results[name] = final_metrics

        # Generate reconstruction
        with torch.no_grad():
            pred_img = trainer.model(coords2d).clamp(0,1).cpu().numpy().reshape(*shape2d, 3)
            reconstructions[name] = pred_img

        ssim = final_metrics.get("ssim")
        if ssim is not None:
            print(f"{name:6s}: Final PSNR = {final_metrics['psnr']:.2f} dB | SSIM = {ssim:.4f}")
        else:
            print(f"{name:6s}: Final PSNR = {final_metrics['psnr']:.2f} dB")

    # Create comprehensive visualization
    create_comparison_visualization(rgb2d.cpu().numpy().reshape(*shape2d, 3), 
                                reconstructions, final_results, training_history,models)

    return final_results, reconstructions, training_history, models, model_weights_history

def create_comparison_visualization(original_img, reconstructions, final_results, training_history,models):
    """Create comprehensive visualization comparing all methods"""
    
    # --- Block-wise PSNR Analysis ---
    def compute_block_psnr(original, reconstruction, block_size):
        """Compute PSNR for each block in the image"""
        H, W = original.shape[:2]
        n_blocks_h = H // block_size
        n_blocks_w = W // block_size
        psnr_blocks = np.zeros((n_blocks_h, n_blocks_w))
        
        for i in range(n_blocks_h):
            for j in range(n_blocks_w):
                h_start = i * block_size
                w_start = j * block_size
                orig_block = original[h_start:h_start+block_size, w_start:w_start+block_size]
                recon_block = reconstruction[h_start:h_start+block_size, w_start:w_start+block_size]
                mse = np.mean((orig_block - recon_block) ** 2)
                psnr_blocks[i, j] = -10 * np.log10(mse + 1e-8)
        return psnr_blocks

    def compute_block_ssim(original, reconstruction, block_size):
        """Compute SSIM for each block in the image."""
        H, W = original.shape[:2]
        n_blocks_h = H // block_size
        n_blocks_w = W // block_size
        ssim_blocks = np.zeros((n_blocks_h, n_blocks_w))

        for i in range(n_blocks_h):
            for j in range(n_blocks_w):
                h_start = i * block_size
                w_start = j * block_size
                orig_block = original[h_start:h_start+block_size, w_start:w_start+block_size]
                recon_block = reconstruction[h_start:h_start+block_size, w_start:w_start+block_size]
                orig_tensor = torch.from_numpy(orig_block).permute(2, 0, 1).unsqueeze(0).float()
                recon_tensor = torch.from_numpy(recon_block).permute(2, 0, 1).unsqueeze(0).float()
                ssim_blocks[i, j] = compute_ssim_torch(recon_tensor, orig_tensor, data_range=1.0)
        return ssim_blocks

    # --- Random Crop and Super-resolution Utilities ---
    def get_random_crop(img, crop_size):
        H, W = img.shape[:2]
        top = np.random.randint(0, H - crop_size)
        left = np.random.randint(0, W - crop_size)
        return img[top:top+crop_size, left:left+crop_size], (top, left)

    def reconstruct_crop_hr(model, crop_coords, crop_size, hr_size, device):
        # Generate high-res coordinate grid for the crop region
        ys = np.linspace(crop_coords[0], crop_coords[0] + crop_size, hr_size, dtype=np.float32) / (original_img.shape[0]/2) - 1
        xs = np.linspace(crop_coords[1], crop_coords[1] + crop_size, hr_size, dtype=np.float32) / (original_img.shape[1]/2) - 1
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        coords = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
        coords = torch.from_numpy(coords).to(device)
        
        # Generate high-res reconstruction
        with torch.no_grad():
            pred = model(coords).clamp(0, 1).cpu().numpy()
        return pred.reshape(hr_size, hr_size, 3)

    def bilinear_upsample_with_lpf(crop_img, hr_size):
        """
        Bilinear interpolation upsampling with low-pass filtering to prevent spectral folding.
        
        Args:
            crop_img: Input crop image (H, W, 3) with values in [0, 1]
            hr_size: Target high-resolution size
        
        Returns:
            Upsampled image with low-pass filtering applied
        """
        # Convert to PIL for bilinear upsampling
        crop_pil = Image.fromarray((crop_img * 255).astype(np.uint8))
        upsampled_pil = crop_pil.resize((hr_size, hr_size), Image.BILINEAR)
        upsampled = np.array(upsampled_pil).astype(np.float32) / 255.0
        
        # Apply low-pass filter to each channel to prevent spectral folding
        # Use a Gaussian filter with sigma based on the upsampling factor
        crop_size = crop_img.shape[0]
        upsampling_factor = hr_size / crop_size
        
        # Sigma calculation: larger upsampling factors need more smoothing
        # The cutoff frequency should be approximately Nyquist/upsampling_factor
        sigma = upsampling_factor * 0.5  # Conservative smoothing
        
        filtered = np.zeros_like(upsampled)
        for c in range(3):  # Apply to each RGB channel
            filtered[:, :, c] = ndimage.gaussian_filter(upsampled[:, :, c], sigma=sigma, mode='reflect')
        
        return np.clip(filtered, 0.0, 1.0)

    # --- Fourier Spectrum Analysis Utilities ---
    def compute_fft_spectrum(img):
        # img: H x W x 3, values in [0,1]
        img_gray = np.mean(img, axis=-1)  # Convert to grayscale for spectrum
        fft = np.fft.fft2(img_gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        log_magnitude = np.log1p(magnitude)
        return log_magnitude

    def compute_radial_power_spectrum(mag):
        # mag: 2D array (log-magnitude)
        y, x = np.indices(mag.shape)
        center = np.array([mag.shape[0]//2, mag.shape[1]//2])
        r = np.sqrt((x - center[1])**2 + (y - center[0])**2)
        r = r.astype(np.int32)
        tbin = np.bincount(r.ravel())
        radial_mean = np.bincount(r.ravel(), mag.ravel()) / np.maximum(1, tbin)
        return radial_mean

    methods = list(models.keys())  
    n_methods = len(methods)

    # --- Block-wise PSNR Analysis ---
    block_size = 32  # Size of each block for PSNR analysis
    psnr_blocks = {}
    vmin, vmax = float('inf'), -float('inf')
    ssim_blocks = {}
    vmin_ssim, vmax_ssim = float('inf'), -float('inf')
    
    for method in methods:
        psnr_blocks[method] = compute_block_psnr(original_img, reconstructions[method], block_size)
        vmin = min(vmin, psnr_blocks[method].min())
        vmax = max(vmax, psnr_blocks[method].max())
        ssim_blocks[method] = compute_block_ssim(original_img, reconstructions[method], block_size)
        vmin_ssim = min(vmin_ssim, ssim_blocks[method].min())
        vmax_ssim = max(vmax_ssim, ssim_blocks[method].max())

    # Create block-wise PSNR visualization
    import math
    n_cols = 3
    n_rows = math.ceil(n_methods / n_cols)
    fig_blocks, axes_blocks = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig_blocks.suptitle('Block-wise PSNR Analysis (Higher is Better)', fontsize=16, y=0.95)
    
    for idx, method in enumerate(methods):
        i, j = idx // 3, idx % 3
        im = axes_blocks[i, j].imshow(psnr_blocks[method], cmap='viridis', vmin=vmin, vmax=vmax)
        axes_blocks[i, j].set_title(f'{method}\nMean Block PSNR: {np.mean(psnr_blocks[method]):.2f} dB', fontsize=12)
        axes_blocks[i, j].axis('off')
    
    # Add colorbar
    plt.colorbar(im, ax=axes_blocks.ravel().tolist(), label='PSNR (dB)')
    fig_blocks.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.show()

    # Create block-wise SSIM visualization
    fig_blocks_ssim, axes_blocks_ssim = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    fig_blocks_ssim.suptitle('Block-wise SSIM Analysis (Higher is Better)', fontsize=16, y=0.95)

    for idx, method in enumerate(methods):
        i, j = idx // 3, idx % 3
        im_ssim = axes_blocks_ssim[i, j].imshow(ssim_blocks[method], cmap='magma', vmin=vmin_ssim, vmax=vmax_ssim)
        axes_blocks_ssim[i, j].set_title(f'{method}\nMean Block SSIM: {np.mean(ssim_blocks[method]):.4f}', fontsize=12)
        axes_blocks_ssim[i, j].axis('off')

    plt.colorbar(im_ssim, ax=axes_blocks_ssim.ravel().tolist(), label='SSIM')
    fig_blocks_ssim.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.show()

    # --- Image and Spectrum Visualization ---
    crop_sizes = [64, 32, 16]
    hr_size = 256
    n_rows = 3 + len(crop_sizes)  # Original 3 rows + crop rows
    n_cols_viz = n_methods + 2  # +1 for original, +1 for bilinear baseline
    fig, axes = plt.subplots(n_rows, n_cols_viz, figsize=(5*n_cols_viz, 4*n_rows))
    
    # Row 0: Full Images
    axes[0,0].imshow(original_img)
    axes[0,0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0,0].axis("off")
    
    # Generate random crops and their reconstructions
    crops_data = {}
    np.random.seed(42)  # For reproducibility
    device = next(iter(models.values())).parameters().__next__().device
    
    for crop_size in crop_sizes:
        crop_orig, crop_coords = get_random_crop(original_img, crop_size)
        crops_hr = {}
        
        # Add bilinear interpolation baseline
        crops_hr['Bilinear+LPF'] = bilinear_upsample_with_lpf(crop_orig, hr_size)
        
        # Add INR method reconstructions
        for method in methods:
            crops_hr[method] = reconstruct_crop_hr(models[method], crop_coords, crop_size, hr_size, device)
        crops_data[crop_size] = {'orig': crop_orig, 'hr': crops_hr, 'coords': crop_coords}
    for i, method in enumerate(methods):
        axes[0,i+1].imshow(reconstructions[method])
        psnr = final_results[method]['psnr']
        ssim = final_results[method].get('ssim')
        if ssim is not None:
            axes[0,i+1].set_title(f"{method} Reconstruction\nPSNR: {psnr:.2f} dB\nSSIM: {ssim:.4f}", fontsize=14, fontweight='bold')
        else:
            axes[0,i+1].set_title(f"{method} Reconstruction\nPSNR: {psnr:.2f} dB", fontsize=14, fontweight='bold')
        axes[0,i+1].axis("off")
    
    # Crop visualization rows
    for row_idx, crop_size in enumerate(crop_sizes, start=1):
        crop_data = crops_data[crop_size]
        
        # Original crop
        axes[row_idx,0].imshow(crop_data['orig'])
        axes[row_idx,0].set_title(f"Crop {crop_size}×{crop_size}\nat ({crop_data['coords'][0]},{crop_data['coords'][1]})", 
                                 fontsize=12, fontweight='bold')
        axes[row_idx,0].axis("off")
        
        # Bilinear baseline
        bilinear_crop = crop_data['hr']['Bilinear+LPF']
        axes[row_idx,1].imshow(bilinear_crop)
        # Calculate PSNR for the bilinear baseline
        orig_crop_img = Image.fromarray((crop_data['orig'] * 255).astype(np.uint8))
        orig_crop_hr = np.array(orig_crop_img.resize((hr_size, hr_size), Image.LANCZOS)).astype(np.float32) / 255.0
        mse_bilinear = np.mean((orig_crop_hr - bilinear_crop) ** 2)
        psnr_bilinear = -10 * np.log10(mse_bilinear + 1e-8)
        axes[row_idx,1].set_title(f"Bilinear+LPF\nPSNR: {psnr_bilinear:.2f} dB", fontsize=12)
        axes[row_idx,1].axis("off")
        
        # INR method reconstructions
        for i, method in enumerate(methods):
            hr_crop = crop_data['hr'][method]
            axes[row_idx,i+2].imshow(hr_crop)  # +2 to account for original and bilinear columns
            # Calculate PSNR for the upscaled crop
            mse = np.mean((orig_crop_hr - hr_crop) ** 2)
            psnr = -10 * np.log10(mse + 1e-8)
            axes[row_idx,i+2].set_title(f"{method}\nPSNR: {psnr:.2f} dB", fontsize=12)
            axes[row_idx,i+2].axis("off")

    # FFT row (after crop rows)
    spectrum_row = len(crop_sizes) + 1
    orig_fft = compute_fft_spectrum(original_img)
    axes[spectrum_row,0].imshow(orig_fft, cmap='magma')
    axes[spectrum_row,0].set_title("Original Spectrum (log|FFT|)", fontsize=14)
    axes[spectrum_row,0].axis("off")
    
    # Add bilinear baseline spectrum (skip this column for now - not meaningful for full image)
    axes[spectrum_row,1].axis("off")
    axes[spectrum_row,1].text(0.5, 0.5, "Bilinear\n(Full Image)", ha='center', va='center', 
                              transform=axes[spectrum_row,1].transAxes, fontsize=12)
    
    recon_ffts = {}
    for i, method in enumerate(methods):
        recon_fft = compute_fft_spectrum(reconstructions[method])
        recon_ffts[method] = recon_fft
        axes[spectrum_row,i+2].imshow(recon_fft, cmap='magma')  # +2 to account for original and bilinear columns
        axes[spectrum_row,i+2].set_title(f"{method} Spectrum", fontsize=14)
        axes[spectrum_row,i+2].axis("off")

    # Last row: Radial power spectra
    radial_row = spectrum_row + 1
    orig_radial = compute_radial_power_spectrum(orig_fft)
    axes[radial_row,0].plot(orig_radial, label='Original', color='black', linewidth=2)
    axes[radial_row,0].set_title("Radial Power Spectrum\n(Original)", fontsize=14)
    axes[radial_row,0].set_xlabel('Frequency radius')
    axes[radial_row,0].set_ylabel('Mean log-magnitude')
    axes[radial_row,0].grid(True, alpha=0.3)
    
    # Skip bilinear column for radial spectrum (not meaningful for full image)
    axes[radial_row,1].axis("off")
    axes[radial_row,1].text(0.5, 0.5, "Bilinear\n(Full Image)", ha='center', va='center', 
                            transform=axes[radial_row,1].transAxes, fontsize=12)
    
    for i, method in enumerate(methods):
        recon_radial = compute_radial_power_spectrum(recon_ffts[method])
        axes[radial_row,i+2].plot(orig_radial, label='Original', color='black', linewidth=2)  # +2 for column offset
        axes[radial_row,i+2].plot(recon_radial, label=method, color='C'+str(i), linewidth=2)
        axes[radial_row,i+2].set_title(f"Radial Power Spectrum\n{method}", fontsize=14)
        axes[radial_row,i+2].set_xlabel('Frequency radius')
        axes[radial_row,i+2].set_ylabel('Mean log-magnitude')
        axes[radial_row,i+2].grid(True, alpha=0.3)
        axes[radial_row,i+2].legend(fontsize=10)

    plt.tight_layout()
    plt.show()

    # --- Overlayed Radial Spectra for All Methods ---
    plt.figure(figsize=(10,6))
    plt.plot(orig_radial, label='Original', color='black', linewidth=3)
    for i, method in enumerate(methods):
        recon_radial = compute_radial_power_spectrum(recon_ffts[method])
        plt.plot(recon_radial, label=method, linewidth=2)
    plt.title('Overlayed Radial Power Spectra (Spectral Bias)', fontsize=16)
    plt.xlabel('Frequency radius')
    plt.ylabel('Mean log-magnitude')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # --- Spectral Error Metrics ---
    print("\nSpectral Error (MSE in log-magnitude spectrum vs original):")
    for method in methods:
        mse = np.mean((recon_ffts[method] - orig_fft)**2)
        print(f"  {method:6s}: {mse:.6f}")

    # --- Super-Resolution Baseline Performance ---
    print(f"\n{'='*70}")
    print("SUPER-RESOLUTION PERFORMANCE COMPARISON (includes Bilinear+LPF baseline)")
    print(f"{'='*70}")
    
    # Calculate average PSNR across all crop sizes for each method and bilinear baseline
    sr_results = {}
    
    for crop_size in crop_sizes:
        crop_data = crops_data[crop_size]
        orig_crop_img = Image.fromarray((crop_data['orig'] * 255).astype(np.uint8))
        orig_crop_hr = np.array(orig_crop_img.resize((hr_size, hr_size), Image.LANCZOS)).astype(np.float32) / 255.0
        
        # Bilinear baseline
        bilinear_crop = crop_data['hr']['Bilinear+LPF']
        mse_bilinear = np.mean((orig_crop_hr - bilinear_crop) ** 2)
        psnr_bilinear = -10 * np.log10(mse_bilinear + 1e-8)
        
        if 'Bilinear+LPF' not in sr_results:
            sr_results['Bilinear+LPF'] = []
        sr_results['Bilinear+LPF'].append(psnr_bilinear)
        
        # INR methods
        for method in methods:
            hr_crop = crop_data['hr'][method]
            mse = np.mean((orig_crop_hr - hr_crop) ** 2)
            psnr = -10 * np.log10(mse + 1e-8)
            
            if method not in sr_results:
                sr_results[method] = []
            sr_results[method].append(psnr)
    
    print(f"{'Method':<12} {'Avg SR PSNR (dB)':<18} {'Crop Sizes Performance':<40}")
    print("-" * 70)
    
    # Sort by average performance
    avg_psnrs = {method: np.mean(psnrs) for method, psnrs in sr_results.items()}
    sorted_methods = sorted(avg_psnrs.keys(), key=lambda k: avg_psnrs[k], reverse=True)
    
    for method in sorted_methods:
        avg_psnr = avg_psnrs[method]
        crop_performance = [f"{psnr:.1f}" for psnr in sr_results[method]]
        crop_str = " | ".join([f"{crop_sizes[i]}×{crop_sizes[i]}: {crop_performance[i]}" for i in range(len(crop_sizes))])
        print(f"{method:<12} {avg_psnr:<18.2f} {crop_str}")
    
    best_sr_method = sorted_methods[0]
    print(f"\n🏆 BEST SUPER-RESOLUTION METHOD: {best_sr_method} with {avg_psnrs[best_sr_method]:.2f} dB average PSNR")
    print(f"{'='*70}")

    # --- Training curves (unchanged) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    for method in methods:
        losses = training_history[method]['losses']
        ax1.plot(losses, label=method, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    epochs_psnr = list(range(50, len(training_history['SIREN']['psnrs']) * 50 + 1, 50))
    for method in methods:
        psnrs = training_history[method]['psnrs']
        ax2.plot(epochs_psnr, psnrs, label=method, linewidth=2, marker='o', markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('PSNR (dB)', fontsize=12)
    ax2.set_title('PSNR Progress Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"\n{'='*70}")
    print("PERFORMANCE SUMMARY TABLE")
    print(f"{'='*70}")
    print(f"{'Method':<10} {'Final PSNR (dB)':<18} {'Final SSIM':<12} {'Relative Performance':<20}")
    print("-" * 70)
    best_psnr = max(final_results[method]['psnr'] for method in methods)
    for method in methods:
        psnr = final_results[method]['psnr']
        ssim_val = final_results[method].get('ssim', float('nan'))
        relative_perf = (psnr / best_psnr) * 100
        if np.isnan(ssim_val):
            ssim_str = "N/A"
        else:
            ssim_str = f"{ssim_val:.4f}"
        print(f"{method:<10} {psnr:<18.2f} {ssim_str:<12} {relative_perf:<20.1f}%")
    print(f"{'='*70}")

# -------- Main 2D INR Training --------
def main():
    device = get_device()
    print("Using device:", device)

    # Enable optimizations for CUDA if available
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")

    # Try to download the test image, but proceed with fallback if it fails
    download_success = True
    if not os.path.exists(IMAGE_PATH):
        download_success = download_file(CIRCLE_PATTERN_URL, IMAGE_PATH)

    # Load the image (will use fallback gradient if download failed)
    coords2d, rgb2d, shape2d = load_image_as_dataset(IMAGE_PATH, resize_to=(256,256))
    
    # Move tensors to device early
    coords2d = coords2d.to(device)
    rgb2d = rgb2d.to(device)
    
    # Run comparison of all methods
    EPOCHS_2D = 600
    final_results, reconstructions, training_history, models, model_weights_history = compare_inr_methods(
        coords2d, rgb2d, shape2d, device, epochs=EPOCHS_2D
    )

    # Print detailed analysis
    print("\n" + "="*70)
    print("DETAILED ANALYSIS")
    print("="*70)


    # Method descriptions
    method_descriptions = {
        'SIREN': 'Baseline SIREN (Sitzmann et al., 2020) - sine activations with standard initialization',
        'FM-SIREN': 'Frequency Modulated SIREN - per-neuron first-layer omega_k=(k/N)*omega0',
        'SIREN2': 'SIREN + WINNER initialization (target-aware noise in first two layers)',
        'FINER': 'FINER (Liu et al., 2024) - variable-periodic activation with learnable frequency & phase',
        'FM-FINER': 'Frequency Modulated FINER - per-neuron first-layer omega_k=(k/N)*omega0 within FINER activation',
        'HSIREN': 'H-SIREN - sin(w0 * sinh(x)) activation variant',
        'FM-HSIREN': 'Frequency Modulated H-SIREN - per-neuron first-layer omega_k=(k/N)*omega0 with sin(omega_k * sinh(x))',
        'H-HSIREN': 'Harmonized H-SIREN - coordinate-conditioned gating of second-layer frequencies',
        'GUASS': 'Gaussian MLP - exp(-x^2) activations',
        'WIRE': 'WIRE (Saragadam et al., 2023) - complex Gabor wavelets',
        'PEMLP': 'Positional Encoding MLP - positional encoding + ReLU layers',
        'KAN-RBF': 'KAN with Gaussian RBF kernels - Kolmogorov-Arnold representation using radial basis functions for fast high-frequency reconstruction'
    }
    for method, description in method_descriptions.items():
        if method in final_results:
            psnr = final_results[method]['psnr']
            ssim = final_results[method].get('ssim')
            print(f"\n{method}:")
            print(f"  Description: {description}")
            if ssim is not None:
                print(f"  Final PSNR: {psnr:.2f} dB | Final SSIM: {ssim:.4f}")
            else:
                print(f"  Final PSNR: {psnr:.2f} dB")

    # Find best method
    
    best_method = max(final_results.keys(), key=lambda k: final_results[k]['psnr'])
    best_psnr = final_results[best_method]['psnr']

    print(f"\n🏆 BEST METHOD: {best_method} with {best_psnr:.2f} dB PSNR")

    # Clean up GPU memory
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        print("\nGPU memory cleaned up")

    return final_results, reconstructions, training_history, models, model_weights_history

if __name__ == "__main__":
    a,b,c,models,model_history=main()
