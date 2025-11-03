# Implicit Neural Representation (INR) curve fitting with both ReLU and SIREN networks.
# - Implements both ReLU and SIREN architectures for 1D function fitting
# - No external data required; edit the CONFIG block to use your own options.
# - Produces plots and table of predictions at new (interpolation) points.
# - Saves figures and a CSV of new-point predictions.

import numpy as np
import matplotlib.pyplot as plt
import math
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, Tuple

import torch
import torch.nn as nn
import numpy as np

class BSplineBasis(nn.Module):
    def __init__(self, num_basis=64, degree=3):
        super().__init__()
        self.num_basis = num_basis
        self.degree = degree
        # Initialize knot points for B-spline basis
        self.knots = nn.Parameter(torch.linspace(-1, 1, num_basis + degree + 1))
        
    def cox_de_boor(self, x, i, k):
        if k == 0:
            return ((x >= self.knots[i]) & (x < self.knots[i+1])).float()
        
        denom1 = self.knots[i+k] - self.knots[i]
        term1 = 0 if denom1 == 0 else (x - self.knots[i]) / denom1 * self.cox_de_boor(x, i, k-1)
        
        denom2 = self.knots[i+k+1] - self.knots[i+1]
        term2 = 0 if denom2 == 0 else (self.knots[i+k+1] - x) / denom2 * self.cox_de_boor(x, i+1, k-1)
        
        return term1 + term2
        
    def forward(self, x):
        # Compute B-spline basis functions
        basis_values = torch.stack([self.cox_de_boor(x, i, self.degree) 
                                  for i in range(self.num_basis)], dim=-1)
        return basis_values

class InnerFunction(nn.Module):
    def __init__(self, input_dim, num_basis=64):
        super().__init__()
        self.input_dim = input_dim
        self.basis = BSplineBasis(num_basis=num_basis)
        # Learnable parameters for the inner functions
        self.weights = nn.Parameter(torch.randn(input_dim, num_basis))
        
    def forward(self, x):
        # x shape: (batch_size, input_dim)
        basis_values = self.basis(x)  # (batch_size, input_dim, num_basis)
        # Combine basis functions with weights
        return torch.einsum('bij,ij->bi', basis_values, self.weights)

class OuterFunction(nn.Module):
    def __init__(self, input_dim, num_basis=32):
        super().__init__()
        self.input_dim = input_dim
        self.basis = BSplineBasis(num_basis=num_basis)
        # Learnable parameters for the outer function
        self.weights = nn.Parameter(torch.randn(num_basis))
        
    def forward(self, x):
        # x shape: (batch_size,)
        basis_values = self.basis(x)  # (batch_size, num_basis)
        return torch.matmul(basis_values, self.weights)

class KANetwork(nn.Module):
    """
    Implementation of Kolmogorov-Arnold Network based on the representation theorem.
    The network approximates any continuous multivariate function using compositions
    of univariate functions as specified by Kolmogorov's theorem.
    """
    def __init__(self, input_dim=1, num_inner_basis=64, num_outer_basis=32):
        super().__init__()
        self.input_dim = input_dim
        
        # Create 2n+1 inner functions (ψ) as specified by the theorem
        self.inner_functions = nn.ModuleList([
            InnerFunction(input_dim, num_basis=num_inner_basis)
            for _ in range(2 * input_dim + 1)
        ])
        
        # Create outer functions (g) for each dimension
        self.outer_functions = nn.ModuleList([
            OuterFunction(input_dim, num_basis=num_outer_basis)
            for _ in range(input_dim)
        ])
        
    def forward(self, x):
        # Apply inner functions
        inner_outputs = []
        for inner_fn in self.inner_functions:
            inner_outputs.append(inner_fn(x))
        inner_outputs = torch.stack(inner_outputs, dim=1)
        
        # Apply outer functions and sum
        outer_outputs = []
        for i, outer_fn in enumerate(self.outer_functions):
            outer_outputs.append(outer_fn(inner_outputs[:, i]))
        
        # Sum the outputs as per Kolmogorov's theorem
        return sum(outer_outputs)
# =========================
# Network Architectures
# =========================
class ReluNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1):
        super().__init__()
        
        layers = []
        # First layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)

class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                          1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                          np.sqrt(6 / self.in_features) / self.omega_0)
                
    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))

class SirenNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, omega_0=30):
        super().__init__()
        
        layers = []
        # First layer
        layers.append(SineLayer(input_dim, hidden_dim, is_first=True, omega_0=omega_0))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(SineLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0))
            
        # Output layer - regular linear layer
        final_linear = nn.Linear(hidden_dim, output_dim)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_dim) / omega_0, 
                                       np.sqrt(6 / hidden_dim) / omega_0)
        layers.append(final_linear)
            
        self.net = nn.Sequential(*layers)
            
    def forward(self, x):
        return self.net(x)

# FINER Network
class FinerLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30, first_bias_scale=None, scale_req_grad=False):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.scale_req_grad = scale_req_grad
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.first_bias_scale = first_bias_scale
        self.init_weights()
        if is_first and first_bias_scale is not None:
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
            self.linear.bias.uniform_(-self.first_bias_scale, 
                                    self.first_bias_scale)

    def generate_scale(self, x):
        if self.scale_req_grad:
            scale = torch.abs(self.linear(x)) + 1
        else:
            with torch.no_grad():
                scale = torch.abs(self.linear(x)) + 1
        return scale
        
    def forward(self, input):
        scale = self.generate_scale(input)
        return torch.sin(self.omega_0 * scale * self.linear(input))

class FinerNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, first_omega_0=30, hidden_omega_0=30.0, bias=True, first_bias_scale=None, scale_req_grad=False):
        super().__init__()
        layers = []
        # First layer
        layers.append(FinerLayer(input_dim, hidden_dim, bias=bias, is_first=True, 
                               omega_0=first_omega_0, first_bias_scale=first_bias_scale, 
                               scale_req_grad=scale_req_grad))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(FinerLayer(hidden_dim, hidden_dim, bias=bias, is_first=False, 
                                   omega_0=hidden_omega_0, scale_req_grad=scale_req_grad))
            
        # Output layer - regular linear layer
        final_linear = nn.Linear(hidden_dim, output_dim)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_dim) / hidden_omega_0, 
                                       np.sqrt(6 / hidden_dim) / hidden_omega_0)
        layers.append(final_linear)
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

# HSiren Network
class HSirenLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30, first_bias_scale=None):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.first_bias_scale = first_bias_scale
        
        self.init_weights()
        if is_first and first_bias_scale is not None:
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
            self.linear.bias.uniform_(-self.first_bias_scale, 
                                    self.first_bias_scale)
    
    def forward(self, input):
        return torch.sin(self.omega_0 * torch.sinh(self.linear(input)))

class HSirenNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, first_omega_0=30, hidden_omega_0=30.0, bias=True, first_bias_scale=None):
        super().__init__()
        
        layers = []
        # First layer
        layers.append(HSirenLayer(input_dim, hidden_dim, bias=bias, is_first=True, 
                                omega_0=first_omega_0, first_bias_scale=first_bias_scale))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(HSirenLayer(hidden_dim, hidden_dim, bias=bias, is_first=False, 
                                    omega_0=hidden_omega_0))
            
        # Output layer - regular linear layer
        final_linear = nn.Linear(hidden_dim, output_dim)
        with torch.no_grad():
            final_linear.weight.uniform_(-np.sqrt(6 / hidden_dim) / hidden_omega_0, 
                                       np.sqrt(6 / hidden_dim) / hidden_omega_0)
        layers.append(final_linear)
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

# Gauss Network
class GaussLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, scale=30.0):
        super().__init__()
        self.scale = scale
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        
    def forward(self, input):
        return torch.exp(-self.scale * self.linear(input)**2)
    
class GaussNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, scale=10.0):
        super().__init__()
        
        layers = []
        # First layer
        layers.append(GaussLayer(input_dim, hidden_dim, scale=scale))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(GaussLayer(hidden_dim, hidden_dim, scale=scale))
            
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

# WIRE Network (Complex Gabor)
class ComplexGaborLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega0=10.0, sigma0=40.0, trainable=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.omega0 = omega0
        self.sigma0 = sigma0
        self.bias = bias
        self.trainable = trainable

        # Initialize real and imaginary weights
        self.weights_real = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weights_imag = nn.Parameter(torch.Tensor(out_features, in_features))
        
        if bias:
            self.bias_real = nn.Parameter(torch.Tensor(out_features))
            self.bias_imag = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias_real', None)
            self.register_parameter('bias_imag', None)
        
        self.reset_parameters()

    def reset_parameters(self):
        # Use standard initialization
        nn.init.normal_(self.weights_real, 0, 0.02)
        nn.init.normal_(self.weights_imag, 0, 0.02)
        if self.bias:
            nn.init.normal_(self.bias_real, 0, 0.02)
            nn.init.normal_(self.bias_imag, 0, 0.02)
        
    def forward(self, input):
        real = torch.mm(input, self.weights_real.t())
        imag = torch.mm(input, self.weights_imag.t())
        if self.bias:
            real = real + self.bias_real
            imag = imag + self.bias_imag
        return torch.exp(-self.sigma0 * (real**2 + imag**2)) * torch.cos(self.omega0 * real)
    
class WireNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, first_omega_0=20, hidden_omega_0=30, scale=0.1):
        super().__init__()
        
        self.in_features = input_dim
        self.gabor_layers = nn.ModuleList()
        
        # First layer
        self.gabor_layers.append(
            ComplexGaborLayer(input_dim, hidden_dim, omega0=first_omega_0, sigma0=scale)
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.gabor_layers.append(
                ComplexGaborLayer(hidden_dim, hidden_dim, omega0=hidden_omega_0, sigma0=scale)
            )
            
        # Output layer
        self.final = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, coords):
        x = coords
        for layer in self.gabor_layers:
            x = layer(x)
        return self.final(x)

# PEMLP Network (Positional Encoding MLP)
class PositionalEncoding(nn.Module):
    def __init__(self, in_channels, N_freqs, logscale=True):
        super().__init__()
        self.N_freqs = N_freqs
        self.in_channels = in_channels
        self.funcs = [torch.sin, torch.cos]
        self.out_channels = in_channels * (len(self.funcs) * N_freqs)

        if logscale:
            self.freq_bands = 2**torch.linspace(0, N_freqs-1, N_freqs)
        else:
            self.freq_bands = torch.linspace(1, 2**(N_freqs-1), N_freqs)

    def forward(self, x):
        out = []
        for freq in self.freq_bands:
            for func in self.funcs:
                out += [func(freq * x)]
        return torch.cat(out, -1)

class PEMLPNetwork(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=4, output_dim=1, N_freqs=10):
        super().__init__()
        
        self.positional_encoding = PositionalEncoding(
            in_channels=input_dim,
            N_freqs=N_freqs,
            logscale=True
        )
        
        pe_dim = self.positional_encoding.out_channels
        layers = []
        
        # First layer after PE
        layers.append(nn.Linear(pe_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            
        # Output layer
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.positional_encoding(x)
        return self.net(x)

# =========================
# Training and Inference
# =========================
def train_inr(
    model,
    x_train,
    y_train,
    num_epochs=5000,
    lr=1e-4,
    use_ttv_loss=False,
    ttv_alpha=1e-3,
    ttv_warmup_epochs=1000,
):
    """Train the INR model with optional Total Variation (TTV) regularization."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Convert to torch tensors if not already
    if not isinstance(x_train, torch.Tensor):
        x_train = torch.FloatTensor(x_train)
    if not isinstance(y_train, torch.Tensor):
        y_train = torch.FloatTensor(y_train)
    
    # Reshape inputs to (N, 1)
    if x_train.dim() == 1:
        x_train = x_train.view(-1, 1)
    if y_train.dim() == 1:
        y_train = y_train.view(-1, 1)
    
    # Keep detached copies for each iteration
    x_train_base = x_train.detach()
    y_train = y_train.detach()
    
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        
        # Clone inputs with gradients enabled only when TTV is active
        requires_grad = use_ttv_loss and ttv_alpha > 0
        x_batch = x_train_base.clone().requires_grad_(requires_grad)
        y_pred = model(x_batch)
        
        data_loss = criterion(y_pred, y_train)
        total_loss = data_loss
        
        current_ttv_weight = 0.0
        if requires_grad:
            grad_outputs = torch.ones_like(y_pred)
            jacobian = torch.autograd.grad(
                outputs=y_pred,
                inputs=x_batch,
                grad_outputs=grad_outputs,
                create_graph=True,
            )[0]
            ttv_loss = jacobian.abs().mean()
            if ttv_warmup_epochs <= 0:
                current_ttv_weight = ttv_alpha
            elif ttv_warmup_epochs <= 1:
                current_ttv_weight = ttv_alpha
            else:
                warmup_steps = float(ttv_warmup_epochs - 1)
                progress = min(1.0, epoch / warmup_steps)
                current_ttv_weight = ttv_alpha * progress
            total_loss = total_loss + current_ttv_weight * ttv_loss
        else:
            ttv_loss = torch.tensor(0.0, device=y_train.device, dtype=y_train.dtype)
        
        total_loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 1000 == 0:
            if requires_grad:
                print(
                    f'Epoch [{epoch+1}/{num_epochs}], Loss: {data_loss.item():.6f}, '
                    f'TTV: {ttv_loss.item():.6f}, weight: {current_ttv_weight:.6f}'
                )
            else:
                print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {data_loss.item():.6f}')
    
    return model

def predict_inr(model, x_new):
    """Make predictions using the trained INR model."""
    model.eval()
    with torch.no_grad():
        if not isinstance(x_new, torch.Tensor):
            x_new = torch.FloatTensor(x_new)
        if x_new.dim() == 1:
            x_new = x_new.view(-1, 1)
        y_pred = model(x_new)
        return y_pred.numpy().ravel()

# =========================
# CONFIG (Edit this block)
# =========================
CONFIG: Dict = {
    # Training data generation
    "num_train_points": 30,         # Number of training points to sample
    "sampling_method": "random",    # "random" or "uniform"
    "target_function": "lowhigh",   # "sin2pi" or "complex" or "lowhigh"
    "noise_level": 0.001,          # Standard deviation of Gaussian noise to add
    
    # Network architecture
    "model_type": "all",          # "relu", "siren", "finer", "hsiren", "gauss", "wire", "pemlp", or "all"
    "hidden_dim": 64,              # Number of hidden units per layer
    "num_layers": 4,               # Total number of layers including input and output
    "omega_0": 30.0,              # Base frequency for sine-based networks
    
    # Model-specific parameters
    "finer_first_bias_scale": 6.0, # First layer bias scale for FINER
    "wire_scale": 0.1,            # Scale parameter for WIRE network
    "pemlp_freqs": 10,            # Number of frequencies for positional encoding
    
    # Training options
    "num_epochs": 5000,           # Number of training epochs
    "learning_rate": 1e-4,        # Learning rate for Adam optimizer
    "batch_size": 32,             # Mini-batch size for training (or None for full batch)
    "use_ttv_loss": True,         # Apply Total Variation regularization on the model output
    "ttv_alpha": 1e-3,            # Maximum weight for the TTV regularization term
    "ttv_warmup_epochs": 1000,    # Number of epochs to reach full TTV weight (linear schedule)
    
    # Visualization / domain
    "domain": (0.0, 1.0),          # Plot domain [min, max]
    "num_plot_points": 400,        # Resolution of the plotted curve
    
    # Predictions at new points (interpolation targets)
    "new_points": "grid",          # "grid" or array of points
    "num_new_grid_points": 30,     # Used only if new_points == "grid"

    # File outputs
    "save_relu_path": "relu_fit.png",
    "save_siren_path": "siren_fit.png",
    "save_newpoint_csv_path": "inr_predictions.csv",
}

# =========================
# Data Generation
# =========================
def target_function(x: np.ndarray, fn_type: str = "lowhigh") -> np.ndarray:
    if fn_type == "sin2pi":
        return np.sin(2 * np.pi * x)
    elif fn_type == "complex":
        return 0.5 * np.sin(4 * np.pi * x) + 0.2 * np.cos(16 * np.pi * x)
    elif fn_type == "lowhigh":
        # Low frequency for x in [0, 0.2], ultra high frequency for x > 0.2
        x = np.asarray(x)
        y = np.zeros_like(x)
        mask_low = x <= 0.2
        mask_high = x > 0.2
        y[mask_low] = np.sin(3 * np.pi * x[mask_low])
        y[mask_high] = np.sin(100 * np.pi * x[mask_high])
        return y
    else:
        raise ValueError(f"Unknown target function: {fn_type}")

def generate_training_data(config: Dict) -> Tuple[np.ndarray, np.ndarray]:
    domain = config["domain"]
    n_points = config["num_train_points"]
    method = config["sampling_method"]
    
    if method == "uniform":
        x = np.linspace(domain[0], domain[1], n_points)
    elif method == "random":
        x = np.random.uniform(domain[0], domain[1], n_points)
        x = np.sort(x)  # Sort for better visualization
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    
    # Generate clean targets
    y = target_function(x, config["target_function"])
    
    # Add noise if specified
    if config["noise_level"] > 0:
        noise = np.random.normal(0, config["noise_level"], size=y.shape)
        y = y + noise
    
    return x, y

def train_and_visualize_model(model_type: str, x_train: np.ndarray, y_train: np.ndarray, config: Dict, model_fn=None):
    """Train and visualize any of the INR models."""
    # Create the model
    model = model_fn()
    save_path = f"inr_{model_type}_fit.png"
    
    # Train the model
    model = train_inr(
        model,
        x_train,
        y_train,
        num_epochs=config["num_epochs"],
        lr=config["learning_rate"],
        use_ttv_loss=config.get("use_ttv_loss", False),
        ttv_alpha=config.get("ttv_alpha", 0.0),
        ttv_warmup_epochs=config.get("ttv_warmup_epochs", 0),
    )
    
    # Generate points for visualization
    xx_true = np.linspace(config["domain"][0], config["domain"][1], 1000)
    yy_true = target_function(xx_true, config["target_function"])
    
    xmin, xmax = config["domain"]
    xx = np.linspace(xmin, xmax, config["num_plot_points"])
    yy = predict_inr(model, xx)

    # Create new points for prediction
    if isinstance(config["new_points"], str) and config["new_points"].lower() == "grid":
        new_x = np.linspace(xmin, xmax, config["num_new_grid_points"])
    else:
        new_x = np.asarray(config["new_points"], dtype=float)
    new_y = predict_inr(model, new_x)
    
    # Compute RMSE
    rmse = np.sqrt(np.mean((predict_inr(model, xx_true) - yy_true) ** 2))
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(xx_true, yy_true, '--', color='gray', alpha=0.5, label='True function')
    plt.plot(xx, yy, label=f"{model_type.upper()} INR fit")
    plt.scatter(x_train, y_train, s=60, label="Training points", alpha=0.6)
    plt.scatter(new_x, new_y, marker="x", s=80, label="Predictions at new points")
    
    plt.title(f"{model_type.upper()} INR Fit (RMSE: {rmse:.4f}, hidden_dim={config['hidden_dim']}, layers={config['num_layers']})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(loc="best")
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    
    return model, new_x, new_y, rmse

# =========================
# Main Execution
# =========================
if __name__ == "__main__":
    # Generate training data
    x_train, y_train = generate_training_data(CONFIG)

    models = {}
    predictions = {}
    rmse_values = {}
    
    model_configs = {
        'relu': lambda: ReluNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"]),
        'siren': lambda: SirenNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"], omega_0=CONFIG["omega_0"]),
        'finer': lambda: FinerNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"],
                                    first_omega_0=CONFIG["omega_0"], hidden_omega_0=CONFIG["omega_0"],
                                    first_bias_scale=CONFIG["finer_first_bias_scale"]),
        'hsiren': lambda: HSirenNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"],
                                      first_omega_0=CONFIG["omega_0"], hidden_omega_0=CONFIG["omega_0"]),
        'gauss': lambda: GaussNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"], scale=6.0),
        'wire': lambda: WireNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"],
                                  first_omega_0=CONFIG["omega_0"], scale=CONFIG["wire_scale"]),
        'pemlp': lambda: PEMLPNetwork(input_dim=1, hidden_dim=CONFIG["hidden_dim"], num_layers=CONFIG["num_layers"],
                                    N_freqs=CONFIG["pemlp_freqs"]),
        'ka': lambda: KANetwork(input_dim=1, num_inner_basis=64, num_outer_basis=32)
    }

    if CONFIG["model_type"] == "all":
        model_types = list(model_configs.keys())
    else:
        model_types = [CONFIG["model_type"]]
        
    for model_type in model_types:
        if model_type in model_configs:
            print(f"\nTraining {model_type.upper()} INR model...")
            models[model_type], new_x, predictions[model_type], rmse_values[model_type] = \
            train_and_visualize_model(model_type, x_train, y_train, CONFIG, model_configs[model_type])

    # Output table for new points
    df_data = {"x_new": new_x}
    for model_type in model_types:
        if model_type in predictions:
            df_data[f"y_pred_{model_type}"] = predictions[model_type]

    df_new = pd.DataFrame(df_data).sort_values("x_new").reset_index(drop=True)
    df_new.to_csv(CONFIG["save_newpoint_csv_path"], index=False)

    # Display statistics
    print(f"\nInterpolation Performance:")
    for model_type, rmse in rmse_values.items():
        print(f"{model_type.upper()} RMSE: {rmse:.6f}")

    print(f"\nNumber of training points: {len(x_train)}")
    print(f"\nFiles saved:")
    if "relu" in models:
        print("ReLU figure saved to:", CONFIG["save_relu_path"])
    if "siren" in models:
        print("SIREN figure saved to:", CONFIG["save_siren_path"])
    print("Predictions CSV saved to:", CONFIG["save_newpoint_csv_path"])
