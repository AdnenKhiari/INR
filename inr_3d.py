# ================================================================
# INR (Implicit Neural Representation) - 3D SDF Reconstruction
# - 3D SDF fitting (coords -> signed distance) for Thai statue mesh
# - SIREN neural networks for 3D coordinate mapping
# - Shell IOU metrics and Plotly 3D visualization (marching cubes)
# ================================================================

# -------- installs (safe to re-run) --------
# pip install trimesh shapely rtree scikit-image plotly requests torch numpy

# -------- imports --------
import os, math, numpy as np, torch
import plotly.graph_objects as go
import trimesh
from skimage.measure import marching_cubes
import requests
import gzip
import shutil

# -------- user paths (EDIT THESE) ----------
THAI_STATUE_URL = "https://graphics.stanford.edu/data/3Dscanrep/xyzrgb/xyzrgb_statuette.ply.gz"
MESH_PATH = "thai_statue.ply.gz"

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

def compute_shell_iou(pred_sdf, target_sdf, shell_thickness=0.02):
    """Compute Shell IOU for 3D SDF evaluation
    
    Args:
        pred_sdf: Predicted SDF values
        target_sdf: Target SDF values  
        shell_thickness: Thickness of the shell around the surface (default: 0.02)
    
    Returns:
        Shell IOU value
    """
    # Create shell masks (points near the surface)
    pred_shell = torch.abs(pred_sdf) <= shell_thickness
    target_shell = torch.abs(target_sdf) <= shell_thickness
    
    # Compute intersection and union
    intersection = torch.logical_and(pred_shell, target_shell).sum().float()
    union = torch.logical_or(pred_shell, target_shell).sum().float()
    
    if union == 0:
        return 1.0  # Perfect match if both have no shell points
    
    iou = intersection / union
    return iou.item()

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

# -------- positional encodings / models --------
class FourierFeatures(torch.nn.Module):
    def __init__(self, in_dim, num_frequencies=10, sigma=10.0):
        super().__init__()
        B = torch.randn(in_dim, num_frequencies, dtype=torch.float32) * sigma
        self.register_buffer("B", B)
    def forward(self, x):
        # Ensure x is on the same device as B
        x = x.to(self.B.device)
        x_proj = 2.0 * math.pi * x @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)

class SineLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, is_first=False, w0=30.0):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.is_first = is_first
        self.w0 = w0
        self._init()
    def _init(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1/self.linear.in_features, 1/self.linear.in_features)
            else:
                bound = (math.sqrt(6/self.linear.in_features) / self.w0)
                self.linear.weight.uniform_(-bound, bound)
    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))

class Siren(torch.nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, depth=5, w0=30.0):
        super().__init__()
        layers = [SineLayer(in_dim, hidden, is_first=True, w0=w0)]
        for _ in range(depth-2):
            layers.append(SineLayer(hidden, hidden, is_first=False, w0=w0))
        layers.append(torch.nn.Linear(hidden, out_dim))
        self.net = torch.nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FFN(torch.nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, depth=5, use_fourier=True, num_freq=10, sigma=10.0):
        super().__init__()
        self.enc = FourierFeatures(in_dim, num_frequencies=num_freq, sigma=sigma) if use_fourier else None
        enc_dim = (2*num_freq) if use_fourier else in_dim
        layers = [torch.nn.Linear(enc_dim, hidden), torch.nn.ReLU(inplace=True)]
        for _ in range(depth-2):
            layers += [torch.nn.Linear(hidden, hidden), torch.nn.ReLU(inplace=True)]
        layers += [torch.nn.Linear(hidden, out_dim)]
        self.net = torch.nn.Sequential(*layers)
    def forward(self, x):
        if self.enc is not None: x = self.enc(x)
        return self.net(x)

class GaussianLayer(torch.nn.Module):
    """Gaussian activation layer for 3D SDF reconstruction"""
    def __init__(self, in_features, out_features, is_first=False, scale=10.0):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.is_first = is_first
        self.scale = scale
        self._init()
    
    def _init(self):
        """Initialize weights using uniform distribution"""
        with torch.no_grad():
            if self.is_first:
                # For first layer, initialize weights to ensure good coverage
                self.linear.weight.uniform_(-1.0, 1.0)
            else:
                # For hidden layers, use standard initialization
                bound = np.sqrt(6.0 / self.linear.in_features)
                self.linear.weight.uniform_(-bound, bound)
    
    def forward(self, x):
        # Apply linear transformation then Gaussian activation: exp(-x²)
        linear_out = self.linear(x)
        if self.is_first:
            # Scale input for first layer to control frequency
            linear_out = linear_out * self.scale
        return torch.exp(-linear_out * linear_out)

class GARF3D(torch.nn.Module):
    """Gaussian Activated Radiance Fields adapted for 3D SDF reconstruction"""
    def __init__(self, in_dim, out_dim, hidden=256, depth=5, scale=10.0):
        super().__init__()
        layers = [GaussianLayer(in_dim, hidden, is_first=True, scale=scale)]
        for _ in range(depth-2):
            layers.append(GaussianLayer(hidden, hidden, is_first=False, scale=scale))
        # Final layer uses standard linear activation
        layers.append(torch.nn.Linear(hidden, out_dim))
        self.net = torch.nn.Sequential(*layers)
    
    def forward(self, x): 
        return self.net(x)

# -------- INR Trainer for 3D --------
class INRTrainer3D:
    def __init__(self, model, lr=1e-4, loss="l1", device=None):
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = torch.nn.MSELoss() if loss == "mse" else torch.nn.L1Loss()

    def train_epoch(self, x, y, bs=16384):
        self.model.train()
        total, n = 0.0, 0
        N = x.shape[0]
        x = x.to(self.device)
        y = y.to(self.device)
        for idx in batch_indices(N, bs=bs, shuffle=True, device=self.device):
            idx = idx.to(self.device)
            xb = x[idx]
            yb = y[idx]
            self.opt.zero_grad(set_to_none=True)
            pred = self.model(xb)
            loss = self.loss_fn(pred, yb)
            loss.backward()
            self.opt.step()
            total += loss.item()
            n += 1

            if self.device.type == 'cuda' and n % 100 == 0:
                torch.cuda.empty_cache()
        return total / max(n, 1)

    @torch.no_grad()
    def compute_metrics(self, x, y, shell_thickness=0.02):
        """Compute Shell IOU metrics for 3D SDF reconstruction"""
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
        shell_iou = compute_shell_iou(pred, y, shell_thickness=shell_thickness)
        return {"shell_iou": shell_iou}

# -------- 3D SDF sampling from mesh (with fallback sphere) --------
def sample_sdf_from_mesh(mesh_path, n_points=200_000, bbox_scale=1.1):
    if os.path.exists(mesh_path):
        mesh = trimesh.load(mesh_path, force='mesh')
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(tuple(mesh.dump()))
        print(f"Loaded mesh from {mesh_path}")
    else:
        # Fallback: sphere primitive
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        print("WARNING: MESH_PATH not found — using a sphere as fallback.")

    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) * 0.5
    extent = (bounds[1] - bounds[0]) * 0.5 * bbox_scale
    xyz = np.random.uniform(low=center-extent, high=center+extent, size=(n_points, 3)).astype(np.float32)

    # signed distance (requires watertight mesh; sphere primitive is fine)
    sdf = trimesh.proximity.signed_distance(mesh, xyz).astype(np.float32).reshape(-1, 1)

    print(f"Sampled {n_points} points for SDF training")
    print(f"SDF range: [{sdf.min():.4f}, {sdf.max():.4f}]")

    return {
        "xyz": torch.from_numpy(xyz),
        "sdf": torch.from_numpy(sdf),
        "center": center.astype(np.float32),
        "extent": extent.astype(np.float32),
    }

# -------- Main 3D INR Training --------
def main():
    device = get_device()
    print("Using device:", device)

    # Enable optimizations for CUDA if available
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")

    # Download Thai statue
    download_file(THAI_STATUE_URL, MESH_PATH)

    # Decompress the file if needed
    actual_mesh_path = MESH_PATH
    if MESH_PATH.endswith(".gz"):
        decompressed_path = MESH_PATH[:-3]  # Remove .gz extension
        if not os.path.exists(decompressed_path):
            print(f"Decompressing {MESH_PATH} to {decompressed_path}...")
            with gzip.open(MESH_PATH, 'rb') as f_in:
                with open(decompressed_path, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            print(f"Decompressed to {decompressed_path}")
        actual_mesh_path = decompressed_path

    # Sample SDF data
    sdf_data = sample_sdf_from_mesh(actual_mesh_path, n_points=250_000, bbox_scale=1.2)
    xyz = sdf_data["xyz"]
    sdf = sdf_data["sdf"]

    center = torch.from_numpy(sdf_data["center"]).to(device)
    extent = torch.from_numpy(sdf_data["extent"]).to(device)
    xyz_norm = ((xyz.to(device) - center) / extent)  # normalize box to ~[-1,1]^3
    sdf = sdf.to(device)

    # Create model and trainer
    net3d = Siren(in_dim=3, out_dim=1, hidden=256, depth=5, w0=30.0)
    trainer3d = INRTrainer3D(net3d, lr=1e-4, loss="l1", device=device)

    EPOCHS_3D = 500
    print("Starting 3D SDF fitting...")
    print(f"Training points: {xyz_norm.shape[0]}")
    
    for e in range(1, EPOCHS_3D+1):
        loss = trainer3d.train_epoch(xyz_norm, sdf, bs=16384)
        if e % 50 == 0:
            # Compute Shell IOU metric
            metrics = trainer3d.compute_metrics(xyz_norm, sdf, shell_thickness=0.02)
            shell_iou = metrics["shell_iou"]
            print(f"[3D] epoch {e:04d} | loss={loss:.6f} | Shell IOU={shell_iou:.4f}")
            # Clear CUDA cache after logging
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # Final 3D metrics
    print("\n=== Final 3D SDF Metrics ===")
    final_metrics_3d = trainer3d.compute_metrics(xyz_norm, sdf, shell_thickness=0.02)
    print(f"Final Shell IOU: {final_metrics_3d['shell_iou']:.4f}")

    # -------- extract isosurface via marching cubes and visualize --------
    res = 128  # trade-off: quality vs. speed/memory
    print(f"Generating {res}³ grid for marching cubes...")

    # Process in chunks to avoid memory issues on large grids
    chunk_size = 32768  # Adjust based on available memory
    total_points = res * res * res

    xs = torch.linspace(-1, 1, res, device=device)
    ys = torch.linspace(-1, 1, res, device=device)
    zs = torch.linspace(-1, 1, res, device=device)
    grid = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), dim=-1).reshape(-1,3)

    with torch.no_grad():
        sdf_pred = torch.zeros(total_points, device='cpu')  # Store on CPU to save GPU memory
        for i in range(0, total_points, chunk_size):
            end_idx = min(i + chunk_size, total_points)
            grid_chunk = grid[i:end_idx]
            pred_chunk = net3d(grid_chunk).cpu()
            sdf_pred[i:end_idx] = pred_chunk.squeeze()
            
            # Clear GPU cache periodically
            if device.type == 'cuda' and i % (chunk_size * 4) == 0:
                torch.cuda.empty_cache()
        
        sdf_pred = sdf_pred.numpy().reshape(res, res, res)

    grid_min = (-extent).cpu().numpy()
    grid_max = (extent).cpu().numpy()
    spacing = (
        (grid_max[0]-grid_min[0])/(sdf_pred.shape[0]-1),
        (grid_max[1]-grid_min[1])/(sdf_pred.shape[1]-1),
        (grid_max[2]-grid_min[2])/(sdf_pred.shape[2]-1),
    )
    
    print("Extracting isosurface with marching cubes...")
    verts, faces, normals, _ = marching_cubes(sdf_pred, level=0.0, spacing=spacing)
    verts = verts + np.array(grid_min)  # shift back to world coords

    print(f"Extracted {len(verts)} vertices and {len(faces)} faces")

    # Plotly mesh visualization
    i, j, k = faces.T
    fig = go.Figure(data=[go.Mesh3d(x=verts[:,0], y=verts[:,1], z=verts[:,2],
                                    i=i, j=j, k=k, opacity=1.0, flatshading=True)])
    fig.update_layout(
        title=f"Reconstructed 3D Surface (SDF=0) - Shell IOU: {final_metrics_3d['shell_iou']:.4f}", 
        scene=dict(aspectmode='data'),
        margin=dict(l=0,r=0,b=0,t=50)
    )
    fig.show()

    # Clean up GPU memory
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        print("GPU memory cleaned up")

    return verts, faces, final_metrics_3d

if __name__ == "__main__":
    main()