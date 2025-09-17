import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from scipy.optimize import minimize_scalar
from tqdm import tqdm

import numpy as np

import matplotlib.pyplot as plt

# ========================================
# Linear Encoder
# ========================================
def ridgeMML(Y, X, recenter=True, lambdas=None):
    """
    Ridge regression with Marginal Maximum Likelihood estimation of lambdas.
    Implements Karabatsos 2017 with smoothing and adaptive step size.

    Args:
        Y (torch.Tensor): (n_samples, n_targets) response matrix
        X (torch.Tensor): (n_samples, n_features) design matrix
        recenter (bool): Whether to center X and Y at zero
        lambdas (torch.Tensor or None): Predefined lambdas (optional)

    Returns:
        lambdas (torch.Tensor): Optimal Ridge parameters per target
        betas (torch.Tensor): Regression coefficients
        failures (torch.BoolTensor): Convergence failures per target

    Source: "Marginal maximum likelihood estimation methods for the tuning
    parameters of ridge, power ridge, and generalized ridge regression" by G
    Karabatsos, Communications in Statistics -- Simulation and Computation,
    2017. Page 6.
    http://www.tandfonline.com/doi/pdf/10.1080/03610918.2017.1321119

    Written by Matt Kaufman, 2018. mattkaufman@uchicago.edu
    Converted from Matlab to PyTorch by Alon Saguy, 2025. as7709@columbia.edu
    """

    device = Y.device
    n_samples, n_features = X.shape
    n_targets = Y.shape[1]

    assert X.shape[0] == Y.shape[0]

    if lambdas is None:
        computeL = True
    else:
        computeL = False

    # Ensure Y is zero-mean
    if recenter or computeL:
        Y_mean = Y.mean(dim=0)
        Yc = Y - Y_mean
    else:
        Yc = Y.clone()

    X_std = X.std(dim=0).clamp(min=1e-8)

    # Renorm (Z-score)
    if computeL or recenter:
        X_mean = X.mean(dim=0)
        Xs = (X - X_mean) / X_std
        Xs = torch.nan_to_num(Xs)
    else:
        Xs = X

    # Optimize lambda
    failures = torch.zeros(n_targets, dtype=torch.bool, device=device)

    if computeL:
        lambdas = torch.zeros(n_targets, device=device)

        # SVD the predictors
        U, S, V = torch.linalg.svd(Xs, full_matrices=False)

        # Find the valid singular values of X, compute d and alpha
        p = V.shape[1]
        d = S

        # Find the number of good singular values. Ensure numerical stability.
        q = torch.sum(d > torch.finfo(U.dtype).eps * max(X.shape) * d[0]).to(device)

        d2 = d ** 2

        # Equation 1
        # Eliminated the diag(1 / d2) term: it gets cancelled later and only adds
        # numerical instability (since later elements of d may be tiny).
        alpha = (U.T @ Yc) * S.view(-1, 1)
        alpha2 = alpha ** 2

        # Compute variance of Y
        # In equation 19,this shows as y'y
        Y_var = torch.sum(Yc ** 2, dim=0)

        for i in range(n_targets):
            lam, fail = _ridge_mml_one_y(q.item(), d2.cpu().numpy(), n_samples, Y_var[i].item(), alpha2[:, i].cpu().numpy())
            lambdas[i] = lam
            failures[i] = fail
    else:
        p = X.shape[1]

    if not recenter:
        # Restore the means of X and Y (but don't rescale)
        if computeL:
            Yc = Yc + Y_mean
            Xs = Xs * X_std + X_mean

        # Augment X with a column of ones, to allow for a non-zero intercept
        # (offset). This is what we'll use for regression, without a penalty on
        # the intercept column.
        Xs_aug = torch.cat([torch.ones(n_samples, 1, device=device), Xs], dim=1)

        XtX = torch.matmul(Xs_aug.T, Xs_aug)

        # Prep penalty matrix
        ep = torch.eye(p + 1, device=device)
        ep[0, 0] = 0 # No penalty for intercept column
    else:
        # You would think you could compute X'X more efficiently as VSSV', but
        # this is numerically unstable and can alter results slightly. Oh well.
        # XTX = V * (V' ** d2)
        XtX = torch.matmul(Xs.T, Xs)

        # Prep penalty matrix
        ep = torch.eye(p, device=device)

        # For renorming the betas
        renorm = X_std

    # Compute X' * Y all at once, again for speed
    XtY = torch.matmul(Xs_aug.T if not recenter else Xs.T, Yc)
    betas_out = torch.empty((XtX.shape[0], n_targets), device=device)

    for i in range(n_targets):
        XtX_reg = XtX + lambdas[i] * ep
        beta_scaled = torch.linalg.solve(XtX_reg, XtY[:, i])
        if recenter:
            beta = beta_scaled / renorm
        else:
            beta = beta_scaled
        betas_out[:, i] = beta

    betas_out = torch.nan_to_num(betas_out)

    return lambdas, betas_out, failures

def _ridge_mml_one_y(q, d2, n, Y_var, alpha2):
    """Compute the lambda for one column of Y"""

    # Width of smoothing kernel to use when dealing with large lambda
    smooth = 7

    # Value of lambda at which to switch from step size 1/4 to step size L/stepDenom.
    # Value of stepSwitch must be >= smooth/4, and stepSwitch/stepDenom should
    # be >= 1/4.
    step_switch = 25
    step_denom = 100

    # Set up smoothing
    # These rolling buffers will hold the last few values, to average for smoothing
    sm_buffer = np.full(smooth, np.nan)
    test_vals = np.full(smooth, np.nan)

    # Evaluate the log likelihood of the data for increasing values of lambda
    # This is step 1 of the two-step algorithm at the bottom of page 6.
    # Basically, increment until we pass the peak. Here, I've added trying
    # small steps as normal, then switching over to using larger steps and
    # smoothing to combat local minima.

    # Loop through first few values of k before you apply smoothing.
    # Step size 1/4, as recommended by Karabatsos
    NLL = np.inf
    done = False

    for k in range(int(step_switch * 4) + 1):
        idx = k % smooth
        prev = NLL

        # Compute negative log likelihood of the data for this value of lambda
        lam = k / 4
        NLL = nll(lam, q, d2, n, Y_var, alpha2)

        # Add to smoothing buffer
        sm_buffer[idx] = NLL
        test_vals[idx] = lam

        # Check if we've passed the minimum
        if NLL > prev and k >= 2:
            min_lam = (k - 2) / 4
            max_lam = k / 4
            done = True
            break

    # If we haven't already hit the max likelihood, continue increasing lambda,
    # but now apply smoothing to try to reduce the impact of local minima that
    # occur when lambda is large

    # Also increase step size from 1/4 to L/stepDenom, for speed and robustness
    # to local minima
    if not done:
        lam = k / 4
        NLL = np.nanmean(sm_buffer)
        while True:
            lam += lam / step_denom
            idx = (idx + 1) % smooth
            prev = NLL

            # Compute negative log likelihood of the data for this value of lambda,
            # overwrite oldest value in the smoothing buffer
            sm_buffer[idx] = nll(lam, q, d2, n, Y_var, alpha2)
            test_vals[idx] = lam
            NLL = np.nanmean(sm_buffer)

            # Check if we've passed the minimum
            if NLL > prev:
                i_adj = (idx - (smooth - 1) // 2) % smooth
                max_lam = test_vals[i_adj]
                i_adj = (i_adj - 2) % smooth
                min_lam = test_vals[i_adj]
                break

    res = minimize_scalar(
        lambda lam: nll(lam, q, d2, n, Y_var, alpha2),
        bounds=(max(0, min_lam), max_lam),
        method='bounded',
        options={'disp': False}
    )
    return res.x, not res.success

def nll(lam, q, d2, n, Y_var, alpha2):
    """
    Mint an anonymous function with L as the only input parameter, with all
    the other terms determined by the data.

    Equation 19
    We've modified the math here to eliminate the d^2 term from both alpha
    (Equation 1, in main function) and here (Equation 19), because they
    cancel out and add numerical instability.
    """
    denom = lam + d2[:q]
    term1 = q * np.log(lam + 1e-12)
    term2 = np.sum(np.log(denom))
    term3 = n * np.log(Y_var - np.sum(alpha2[:q] / denom))
    return -(term1 - term2 - term3)

# ========================================
# MLP Encoder
# ========================================
class MultiTaskMLP(nn.Module):
    def __init__(self, input_dim, output_dims):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 10),
            nn.Dropout(0.2),
            nn.ELU()
        )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(10 + input_dim, 10),
                nn.ELU(),
                nn.Linear(10, 1)
            ) for _ in output_dims
        ])

    def forward(self, x):
        shared_out = self.shared(x)
        outputs = [head(torch.cat([shared_out, x], dim=-1)).squeeze(-1)
                   for head in self.heads]
        return outputs  # list of [batch_size]

def train_multitask(model,
                    dataloader,
                    val_loader,
                    num_epochs,
                    learning_rate,
                    device,
                    weight_decay=1e-4,
                    patience=3):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    criterion = nn.MSELoss()
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(num_epochs):
        print('learning rate:', optimizer.param_groups[0]['lr'])
        model.train()
        total_train_loss = 0.0
        for X_batch, Y_batch in tqdm(dataloader):
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = sum(criterion(preds[i], Y_batch[:, i]) for i in range(len(preds)))

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(dataloader.dataset)

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
                preds = model(X_batch)
                val_loss = sum(criterion(preds[i], Y_batch[:, i]) for i in range(len(preds)))
                total_val_loss += val_loss.item()
        avg_val_loss = total_val_loss / len(val_loader.dataset)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch+1}/{num_epochs} Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"======= Early stopping at epoch {epoch + 1} =======")
                break

    model.load_state_dict(best_model_state)

    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.legend()
    plt.title("Loss curves")
    plt.show()

    return model

def run_training(X_train,
                 Y_train,
                 X_val,
                 Y_val,
                 batch_size=128,
                 num_epochs=100,
                 lr=1e-3,
                 device='cuda'):
    input_dim = X_train.shape[1]
    output_dims = [1] * Y_train.shape[1]

    train_ds = TensorDataset(X_train, Y_train)
    val_ds = TensorDataset(X_val, Y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = MultiTaskMLP(input_dim, output_dims).to(device)
    trained_model = train_multitask(model, train_loader, val_loader, num_epochs, lr, device)
    torch.save(trained_model.state_dict(), 'mlp_model.pth')
    return trained_model

# ========================================
# Transformer Encoder
# ========================================
class SinusoidalChannelPosEncoding(nn.Module):
    def __init__(self, C, d_model):
        super().__init__()
        pe = torch.zeros(C, d_model)
        position = torch.arange(0, C, dtype=torch.float32).unsqueeze(1)           # [C,1]
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # [C, d_model]

    def forward(self, B):
        return self.pe.unsqueeze(0).expand(B, -1, -1)  # [B, C, d_model]

class TransformerEncoder(nn.Module):
    """
    Encoder:   X (B,C,275) -> per-channel latent (mu, logvar) of size latent_dim
    Decoder:   Z (B,C,latent_dim) -> X_hat (B,C,275)
    Ephys readout: use encoder's mu as the bottleneck prediction (shape [B,C,latent_dim])
    """
    def __init__(self, input_dim=275, latent_dim=30, hidden=256, nhead=8, nlayers_enc=4, dropout=0.1, max_channels=384):
        super().__init__()
        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.hidden     = hidden

        # Encoder: channel-wise embedding + transformer over channels
        self.enc_embed = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden)
        )
        self.pos_enc = SinusoidalChannelPosEncoding(max_channels, hidden)

        enc_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=nhead, dim_feedforward=4*hidden,
                                               dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers_enc)

        # Optional small layernorms help stability
        self.norm_enc = nn.LayerNorm(hidden)

        # Head to latent per channel
        self.pred_head = nn.Linear(hidden, latent_dim)

    def forward(self, x):
        """
        x: [B,C,275] -> z (all [B,C,latent_dim])
        """
        B, C, _ = x.shape
        h = self.enc_embed(x)                                  # [B,C,H]
        h = h + self.pos_enc(B)[:, :C, :]                      # [B,C,H]
        h = self.encoder(h)                                    # [B,C,H]
        h = self.norm_enc(h)
        z = self.pred_head(h)                                  # [B,C,latent_dim]
        return z

def transformer_encoder_train(
    model,
    train_loader,
    val_loader,
    epochs=50,
    lr=1e-3,
    weight_decay=1e-5,
    device=torch.device('cpu'),
    patience=10,
    delta=1e-4,
    model_path='transformer_encoder.pth',
):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float('inf')
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        sup_loss = []
        for x_sup, y_sup in train_loader:
            x_sup = x_sup.float().to(device)   # [B,C,275]
            y_sup = y_sup.float().to(device)   # [B,C,latent_dim]

            opt.zero_grad()
            z = model(x_sup)
            loss = F.mse_loss(z, y_sup)
            sup_loss.append(loss.item())
            loss.backward()
            opt.step()

        model.eval()
        val_sup = []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.float().to(device)
                y = y.float().to(device)
                z = model(x)
                loss = F.mse_loss(z, y)
                val_sup.append(loss.item())
        cur_val = float(np.mean(val_sup)) # Use just the supervised loss for validation

        # --- logging (train) ---
        print(f"Epoch {epoch} | Train sup={np.mean(sup_loss):.6f} | Val sup={cur_val:.6f}")

        # --- early stopping ---
        if cur_val < best_val - delta:
            best_val = cur_val
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), model_path)
        print(f"Best model saved to {model_path}")

    return model