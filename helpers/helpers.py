import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
import time
from sklearn.metrics import f1_score
from models_ansatz.cache import clear_all_caches
from models_noisy.cache import clear_all_noisy_caches

def _get_model_device_dtype(model, fallback_device, fallback_dtype):
    try:
        p0 = next(model.parameters())
        return p0.device, p0.dtype
    except StopIteration:
        return fallback_device, fallback_dtype

def _align_xy_to_model(model, X, y, fallback_device=None):
    fallback_device = X.device if fallback_device is None else fallback_device
    model_device, model_dtype = _get_model_device_dtype(model, fallback_device, X.dtype)
    X = X.to(device=model_device, dtype=model_dtype)
    y = y.to(device=model_device, dtype=model_dtype)
    return X, y, model_device, model_dtype

def _align_encoded_to_model(encoded, model_device, model_dtype):
    # Encoded tensors may be complex (statevectors); don't force dtype cast in that case.
    encoded = encoded.to(device=model_device)
    if not encoded.is_complex() and encoded.dtype != model_dtype:
        encoded = encoded.to(dtype=model_dtype)
    return encoded

def _supports_encoded_inputs(model):
    return hasattr(model, 'encode_x') and hasattr(model, 'forward_encoded')

def load_data(filename, device, dtype=torch.float64):
    df = pd.read_csv(filename)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return torch.tensor(X, dtype=dtype).to(device), torch.tensor(y, dtype=dtype).to(device)

class BinaryHingeLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        # Targets must be in {-1, +1}
        loss = torch.mean(torch.clamp(1 - logits * targets, min=0))
        return loss

def get_criterion(loss_fn):
    loss_fn = loss_fn.lower()
    if 'bce' in loss_fn:
        return nn.BCEWithLogitsLoss()
    elif 'mse' in loss_fn:
        return nn.MSELoss()
    elif 'hinge' in loss_fn:
        return BinaryHingeLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_fn}")

def get_loss(loss_fn, criterion, y_hat, y_batch):
    loss_fn = loss_fn.lower()
    if 'bce' in loss_fn:
        return criterion(y_hat, (y_batch + 1) / 2)
    elif 'mse' in loss_fn and 'logits' in loss_fn:
        return criterion(torch.sigmoid(y_hat),  (y_batch + 1) / 2)
    elif 'mse' in loss_fn:
        return criterion(y_hat, y_batch )
    elif 'hinge' in loss_fn:
        return criterion(y_hat, y_batch)
    else:
        raise ValueError(f"Unknown loss function: {loss_fn}")

def train_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    device,
    epochs=1000,
    batch_size=100000,
    lr=0.01,
    verbose=True,
    early_stopping=False,
    check_every=10,
    patience=100,
    metric='accuracy',
    loss_fn='bce',
    loss_term=False,
    cache_inputs=None,
    timer=True,
    timer_every=10,
    **kwargs,
):
    optimizer = optim.Adam(model.parameters(), lr=lr)

    def _clear_caches():
        try:
            clear_all_caches()
        except Exception:
            pass
        try:
            clear_all_noisy_caches()
        except Exception:
            pass

    criterion = get_criterion(loss_fn)

    if early_stopping:
        best_perf = 0
        patience_counter = 0

    X_train, y_train, model_device, model_dtype = _align_xy_to_model(model, X_train, y_train, fallback_device=device)
    X_test, y_test, _, _ = _align_xy_to_model(model, X_test, y_test, fallback_device=model_device)

    # input caching
    if cache_inputs is None:
        # enable only when training is full-batch
        cache_inputs = bool(batch_size >= int(X_train.size(0)))

    supports_encoded = _supports_encoded_inputs(model)
    use_encoded = bool(cache_inputs) and supports_encoded
    psi_train = None
    psi_test = None
    if use_encoded:
        with torch.no_grad():
            t0 = time.perf_counter()
            encoded_train = model.encode_x(X_train)
            if isinstance(encoded_train, tuple):
                psi_train = tuple(_align_encoded_to_model(e.detach(), model_device, model_dtype) if isinstance(e, torch.Tensor) else e for e in encoded_train)
            else:
                psi_train = _align_encoded_to_model(encoded_train.detach(), model_device, model_dtype)
            t_train_enc = time.perf_counter() - t0

            t0 = time.perf_counter()
            encoded_test = model.encode_x(X_test)
            if isinstance(encoded_test, tuple):
                psi_test = tuple(_align_encoded_to_model(e.detach(), model_device, model_dtype) if isinstance(e, torch.Tensor) else e for e in encoded_test)
            else:
                psi_test = _align_encoded_to_model(encoded_test.detach(), model_device, model_dtype)
            t_test_enc = time.perf_counter() - t0

        if verbose and timer:
            print(f"encode_x: train {t_train_enc:.6f}s, test {t_test_enc:.6f}s")

    t_train0 = time.perf_counter() if timer else None

    for epoch in range(epochs):
        model.train()

        if use_encoded:
            # Full-batch cached inputs: shuffling has no effect on the epoch result.
            X_train_shuffled = X_train
            y_train_shuffled = y_train
            psi_train_shuffled = psi_train
        else:
            indices = torch.randperm(X_train.size(0), device=X_train.device)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]
            psi_train_shuffled = None

        for i in range(0, X_train_shuffled.size(0), batch_size):
            X_batch = X_train_shuffled[i : i + batch_size]
            y_batch = y_train_shuffled[i : i + batch_size]
            
            if use_encoded:
                psi_batch = psi_train_shuffled
            else:
                psi_batch = None

            optimizer.zero_grad()

            if use_encoded:
                y_hat = model.forward_encoded(psi_batch).squeeze()
            else:
                y_hat = model(X_batch).squeeze()
            loss = get_loss(loss_fn, criterion, y_hat, y_batch)
            #criterion(torch.sigmoid(y_hat), (y_batch + 1) / 2)#criterion(y_hat, y_batch)#criterion(y_hat, (y_batch + 1) / 2)# + 1e-5 * model.l1_loss()

            if loss_term:
                loss = loss + model.term_loss_regularizer(X_batch, y_batch)  # add model-specific term

            loss.backward()
            optimizer.step()

        if (epoch + 1) % check_every == 0:
            y_pred = test_model(model, X_test, y_test, verbose=False, psi_test=psi_test if use_encoded else None)
            predictions = (y_pred == y_test).float()
            if metric == 'accuracy':
                perf = predictions.mean().detach().cpu().item()
            elif metric == 'f1':
                perf = f1_score(y_test.cpu().numpy(), y_pred.cpu().numpy())
            else:
                raise ValueError("Invalid metric. Choose 'accuracy' or 'f1'.")
            if verbose:
                msg = f"epoch {epoch+1}, \t loss: {loss.item():.4f}, \t {metric}: {perf:.2f}"
                if timer and ((epoch + 1) % timer_every == 0):
                    msg += f", \t avg epoch time: {1000 * (time.perf_counter() - t_train0) / (epoch + 1):.3f} ms/epoch"
                print(msg)

            if early_stopping:
                if perf == 1:
                    if verbose:
                        print('Early stopping.')
                    _clear_caches()
                    return False
                # implement early stopping based on last performance
                if perf > best_perf:
                    best_perf = perf
                    patience_counter = 0
                else:
                    patience_counter += check_every
                    if patience_counter >= patience:
                        if verbose:
                            print('Early stopping.')
                        _clear_caches()
                        return False
    _clear_caches()
    return True

def test_model(model, X_test, y_test, verbose=False, psi_test=None):
    X_test, y_test, model_device, model_dtype = _align_xy_to_model(model, X_test, y_test)
    supports_encoded = _supports_encoded_inputs(model)
    if psi_test is not None:
        if isinstance(psi_test, tuple):
            # Align each tuple element
            psi_test = tuple(_align_encoded_to_model(e, model_device, model_dtype) if isinstance(e, torch.Tensor) else e for e in psi_test)
        else:
            psi_test = _align_encoded_to_model(psi_test, model_device, model_dtype)

    model.eval()
    with torch.no_grad():
        if psi_test is not None and supports_encoded:
            z = model.forward_encoded(psi_test).squeeze()
        else:
            z = model(X_test).squeeze()
        y_pred = torch.sign(z)
        y_pred[y_pred == 0] = -1
    if verbose:
        accuracy = (y_pred == y_test).float().mean().detach().cpu().item()
        print(f"accuracy: {accuracy:.2f}")
    return y_pred
