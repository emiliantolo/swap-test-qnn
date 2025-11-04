import torch
import torch.optim as optim
import torch.nn as nn
import pandas as pd
from sklearn.metrics import f1_score

def load_data(filename, device):
    df = pd.read_csv(filename)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return torch.tensor(X, dtype=torch.float32).to(device), torch.tensor(y, dtype=torch.float32).to(device)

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

def train_model(model, X_train, y_train, X_test, y_test, device, epochs=1000, batch_size=100000, lr=0.01, verbose=True, early_stopping=False, check_every=10, patience=100, metric='accuracy', loss_fn='bce', loss_term=False, **kwargs):
    optimizer = optim.Adam(model.parameters(), lr=lr)

    criterion = get_criterion(loss_fn)

    if early_stopping:
        best_perf = 0
        patience_counter = 0

    for epoch in range(epochs):
        model.train()

        indices = torch.randperm(X_train.size(0), device=device)  # Generate shuffled indices on the same device
        X_train = X_train[indices]
        y_train = y_train[indices]

        for i in range(0, X_train.size(0), batch_size):
            X_batch = X_train[i : i + batch_size]
            y_batch = y_train[i : i + batch_size]

            optimizer.zero_grad()

            y_hat = model(X_batch).squeeze()
            loss = get_loss(loss_fn, criterion, y_hat, y_batch)
            #criterion(torch.sigmoid(y_hat), (y_batch + 1) / 2)#criterion(y_hat, y_batch)#criterion(y_hat, (y_batch + 1) / 2)# + 1e-5 * model.l1_loss()

            if loss_term:
                loss = loss + model.term_loss_regularizer(X_batch, y_batch)  # add model-specific term

            loss.backward()
            optimizer.step()

        if (epoch + 1) % check_every == 0:
            y_pred = test_model(model, X_test, y_test, verbose=False)
            predictions = (y_pred == y_test).float()
            if metric == 'accuracy':
                perf = predictions.mean().detach().cpu().item()
            elif metric == 'f1':
                perf = f1_score(y_test.cpu().numpy(), y_pred.cpu().numpy())
            else:
                raise ValueError("Invalid metric. Choose 'accuracy' or 'f1'.")
            if verbose:
                print(f"epoch {epoch+1}, \t loss: {loss.item():.4f}, \t {metric}: {perf:.2f}")

            if early_stopping:
                if perf == 1:
                    if verbose:
                        print('Early stopping.')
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
                        return False
    return True

def test_model(model, X_test, y_test, verbose=False):
    model.eval()
    with torch.no_grad():
        z = model(X_test).squeeze()
        y_pred = torch.sign(z)
        y_pred[y_pred == 0] = -1
    if verbose:
        accuracy = (y_pred == y_test).float().mean().detach().cpu().item()
        print(f"accuracy: {accuracy:.2f}")
    return y_pred
