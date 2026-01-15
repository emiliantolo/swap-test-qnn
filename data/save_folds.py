import torch
import argparse
import os
import pandas as pd
from sklearn.model_selection import KFold

def load_data(filename, device):
    df = pd.read_csv(filename)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return torch.tensor(X, dtype=torch.float32).to(device), torch.tensor(y, dtype=torch.float32).to(device)

def save_fold_data(dataset_name, fold, X_train, y_train, X_test, y_test):
    fold_dir = os.path.join("folds", dataset_name.split('.')[0])
    os.makedirs(fold_dir, exist_ok=True)
    for t in ['train', 'test']:
        fold_file = os.path.join(fold_dir, f"fold_{fold}_{t}.csv")
        if t == 'train':
            df = pd.DataFrame(X_train.cpu().numpy())
            df['y'] = y_train.cpu().numpy()
        else:
            df = pd.DataFrame(X_test.cpu().numpy())
            df['y'] = y_test.cpu().numpy()
        df.to_csv(fold_file, index=False)

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser(description="Save folds for cross-validation.")

    parser.add_argument("--dataset_dir", type=str, default="real_world", help="Dataset directory.")
    parser.add_argument("--d", type=str, default="all", help="Comma-separated list of dataset indexes.")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--seed", type=int, default=123, help="RNG seed.")

    args = parser.parse_args()

    datasets = sorted(os.listdir(args.dataset_dir))
    if args.d == 'all':
        data = datasets
    else:
        d_list = list(map(int, args.d.split(',')))
        data = [datasets[d] for d in d_list]

    for dat in data:
        data_file = os.path.join(args.dataset_dir, dat)
        X, y = load_data(data_file, device)
        # KFold cross-validation

        kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
        res_dict = {}
        dist_dict = {}
        for fold, (train_index, test_index) in enumerate(kf.split(X)):
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]
            save_fold_data(dat, fold, X_train, y_train, X_test, y_test)

if __name__ == "__main__":
    main()
