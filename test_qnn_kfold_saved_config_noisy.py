import torch
import argparse
import time
import os
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.decomposition import PCA
import math
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import json
from helpers.helpers import load_data, train_model, test_model
from helpers.factories import get_model

def load_fold_data(dataset_name, fold, device):
    fold_dir = os.path.join("data", "folds", dataset_name.split('.')[0])
    for t in ['train', 'test']:
        fold_file = os.path.join(fold_dir, f"fold_{fold}_{t}.csv")
        X, y = load_data(fold_file, device)
        if t == 'train':
            X_train, y_train = X, y
        else:
            X_test, y_test = X, y
    return X_train, y_train, X_test, y_test

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser(description="Train Factorized QNN on datasets.")

    parser.add_argument("--config_file", type=str, default="configs/config.json", help="Config file.")
    parser.add_argument("--dataset_dir", type=str, default="data/real_world", help="Dataset directory.")
    parser.add_argument("--d", type=str, default="all", help="Comma-separated list of dataset indexes.")
    parser.add_argument("--early_stopping", action=argparse.BooleanOptionalAction, default=True, help="Early stopping.")
    parser.add_argument("--validation_size", type=int, default=20, help="Validation set size percentage.")
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated list of fold indexes.")
    parser.add_argument("--num_trials", type=int, default=1000, help="Number of trials for sampling simulation.")
    parser.add_argument("--logdir", type=str, default='out/logs_data_kfold', help="Logging directory.")
    parser.add_argument("--modeldir", type=str, default='out/models_data_kfold', help="Models directory.")
    parser.add_argument("--plotdir", type=str, default='out/plots_data_kfold', help="Plotting directory.")
    parser.add_argument("--save_model", action=argparse.BooleanOptionalAction, default=True, help="Save the model file.")
    parser.add_argument("--seed", type=int, default=123, help="RNG seed.")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True, help="Verbose output.")

    parser.add_argument("--shots", type=str, default="64,1024,16384", help="Comma-separated list of shot values for simulation.")

    parser.add_argument("--N", type=int, default=5, help="Swap test count.")
    parser.add_argument("--k", type=int, default=1, help="Factor module count.")
    parser.add_argument("--lr", type=float, default=1.0, help="Learning rate.")
    parser.add_argument("--epochs", type=int, default=50000, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=256000, help="Batch size for training and testing data.")
    parser.add_argument("--patience", type=int, default=5000, help="Patience for early stopping.")
    parser.add_argument("--validation_metric", type=str, default='accuracy', help="Metric chosen for validation.")
    parser.add_argument("--adaptive_shots", action=argparse.BooleanOptionalAction, default=False, help="Adaptive shots for different modules based on alpha.")
    parser.add_argument("--loss_fn", type=str, default='bce', help="Loss function.")
    parser.add_argument("--reps", type=int, default=1, help="Reps for encoding, if applicable.")
    parser.add_argument("--runs", type=int, default=1, help="Number of run repetitions.")
    parser.add_argument("--loss_term", action=argparse.BooleanOptionalAction, default=False, help="Adaptive shots loss term.")
    parser.add_argument("--lambda_loss", type=float, default=1e-6, help="Lambda hyperparameter for adaptive loss term.")

    args = parser.parse_args()

    with open(args.config_file, 'r') as file:
        config_file = json.load(file)
    configs = config_file['configs']
    config_args = config_file['default_args']
    datasets = sorted(os.listdir(args.dataset_dir))
    if args.d == 'all':
        data = datasets
    else:
        d_list = list(map(int, args.d.split(',')))
        data = [datasets[d] for d in d_list]

    folds = list(map(int, args.folds.split(',')))

    shot_values = [-1]
    shot_values.extend(list(map(int, args.shots.split(','))))

    if not os.path.exists(args.logdir):
        os.makedirs(args.logdir)
    if not os.path.exists(args.modeldir):
        os.makedirs(args.modeldir)
    if not os.path.exists(args.plotdir):
        os.makedirs(args.plotdir)

    mytime = str(time.time())
    filename = f'results_{mytime}.csv'
    err_bars_name = f'err_bars_{mytime}.csv'
    
    early_stopping = config_args.get('early_stopping', args.early_stopping)
    val_size = config_args.get('validation_size', args.validation_size) / 100

    res = []
    err_bars = []

    err_bars_palette = sns.color_palette("tab20", n_colors=len(configs))

    for dat in data:
        plot_time = str(time.time())
        plot_file = os.path.join(args.plotdir, f'accuracy_scaling_qnn_{plot_time}.pdf')
        dist_plot_file = os.path.join(args.plotdir, f'dist_qnn_{plot_time}.pdf')
        data_file = os.path.join(args.dataset_dir, dat)
        res_dict = {}
        dist_dict = {}
        for fold in folds:
            X_train, y_train, X_test, y_test = load_fold_data(dat, fold, device)
            #validation
            if early_stopping:
                X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=args.seed)
            else:
                X_val, y_val = X_train, y_train
            d = X_train.shape[1]
            print(f"Training on dataset: {data_file}, fold: {fold}")
            for idx, config in enumerate(configs):
                my_args = {**vars(args)}
                my_args.update({k: config_args[k] for k in config_args})
                my_args.update({k: config[k] for k in config})
                print(f"Training config:{idx},\n{config}")
                key = idx
                res_dict[key] = res_dict.get(key, [])
                dist_dict[key] = dist_dict.get(key, {'dists':[], 'alpha': None, 'beta': None})
                for run in range(my_args['runs']):
                    acc = []
                    for shots in shot_values:
                        print(f"Run: {run}")
                        if shots > 0:
                            args_ = {**my_args, 'd': d, 'shots': shots, 'noise': True}
                            model = get_model(**args_).to(device)
                        else:
                            args_ = {**my_args, 'd': d, 'shots': shots, 'noise': False}
                            model = get_model(**args_).to(device)
                        train_model(model, X_train, y_train, X_val, y_val, epochs=my_args['epochs'], batch_size=my_args['batch_size'], lr=my_args['lr'], device=device, early_stopping=early_stopping, patience=my_args['patience'], metric=my_args['validation_metric'], verbose=args.verbose, loss_fn=my_args['loss_fn'], loss_term=my_args['loss_term'], lambda_loss=my_args['lambda_loss'], shots=shots, num_trials=args.num_trials, adaptive_shots=my_args['adaptive_shots'])
                        if args.save_model:
                            model_file = os.path.join(args.modeldir, f'{my_args["model_name"]}_{time.time()}.pt')
                            torch.save(model.state_dict(), model_file)
                        else:
                            model_file = None
                        y_hat = test_model(model, X_test, y_test)
                        accuracy = accuracy_score(y_test.detach().cpu().numpy(), y_hat.cpu().numpy())
                        f1 = f1_score(y_test.detach().cpu().numpy(), y_hat.cpu().numpy())
                        acc.append(accuracy)
                        if shots < 0 and run == 0:
                            dist_dict[key]['alpha'] = model.alpha.detach().cpu().numpy()
                            dist_dict[key]['beta'] = model.beta.detach().cpu().numpy()
                            proj = model(X_test).detach().cpu().numpy() / np.linalg.norm(model.alpha.detach().cpu().numpy())
                            dist_dict[key]['dists'].append([proj[y_test==-1], proj[y_test==1]])
                        print(f'{my_args["model_name"]}, Accuracy: {accuracy}, F1-score: {f1}, shots: {shots}')
                        info = {'dataset': data_file, 'fold': fold, 'N': my_args['N'], 'k': my_args['k'], 'lr': my_args['lr']}
                        args_dict = {f'args_{k}': v for k, v in vars(args).items()}
                        info_qnn = {'model': my_args['model_name'], **info, **args_dict, 'model_file': model_file, 'err_bars_file': err_bars_name,'plot_file': plot_file}
                        res.append({**info_qnn, 'key': key, 'run': run, 'shots': shots, 'acc': accuracy, 'f1_score': f1})
                        pd.DataFrame(res).to_csv(os.path.join(args.logdir, filename), index=False)

                    res_dict[key].append(acc)

            del X_train, y_train
            del X_test, y_test
            del X_val, y_val
            torch.cuda.empty_cache()

        for key in res_dict.keys():
            acc = np.array(res_dict[key])
            means = np.mean(acc, axis=0)
            stds = np.std(acc, axis=0)
            plt.errorbar(shot_values[1:], means[1:], yerr=stds[1:], fmt='-o', capsize=4, label=f'idx:{key}', color=err_bars_palette[key % len(err_bars_palette)])
            plt.errorbar([shot_values[-1], 4*shot_values[-1]], [means[-1], means[0]], yerr=[stds[-1], stds[0]], fmt='--o', capsize=4, label=f'idx:{key}', color=err_bars_palette[key % len(err_bars_palette)])
            for i in range(len(shot_values)):
                err_bars.append({'key': configs[key], 'shots': shot_values[i], 'mean': means[i], 'std': stds[i]})
            pd.DataFrame(err_bars).to_csv(os.path.join(args.logdir, err_bars_name), index=False)

        plt.ylim(0.5, 1)
        plt.xscale('log', base=2)
        plt.xlabel('Number of Shots')
        plt.ylabel('Accuracy')
        plt.title(f'QNN_shots\n{args.config_file}\n{data_file}')
        plt.grid(True, which="both", ls="--")
        plt.legend()
        plt.savefig(plot_file)
        plt.gca().clear()

        fold_colors = sns.color_palette("tab20", n_colors=len(folds))

        columns = 2
        lines = math.ceil(len(dist_dict.keys()) / columns)

        fig, axs = plt.subplots(lines, columns, figsize=(5 * columns, 3.5 * lines), sharex=True, sharey=True)

        if lines == 1 and columns == 1:
            axs = np.array([[axs]])
        elif lines == 1 or columns == 1:
            axs = axs.reshape((lines, columns))

        for i, key in enumerate(dist_dict.keys()):
            ax = axs[i // columns][i % columns]
            num_folds = len(dist_dict[key]['dists'])

            for fold in range(num_folds):
                proj0 = dist_dict[key]['dists'][fold][0]
                proj1 = dist_dict[key]['dists'][fold][1]

                # Use different colors per fold
                color0 = fold_colors[fold % len(fold_colors)]
                color1 = fold_colors[fold % len(fold_colors)]

                tot = len(proj0) + len(proj1)

                weights0 = (len(proj0) / tot) * np.ones(proj0.shape[0])
                weights1 = (len(proj1) / tot) * np.ones(proj1.shape[0])

                sns.kdeplot(x=proj0, weights=weights0, ax=ax, color=color0, linestyle='--', label=f'Fold {fold} Class 0')
                sns.kdeplot(x=proj1, weights=weights1, ax=ax, color=color1, linestyle='-', label=f'Fold {fold} Class 1')

            ax.set_title(f'idx:{key}')
            ax.set_xlabel('z(x)/||alpha||')

        ax.legend()

        fig.suptitle(f'QNN_shots\n{args.config_file}\n{data_file}')
        plt.tight_layout()
        plt.savefig(dist_plot_file)
        plt.close()

    # plot
    # os.system(f'python3 plot_boxplot_spirals_latex_args.py --log {os.path.join(args.logdir, filename)} --text {filename}')


if __name__ == "__main__":
    main()
