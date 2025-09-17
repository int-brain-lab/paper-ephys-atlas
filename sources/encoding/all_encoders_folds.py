from encoding_utils import *
from models import *

# Initialize run params
folds = 5
blur_features = True
small_feature_list = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

r2_all = []
for model_type in ['ridge', 'mlp', 'transformer']:
    for data_type in ['agea', 'merfish']:
        print("Model: ", model_type, "| data type: ", data_type)
        r2_folds = []
        for fold in range(folds):
            print(f"==== Getting ephys and {data_type} data ====")
            # Load ephys features
            VINTAGE = '2025_W27'
            Y, Y_index, train_ind, val_ind, test_ind = load_ephys_features(
                path_features=f'../../ephys-atlas-features/features/{VINTAGE}',
                VINTAGE=VINTAGE,
                filter_filename='ea_bad_pids.json',
                shift=0.2*fold)
            Y = torch.from_numpy(Y).to(torch.float32)
            Y_index = torch.from_numpy(Y_index)

            # Load AGEA/MERFISH atlas data
            print(f"Loading {data_type} features")
            if data_type == 'agea':
                X_model = load_agea_features(Y_index, blur_features, device)
            elif data_type == 'merfish':
                X_model = load_merfish_features(Y_index, blur_features, device)
            else:
                raise ValueError("data_type is not recognized")

            # Split data to train-val-test sets
            X_train = X_model[train_ind]
            X_val = X_model[val_ind]
            X_test = X_model[test_ind]

            Y_train = Y[train_ind]
            Y_val = Y[val_ind]
            Y_test = Y[test_ind]

            # Utilizing only the first 9 features since they are the most predictable
            if (small_feature_list):
                Y_train = Y_train[:, :, :9]
                Y_val = Y_val[:, :, :9]
                Y_test = Y_test[:, :, :9]

            # Training
            print(f"==== Training model: {model_type} ====")
            if model_type == 'ridge':
                print("Training ridge regression model")
                # Don't use GPU for ridge
                X_train = X_train.cpu()
                X_val = X_val.cpu()
                X_test = X_test.cpu()
                Y_train = Y_train.cpu()
                Y_val = Y_val.cpu()
                Y_test = Y_test.cpu()

                recenter = False
                # Here we don't need validation set
                X_train = torch.concatenate([X_train, X_val], dim=0)
                Y_train = torch.concatenate([Y_train, Y_val], dim=0)

                # Reshape since the model predict the ephys features per channel
                X_train = X_train.reshape([-1, X_train.shape[-1]])
                X_test = X_test.reshape([-1, X_test.shape[-1]])
                Y_train = Y_train.reshape([-1, Y_train.shape[-1]])
                Y_test = Y_test.reshape([-1, Y_test.shape[-1]])

                # Train model
                L_model, beta_model, failures = ridgeMML(Y_train, X_train, recenter=recenter)

                # Inference
                if recenter:
                    X_test_scaled = (X_test - X_train.mean(dim=0)) / X_train.std(dim=0).clamp(1e-8)
                    Y_pred = torch.matmul(X_test_scaled, beta_model) + Y_train.mean(dim=0)
                else:
                    X_test_aug = torch.cat([torch.ones(X_test.shape[0], 1), X_test], dim=1)
                    Y_pred = torch.matmul(X_test_aug, beta_model)
            elif model_type == 'mlp':
                print("Training mlp models")
                # Reshape since the model predict the ephys features per channel
                X_train = X_train.reshape([-1, X_train.shape[-1]])
                X_val = X_val.reshape([-1, X_val.shape[-1]])
                X_test = X_test.reshape([-1, X_test.shape[-1]])
                Y_train = Y_train.reshape([-1, Y_train.shape[-1]])
                Y_val = Y_val.reshape([-1, Y_val.shape[-1]])
                Y_test = Y_test.reshape([-1, Y_test.shape[-1]])

                X_train_mean = X_train[X_train != 0].mean(dim=0)
                X_train_std = X_train[X_train != 0].std(dim=0)
                X_train[X_train != 0] = (X_train[X_train != 0] - X_train_mean) / X_train_std
                X_val[X_val != 0] = (X_val[X_val != 0] - X_train_mean) / X_train_std
                X_test[X_test != 0] = (X_test[X_test != 0] - X_train_mean) / X_train_std

                Y_train_mean = Y_train.mean(dim=0)
                Y_train_std = Y_train.std(dim=0)
                Y_train = (Y_train - Y_train_mean) / Y_train_std
                Y_val = (Y_val - Y_train_mean) / Y_train_std

                # Train model
                model = run_training(X_train, Y_train, X_val, Y_val, batch_size=64, num_epochs=100, lr=1e-4, device=device)

                # Inference
                with torch.no_grad():
                    Y_pred = (Y_train_std * torch.stack(model(X_test.to(device))).cpu().T) + Y_train_mean
            elif model_type == 'transformer':
                print("Training transformer models")
                transformer_model = TransformerEncoder(input_dim=X_train.shape[-1],
                                                       latent_dim=Y_train.shape[-1],
                                                       hidden=256,
                                                       nhead=4,
                                                       nlayers_enc=2,
                                                       dropout=0.0,
                                                       max_channels=Y_train.shape[1]).to(device)

                # Standardize X
                X_train, X_train_mean, X_train_std = standardize_without_zeros(X_train)
                X_val, _, _ = standardize_without_zeros(X_val, X_train_mean, X_train_std)
                X_test, _, _ = standardize_without_zeros(X_test, X_train_mean, X_train_std)

                Y_train, Y_train_mean, Y_train_std = standardize_without_zeros(Y_train)
                Y_val, _, _ = standardize_without_zeros(Y_val, Y_train_mean, Y_train_std)
                Y_test, _, _ = standardize_without_zeros(Y_test, Y_train_mean, Y_train_std)

                train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=32, shuffle=True,  drop_last=True)
                val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=32, shuffle=False, drop_last=False)

                # Train model
                transformer_model = transformer_encoder_train(
                    transformer_model,
                    train_loader,
                    val_loader,
                    epochs=100,
                    lr=1e-3,
                    weight_decay=1e-4,
                    device=device,
                    patience=10,
                    delta=1e-4,
                    model_path='transformer_encoder.pth',
                )

                # Inference
                with torch.no_grad():
                    Y_pred = transformer_model(X_test.to(device)).cpu()
                    Y_pred = Y_pred.reshape([-1, Y_test.shape[-1]]) # Reshape to match Y_test

                Y_test = Y_test.reshape([-1, Y_test.shape[-1]])
            else:
                raise ValueError("model_type not recognized")

            r2_list = []
            for i in range(Y_pred.shape[-1]):
                ss_res = torch.sum((Y_test[:, i] - Y_pred[:, i]) ** 2)
                ss_tot = torch.sum((Y_test[:, i] - torch.mean(Y_test[:, i])) ** 2)
                r2_list.append((1 - ss_res / ss_tot).item())
            print(f"R² per feature: {r2_list}")

            r2_folds.append(r2_list)

        r2_all.append(r2_folds)

print("Summary:")
print(r2_all)

r2_all = np.array(r2_all)
print("Means")
print(r2_all.mean(axis=1))
print("STDs")
print(r2_all.std(axis=1))

import pandas as pd

# transpose to [F, N]
r2_mean_transposed = r2_all.mean(axis=1).T
r2_std_transposed = r2_all.std(axis=1).T

# save to CSV
suffix = "blur" if blur_features else ""
suffix += "short_list" if small_feature_list else "long_list"
pd.DataFrame(r2_mean_transposed).to_csv(f"r2_mean_transposed_{suffix}.csv", index=False)
pd.DataFrame(r2_std_transposed).to_csv(f"r2_std_transposed_{suffix}.csv", index=False)

print("=== **** ===")