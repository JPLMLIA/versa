import os
import os.path as op

from scipy import stats
from ray import tune


rnn_config = {"epochs": tune.choice([25]),
              "rnn_type": tune.choice(["LSTM"]),
              "rnn_size": tune.choice([16, 32, 64, 128]),
              "dropout": tune.uniform(0, 0.25),
              "recurrent_dropout": tune.uniform(0, 0.25),
              "output_activation": tune.choice(["sigmoid"]),
              "batch_size": tune.choice([1024, 2048, 4096, 8192]),
              "learning_rate": tune.loguniform(1e-3, 1e-2),
              "prob_thresh": 0.5,  # Likely don't want to change this unless also updating weighting
              "label_column": 'gt_4xfwhm',
              "window_length": 60,  # Length of input data
              "max_optuna_concurrent": 4,
              "n_ray_trials": 64,
              "ray_resources": {"cpu": 6},
              "stopper_config": {"metric": "val_auc", "std": 0.01, "grace_period": 2},  # Early stopping via ray.tune.stopper.TrialPlateauStopper
              "asha_config": {'time_attr': 'training_iteration', 
                              'max_t':10,
                              'grace_period': 1, 
                              'reduction_factor': 4, 
                              'brackets': 2}}

transformer_config = {"epochs": tune.choice([25]),
                      "num_heads": tune.choice([1]),  # 1 or 2, 1 is good for interpretability
                      "d_model": tune.choice([8, 16, 32]),  # Original transformer paper used 512
                      "dff": tune.choice([16, 64, 128]),      # Size of the dense layer
                      "dropout": tune.uniform(0, 0.2),  # Original transformer paper used 0.1
                      "batch_size": tune.choice([1024, 2048, 4096, 8192]),
                      "learning_rate": tune.loguniform(1e-4, 1e-3),
                      "prob_thresh": 0.5,
                      "pooling": tune.choice(['avg', 'max']),  # Can be 'avg' or 'max'
                      "label_column": 'gt_4xfwhm',
                      "window_length": 60,
                      "max_optuna_concurrent": 6,
                      "n_ray_trials": 32,
                      "ray_resources": {"cpu": 4},
                      "stopper_config": {"metric": "val_auc", "std": 0.01, "grace_period": 2},
                      "asha_config": {'time_attr': 'training_iteration', 
                                      'max_t': 10,
                                      'grace_period': 1, 
                                      'reduction_factor': 4, 
                                      'brackets': 2}}

dist_fit_config = {"dist_name": tune.grid_search(['norm', 'lognorm', 'gamma']),
                   "DIST_MAP": {'t': stats.t, 
                                'nct': stats.nct, 
                                'gennorm': stats.gennorm, 
                                'norm': stats.norm, 
                                'lognorm':stats.lognorm, 
                                'gamma': stats.gamma},
                   "max_optuna_concurrent": 1,
                   "n_ray_trials": 1,  # Number of samples *per grid search combo*
                   "prob_thresh": 0.9,  # Just for printing point estimates. We'll be looking at AUC for optimization
                   "ray_resources": {"cpu": 8}}

adaptive_dist_fit_config = {"window_size": tune.grid_search([60, 90, 120, 180, 250, 300, 500, 600, 1000, 1200]),
                            "adapt_interval": tune.grid_search([1]),
                            "time_series_col": tune.grid_search(['PRESSURE', 'PRESSURE_DIFF']),
                            "min_valid_data_points": tune.grid_search([60]),
                            "detrend": tune.grid_search([True]),
                            "only_neg_deflections": tune.grid_search([True]),
                            "max_concurrent_trials": 5,
                            "n_ray_trials": 1,  # Number of samples *per grid search combo*
                            "prob_thresh": 0.9999,  # Just for printing point estimates. We'll be looking at AUC for optimization
                            "ray_resources": {"cpu": 2}}  # 2 for mlia-compute1

static_config = {#"mlflow_tracking_uri": op.expanduser("~/Data/versa/mlruns"),
                 #"ml_ready_data_fpath": op.expanduser("~/Data/versa/meda/ml_ready_vortex_data.csv"),
                 "mlflow_tracking_uri": op.join(os.environ['MLIA_Active_Data'], 'VERSA', 'mlruns'),
                 "ml_ready_data_fpath": op.join(os.environ['MLIA_Active_Data'], 'VERSA', 'data', 'ml_ready_vortex_data.csv'),
                 #"experiment_name": None,  # Leave as 'None' unless resuming an experiment 
                 "tscv_n_splits": 5,
                 "ml_ready_data_training_proportion": 0.8,  # Only load a proportion of the dataset (saving the rest for testing)
                 "verbose": 1}

eval_config = {'fontsize': 14,
               "prob_thresh": 0.5}
