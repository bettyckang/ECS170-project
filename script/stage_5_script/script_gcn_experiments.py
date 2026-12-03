from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Run_Random_Splits import run_random_splits
import csv
import json
import os
import sys

# Ablation study for report section 3.7: change one thing about the baseline GCN at a time and
# train it on the same 10 random splits of each dataset.
# usage: python script_gcn_experiments.py [cora] [citeseer] [pubmed]   (no arguments = all three)
DATASETS = sys.argv[1:] or ['cora', 'citeseer', 'pubmed']
N_SPLITS = 10
RESULT_FOLDER = '../../result/stage_5_result/experiments/'
os.makedirs(RESULT_FOLDER, exist_ok=True)
NAMES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}

# (group, setting, dataset loader attributes, Method_GCN arguments, Method_GCN attributes[, split attributes])
# baseline: 2 layers, 16 hidden units, dropout 0.5, L2 5e-4 on the first layer, D^-1/2 (A+I) D^-1/2,
# row-normalized features, early stopping with patience 10 on the validation loss
EXPERIMENTS = [
    ('baseline', 'Baseline GCN (2 layers, 16 hidden units)', {}, {}, {}),
    ('depth', '1 layer (no hidden layer)', {}, {'hidden_dims': ()}, {}),
    ('depth', '3 layers', {}, {'hidden_dims': (16, 16)}, {}),
    ('depth', '5 layers', {}, {'hidden_dims': (16, 16, 16, 16)}, {}),
    # deeper models stop early (their validation loss is flat at first), so they also get all 200 epochs
    ('depth', '3 layers (all 200 epochs)', {}, {'hidden_dims': (16, 16)}, {'patience': None}),
    ('depth', '5 layers (all 200 epochs)', {}, {'hidden_dims': (16, 16, 16, 16)}, {'patience': None}),
    ('hidden units', '8 hidden units', {}, {'hidden_dims': (8,)}, {}),
    ('hidden units', '64 hidden units', {}, {'hidden_dims': (64,)}, {}),
    ('hidden units', '256 hidden units', {}, {'hidden_dims': (256,)}, {}),
    ('dropout', 'Dropout 0 (none)', {}, {'dropout': 0.0}, {}),
    ('dropout', 'Dropout 0.8', {}, {'dropout': 0.8}, {}),
    ('regularization', 'No L2 regularization', {}, {}, {'weight_decay': 0.0}),
    ('regularization', 'No early stopping (all 200 epochs)', {}, {}, {'patience': None}),
    ('propagation', 'Row normalization D^-1 (A+I)', {'normalization': 'row'}, {}, {}),
    ('propagation', 'No self-loops D^-1/2 A D^-1/2', {'normalization': 'sym_no_self'}, {}, {}),
    ('propagation', 'Raw features (no row normalization)', {'normalize_features': False}, {}, {}),
    ('propagation', 'No graph (MLP on the features only)', {}, {'use_graph': False}, {}),
    # the same baseline GCN tested the GCN paper's way, to see how much the course's balanced test set matters
    ('test set', "Paper's test set (1000 random nodes)", {}, {}, {}, {'test_mode': 'paper'}),
]
COLUMNS = ['dataset', 'group', 'setting', 'test_accuracy', 'test_accuracy_stderr', 'test_f1_macro',
           'test_f1_macro_stderr', 'test_precision_macro', 'test_recall_macro', 'train_accuracy', 'kept_epoch',
           'seconds_per_split', 'parameters']


def summary_row(dataset, setting, entry):
    s = entry['summary']
    return {'dataset': dataset, 'group': entry['group'], 'setting': setting,
            'test_accuracy': s['test']['accuracy']['mean'], 'test_accuracy_stderr': s['test']['accuracy']['stderr'],
            'test_f1_macro': s['test']['f1_macro']['mean'], 'test_f1_macro_stderr': s['test']['f1_macro']['stderr'],
            'test_precision_macro': s['test']['precision_macro']['mean'],
            'test_recall_macro': s['test']['recall_macro']['mean'], 'train_accuracy': s['train']['accuracy']['mean'],
            'kept_epoch': s['best_epoch']['mean'], 'seconds_per_split': s['seconds']['mean'],
            'parameters': entry['parameters']}


#---- GCN ablation script ----
if 1:
    for name in DATASETS:
        # settings already in the results file are read back instead of retrained (training on the CPU with fixed
        # seeds gives the same numbers every time), so adding a setting only trains the new one;
        # delete the file to retrain everything
        details_path = RESULT_FOLDER + NAMES[name] + '_experiments.json'
        details = json.load(open(details_path)) if os.path.exists(details_path) else {}
        loaders = {}
        for group, setting, loader_attrs, model_args, method_attrs, *split_attrs in EXPERIMENTS:
            if setting in details:
                continue
            # the dataset is loaded once per loader setting and shared by every experiment that uses it
            key = tuple(sorted(loader_attrs.items()))
            if key not in loaders:
                data_obj = Dataset_Loader(dName=name)
                data_obj.dataset_source_folder_path = '../../data/stage_5_data/' + name
                for attr, value in loader_attrs.items():
                    setattr(data_obj, attr, value)
                data_obj.load()
                loaders[key] = data_obj
            print('************ %s: %s ************' % (NAMES[name], setting))
            out = run_random_splits(loaders[key], N_SPLITS, model_args, method_attrs,
                                    setting_attrs=split_attrs[0] if split_attrs else None)
            details[setting] = {'group': group, 'summary': out['summary'], 'runs': out['runs'],
                                'parameters': out['parameters'], 'history_split0': out['history_split0'],
                                'best_epoch_split0': out['best_epoch_split0']}
            print('%s, %s: test accuracy %.4f +- %.4f' % (NAMES[name], setting,
                                                         out['summary']['test']['accuracy']['mean'],
                                                         out['summary']['test']['accuracy']['stderr']))

        rows = [summary_row(NAMES[name], e[1], details[e[1]]) for e in EXPERIMENTS]
        with open(RESULT_FOLDER + NAMES[name] + '_summary.csv', 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        with open(details_path, 'w') as f:
            json.dump({e[1]: details[e[1]] for e in EXPERIMENTS}, f)
        print('************ %s summary ************' % NAMES[name])
        for row in rows:
            print('%-45s test accuracy %.4f +- %.4f   macro F1 %.4f   train accuracy %.4f   kept epoch %.0f'
                  % (row['setting'], row['test_accuracy'], row['test_accuracy_stderr'], row['test_f1_macro'],
                     row['train_accuracy'], row['kept_epoch']))
