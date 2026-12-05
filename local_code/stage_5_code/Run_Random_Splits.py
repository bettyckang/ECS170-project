'''
Trains one GCN configuration on several random splits of a dataset and summarizes the scores
(mean, standard deviation and standard error over the splits, as in the GCN paper's Table 2)
'''

from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_Random_Split import Setting_Random_Split
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics
from sklearn.metrics import recall_score
import numpy as np
import torch


def summarize(values):
    values = np.array(values, dtype=float)
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return {'mean': float(values.mean()), 'std': float(std), 'stderr': float(std / np.sqrt(len(values)))}


def run_random_splits(data_obj, n_splits=10, model_args=None, method_attrs=None, result_prefix=None,
                      setting_attrs=None):
    '''
    data_obj: a loaded (or not yet loaded) Dataset_Loader
    model_args: keyword arguments for Method_GCN (hidden_dims, dropout, use_graph)
    method_attrs: Method_GCN attributes to change (learning_rate, weight_decay, patience, max_epoch)
    setting_attrs: Setting_Random_Split attributes to change (test_mode)
    result_prefix: where Result_Saver writes each split's predictions; None keeps only the scores
    Split k uses random seed k, for both the split and the weight initialization, so every
    configuration is trained and tested on the same 10 splits.
    '''
    data = data_obj.data or data_obj.load()
    in_dim = data['graph']['X'].shape[1]
    n_classes = len(data['graph']['utility']['class_names'])
    runs, first = [], None
    for seed in range(n_splits):
        #---- parameter section -------------------------------
        np.random.seed(seed)
        torch.manual_seed(seed)
        #------------------------------------------------------

        # ---- objection initialization setction ---------------
        method_obj = Method_GCN('GCN', '', in_dim, n_classes, **(model_args or {}))
        for key, value in (method_attrs or {}).items():
            setattr(method_obj, key, value)

        result_obj = Result_Saver('saver', '')
        result_obj.result_destination_folder_path = result_prefix
        result_obj.result_destination_file_name = 'prediction_result'

        setting_obj = Setting_Random_Split('random split %d' % seed, '')
        setting_obj.seed = seed
        for key, value in (setting_attrs or {}).items():
            setattr(setting_obj, key, value)

        evaluate_obj = Evaluate_Metrics('accuracy, precision, recall, f1', '')
        # ------------------------------------------------------

        # ---- running section ---------------------------------
        print('---- %s, split %d ----' % (data_obj.dataset_name, seed))
        setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
        test_scores = setting_obj.load_run_save_evaluate()
        learned = result_obj.data
        # the same metrics on the 20-per-class training nodes, for the train/test comparison
        evaluate_obj.data = {'true_y': learned['train_true_y'], 'pred_y': learned['train_pred_y']}
        train_scores = evaluate_obj.evaluate()
        # accuracy within each class (= that class's recall), to see which classes the model gets wrong
        per_class = recall_score(learned['true_y'], learned['pred_y'], labels=list(range(n_classes)), average=None,
                                 zero_division=0)
        runs.append({'seed': seed, 'test': test_scores, 'train': train_scores, 'best_epoch': learned['best_epoch'],
                     'epochs_run': len(learned['history']['epoch']), 'seconds': learned['train_seconds'],
                     'test_per_class_accuracy': [float(a) for a in per_class]})
        print('split %d: test accuracy %.4f, weights kept from epoch %d of %d'
              % (seed, test_scores['accuracy'], learned['best_epoch'], runs[-1]['epochs_run']))
        if first is None:
            first = method_obj
        # ------------------------------------------------------

    summary = {part: {m: summarize([r[part][m] for r in runs]) for m in runs[0][part]} for part in ('test', 'train')}
    for key in ('best_epoch', 'epochs_run', 'seconds'):
        summary[key] = summarize([r[key] for r in runs])
    class_names = data['graph']['utility']['class_names']
    summary['test_per_class_accuracy'] = {c: summarize([r['test_per_class_accuracy'][k] for r in runs])
                                          for k, c in enumerate(class_names)}
    return {'runs': runs, 'summary': summary,
            'parameters': sum(p.numel() for p in first.parameters() if p.requires_grad),
            'history_split0': first.history, 'best_epoch_split0': first.best_epoch}
