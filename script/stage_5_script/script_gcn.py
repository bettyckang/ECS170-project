from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Run_Random_Splits import run_random_splits
from local_code.stage_5_code.Plot_Learning_Curve import plot_learning_curve
import json
import os
import sys

# usage: python script_gcn.py [cora] [citeseer] [pubmed]   (no arguments = all three)
DATASETS = sys.argv[1:] or ['cora', 'citeseer', 'pubmed']
N_SPLITS = 10
RESULT_FOLDER = '../../result/stage_5_result/gcn/'
os.makedirs(RESULT_FOLDER, exist_ok=True)
NAMES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}
# GCN paper (Kipf & Welling, 2017), Table 2, "GCN (rand. splits)": test accuracy in %, mean and standard error
PAPER = {'cora': (80.1, 0.5), 'citeseer': (67.9, 0.5), 'pubmed': (78.9, 0.7)}


#---- GCN script: node classification on the three citation networks ----
if 1:
    for name in DATASETS:
        data_obj = Dataset_Loader(dName=name)
        data_obj.dataset_source_folder_path = '../../data/stage_5_data/' + name
        data_obj.load()

        print('************ Start: %s ************' % NAMES[name])
        out = run_random_splits(data_obj, N_SPLITS, result_prefix=RESULT_FOLDER + NAMES[name] + '_')
        plot_learning_curve(out['history_split0'], RESULT_FOLDER + NAMES[name] + '_learning_curve.png',
                            'GCN on %s (split 0): loss and accuracy per epoch' % NAMES[name],
                            out['best_epoch_split0'])

        print('************ Overall Performance: %s, %d random splits ************' % (NAMES[name], N_SPLITS))
        summary = out['summary']
        for metric in summary['test']:
            print('%-20s train: %.4f   test: %.4f +- %.4f (standard error)'
                  % (metric, summary['train'][metric]['mean'], summary['test'][metric]['mean'],
                     summary['test'][metric]['stderr']))
        print('test accuracy per class: ' + ', '.join('%s %.4f' % (c, v['mean'])
                                                      for c, v in summary['test_per_class_accuracy'].items()))
        print('GCN paper, random splits: %.1f +- %.1f' % PAPER[name])
        print('weights kept from epoch %.1f on average, %.2f s of training per split'
              % (summary['best_epoch']['mean'], summary['seconds']['mean']))
        with open(RESULT_FOLDER + NAMES[name] + '_scores.json', 'w') as f:
            json.dump(dict(out, dataset=NAMES[name], paper_accuracy_percent=PAPER[name]), f, indent=1)
        print('************ Finish ************')
