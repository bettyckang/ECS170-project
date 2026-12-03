from local_code.stage_5_code.Plot_Learning_Curve import plot_loss_panels, plot_line_comparison
import json
import os

# report section 3.5: training and validation loss per epoch on the three datasets (split 0),
# plus training loss for GCNs of different depths if the ablation study has been run
# (run script_gcn.py first, and script_gcn_experiments.py for the second figure)
RESULT = '../../result/stage_5_result/'
DATASETS = ['Cora', 'Citeseer', 'Pubmed']


if 1:
    panels = []
    for name in DATASETS:
        with open(RESULT + 'gcn/' + name + '_scores.json') as f:
            scores = json.load(f)
        panels.append((name, scores['history_split0'], scores['best_epoch_split0']))
    plot_loss_panels(panels, RESULT + 'gcn_loss_all_datasets.png')

    # the deeper models are shown with all 200 epochs, since early stopping ends them before they have learned much
    depth_settings = {'1 layer': '1 layer (no hidden layer)', '2 layers': 'Baseline GCN (2 layers, 16 hidden units)',
                      '3 layers': '3 layers (all 200 epochs)', '5 layers': '5 layers (all 200 epochs)'}
    if all(os.path.exists(RESULT + 'experiments/' + name + '_experiments.json') for name in DATASETS):
        panels = []
        for name in DATASETS:
            with open(RESULT + 'experiments/' + name + '_experiments.json') as f:
                details = json.load(f)
            panels.append((name, {label: details[setting]['history_split0']
                                  for label, setting in depth_settings.items()}))
        plot_line_comparison(panels, RESULT + 'gcn_depth_training_loss.png')
