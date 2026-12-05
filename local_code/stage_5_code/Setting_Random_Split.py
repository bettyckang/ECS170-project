'''
Concrete SettingModule class for a specific experimental SettingModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.setting import setting
import numpy as np
import torch


class Setting_Random_Split(setting):
    '''
    Random, class-balanced split as the dataset ReadMe asks: 20 training nodes per class, and a test set with
    test_per_class nodes per class (cora 150, citeseer 200, pubmed 200). As in the GCN paper, 500 further nodes
    (drawn at random from the rest) form a validation set, used only to decide when to stop training.
    Every other node is unlabeled during training but still part of the graph.
    '''
    train_per_class = 20
    test_per_class = {'cora': 150, 'citeseer': 200, 'pubmed': 200}
    val_size = 500
    seed = 0
    # 'balanced': the course ReadMe's test set, test_per_class nodes of every class.
    # 'paper': the GCN paper's random splits, 1000 test nodes drawn at random from the non-training nodes,
    # so every class appears in its natural share (used once, to compare with the paper)
    test_mode = 'balanced'
    paper_test_size = 1000

    def split(self, labels, dataset_name):
        rng = np.random.RandomState(self.seed)
        n_test = self.test_per_class[dataset_name] if self.test_mode == 'balanced' else 0
        train, test, rest = [], [], []
        for c in np.unique(labels):
            members = rng.permutation(np.where(labels == c)[0])
            train += list(members[:self.train_per_class])
            test += list(members[self.train_per_class:self.train_per_class + n_test])
            rest += list(members[self.train_per_class + n_test:])
        if self.test_mode == 'paper':
            rest = rng.permutation(rest)
            test, rest = rest[:self.paper_test_size], rest[self.paper_test_size:]
        val = rng.choice(rest, self.val_size, replace=False)
        as_tensor = lambda idx: torch.LongTensor(np.sort(np.array(idx, dtype=np.int64)))
        return {'idx_train': as_tensor(train), 'idx_val': as_tensor(val), 'idx_test': as_tensor(test)}

    def load_run_save_evaluate(self):

        # load dataset (once: later splits of the same dataset reuse it)
        loaded_data = self.dataset.data or self.dataset.load()
        labels = loaded_data['graph']['y'].numpy()
        data = {'graph': loaded_data['graph'],
                'train_test_val': self.split(labels, self.dataset.dataset_name)}

        # run MethodModule
        self.method.data = data
        learned_result = self.method.run()

        # save raw ResultModule
        self.result.data = learned_result
        self.result.fold_count = self.seed
        self.result.save()

        self.evaluate.data = learned_result
        return self.evaluate.evaluate()
