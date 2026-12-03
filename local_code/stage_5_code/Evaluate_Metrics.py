'''
Concrete Evaluate class for classification metrics
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.evaluate import evaluate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class Evaluate_Metrics(evaluate):
    data = None
    # 'macro' averages the classes equally; 'weighted' by how many test nodes each class has.
    # The test sets here have the same number of nodes per class, so the two come out equal.
    averages = ('macro', 'weighted')

    def evaluate(self):
        print('evaluating performance...')
        true_y = self.data['true_y']
        pred_y = self.data['pred_y']
        scores = {'accuracy': accuracy_score(true_y, pred_y)}
        for average in self.averages:
            scores['precision_' + average] = precision_score(true_y, pred_y, average=average, zero_division=0)
            scores['recall_' + average] = recall_score(true_y, pred_y, average=average, zero_division=0)
            scores['f1_' + average] = f1_score(true_y, pred_y, average=average, zero_division=0)
        return scores
