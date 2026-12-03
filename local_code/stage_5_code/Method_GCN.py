'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
import copy
import time
import numpy as np
import torch
from torch import nn


class GraphConvolution(nn.Module):
    '''
    One graph convolution layer (Kipf & Welling, 2017): H_out = A_hat H W + b.
    H W turns every node's features into out_dim numbers; multiplying by A_hat then mixes each node's
    numbers with its neighbours' (A_hat = D^-1/2 (A + I) D^-1/2, built by the dataset loader).
    '''

    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        # Glorot (Xavier) uniform initialization, as in the GCN paper
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

    def forward(self, x, adj=None):
        support = torch.sparse.mm(x, self.weight) if x.is_sparse else x @ self.weight
        # adj=None skips the graph: the layer is then a plain linear layer (the MLP ablation)
        out = support if adj is None else torch.sparse.mm(adj, support)
        return out if self.bias is None else out + self.bias


class Method_GCN(method, nn.Module):
    '''
    Graph convolutional network for node classification.
    Architecture (default): features -> dropout -> GCN layer (16 units) -> ReLU -> dropout -> GCN layer -> class scores.
    Only the training nodes' labels are used in the loss, but every node's features and links take part,
    so unlabeled neighbours still shape each prediction (semi-supervised learning).
    '''
    data = None
    max_epoch = 200
    learning_rate = 0.01
    # L2 regularization on the first layer's weights only, as in the GCN paper
    weight_decay = 5e-4
    # stop when the validation loss has not improved for this many epochs, then keep the best epoch's weights;
    # None trains all max_epoch epochs
    patience = 10
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    track_history = True
    # speed only, the model is the same: the bag-of-words features are mostly zeros (1% non-zero in cora and
    # citeseer), so below this share of non-zeros the first layer multiplies a sparse copy of X (6-10x faster
    # per epoch); pubmed (10% non-zero) stays dense, where the dense product is faster
    sparse_input_below = 0.05

    def __init__(self, mName, mDescription, in_dim, n_classes, hidden_dims=(16,), dropout=0.5, use_graph=True):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        dims = [in_dim] + list(hidden_dims) + [n_classes]
        self.layers = nn.ModuleList([GraphConvolution(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.dropout = nn.Dropout(dropout)
        self.use_graph = use_graph
        self.history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': [],
                        'test_accuracy': []}
        self.best_epoch = None
        self.input_nonzero = None

    def forward(self, x, adj):
        '''Forward propagation: class scores for every node in the graph'''
        adj = adj if self.use_graph else None
        for k, layer in enumerate(self.layers):
            x = layer(self.input_dropout(x) if k == 0 else self.dropout(x), adj)
            if k < len(self.layers) - 1:
                x = torch.relu(x)
        return x

    def input_dropout(self, x):
        '''
        Dropout on the input features, drawn for the non-zero entries only. Zeros stay zero under ordinary dropout
        anyway, so the result follows the same distribution, but it needs 10-100x fewer random numbers
        (drawing them for all 9.9 million pubmed entries took most of each epoch).
        '''
        if not self.dropout.training or self.dropout.p == 0:
            return x
        if x.is_sparse:
            return torch.sparse_coo_tensor(x.indices(), self.dropout(x.values()), x.shape, is_coalesced=True)
        if self.input_nonzero is None:
            return self.dropout(x)
        flat = x.reshape(-1).clone()
        flat[self.input_nonzero] = self.dropout(flat[self.input_nonzero])
        return flat.view(x.shape)

    def _graph(self):
        g = self.data['graph']
        X = g['X']
        nonzero = X.reshape(-1).nonzero().squeeze(1)
        if len(nonzero) < self.sparse_input_below * X.numel():
            X, self.input_nonzero = X.to_sparse().coalesce(), None
        else:
            self.input_nonzero = nonzero.to(self.device)
        return X.to(self.device), g['utility']['A'].to(self.device), g['y'].to(self.device)

    def train(self, X, A, y, split):
        idx_train, idx_val, idx_test = (split[k].to(self.device) for k in ('idx_train', 'idx_val', 'idx_test'))
        first, rest = self.layers[0], list(self.layers[1:])
        # check here for the torch.optim doc: https://pytorch.org/docs/stable/optim.html
        optimizer = torch.optim.Adam([
            {'params': [first.weight], 'weight_decay': self.weight_decay},
            {'params': ([first.bias] if first.bias is not None else []) + [p for l in rest for p in l.parameters()],
             'weight_decay': 0.0}], lr=self.learning_rate)
        loss_function = nn.CrossEntropyLoss()
        best_val, best_state, waited = float('inf'), None, 0

        for epoch in range(1, self.max_epoch + 1):
            nn.Module.train(self, True)
            optimizer.zero_grad()
            scores = self.forward(X, A)
            train_loss = loss_function(scores[idx_train], y[idx_train])
            train_loss.backward()
            optimizer.step()

            # validation loss and accuracies with dropout off
            nn.Module.train(self, False)
            with torch.no_grad():
                scores = self.forward(X, A)
                val_loss = loss_function(scores[idx_val], y[idx_val]).item()
                pred = scores.argmax(1)
            if self.track_history:
                acc = lambda idx: (pred[idx] == y[idx]).float().mean().item()
                self.history['epoch'].append(epoch)
                self.history['train_loss'].append(train_loss.item())
                self.history['val_loss'].append(val_loss)
                self.history['train_accuracy'].append(acc(idx_train))
                self.history['val_accuracy'].append(acc(idx_val))
                self.history['test_accuracy'].append(acc(idx_test))
            if epoch % 20 == 0 or epoch == 1:
                print('Epoch:', epoch, 'Train Loss: %.4f' % train_loss.item(), 'Val Loss: %.4f' % val_loss,
                      'Val Accuracy: %.4f' % (pred[idx_val] == y[idx_val]).float().mean().item())

            if val_loss < best_val:
                best_val, waited, self.best_epoch = val_loss, 0, epoch
                best_state = copy.deepcopy(self.state_dict())
            else:
                waited += 1
                if self.patience is not None and waited >= self.patience:
                    print('early stopping at epoch %d (best validation loss at epoch %d)' % (epoch, self.best_epoch))
                    break
        if self.patience is not None and best_state is not None:
            self.load_state_dict(best_state)
        else:
            self.best_epoch = epoch

    def test(self, X, A, idx):
        nn.Module.train(self, False)
        with torch.no_grad():
            return self.forward(X, A)[idx.to(self.device)].argmax(1).cpu().numpy()

    def run(self):
        print('method running...')
        self.to(self.device)
        X, A, y = self._graph()
        split = self.data['train_test_val']
        start = time.time()
        print('--start training...')
        self.train(X, A, y, split)
        train_seconds = time.time() - start
        print('--start testing...')
        idx_test = split['idx_test']
        return {'pred_y': self.test(X, A, idx_test), 'true_y': self.data['graph']['y'][idx_test].numpy(),
                'train_pred_y': self.test(X, A, split['idx_train']),
                'train_true_y': self.data['graph']['y'][split['idx_train']].numpy(),
                'history': self.history, 'best_epoch': self.best_epoch, 'train_seconds': train_seconds}
