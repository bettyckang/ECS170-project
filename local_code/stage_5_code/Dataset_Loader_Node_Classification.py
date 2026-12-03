'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

# Based on the instructor's Dataset_Loader_Node_Classification.py. Changes:
#  - the node file is read with pandas (the 55 MB pubmed file takes seconds instead of minutes with genfromtxt)
#  - self-loops listed in the link file (124 in citeseer) are dropped before the identity is added, so no node counts twice
#  - the adjacency is binary: a citation in both directions is one undirected edge
#  - feature rows are normalized to sum to 1, as in the GCN paper
#  - the propagation matrix can be built three ways for the ablation study (normalization attribute)
#  - the train/val/test split is drawn in Setting_Random_Split, since it changes with every random seed
#  - torch.sparse.FloatTensor (deprecated) is replaced by torch.sparse_coo_tensor

from local_code.base_class.dataset import dataset
import torch
import numpy as np
import pandas as pd
import scipy.sparse as sp


class Dataset_Loader(dataset):
    data = None
    dataset_name = None
    # 'sym': D^-1/2 (A + I) D^-1/2 (the GCN paper's renormalization trick)
    # 'row': D^-1 (A + I) (each node averages itself and its neighbours)
    # 'sym_no_self': D^-1/2 A D^-1/2 (neighbours only, the node's own features are left out)
    normalization = 'sym'
    normalize_features = True

    def __init__(self, seed=None, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)

    def adj_normalize(self, mx):
        """normalize sparse matrix: D^-1/2 M D^-1/2"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx

    def row_normalize(self, mx):
        """normalize sparse matrix: D^-1 M (every row sums to 1; all-zero rows stay zero)"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1.0).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        return sp.diags(r_inv).dot(mx)

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        return torch.sparse_coo_tensor(indices, values, torch.Size(sparse_mx.shape)).coalesce()

    def propagation_matrix(self, adj):
        n = adj.shape[0]
        if self.normalization == 'sym':
            return self.adj_normalize(adj + sp.eye(n))
        if self.normalization == 'row':
            return self.row_normalize(adj + sp.eye(n))
        if self.normalization == 'sym_no_self':
            return self.adj_normalize(adj)
        raise ValueError('unknown normalization: %s' % self.normalization)

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # load node data from file: <node_id> <features> <class label>, tab separated
        nodes = pd.read_csv('{}/node'.format(self.dataset_source_folder_path), sep='\t', header=None, dtype=str)
        features = sp.csr_matrix(nodes.iloc[:, 1:-1].to_numpy(dtype=np.float32))
        if self.normalize_features:
            features = self.row_normalize(features)
        # sorted, so class k means the same class in every run
        class_names = sorted(nodes.iloc[:, -1].unique())
        class_index = {c: k for k, c in enumerate(class_names)}
        labels = np.array([class_index[c] for c in nodes.iloc[:, -1]], dtype=np.int64)

        # load link data from file and build graph
        idx = np.array(nodes.iloc[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        edges = edges[edges[:, 0] != edges[:, 1]]
        n = len(idx)
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(n, n), dtype=np.float32)
        # links are directed (B cites A); the GCN treats each citation as an undirected, unweighted edge
        adj = ((adj + adj.T) > 0).astype(np.float32)
        norm_adj = self.propagation_matrix(adj)

        # convert to pytorch tensors
        graph = {'node': idx_map, 'edge': edges, 'X': torch.FloatTensor(np.array(features.todense())),
                 'y': torch.LongTensor(labels),
                 'utility': {'A': self.sparse_mx_to_torch_sparse_tensor(norm_adj), 'reverse_idx': reverse_idx_map,
                             'class_names': class_names, 'undirected_edges': int(adj.nnz // 2)}}
        print('nodes: %d, undirected edges: %d, features: %d, classes: %d'
              % (n, adj.nnz // 2, features.shape[1], len(class_names)))
        # the train/val/test indices depend on the random seed, so Setting_Random_Split adds them
        self.data = {'graph': graph, 'train_test_val': None}
        return self.data
