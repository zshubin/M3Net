import torch
import torch.nn as nn
import numpy as np
from STGCN_casual import layers
from utils import utility


class STGCNChebGraphConv(nn.Module):
    def __init__(self, args):
        super(STGCNChebGraphConv, self).__init__()
        modules = []
        n_vertex = args.water_para_num
        blocks = args.blocks
        gso = torch.from_numpy(utility.calc_gso(args.adj_mat-np.min(args.adj_mat), args.gso_type).toarray()).to(torch.float32).to(args.device)
        for l in range(len(blocks) - 3):
            modules.append(layers.STConvBlock(args.Kt, args.Ks, n_vertex, blocks[l][-1], blocks[l + 1], args.act_func,
                                              args.graph_conv_type, gso, args.bias, args.dropout))
        self.st_blocks = nn.Sequential(*modules)
        Ko = args.input_step - (len(blocks) - 3) * 2 * (args.Kt - 1)
        self.Ko = Ko
        if self.Ko > 1:
            self.output = layers.OutputBlock(Ko, blocks[-3][-1], blocks[-2], blocks[-1][0], n_vertex, args.act_func,
                                             args.bias, args.dropout)
        elif self.Ko == 0:
            self.fc1 = nn.Linear(in_features=blocks[-3][-1], out_features=blocks[-2][0], bias=args.bias)
            self.fc2 = nn.Linear(in_features=blocks[-2][0], out_features=blocks[-1][0], bias=args.bias)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(p=args.dropout)

    def forward(self, x):
        x = self.st_blocks(x)
        if self.Ko > 1:
            x = self.output(x)
        elif self.Ko == 0:
            x = self.fc1(x.permute(0, 2, 3, 1))
            x = self.relu(x)
            x = self.fc2(x)
        x = x.squeeze()
        return x


class STGCNGraphConv(nn.Module):
    def __init__(self, args):
        super(STGCNGraphConv, self).__init__()
        n_vertex = args.water_para_num
        blocks = args.blocks
        modules = []
        gso = torch.from_numpy(utility.calc_gso(args.adj_mat-np.min(args.adj_mat), args.gso_type).toarray()).to(torch.float32).to(args.device)
        for l in range(len(blocks) - 3):
            modules.append(layers.STConvBlock(args.Kt, args.Ks, n_vertex, blocks[l][-1], blocks[l + 1], args.act_func,
                                              args.graph_conv_type, gso, args.bias, args.dropout))
        self.st_blocks = nn.Sequential(*modules)
        Ko = args.input_step - (len(blocks) - 3) * 2 * (args.Kt - 1)
        self.Ko = Ko
        if self.Ko > 1:
            self.output = layers.OutputBlock(Ko, blocks[-3][-1], blocks[-2], blocks[-1][0], n_vertex, args.act_func,
                                             args.bias, args.dropout)
        elif self.Ko == 0:
            self.fc1 = nn.Linear(in_features=blocks[-3][-1], out_features=blocks[-2][0], bias=args.bias)
            self.fc2 = nn.Linear(in_features=blocks[-2][0], out_features=blocks[-1][0], bias=args.bias)
            self.relu = nn.ReLU()
            self.do = nn.Dropout(p=args.dropout)

    def forward(self, x):
        x = self.st_blocks(x)
        if self.Ko > 1:
            x = self.output(x)
        elif self.Ko == 0:
            x = self.fc1(x.permute(0, 2, 3, 1))
            x = self.relu(x)
            x = self.fc2(x)
        x = x.squeeze()
        return x
