import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class nconv(nn.Module):
    def __init__(self):
        super(nconv,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,vw->ncwl',(x,A))
        return x.contiguous()


class nconvGLM(nn.Module):
    def __init__(self):
        super(nconvGLM,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,nvw->ncwl',(x,A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self,c_in,c_out):
        super(linear,self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)

    def forward(self,x):
        return self.mlp(x)


class GraphConvolution(Module):
    def __init__(self, Config, in_features, out_features, bias=True,num_nodes=10):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        device = Config.device
        self.weightLeft = nn.Parameter(torch.randn(num_nodes, num_nodes).to(device), requires_grad=True).to(device)
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
    #     self.reset_parameters()
    #
    # def reset_parameters(self):
    #     stdv = 1. / math.sqrt(self.weight.size(1))
    #     self.weight.data.uniform_(-stdv, stdv)
    #     if self.bias is not None:
    #         self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        adj = torch.mm(self.weightLeft, adj[0])
        output = torch.einsum('wv,ncvl->ncwl', (adj, input))
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'


class gcn(nn.Module):
    def __init__(self,c_in,c_out,dropout,support_len,order,num_nodes,device):
        super(gcn,self).__init__()
        self.nconv = nconv()
        c_in = (order*support_len+1)*c_in
        self.mlp = linear(c_in,c_out)
        self.dropout = dropout
        self.order = order

    def forward(self,x,support):
        out = [x]
        for a in support:
            x1 = self.nconv(x,a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1,a)
                out.append(x2)
                x1 = x2
        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class gcnGLM(nn.Module):
    def __init__(self,c_in,c_out,dropout,support_len,order,num_nodes,device):
        super(gcnGLM,self).__init__()
        self.nconvGLM = nconvGLM()
        c_in = (order*support_len+1)*c_in
        self.mlp = linear(c_in,c_out)
        self.dropout = dropout
        self.order = order

    def forward(self,x,adjs):
        out = [x]
        x1 = self.nconvGLM(x,adjs)
        out.append(x1)
        for k in range(2, self.order + 1):
            x2 = self.nconvGLM(x1,adjs)
            out.append(x2)
            x1 = x2

        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class GLM(nn.Module):
    def __init__(self, Config, in_dim,num_node,input_length):
        super(GLM, self).__init__()
        self.in_dim = in_dim
        self.Config = Config
        self.num_node = num_node
        self.input_length = input_length
        self.hidden = 32
        self.start_conv = nn.Conv2d(in_channels=in_dim,out_channels=self.hidden,kernel_size=(1,1))
        self.convs = nn.ModuleList()
        # only diag
        self.mlp1 = nn.Linear(input_length,1)
        self.mlp2 = nn.Linear(self.num_node,1)
        self.mlp3 = nn.Linear(self.hidden,self.num_node)

    def forward(self, input):
        # mlp
        batch_size,_,num_node,_ = input.shape
        x = F.relu(self.start_conv(input))
        x = F.relu(self.mlp1(x))
        x = x.squeeze(dim=3)
        x = F.relu(self.mlp2(x))
        x = x.squeeze(dim=2)
        x = F.relu(self.mlp3(x))
        x = F.dropout(x, self.Config.dropout, training=self.training)

        # generate adj
        device = self.Config.device
        x_matrix = torch.zeros([batch_size,num_node,num_node]).to(device)
        for i in range(num_node - 1):
            x_matrix[:,i,i+1] = x[:,i]
        adj = torch.zeros([batch_size,num_node,num_node],requires_grad=True).to(device)
        adj = adj + x_matrix
        return adj


class gcnWeight(nn.Module):
    def __init__(self,  c_in,c_out,dropout,support_len,order,num_nodes,device):
        super(gcnWeight,self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order
        self.weight = nn.Parameter(torch.randn(num_nodes, num_nodes).to(device), requires_grad=True).to(device)

    def forward(self,x,support):
        out = [x]
        wa = self.weight
        for a in support:
            wa = torch.mm(wa, a)
        x1 = self.nconv(x, wa)
        out.append(x1)
        for k in range(2, self.order + 1):
            x2 = self.nconv(x1, wa)
            out.append(x2)
            x1 = x2
        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class gcn_decomp(nn.Module):
    def __init__(self,  c_in,c_out,dropout,support_len,order,num_nodes,device):
        super(gcn_decomp,self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self,x,support):
        out = [x]
        wa = 1.
        for a in support:
            wa = wa*a
        x1 = self.nconv(x, wa)
        out.append(x1)
        for k in range(2, self.order + 1):
            x2 = self.nconv(x1, wa)
            out.append(x2)
            x1 = x2
        h = torch.cat(out,dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


class gwnet(nn.Module):
    def __init__(self,Config, device, dropout=0.3, supports=None,in_dim=1,out_dim=12,
                 residual_channels=32,dilation_channels=32,skip_channels=256, end_channels=512,
                 kernel_size=4,blocks=8,layers=2,order=3):
        super(gwnet, self).__init__()
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = Config.gcn_bool
        self.device = device
        num_nodes = Config.water_para_num
        self.adjlearn = Config.adj_learn_type
        self.use_LSTM= Config.use_LSTM
        self.supports = supports
        self.adj = None
        input_data_len = Config.input_step
        input_feature = input_data_len
        receptive_field = 1
        self.filter_convs = nn.ModuleList()
        self.lstms = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        # GLM
        if self.gcn_bool and self.adjlearn=='GLM':
            self.GLM = GLM(Config, in_dim, num_nodes, input_data_len).to(device)
            self.GLMadjs = None
        self.start_conv = nn.Conv2d(in_channels=in_dim,out_channels=residual_channels,kernel_size=(1,1))
        self.supports_len = 0
        if supports is not None:
            self.supports_len += len(supports)
        if self.gcn_bool:
            if supports is None:
                self.supports = []
            if self.adjlearn == 'graph-embedding':
                vec_length = 16
            else:
                vec_length = num_nodes
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, vec_length).to(device), requires_grad=True).to(device)
            self.nodevec2 = nn.Parameter(torch.randn(vec_length, num_nodes).to(device), requires_grad=True).to(device)
            if self.adjlearn == 'gcnOfficial' or self.adjlearn == 'chebynet':
                self.adj = nn.Parameter(torch.randn(num_nodes, num_nodes).to(device), requires_grad=True).to(device)
            self.supports_len += 1

        for b in range(self.blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                # dilated convolutions
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1,kernel_size),dilation=new_dilation))
                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))
                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))
                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                new_dilation *=2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool:
                    if self.adjlearn == 'w-wavenet':
                        self.gconv.append(gcnWeight(dilation_channels, residual_channels, dropout,
                                                    support_len=self.supports_len, order=order, num_nodes=num_nodes,
                                                    device=device))
                    elif self.adjlearn == 'wavenet' or self.adjlearn == 'graph-embedding':
                        self.gconv.append(gcn_decomp(dilation_channels, residual_channels, dropout,
                                                    support_len=self.supports_len, order=order, num_nodes=num_nodes,
                                                    device=device))
                    elif self.adjlearn == 'GLM':
                        self.gconv.append(gcnGLM(dilation_channels,residual_channels,dropout,
                                          support_len=self.supports_len,order=order,num_nodes=num_nodes,device=device))
                    elif self.adjlearn == 'gcnOfficial':
                        self.gconv.append(GraphConvolution(Config,input_feature,input_feature,False,num_nodes))
                        input_feature = input_feature - (2-i)
                    elif self.adjlearn == 'chebynet':
                        self.gconv.append(gcn(dilation_channels, residual_channels, dropout,
                                              support_len=self.supports_len, order=order, num_nodes=num_nodes,
                                              device=device))

        if self.use_LSTM:
            self.lstm_last = nn.LSTM(input_size=skip_channels,hidden_size=64,num_layers=2)
            self.dnn_last = nn.Linear(64,3)
        else:
            self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                        out_channels=end_channels,
                                        kernel_size=(1, 1),
                                        bias=True)

            self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                        out_channels=out_dim,
                                        kernel_size=(1, 1),
                                        bias=True)
        self.receptive_field = receptive_field

    def forward(self, input, return_adj=False):
        in_len = input.size(3)
        if in_len<self.receptive_field:
            x = nn.functional.pad(input,(self.receptive_field-in_len,0,0,0))
        else:
            x = input
        x = self.start_conv(x)
        skip = 0
        new_supports = None
        if self.gcn_bool and self.supports is not None:
            if self.adjlearn == 'GLM':
                self.GLMadjs = self.GLM(input)
                if return_adj:
                    return self.GLMadjs
            elif self.adjlearn == 'gcnOfficial' or self.adjlearn == 'chebynet':
                new_supports = self.supports + [F.softmax(F.relu(self.adj), dim=1)]
            elif self.adjlearn == 'w-wavenet' or self.adjlearn == 'graph-embedding' or self.adjlearn == 'wavenet':
                adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
                new_supports = self.supports + [adp]

        for i in range(self.blocks * self.layers):
            residual = x
            filter = self.filter_convs[i](x)
            filter = torch.tanh(filter)
            gate = self.gate_convs[i](x)
            gate = torch.sigmoid(gate)
            x = filter * gate
            # parametrized skip connection
            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :,  -s.size(3):]
            except:
                skip = 0
            skip = s + skip
            if self.gcn_bool and self.supports is not None:
                if self.adjlearn == 'GLM':
                    x = self.gconv[i](x, self.GLMadjs)
                else:
                    x = self.gconv[i](x, new_supports)
            else:
                x = self.residual_convs[i](x)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)
        if self.use_LSTM:
            x = skip.squeeze(dim=3)
            x = x.transpose(1,2)
            x = self.lstm_last(x)[0]
            x = self.dnn_last(x)
            x = x.transpose(1,2)
            x = x.unsqueeze(3)
        else:
            x = F.relu(skip)
            x = F.relu(self.end_conv_1(x))
            x = self.end_conv_2(x)
        return x

