from torch import nn
import torch


class Balanced_loss(nn.Module):
    def __init__(self, decay_index=(1,6,11),alpha=0.2, gamma=1, beta=2.0, scale=1.0,num_para=15, seq_length=3,reduction='mean',
                 loss_coff=(1,1,1),activate='sigmoid', device='cpu'):
        """
        smaller deacy_value for harder parameter;
        pred,target:batch*num_para*seq_length;
        reduction="mean" or "sum"
        """
        super(Balanced_loss, self).__init__()
        self.reduction = reduction
        self.seq_length = seq_length
        self.activate = activate
        self.beta = beta
        self.scale = scale
        self.loss_coff = list(loss_coff)
        if isinstance(alpha, list):
            assert len(alpha) == num_para
            self.alpha = torch.unsqueeze(torch.Tensor(alpha),1).repeat(1,seq_length).to(device)
        else:
            assert alpha < 1
            self.alpha = torch.zeros(num_para)
            self.alpha[list(decay_index)] += alpha
            self.alpha[list(set(range(num_para)) - set(decay_index))] += (1 - alpha)
            self.alpha = torch.unsqueeze(self.alpha,1).repeat(1,seq_length).to(device)
        self.gamma = gamma

    def forward(self, pred, target):
        loss_full = 0
        loss = torch.pow(pred - target, 2)
        loss_full += self.loss_coff[0]*torch.mul(self.alpha, loss)
        if self.activate == 'tanh':
            loss_full += self.loss_coff[1] * torch.mul(self.alpha, torch.mul(loss, (torch.tanh(self.beta * torch.abs(pred - target))) ** self.gamma))
        elif self.activate == 'sigmoid':
            loss_full += self.loss_coff[1] * torch.mul(loss, (2 * torch.sigmoid(self.beta * self.alpha * torch.abs(pred - target)) - 1) ** self.gamma)
        else:
            raise ValueError(
                f"Invalid activation: {self.reduction}. Expected one of 'sigmoid', 'tanh'"
            )
        loss_full += self.loss_coff[2]*torch.log(1+loss/self.scale)
        if self.reduction == "sum":
            return torch.sum(loss_full)
        elif self.reduction == "mean":
            return torch.mean(loss_full)
        else:
            raise ValueError(
                f"Invalid reduction mode: {self.reduction}. Expected one of 'none', 'mean'"
            )

