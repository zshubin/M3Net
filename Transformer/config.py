import argparse
import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import os


class OptInit:
    def __init__(self, logger):
        self.logger = logger
        parser = argparse.ArgumentParser(description='PyTorch implementation of Transformer for water quality prediction')

        # base
        parser.add_argument('--use_cpu', default=False, help='use cpu?')

        # dataset args
        parser.add_argument('--data_dir', type=str, default='./data')
        parser.add_argument('--water_para_class', type=str, default='multi_var',
                            help='multi_var/single_var prediction')
        parser.add_argument('--water_level', type=str, default='multi',
                            help='multi/up/middle/down water level prediction')
        parser.add_argument('--input_step', type=int, default=6, help='input step')
        parser.add_argument('--pred_step', type=int, default=3, help='prediction step')
        parser.add_argument('--batch_size', default=64, type=int, help='mini-batch size (default:64)')

        # train args
        parser.add_argument('--total_epochs', default=1500, type=int, help='number of total epochs to run')
        parser.add_argument('--seed', type=int, default=2025, help='random seed')
        parser.add_argument('--weight_decay', type=float, default=1e-4, help='L2 weight decay')
        parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')
        parser.add_argument('--lr_decay_rate', default=0.75, type=float, help='learning rate decay')
        parser.add_argument('--optim_patience', default=50, type=int, help='learning rate decay patience epoch')

        # model args
        parser.add_argument('--model_name', type=str, default='ADformer', help='ADformer,Reformer,Transformer')
        parser.add_argument('--decomp_way', type=int, default=0, help='0:trandition, 1:Propose')
        parser.add_argument('--trend_way', type=int, default=2, help=' 1:Propose,2:resmlp,0 3:norm')
        parser.add_argument('--attn_way', type=int, default=2, help=' 1:Propose,2:Auto-,0 3:self-attn')
        parser.add_argument('--bucket_size', type=int, default=4, help='for Reformer')
        parser.add_argument('--n_hashes', type=int, default=4, help='for Reformer')
        parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
        parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
        parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
        parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
        parser.add_argument('--d_ff', type=int, default=512, help='dimension of fcn')
        parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
        parser.add_argument('--factor', type=int, default=1, help='attn factor')
        parser.add_argument('--distil', action='store_false',
                            help='whether to use distilling in encoder, using this argument means not using distilling',
                            default=True)
        parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
        parser.add_argument('--embed', type=str, default='timeF',
                            help='time features encoding, options:[timeF, fixed, learned]')
        parser.add_argument('--activation', type=str, default='gelu', help='activation')
        parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
        parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

        args = parser.parse_args()
        if args.water_level == 'multi':
            level_number = 3
        else:
            level_number = 1
        if args.water_para_class == 'multi_var':
            para_num = 5
        else:
            para_num = 1
        if args.water_level == 'multi' and args.water_para_class == 'multi_var':
            args.para_name = ['pH_Upper', 'turbidity_Upper', 'salinity_Upper', 'DO_Upper', 'temperature_Upper',
                   'pH_M', 'turbidity_M', 'salinity_M', 'DO_M', 'temperature_M',
                   'pH_D', 'turbidity_D', 'salinity_D', 'DO_D', 'temperature_D']
        elif args.water_level == 'up' and args.water_para_class == 'multi_var':
            args.para_name = ['pH_U', 'turbidity_U', 'salinity_U', 'DO_U', 'temperature_U']
            args.adj_mat = np.load(os.path.join(args.data_dir, args.water_level+'_level_var_adj.npy'))
        elif args.water_level == 'middle' and args.water_para_class == 'multi_var':
            args.para_name = ['pH_M', 'turbidity_M', 'salinity_M', 'DO_M', 'temperature_M']
        elif args.water_level == 'down' and args.water_para_class == 'multi_var':
            args.para_name = ['pH_D', 'turbidity_D', 'salinity_D', 'DO_D', 'temperature_D']
        elif args.water_level == 'multi' and args.water_para_class == 'single_var':
            args.para_name = ['DO_U', 'DO_M', 'DO_D']
        args.adj_mat = np.load(os.path.join(args.data_dir, args.water_level+'_level_var_adj.npy'))
        args.water_para_num = level_number*para_num
        args.device = torch.device('cuda' if not args.use_cpu and torch.cuda.is_available() else 'cpu')
        args.task = args.water_para_class+'_'+args.water_level+'_level_'+str(args.input_step)+'-'+str(args.pred_step)+'_step'
        args.save_dir = os.path.join('./save_model/{}/'.format(args.model_name), args.task)
        self.args = args
        self._set_seed(self.args.seed)

        # self.args.writer = SummaryWriter(log_dir=self.args.save_dir + '/log/', comment='comment',
        #                                  filename_suffix="_test_your_filename_suffix")
        # loss
        self.args.epoch = 0
        self.args.step = -1

        # self._configure_logger()
        self._print_args()

    def get_args(self):
        return self.args

    def _print_args(self):
        self.logger.info("==========       args      =============")
        for arg, content in self.args.__dict__.items():
            self.logger.info("{}:{}".format(arg, content))
        self.logger.info("==========     args END    =============")
        self.logger.info("\n")



    def _set_seed(self, seed=0):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False



