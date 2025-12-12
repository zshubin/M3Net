import argparse
import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import os


class OptInit:
    def __init__(self, logger):
        self.logger = logger
        parser = argparse.ArgumentParser(description='PyTorch implementation of STGCN-casual for water quality prediction')

        # base
        parser.add_argument('--use_cpu', default=False, help='use cpu?')

        # dataset args
        parser.add_argument('--data_dir', type=str, default='./data')
        parser.add_argument('--water_para_class', type=str, default='multi_var',
                            help='multi_var/single_var prediction')
        parser.add_argument('--water_level', type=str, default='multi',
                            help='multi/up/middle/down water level prediction')
        parser.add_argument('--input_step', type=int, default=48, help='input step')
        parser.add_argument('--pred_step', type=int, default=3, help='prediction step')
        parser.add_argument('--batch_size', default=64, type=int, help='mini-batch size (default:64)')

        # train args
        parser.add_argument('--total_epochs', default=1500, type=int, help='number of total epochs to run')
        parser.add_argument('--seed', type=int, default=2025, help='random seed')
        parser.add_argument('--weight_decay', type=float, default=0.001, help='L2 weight decay')
        parser.add_argument('--lr', default=1e-3, type=float, help='initial learning rate')
        parser.add_argument('--lr_decay_rate', default=0.75, type=float, help='learning rate decay')
        parser.add_argument('--optim_patience', default=25, type=int, help='learning rate decay patience epoch')
        parser.add_argument('--opt', type=str, default='nadamw', choices=['adamw', 'nadamw', 'lion'],
                            help='optimizer, default as nadamw')

        # model args
        parser.add_argument('--model_name', type=str, default='stgcn-casual', help='model_name')
        parser.add_argument('--bias', default=True,  type=bool, help='bias of conv layer True or False')
        parser.add_argument('--dropout', default=0., type=float, help='ratio of dropout')
        parser.add_argument('--Kt', type=int, default=3)  # 时间卷积核大小
        parser.add_argument('--stblock_num', type=int, default=2)  # 时空卷积块的数量
        parser.add_argument('--act_func', type=str, default='glu', choices=['glu', 'gtu'])  # 激活函数类型
        parser.add_argument('--Ks', type=int, default=3, choices=[3, 2])  # 空间卷积核大小
        parser.add_argument('--graph_conv_type', type=str, default='cheb_graph_conv',
                            choices=['cheb_graph_conv', 'graph_conv'])
        parser.add_argument('--gso_type', type=str, default='sym_norm_adj', #sym_norm_lap
                            choices=['sym_norm_lap', 'rw_norm_lap', 'sym_renorm_adj', 'rw_renorm_adj'])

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

        Ko = args.input_step - (args.Kt - 1) * 2 * args.stblock_num
        args.blocks = []
        args.blocks.append([1])  # 输入层
        for l in range(args.stblock_num):
            args.blocks.append([32, 16, 32])
        if Ko == 0:
            args.blocks.append([16])
        elif Ko > 0:
            args.blocks.append([16, 16])
        args.blocks.append([args.pred_step])  # 最终输出层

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



