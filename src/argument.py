import argparse


def parse():
    '''
    Add arguments.
    '''
    parser = argparse.ArgumentParser(
        description='Bird-Species-Classification-Using-Transfer-Learning')

    parser.add_argument('--root_dir', type=str,
                        default='E:/phy/deep_learning/out_fig', help='root directory of dataset')
    parser.add_argument('--output_dir', type=str,
                        default='../checkpoints/', help='directory of saved checkpoints')
    parser.add_argument('--num_epochs', type=int,
                        default=200, help='number of epochs')
    parser.add_argument('--D', type=int,
                        default=6, help='number of dilated convolutional layer')
    parser.add_argument('--C', type=int,
                        default=64, help='number of channels in hidden layers')
    parser.add_argument('--plot', type=bool, default=False,
                        help='plot loss during training or not')
    parser.add_argument('--model', type=str, default='dudncnn',
                        help='dncnn, udncnn, or dudncnn')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='learning rate for training')
    parser.add_argument('--image_size', type=tuple, default=(127, 512, 512), help='depth, height, width for 3D')
    parser.add_argument('--test_image_size', type=tuple, default=(127, 512, 512), help='depth, height, width for 3D')
    parser.add_argument('--in_channels', type=int, default=3, help='input channels')
    parser.add_argument('--out_channels', type=int, default=1, help='output channels')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--sigma', type=int, default=30)
    parser.add_argument('--dataset_type', type=str, default='multi_channel_3d',
                        help='bsds, 3d, multi_channel_3d')
    parser.add_argument('--min_nonzero_ratio', type=float, default=0.1,
                        help='minimum nonzero ratio for smart cropping')

    return parser.parse_args()


class Args():
    '''
    For jupyter notebook
    '''

    def __init__(self):
        self.root_dir = '../dataset/BSDS300/images'
        self.output_dir = '../checkpoints/'
        self.num_epochs = 200
        self.D = 6
        self.C = 64
        self.plot = False
        self.model = 'dudncnn'
        self.lr = 1e-3
        self.image_size = (180, 180)
        self.test_image_size = (320, 320)
        self.in_channels = 3
        self.out_channels = 1
        self.batch_size = 4
        self.sigma = 30
