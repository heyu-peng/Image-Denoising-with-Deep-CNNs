import argparse
import torch
import matplotlib.pyplot as plt
from data import NoisyBSDSDataset, Noisy3DDataset, MultiChannel3DDataset
from argument import parse
from model import DnCNN, UDnCNN, DUDnCNN
import nntools as nt
from utils import DenoisingStatsManager, plot


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # dataset selection based on dataset_type
    if args.dataset_type == 'bsds':
        train_set = NoisyBSDSDataset(
            args.root_dir, image_size=args.image_size, sigma=args.sigma)
        test_set = Noisy3DDataset(
            args.root_dir, mode='test', image_size=args.test_image_size, sigma=args.sigma)
    elif args.dataset_type == '3d':
        train_set = Noisy3DDataset(
            args.root_dir, image_size=args.image_size, sigma=args.sigma)
        test_set = Noisy3DDataset(
            args.root_dir, mode='test', image_size=args.test_image_size, sigma=args.sigma)
    elif args.dataset_type == 'multi_channel_3d':
        train_set = MultiChannel3DDataset(
            args.root_dir, mode='train', image_size=args.image_size, sigma=args.sigma,
            min_nonzero_ratio=args.min_nonzero_ratio)
        test_set = MultiChannel3DDataset(
            args.root_dir, mode='test', image_size=args.test_image_size, sigma=args.sigma,
            min_nonzero_ratio=args.min_nonzero_ratio)
    else:
        raise ValueError('dataset_type must be bsds, 3d, or multi_channel_3d')

    # model
    if args.model == 'dncnn':
        net = DnCNN(args.D, C=args.C, in_channels=args.in_channels, out_channels=args.out_channels).to(device)
    elif args.model == 'udncnn':
        net = UDnCNN(args.D, C=args.C, in_channels=args.in_channels, out_channels=args.out_channels).to(device)
    elif args.model == 'dudncnn':
        net = DUDnCNN(args.D, C=args.C, in_channels=args.in_channels, out_channels=args.out_channels).to(device)
    else:
        raise NameError('Please enter: dncnn, udncnn, or dudncnn')

    # optimizer
    adam = torch.optim.Adam(net.parameters(),lr=args.lr)

    # stats manager
    stats_manager = DenoisingStatsManager()

    # experiment
    exp = nt.Experiment(net, train_set, test_set, adam, stats_manager, batch_size=args.batch_size,
                        output_dir=args.output_dir, perform_validation_during_training=True)

    # run
    if args.plot:
        fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(9, 7))
        exp.run(num_epochs=args.num_epochs, plot=lambda exp: plot(exp, fig=fig, axes=axes,
                                                noisy=test_set[73][0]))
    else:
        exp.run(num_epochs=args.num_epochs)


if __name__ == '__main__':
    args = parse()
    print(args)
    run(args)
