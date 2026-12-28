"""Train ReGAP from a configuration file."""
import argparse
from pathlib import Path
from regap.training import train


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/seed20260331.json'))
    parser.add_argument('--data',type=Path,default=Path('data/observations.csv'))
    parser.add_argument('--output',type=Path,default=Path('results/training'))
    args=parser.parse_args()
    train(args.config,args.data,args.output)


if __name__=='__main__':
    main()
