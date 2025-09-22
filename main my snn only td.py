import argparse
from tracking import preprocess_all, ensure_dir_exists
from record import train_snn

def main():
    parser = argparse.ArgumentParser(description='Event-based Tracking + SNN Training')
    parser.add_argument('--raw-root', type=str, default='', help='raw AEDAT root')
    parser.add_argument('--track-root', type=str, default='', help='tracked AEDAT root')
    parser.add_argument('--out-dir', type=str, default='', help='output directory')
    parser.add_argument('-device', type=str, default='cuda', help='device (cuda or cpu)')
    parser.add_argument('-epochs', type=int, default=400, help='number of epochs')  # Ensure it's an integer
    parser.add_argument('-b', '--batch', type=int, default=64, help='batch size')  # Ensure it's an integer
    parser.add_argument('--lr', type=float, default=0.00005, help='learning rate')  # Ensure it's a float
    args = parser.parse_args()

    # Ensure values are correctly converted
    epochs = int(args.epochs)  # Make sure epochs is an integer
    batch_size = int(args.batch)  # Make sure batch size is an integer
    learning_rate = float(args.lr)  # Make sure learning rate is a float

    # prepare dirs
    ensure_dir_exists(args.track_root)
    ensure_dir_exists(args.out_dir)

    # 1) preprocess
    preprocess_all(args.raw_root, args.track_root)

    # 2) train
    train_snn(args.track_root, args.out_dir, args.device, epochs, batch_size, learning_rate)

if __name__ == "__main__":
    main()