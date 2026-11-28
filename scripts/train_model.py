import argparse
from pulsegraph.models.train import train_stgcn


def main():
    parser = argparse.ArgumentParser(description="Entrainement du modele PulseSTGCN")
    parser.add_argument("--epochs", type=int, default=15, help="Nombre d'epoques")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taux d'apprentissage")
    args = parser.parse_args()
    train_stgcn(epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
