import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("data/results/metrics.csv")
    plt.figure()
    plt.plot(df["Noise"], df["Accuracy"]*100, marker="o")
    plt.xlabel("Gaussian noise sigma"); plt.ylabel("Accuracy (%)"); plt.title("Accuracy vs Noise"); plt.grid(True)
    plt.tight_layout(); plt.savefig("data/results/accuracy_vs_noise.png", dpi=150)
    plt.figure()
    plt.plot(df["Noise"], df["F1"], marker="o")
    plt.xlabel("Gaussian noise sigma"); plt.ylabel("F1-score (macro)"); plt.title("F1 vs Noise"); plt.grid(True)
    plt.tight_layout(); plt.savefig("data/results/f1_vs_noise.png", dpi=150)

if __name__ == "__main__":
    main()