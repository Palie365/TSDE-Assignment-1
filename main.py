import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.stattools import acf
import statsmodels.api as sm
import numpy as np
import pandas as pd

rng = np.random.default_rng(seed=42)
data = pd.read_csv('data_tsde_assignment_1.csv', header=None).values.flatten()
T=len(data)

def ar1(phi, eps, T):
    X = np.zeros(T)
    for t in range(1, T):
        X[t] = phi * X[t-1] + eps[t]
    return X

def part1_1():
    phi = [0, 0.9, 1, 1.01]

    eps = rng.normal(loc=0.0, scale=1.0, size=1000)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    
    for ax, p in zip(axes, phi):
        path = ar1(p, eps, len(eps))
        ax.plot(path, label=f"phi = {p}")
        ax.set_ylabel("X_t")
        ax.legend(loc="upper left")
        ax.grid(True)

    axes[-1].set_xlabel("t")
    fig.suptitle("AR(1) simulations with different phi values", fontsize=14)
    plt.tight_layout()
    plt.show()

def part1_2(data, lags=20):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    #plot
    axes[0].plot(data, color="tab:blue")
    axes[0].set_title("Data")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("Value")
    axes[0].grid(True)
    
    #sample ACF plot
    plot_acf(data, lags=lags, ax=axes[1])
    axes[1].set_title(f"Sample ACF (to {lags} lags)")
    
    plt.tight_layout()
    plt.show()

def part1_3(data):
    #estimate phi
    acf_vals = acf(data, nlags=20, fft=True)
    phi_hat = acf_vals[1]

    #residuals
    residuals = data[1:] - phi_hat * data[:-1]

    #estimate sigma_e
    mu_res = (np.sum(residuals))/(T-1)
    sigma_hat = np.sqrt((np.sum((residuals - mu_res)**2))/(T-1))

    print("Part 1.3:")
    print(f"Estimated phi: {phi_hat:.4f}")
    print(f"Estimated sigma_e: {sigma_hat:.4f}")

    return residuals

def part1_4(residuals):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    #(a) Residuals over time
    axes[0,0].plot(residuals, color="tab:blue")
    axes[0,0].set_title("Residuals over time")
    axes[0,0].set_xlabel("t")
    axes[0,0].set_ylabel("Residual")

    #(b) Histogram
    axes[0,1].hist(residuals, bins=30, color="tab:orange", edgecolor="black")
    axes[0,1].set_title("Histogram of residuals")

    #(c) QQ-plot
    sm.qqplot(residuals, line="s", ax=axes[1,0])
    axes[1,0].set_title("QQ-plot of residuals vs Normal")

    #(d) SACF up to 20 lags
    plot_acf(residuals, lags=20, ax=axes[1,1])
    axes[1,1].set_title("SACF of residuals (20 lags)")

    plt.tight_layout()
    plt.show()

def ar2(phi1, phi2, eps, T):
    X = np.zeros(T)
    for t in range(2, T):
        X[t] = phi1 * X[t-1] + phi2 * X[t-2] + eps[t]
    return X

def part2_1(T=1000, sigma=1.0):
    eps = rng.normal(0, sigma, size=T)

    params = [
        (0.4, 0.45),
        (0.5, 0.5)
    ]

    #plot AR(2) simulations
    fig, axes = plt.subplots(len(params), 1, figsize=(12, 8), sharex=True)

    for ax, (phi1, phi2) in zip(axes, params):
        path = ar2(phi1, phi2, eps, T)
        ax.plot(path, label=f"$\\phi_1$={phi1}, $\\phi_2$={phi2}")
        ax.set_ylabel("$X_t$")
        ax.legend(loc="upper left")
        ax.grid(True)

    axes[-1].set_xlabel("t")
    fig.suptitle("AR(2) Simulations with Different Parameters", fontsize=14)
    plt.tight_layout()
    plt.show()


def part2_3(data):

    residuals = np.zeros(T)
    for t in range(2, T):
        residuals[t] = data[t] - 0.4 * data[t-1] - 0.45 * data[t-2]
    residuals = residuals[2:]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    #(a) Residuals over time
    axes[0,0].plot(residuals, color="tab:blue")
    axes[0,0].set_title("AR(2) Residuals over time")
    axes[0,0].set_xlabel("t")
    axes[0,0].set_ylabel("Residual")

    #(b) Histogram
    axes[0,1].hist(residuals, bins=30, color="tab:orange", edgecolor="black")
    axes[0,1].set_title("Histogram of AR(2) residuals")

    #(c) QQ-plot
    sm.qqplot(residuals, line="s", ax=axes[1,0])
    axes[1,0].set_title("QQ-plot of AR(2) residuals vs Normal")

    #(d) SACF up to 20 lags
    plot_acf(residuals, lags=20, ax=axes[1,1])
    axes[1,1].set_title("SACF of AR(2) residuals (20 lags)")

    plt.tight_layout()
    plt.show()

def ma1(theta, eps):
    X = np.zeros(T)
    for t in range(1, T):
        X[t] = eps[t] + theta * eps[t-1]
    return X

def part2_4():
    T = 1000
    eps = np.zeros(T)
    eps[0] = 0 
    eps[1:] = rng.normal(0, 1, T-1)

    #sim for theta = 0.5 and theta = 2
    X_05 = ma1(0.5, eps)
    X_2 = ma1(2, eps)

    #plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(X_05, label="MA(1) with θ = 0.5", color="tab:blue")
    axes[0].set_title("MA(1) Time Series (θ = 0.5)")
    axes[0].set_ylabel("X_t")
    axes[0].legend(loc="upper left")
    axes[0].grid(True)

    axes[1].plot(X_2, label="MA(1) with θ = 2", color="tab:orange")
    axes[1].set_title("MA(1) Time Series (θ = 2)")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("X_t")
    axes[1].legend(loc="upper left")
    axes[1].grid(True)
    plt.tight_layout()
    plt.show()

    #plot SACF
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    plot_acf(X_05, lags=20, ax=axes[0], title="SACF for MA(1) with θ = 0.5")
    plot_acf(X_2, lags=20, ax=axes[1], title="SACF for MA(1) with θ = 2")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    part1_1()
    part1_2(data)
    residuals = part1_3(data)
    part1_4(residuals)

    part2_1()
    part2_3(data)

    part2_4()


