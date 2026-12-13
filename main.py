
from __future__ import annotations
import os
import math
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ML100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download_movielens_100k(data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-100k.zip")
    extract_dir = os.path.join(data_dir, "ml-100k")
    if os.path.isdir(extract_dir) and os.path.exists(os.path.join(extract_dir, "u.data")):
        return extract_dir

    if not os.path.exists(zip_path):
        print(f"Downloading MovieLens 100K to: {zip_path}")
        urllib.request.urlretrieve(ML100K_URL, zip_path)

    print(f"Extracting to: {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)

    if not os.path.isdir(extract_dir):
        for name in os.listdir(data_dir):
            if name.lower().startswith("ml-100k") and os.path.isdir(os.path.join(data_dir, name)):
                extract_dir = os.path.join(data_dir, name)
                break

    return extract_dir


def load_uibase_uitest(ml_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    
    base_path = os.path.join(ml_dir, "u1.base")
    test_path = os.path.join(ml_dir, "u1.test")

    cols = ["user", "item", "rating", "ts"]
    if os.path.exists(base_path) and os.path.exists(test_path):
        train = pd.read_csv(base_path, sep="\t", names=cols, engine="python")
        test = pd.read_csv(test_path, sep="\t", names=cols, engine="python")
        return train, test

    data_path = os.path.join(ml_dir, "u.data")
    if not os.path.exists(data_path):
        raise FileNotFoundError("Could not find u1.base/u1.test or u.data in ml-100k directory.")

    df = pd.read_csv(data_path, sep="\t", names=cols, engine="python")
    df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    cut = int(0.8 * len(df))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def remap_ids(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, int, int]:
    
    all_users = pd.Index(pd.concat([train["user"], test["user"]]).unique())
    all_items = pd.Index(pd.concat([train["item"], test["item"]]).unique())
    user_map = {u: i for i, u in enumerate(all_users)}
    item_map = {v: i for i, v in enumerate(all_items)}

    for df in (train, test):
        df["u"] = df["user"].map(user_map).astype(np.int32)
        df["i"] = df["item"].map(item_map).astype(np.int32)

    return train, test, len(all_users), len(all_items)

@dataclass
class ConflictStats:
    m: int
    n_users: int
    n_items: int
    H_U: float
    H_V: float
    p_conf: float


def compute_conflict_stats(df: pd.DataFrame, n_users: int, n_items: int) -> ConflictStats:

    m = len(df)
    d_u = np.bincount(df["u"].to_numpy(), minlength=n_users).astype(np.int64)
    d_i = np.bincount(df["i"].to_numpy(), minlength=n_items).astype(np.int64)

    H_U = float(np.sum((d_u / m) ** 2))
    H_V = float(np.sum((d_i / m) ** 2))
    p_conf = H_U + H_V - 1.0 / m
    return ConflictStats(m=m, n_users=n_users, n_items=n_items, H_U=H_U, H_V=H_V, p_conf=p_conf)


def predicted_E_rho_B_from_degrees(df: pd.DataFrame, n_users: int, n_items: int, B: int) -> float:
 
    m = len(df)
    d_u = np.bincount(df["u"].to_numpy(), minlength=n_users).astype(np.int64)
    d_i = np.bincount(df["i"].to_numpy(), minlength=n_items).astype(np.int64)

    p_u = d_u / m
    p_i = d_i / m

    EU = float(np.sum(1.0 - np.power(1.0 - p_u, B)))
    EV = float(np.sum(1.0 - np.power(1.0 - p_i, B)))
    return (EU + EV) / (2.0 * B)


def expected_conflicts_given_dataset(p_conf: float, T: int) -> float:
    return (T * (T - 1) / 2.0) * p_conf

@dataclass
class MFConfig:
    k: int = 20
    lr: float = 1e-2
    reg: float = 2e-2
    epochs: int = 5
    seed: int = 0


def rmse(P: np.ndarray, Q: np.ndarray, df: pd.DataFrame) -> float:
    u = df["u"].to_numpy()
    i = df["i"].to_numpy()
    r = df["rating"].to_numpy(dtype=np.float64)
    preds = np.sum(P[u] * Q[i], axis=1)
    return float(np.sqrt(np.mean((r - preds) ** 2)))


def train_sgd(P: np.ndarray, Q: np.ndarray, train: pd.DataFrame, cfg: MFConfig) -> None:
    rng = np.random.default_rng(cfg.seed)
    u = train["u"].to_numpy()
    i = train["i"].to_numpy()
    r = train["rating"].to_numpy(dtype=np.float64)
    n = len(train)

    idx = np.arange(n)
    for _ in range(cfg.epochs):
        rng.shuffle(idx)
        for t in idx:
            uu = u[t]
            ii = i[t]
            rt = r[t]
            pu = P[uu].copy()
            qi = Q[ii].copy()
            e = rt - float(np.dot(pu, qi))
            P[uu] = pu + cfg.lr * (e * qi - cfg.reg * pu)
            Q[ii] = qi + cfg.lr * (e * pu - cfg.reg * qi)


def train_lww_stale(P: np.ndarray, Q: np.ndarray, train: pd.DataFrame, cfg: MFConfig, B: int) -> float:
    rng = np.random.default_rng(cfg.seed)
    u = train["u"].to_numpy()
    i = train["i"].to_numpy()
    r = train["rating"].to_numpy(dtype=np.float64)
    n = len(train)
    idx = np.arange(n)

    retained_sum = 0.0
    batch_count = 0

    for _ in range(cfg.epochs):
        rng.shuffle(idx)
        for start in range(0, n, B):
            batch = idx[start : min(start + B, n)]
            if len(batch) == 0:
                continue

            P0 = P  
            Q0 = Q

            dp: Dict[int, np.ndarray] = {}
            dq: Dict[int, np.ndarray] = {}

            for t in batch:
                uu = int(u[t])
                ii = int(i[t])
                rt = float(r[t])

                pu0 = P0[uu]
                qi0 = Q0[ii]
                e = rt - float(np.dot(pu0, qi0))

                dp[uu] = cfg.lr * (e * qi0 - cfg.reg * pu0)
                dq[ii] = cfg.lr * (e * pu0 - cfg.reg * qi0)

            for uu, d in dp.items():
                P[uu] += d
            for ii, d in dq.items():
                Q[ii] += d

            B_eff = len(batch)
            rho_hat = (len(dp) + len(dq)) / (2.0 * B_eff)
            retained_sum += rho_hat
            batch_count += 1

    return retained_sum / max(batch_count, 1)


def save_plots(out: pd.DataFrame, out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    plt.figure()
    plt.plot(out["B"], out["test_RMSE"], marker="o")
    plt.xlabel("Concurrency proxy B (batch size)")
    plt.ylabel("Test RMSE")
    plt.title("MF test RMSE vs simulated concurrency")
    try:
        plt.xscale("log", base=2)
    except TypeError:
        plt.xscale("log")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    rmse_path = os.path.join(out_dir, "rmse_vs_B.png")
    plt.tight_layout()
    plt.savefig(rmse_path, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(out["B"], out["rho_hat"], marker="o", label="empirical $\\hat\\rho_B$")
    plt.plot(out["B"], out["rho_pred(degrees)"], marker="o", label="predicted $\\mathbb{E}[\\rho_B]$")
    plt.xlabel("Concurrency proxy B (batch size)")
    plt.ylabel("Retained fraction")
    plt.title("Retained work vs simulated concurrency")
    try:
        plt.xscale("log", base=2)
    except TypeError:
        plt.xscale("log")
    plt.ylim(0.0, 1.05)
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()
    rho_path = os.path.join(out_dir, "rho_vs_B.png")
    plt.tight_layout()
    plt.savefig(rho_path, dpi=200)
    plt.close()

    return rmse_path, rho_path


def run_experiment(
    data_dir: str = "./data",
    out_dir: str = "./figures",
    B_list: List[int] = [1, 16, 64, 512],
    T_list: List[int] = [2, 4, 8, 16, 32, 64],
) -> None:
    ml_dir = download_movielens_100k(data_dir)
    train, test = load_uibase_uitest(ml_dir)
    train, test, n_users, n_items = remap_ids(train, test)

    stats = compute_conflict_stats(train, n_users, n_items)
    print("\n=== Degree / conflict stats (train) ===")
    print(f"m={stats.m}, n_users={stats.n_users}, n_items={stats.n_items}")
    print(f"H_U={stats.H_U:.6e}, H_V={stats.H_V:.6e}, p_conf={stats.p_conf:.6e}")
    print(f"Uniform baseline ~ 1/n_users+1/n_items = {(1/n_users + 1/n_items):.6e}")

    print("\n=== Expected number of conflicting pairs among T concurrent updates ===")
    ect_rows = []
    for T in T_list:
        ect = expected_conflicts_given_dataset(stats.p_conf, T)
        ect_rows.append((T, ect, min(1.0, ect)))
    ect_df = pd.DataFrame(ect_rows, columns=["T", "E[C_T | Omega]", "Upper bound on P(C_T>=1)"])
    print(ect_df.to_string(index=False, formatters={
        "E[C_T | Omega]": lambda x: f"{x:.4f}",
        "Upper bound on P(C_T>=1)": lambda x: f"{x:.4f}",
    }))

    cfg = MFConfig(k=20, lr=1e-2, reg=2e-2, epochs=5, seed=0)

    results = []
    for B in B_list:
        rng = np.random.default_rng(cfg.seed)
        P = 0.1 * rng.standard_normal((n_users, cfg.k))
        Q = 0.1 * rng.standard_normal((n_items, cfg.k))

        if B == 1:
            train_sgd(P, Q, train, cfg)
            rho_hat = 1.0
        else:
            rho_hat = train_lww_stale(P, Q, train, cfg, B=B)

        test_rmse = rmse(P, Q, test)
        rho_pred = predicted_E_rho_B_from_degrees(train, n_users, n_items, B=B)
        results.append((B, rho_hat, rho_pred, test_rmse))

    out = pd.DataFrame(results, columns=["B", "rho_hat", "rho_pred(degrees)", "test_RMSE"])
    print("\n MF results vs simulated concurrency ")
    print(out.to_string(index=False, formatters={
        "rho_hat": lambda x: f"{x:.4f}",
        "rho_pred(degrees)": lambda x: f"{x:.4f}",
        "test_RMSE": lambda x: f"{x:.4f}",
    }))

    rmse_path, rho_path = save_plots(out, out_dir)
    print("\nSaved plots:")
    print(f" - {rmse_path}")
    print(f" - {rho_path}")


if __name__ == "__main__":
    run_experiment()