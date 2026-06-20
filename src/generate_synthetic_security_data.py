"""Generate a synthetic cyber-security event dataset.

This script creates a small tabular dataset that mimics network/security logs.
It is intentionally synthetic and safe: no real malware samples are used.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "flow_duration",
    "packet_count",
    "byte_rate",
    "failed_logins",
    "suspicious_dns_queries",
    "file_entropy",
    "process_count",
    "file_write_count",
    "registry_modifications",
    "outbound_connections",
    "unique_destination_ips",
    "port_scan_score",
    "privilege_events",
    "executable_downloads",
]


def generate_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    y = rng.binomial(1, 0.35, size=n_samples)

    # Normal baseline behavior.
    X = pd.DataFrame({
        "flow_duration": rng.gamma(2.0, 20.0, n_samples),
        "packet_count": rng.poisson(65, n_samples),
        "byte_rate": rng.lognormal(7.0, 0.65, n_samples),
        "failed_logins": rng.poisson(0.45, n_samples),
        "suspicious_dns_queries": rng.poisson(0.2, n_samples),
        "file_entropy": rng.normal(4.8, 0.6, n_samples),
        "process_count": rng.poisson(35, n_samples),
        "file_write_count": rng.poisson(8, n_samples),
        "registry_modifications": rng.poisson(2, n_samples),
        "outbound_connections": rng.poisson(12, n_samples),
        "unique_destination_ips": rng.poisson(5, n_samples),
        "port_scan_score": rng.beta(1.2, 8.0, n_samples),
        "privilege_events": rng.poisson(0.3, n_samples),
        "executable_downloads": rng.poisson(0.15, n_samples),
    })

    # Attack/malware-like behavior patterns.
    idx = y == 1
    X.loc[idx, "failed_logins"] += rng.poisson(2.1, idx.sum())
    X.loc[idx, "suspicious_dns_queries"] += rng.poisson(1.2, idx.sum())
    X.loc[idx, "file_entropy"] += rng.normal(0.55, 0.45, idx.sum())
    X.loc[idx, "registry_modifications"] += rng.poisson(3.2, idx.sum())
    X.loc[idx, "outbound_connections"] += rng.poisson(11.0, idx.sum())
    X.loc[idx, "unique_destination_ips"] += rng.poisson(4.8, idx.sum())
    X.loc[idx, "port_scan_score"] += rng.beta(3.0, 3.0, idx.sum()) * 0.35
    X.loc[idx, "privilege_events"] += rng.poisson(1.2, idx.sum())
    X.loc[idx, "executable_downloads"] += rng.poisson(0.9, idx.sum())
    X.loc[idx, "byte_rate"] *= rng.uniform(1.0, 1.65, idx.sum())

    X["file_entropy"] = X["file_entropy"].clip(0, 8)
    X["port_scan_score"] = X["port_scan_score"].clip(0, 1)
    flip = rng.random(n_samples) < 0.04
    y = np.where(flip, 1 - y, y)
    X["label"] = y
    X["label_name"] = np.where(y == 1, "suspicious", "benign")
    return X


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    df = generate_dataset()
    df.to_csv(out_dir / "sample_security_events.csv", index=False)
    print(f"Saved {len(df):,} rows to {out_dir / 'sample_security_events.csv'}")


if __name__ == "__main__":
    main()
