import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


SELECTED_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count",
    "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


def clip(v, lo=0.0):
    return max(lo, float(v))


def benign_row(rng):
    fdur = rng.uniform(1e4, 5e5)
    fwd_pkts = rng.integers(5, 80)
    bwd_pkts = rng.integers(4, 70)
    fwd_mean = rng.uniform(40, 300)
    bwd_mean = rng.uniform(40, 280)
    flow_bytes = clip((fwd_pkts * fwd_mean + bwd_pkts * bwd_mean) * rng.uniform(0.8, 1.3))
    flow_pkts = clip(fwd_pkts + bwd_pkts)
    iat_mean = rng.uniform(200, 5000)

    row = {
        "Flow Duration": fdur,
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": clip(fwd_pkts * fwd_mean * rng.uniform(0.8, 1.2)),
        "Total Length of Bwd Packets": clip(bwd_pkts * bwd_mean * rng.uniform(0.8, 1.2)),
        "Fwd Packet Length Max": rng.uniform(200, 1500),
        "Fwd Packet Length Min": rng.uniform(20, 80),
        "Fwd Packet Length Mean": fwd_mean,
        "Fwd Packet Length Std": rng.uniform(10, 120),
        "Bwd Packet Length Max": rng.uniform(180, 1300),
        "Bwd Packet Length Min": rng.uniform(20, 80),
        "Bwd Packet Length Mean": bwd_mean,
        "Bwd Packet Length Std": rng.uniform(8, 110),
        "Flow Bytes/s": clip(flow_bytes / max(fdur / 1e6, 1e-3)),
        "Flow Packets/s": clip(flow_pkts / max(fdur / 1e6, 1e-3)),
        "Flow IAT Mean": iat_mean,
        "Flow IAT Std": rng.uniform(20, 1200),
        "Flow IAT Max": iat_mean * rng.uniform(1.5, 8),
        "Flow IAT Min": rng.uniform(1, 100),
        "Fwd IAT Total": rng.uniform(1e3, 2e5),
        "Fwd IAT Mean": rng.uniform(60, 2200),
        "Fwd IAT Std": rng.uniform(10, 900),
        "Fwd IAT Max": rng.uniform(120, 5000),
        "Fwd IAT Min": rng.uniform(1, 80),
        "Bwd IAT Total": rng.uniform(1e3, 2e5),
        "Bwd IAT Mean": rng.uniform(60, 2000),
        "Bwd IAT Std": rng.uniform(10, 800),
        "Bwd IAT Max": rng.uniform(100, 4500),
        "Bwd IAT Min": rng.uniform(1, 80),
        "Fwd PSH Flags": rng.integers(0, 2),
        "Bwd PSH Flags": rng.integers(0, 2),
        "Fwd URG Flags": 0,
        "Bwd URG Flags": 0,
        "Fwd Header Length": rng.uniform(100, 1000),
        "Bwd Header Length": rng.uniform(80, 900),
        "Fwd Packets/s": rng.uniform(5, 400),
        "Bwd Packets/s": rng.uniform(5, 350),
        "Min Packet Length": rng.uniform(20, 80),
        "Max Packet Length": rng.uniform(200, 1500),
        "Packet Length Mean": rng.uniform(60, 500),
        "Packet Length Std": rng.uniform(10, 160),
        "Packet Length Variance": rng.uniform(100, 25000),
        "FIN Flag Count": rng.integers(0, 3),
        "SYN Flag Count": rng.integers(0, 4),
        "RST Flag Count": rng.integers(0, 2),
        "PSH Flag Count": rng.integers(0, 4),
        "ACK Flag Count": rng.integers(2, 40),
        "URG Flag Count": 0,
        "CWE Flag Count": 0,
        "ECE Flag Count": rng.integers(0, 2),
        "Down/Up Ratio": rng.uniform(0.4, 1.8),
        "Average Packet Size": rng.uniform(60, 500),
        "Avg Fwd Segment Size": rng.uniform(50, 420),
        "Avg Bwd Segment Size": rng.uniform(45, 390),
        "Subflow Fwd Packets": fwd_pkts,
        "Subflow Fwd Bytes": clip(fwd_pkts * fwd_mean),
        "Subflow Bwd Packets": bwd_pkts,
        "Subflow Bwd Bytes": clip(bwd_pkts * bwd_mean),
        "Init_Win_bytes_forward": rng.uniform(1024, 65535),
        "Init_Win_bytes_backward": rng.uniform(1024, 65535),
        "act_data_pkt_fwd": rng.integers(2, max(3, fwd_pkts)),
        "min_seg_size_forward": rng.uniform(20, 64),
        "Active Mean": rng.uniform(100, 3500),
        "Active Std": rng.uniform(20, 700),
        "Active Max": rng.uniform(200, 8000),
        "Active Min": rng.uniform(20, 400),
        "Idle Mean": rng.uniform(200, 9000),
        "Idle Std": rng.uniform(20, 1000),
        "Idle Max": rng.uniform(500, 18000),
        "Idle Min": rng.uniform(20, 800),
    }
    return row


def suspicious_row(rng, kind):
    if kind == "DDoS":
        fdur = rng.uniform(1e3, 5e4)
        fwd_pkts = rng.integers(250, 2500)
        bwd_pkts = rng.integers(0, 40)
        syn = rng.integers(120, 900)
        ack = rng.integers(0, 60)
        bytes_rate_boost = rng.uniform(15, 80)
        pkt_rate_boost = rng.uniform(20, 130)
    elif kind == "PortScan":
        fdur = rng.uniform(2e3, 8e4)
        fwd_pkts = rng.integers(60, 450)
        bwd_pkts = rng.integers(0, 20)
        syn = rng.integers(40, 300)
        ack = rng.integers(0, 20)
        bytes_rate_boost = rng.uniform(6, 20)
        pkt_rate_boost = rng.uniform(8, 35)
    else:  # BruteForce
        fdur = rng.uniform(5e3, 2e5)
        fwd_pkts = rng.integers(30, 220)
        bwd_pkts = rng.integers(5, 70)
        syn = rng.integers(20, 120)
        ack = rng.integers(10, 120)
        bytes_rate_boost = rng.uniform(3, 14)
        pkt_rate_boost = rng.uniform(5, 18)

    fwd_mean = rng.uniform(20, 180)
    bwd_mean = rng.uniform(10, 140)
    flow_bytes = clip((fwd_pkts * fwd_mean + bwd_pkts * bwd_mean) * bytes_rate_boost)
    flow_pkts = clip((fwd_pkts + bwd_pkts) * pkt_rate_boost)
    iat_mean = rng.uniform(0.1, 180)

    row = {
        "Flow Duration": fdur,
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": clip(fwd_pkts * fwd_mean * rng.uniform(0.7, 1.6)),
        "Total Length of Bwd Packets": clip(bwd_pkts * bwd_mean * rng.uniform(0.5, 1.5)),
        "Fwd Packet Length Max": rng.uniform(400, 1500),
        "Fwd Packet Length Min": rng.uniform(0, 30),
        "Fwd Packet Length Mean": fwd_mean,
        "Fwd Packet Length Std": rng.uniform(20, 250),
        "Bwd Packet Length Max": rng.uniform(50, 900),
        "Bwd Packet Length Min": rng.uniform(0, 30),
        "Bwd Packet Length Mean": bwd_mean,
        "Bwd Packet Length Std": rng.uniform(10, 180),
        "Flow Bytes/s": clip(flow_bytes / max(fdur / 1e6, 1e-4)),
        "Flow Packets/s": clip(flow_pkts / max(fdur / 1e6, 1e-4)),
        "Flow IAT Mean": iat_mean,
        "Flow IAT Std": rng.uniform(0.1, 80),
        "Flow IAT Max": iat_mean * rng.uniform(1.2, 3.5),
        "Flow IAT Min": rng.uniform(0.0, 1.5),
        "Fwd IAT Total": rng.uniform(20, 8e3),
        "Fwd IAT Mean": rng.uniform(0.2, 90),
        "Fwd IAT Std": rng.uniform(0.1, 70),
        "Fwd IAT Max": rng.uniform(1, 800),
        "Fwd IAT Min": rng.uniform(0.0, 1.0),
        "Bwd IAT Total": rng.uniform(1, 4e3),
        "Bwd IAT Mean": rng.uniform(0.1, 120),
        "Bwd IAT Std": rng.uniform(0.1, 90),
        "Bwd IAT Max": rng.uniform(1, 600),
        "Bwd IAT Min": rng.uniform(0.0, 1.0),
        "Fwd PSH Flags": rng.integers(0, 4),
        "Bwd PSH Flags": rng.integers(0, 3),
        "Fwd URG Flags": rng.integers(0, 2),
        "Bwd URG Flags": rng.integers(0, 2),
        "Fwd Header Length": rng.uniform(80, 2500),
        "Bwd Header Length": rng.uniform(0, 1000),
        "Fwd Packets/s": rng.uniform(200, 15000),
        "Bwd Packets/s": rng.uniform(0, 2000),
        "Min Packet Length": rng.uniform(0, 30),
        "Max Packet Length": rng.uniform(300, 1514),
        "Packet Length Mean": rng.uniform(20, 250),
        "Packet Length Std": rng.uniform(15, 350),
        "Packet Length Variance": rng.uniform(500, 95000),
        "FIN Flag Count": rng.integers(0, 10),
        "SYN Flag Count": syn,
        "RST Flag Count": rng.integers(0, 30),
        "PSH Flag Count": rng.integers(0, 40),
        "ACK Flag Count": ack,
        "URG Flag Count": rng.integers(0, 3),
        "CWE Flag Count": 0,
        "ECE Flag Count": rng.integers(0, 5),
        "Down/Up Ratio": rng.uniform(0.0, 0.6),
        "Average Packet Size": rng.uniform(20, 260),
        "Avg Fwd Segment Size": rng.uniform(20, 220),
        "Avg Bwd Segment Size": rng.uniform(0, 180),
        "Subflow Fwd Packets": fwd_pkts,
        "Subflow Fwd Bytes": clip(fwd_pkts * fwd_mean),
        "Subflow Bwd Packets": bwd_pkts,
        "Subflow Bwd Bytes": clip(bwd_pkts * bwd_mean),
        "Init_Win_bytes_forward": rng.uniform(0, 65535),
        "Init_Win_bytes_backward": rng.uniform(0, 65535),
        "act_data_pkt_fwd": rng.integers(1, max(2, fwd_pkts)),
        "min_seg_size_forward": rng.uniform(0, 40),
        "Active Mean": rng.uniform(1, 800),
        "Active Std": rng.uniform(0.1, 220),
        "Active Max": rng.uniform(10, 1800),
        "Active Min": rng.uniform(0.1, 120),
        "Idle Mean": rng.uniform(0.1, 900),
        "Idle Std": rng.uniform(0.1, 180),
        "Idle Max": rng.uniform(1, 2600),
        "Idle Min": rng.uniform(0.0, 25),
    }
    return row


def generate_dataset(output_path: str, seed: int = 42):
    rng = np.random.default_rng(seed)

    rows = []
    labels = []
    pattern = (
        [("BENIGN", 130), ("DDoS", 60), ("PortScan", 35), ("BruteForce", 25)]
    )

    for label, count in pattern:
        for _ in range(count):
            if label == "BENIGN":
                rows.append(benign_row(rng))
            else:
                rows.append(suspicious_row(rng, label))
            labels.append(label)

    # Add CIC-like metadata columns so the file looks realistic.
    start = datetime(2017, 7, 5, 9, 0, 0)
    meta = []
    for i in range(len(rows)):
        ts = start + timedelta(seconds=i * int(rng.integers(1, 4)))
        src_ip = f"192.168.{int(rng.integers(0, 10))}.{int(rng.integers(2, 254))}"
        dst_ip = f"10.0.{int(rng.integers(0, 5))}.{int(rng.integers(2, 254))}"
        src_port = int(rng.integers(1024, 65535))
        dst_port = int(rng.choice([21, 22, 53, 80, 443, 8080, 3389]))
        meta.append(
            {
                "Flow ID": f"{src_ip}-{dst_ip}-{src_port}-{dst_port}-{int(ts.timestamp())}",
                "Source IP": src_ip,
                "Destination IP": dst_ip,
                "Source Port": src_port,
                "Destination Port": dst_port,
                "Timestamp": ts.strftime("%d/%m/%Y %H:%M:%S"),
            }
        )

    df = pd.DataFrame(rows)
    df = df[SELECTED_FEATURES]

    meta_df = pd.DataFrame(meta)
    out = pd.concat([meta_df, df], axis=1)
    out["Label"] = labels

    # Shuffle to mimic mixed real-time traffic.
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    print(f"Rows: {len(out)}")
    print("Class counts:")
    print(out["Label"].value_counts())


if __name__ == "__main__":
    target = os.path.join("sample_data", "mixed_network_traffic_sample.csv")
    generate_dataset(target, seed=42)
