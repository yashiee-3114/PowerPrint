import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import CONFIG
from src.models.baseline import evaluate_predictions
from src.models.cnn import Seq2PointCNN
from src.models.dataset import Seq2PointNilmDataset


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_one_appliance(
    app: str,
    train_agg: np.ndarray,
    train_y: np.ndarray,
    val_agg: np.ndarray,
    val_y: np.ndarray,
    test_agg: np.ndarray,
    test_y: np.ndarray,
    window_size: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    ckpt_path: Path,
) -> dict:
    train_ds = Seq2PointNilmDataset(train_agg, train_y, window_size=window_size)
    val_ds = Seq2PointNilmDataset(val_agg, val_y, window_size=window_size)
    test_ds = Seq2PointNilmDataset(test_agg, test_y, window_size=window_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = Seq2PointCNN(window_size=window_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()  # Aligns directly with MAE

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_losses.append(float(criterion(model(x), y).item()))

        val_mae = float(np.mean(val_losses)) if val_losses else float("inf")
        print(f"[{app}] epoch {epoch}/{epochs} train_l1={np.mean(train_losses):.3f} val_l1={val_mae:.3f}")
        if val_mae < best_val_loss:
            best_val_loss = val_mae
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in test_loader:
            preds.append(model(x.to(device)).cpu().numpy())

    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    half = window_size // 2
    y_true = test_y[half : half + len(y_pred)]
    return {
        "best_val_l1_w": round(best_val_loss, 3),
        "test_cnn": evaluate_predictions(y_true, y_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Seq2Point 1D CNN baseline.")
    parser.add_argument("--house", type=str, default="CLEAN_House2")
    parser.add_argument("--appliances", nargs="+", default=["Appliance1", "Appliance2", "Appliance3", "Appliance8"])
    parser.add_argument("--window-size", type=int, default=31)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-rows", type=int, default=150000, help="Contiguous tail cap for RAM-safe CPU runs.")
    args = parser.parse_args()

    set_seed(CONFIG.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_dir = CONFIG.processed_data_dir / args.house
    train_df = pd.read_csv(split_dir / "train.csv").iloc[-args.max_rows :]
    val_df = pd.read_csv(split_dir / "val.csv")
    test_df = pd.read_csv(split_dir / "test.csv")

    train_agg = train_df["Aggregate"].to_numpy(dtype=np.float32)
    val_agg = val_df["Aggregate"].to_numpy(dtype=np.float32)
    test_agg = test_df["Aggregate"].to_numpy(dtype=np.float32)

    ckpt_dir = CONFIG.saved_models_dir / "cnn" / args.house
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = CONFIG.evaluation_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for app in args.appliances:
        ckpt_path = ckpt_dir / f"cnn_{app}.pt"
        results[app] = train_one_appliance(
            app=app,
            train_agg=train_agg,
            train_y=train_df[app].to_numpy(dtype=np.float32),
            val_agg=val_agg,
            val_y=val_df[app].to_numpy(dtype=np.float32),
            test_agg=test_agg,
            test_y=test_df[app].to_numpy(dtype=np.float32),
            window_size=args.window_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            ckpt_path=ckpt_path,
        )

    out_path = metrics_dir / f"cnn_{args.house}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved CNN metrics to: {out_path}")


if __name__ == "__main__":
    main()