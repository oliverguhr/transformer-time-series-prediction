import argparse
import csv
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so plots save cleanly without blocking
from matplotlib import pyplot
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn

# Tensor layout used throughout this script (PyTorch default for nn.Transformer):
# S = source sequence length (input_window)
# N = batch size
# E = feature / embedding dimension (d_model)

# When False (default), MSE loss is computed only over the last `output_window` masked positions.
# When True, MSE loss is computed over all positions (reconstructing the observed prefix + forecasting the horizon).
calculate_loss_over_all_values = False

input_window = 100  # total window length (observed prefix + masked forecast horizon)
output_window = 5  # number of future steps masked with zeros and predicted in one forward pass
batch_size = 10
train_size = 0.8


def get_device(preferred="auto"):
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # shape: (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        return x + self.pe[: x.size(0)]


class TransAm(nn.Module):
    """Encoder-only Transformer with a causal attention mask for multi-step 1D forecasting."""

    def __init__(
        self,
        feature_size=64,
        num_layers=1,
        nhead=4,
        dim_feedforward=256,
        dropout=0.1,
    ):
        super().__init__()
        self.model_type = "Transformer"
        self.src_mask = None

        self.input_embedding = nn.Linear(1, feature_size)
        self.pos_encoder = PositionalEncoding(feature_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.decoder = nn.Linear(feature_size, 1)
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        # src shape: (input_window, batch_size, 1)
        if (
            self.src_mask is None
            or self.src_mask.size(0) != len(src)
            or self.src_mask.device != src.device
        ):
            self.src_mask = self._generate_square_subsequent_mask(len(src), src.device)

        src = self.input_embedding(src)  # project scalar values (and 0 placeholders) into d_model space
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src, self.src_mask)
        output = self.decoder(output)
        return output

    @staticmethod
    def _generate_square_subsequent_mask(sz, device):
        # Upper-triangular matrix with -inf prevents each position from attending to future steps.
        return torch.triu(torch.full((sz, sz), float("-inf"), device=device), diagonal=1)


def load_series(dataset="sine"):
    """Load either the synthetic noisy sine wave or the daily minimum temperature dataset."""
    if dataset == "sine":
        t = np.arange(0, 400, 0.1)
        amplitude = (
            np.sin(t)
            + np.sin(t * 0.05)
            + np.sin(t * 0.12) * np.random.normal(-0.2, 0.2, len(t))
        )
        return amplitude
    if dataset == "temperatures":
        csv_path = Path(__file__).resolve().parent / "daily-min-temperatures.csv"
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            return np.array([float(row["Temp"]) for row in reader], dtype=np.float64)
    raise ValueError(f"Unknown dataset: {dataset!r}. Expected 'sine' or 'temperatures'.")


def create_inout_sequences(input_data, input_window, output_window):
    """Build sliding-window (input, target) pairs for masked-horizon multi-step forecasting.

    For input_window=100 and output_window=5:
        input  -> [x[i], ..., x[i+94], 0, 0, 0, 0, 0]  (last 5 positions masked with zeros)
        target -> [x[i], ..., x[i+94], x[i+95], ..., x[i+99]]

    Returns a FloatTensor of shape (num_blocks, 2, input_window).
    """
    num_blocks = len(input_data) - input_window + 1
    zeros = np.zeros(output_window, dtype=input_data.dtype)
    inout_seq = []
    for i in range(num_blocks):
        window = input_data[i : i + input_window]
        train_seq = np.concatenate((window[:-output_window], zeros))
        train_label = window
        inout_seq.append((train_seq, train_label))
    return torch.tensor(np.array(inout_seq), dtype=torch.float32)


def get_data(
    dataset="sine",
    input_window=input_window,
    output_window=output_window,
    train_size=train_size,
    device=None,
):
    series = load_series(dataset)

    # Split before scaling to prevent test-set statistics from leaking into training.
    split_idx = int(len(series) * train_size)
    train_raw = series[:split_idx]
    test_raw = series[split_idx:]

    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_raw.reshape(-1, 1)).reshape(-1)
    test_scaled = scaler.transform(test_raw.reshape(-1, 1)).reshape(-1)

    train_sequence = create_inout_sequences(train_scaled, input_window, output_window)
    test_sequence = create_inout_sequences(test_scaled, input_window, output_window)

    if device is not None:
        train_sequence = train_sequence.to(device)
        test_sequence = test_sequence.to(device)
    return train_sequence, test_sequence


def get_batch(source, i, batch_size):
    """Return (src, target) tensors of shape (input_window, batch_len, 1)."""
    batch_len = min(batch_size, len(source) - i)
    data = source[i : i + batch_len]  # shape: (batch_len, 2, input_window)
    src = data[:, 0].transpose(0, 1).unsqueeze(-1)
    target = data[:, 1].transpose(0, 1).unsqueeze(-1)
    return src, target


def compute_loss(criterion, output, targets, output_window, loss_over_all_values):
    if loss_over_all_values:
        return criterion(output, targets)
    return criterion(output[-output_window:], targets[-output_window:])


def train(
    model,
    train_data,
    optimizer,
    criterion,
    scheduler,
    epoch,
    batch_size,
    output_window=output_window,
    loss_over_all_values=calculate_loss_over_all_values,
):
    model.train()
    total_loss = 0.0
    batches_since_log = 0
    start_time = time.time()

    # Shuffle sliding windows each epoch so batches aren't dominated by nearly identical windows.
    perm = torch.randperm(len(train_data), device=train_data.device)
    shuffled_data = train_data[perm]

    num_batches = math.ceil(len(shuffled_data) / batch_size)
    log_interval = max(1, num_batches // 5)

    for batch, i in enumerate(range(0, len(shuffled_data), batch_size), start=1):
        data, targets = get_batch(shuffled_data, i, batch_size)
        optimizer.zero_grad()
        output = model(data)
        loss = compute_loss(
            criterion, output, targets, output_window, loss_over_all_values
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        total_loss += loss.item()
        batches_since_log += 1
        if batch % log_interval == 0:
            cur_loss = total_loss / batches_since_log
            elapsed = time.time() - start_time
            print(
                f"| epoch {epoch:3d} | {batch:5d}/{num_batches:5d} batches | "
                f"lr {scheduler.get_last_lr()[0]:02.6f} | "
                f"{elapsed * 1000 / batches_since_log:5.2f} ms | "
                f"loss {cur_loss:5.5f} | rmse {math.sqrt(cur_loss):5.5f}"
            )
            total_loss = 0.0
            batches_since_log = 0
            start_time = time.time()


def evaluate(
    eval_model,
    data_source,
    criterion,
    output_window=output_window,
    loss_over_all_values=calculate_loss_over_all_values,
    eval_batch_size=1000,
):
    eval_model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(data_source), eval_batch_size):
            data, targets = get_batch(data_source, i, eval_batch_size)
            output = eval_model(data)
            loss = compute_loss(
                criterion, output, targets, output_window, loss_over_all_values
            )
            total_loss += data.size(1) * loss.item()
    return total_loss / len(data_source)


def plot_and_loss(
    eval_model,
    data_source,
    criterion,
    epoch,
    output_window=output_window,
    loss_over_all_values=calculate_loss_over_all_values,
    output_dir=Path("graph"),
    eval_batch_size=1000,
):
    eval_model.eval()
    total_loss = 0.0
    preds = []
    truths = []

    with torch.no_grad():
        for i in range(0, len(data_source), eval_batch_size):
            data, target = get_batch(data_source, i, eval_batch_size)
            output = eval_model(data)
            loss = compute_loss(
                criterion, output, target, output_window, loss_over_all_values
            )
            total_loss += data.size(1) * loss.item()
            # Plot the furthest predicted step (t + output_window) for every sliding window.
            preds.append(output[-1, :, 0].cpu())
            truths.append(target[-1, :, 0].cpu())

    test_result = torch.cat(preds).numpy()
    truth = torch.cat(truths).numpy()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pyplot.figure(figsize=(10, 4))
    pyplot.plot(truth, color="blue", label="Truth")
    pyplot.plot(
        test_result,
        color="red",
        alpha=0.8,
        label=f"Prediction ({output_window}-step ahead)",
    )
    pyplot.plot(test_result - truth, color="green", alpha=0.7, label="Error (pred - truth)")
    pyplot.title(f"Multi-step Validation Forecast (Epoch {epoch}, horizon={output_window})")
    pyplot.xlabel("Validation time step")
    pyplot.ylabel("Normalized value")
    pyplot.legend()
    pyplot.grid(True, which="both")
    pyplot.axhline(y=0, color="k", linewidth=0.8)
    pyplot.tight_layout()
    pyplot.savefig(output_dir / f"transformer-multistep-epoch{epoch}.png")
    pyplot.close()
    return total_loss / len(data_source)


def predict_future(
    eval_model,
    data_source,
    steps,
    input_window=input_window,
    output_window=output_window,
    output_dir=Path("graph"),
):
    """Roll out `steps` future values in chunks of `output_window` steps at a time."""
    eval_model.eval()
    history_window = input_window - output_window
    # Start from the unmasked target of the first validation window as the initial context.
    _, data = get_batch(data_source, 0, 1)  # shape: (input_window, 1, 1)
    zeros = torch.zeros((output_window, 1, 1), device=data.device, dtype=data.dtype)

    with torch.no_grad():
        for _ in range(0, steps, output_window):
            # Take the latest (input_window - output_window) points and append `output_window`
            # zero placeholders to predict the next `output_window` steps in one forward pass.
            model_input = torch.cat((data[-history_window:], zeros), dim=0)
            output = eval_model(model_input)
            data = torch.cat((data, output[-output_window:]), dim=0)

    series = data[: input_window + steps].cpu().view(-1).numpy()
    true_future_len = min(steps, len(data_source) - 1)
    true_future = data_source[1 : 1 + true_future_len, 1, -1].cpu().numpy()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pyplot.figure(figsize=(10, 4))
    pyplot.plot(
        range(input_window, input_window + true_future_len),
        true_future,
        color="gray",
        linestyle="--",
        alpha=0.8,
        label="Ground truth (future)",
    )
    pyplot.plot(
        range(input_window, len(series)),
        series[input_window:],
        color="red",
        label=f"Multi-step rollout ({steps} steps, {output_window}/pass)",
    )
    pyplot.plot(
        range(input_window),
        series[:input_window],
        color="blue",
        label="Input window",
    )
    pyplot.title(f"Multi-step Autoregressive Rollout ({steps} Steps, {output_window}/pass)")
    pyplot.xlabel("Time step")
    pyplot.ylabel("Normalized value")
    pyplot.legend()
    pyplot.grid(True, which="both")
    pyplot.axhline(y=0, color="k", linewidth=0.8)
    pyplot.tight_layout()
    pyplot.savefig(output_dir / f"transformer-multistep-future{steps}.png")
    pyplot.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a minimal PyTorch Transformer for multi-step time-series prediction."
    )
    parser.add_argument(
        "--dataset",
        choices=["sine", "temperatures"],
        default="sine",
        help="Dataset to train on (default: sine).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs (default: 20).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=batch_size,
        help=f"Training batch size (default: {batch_size}).",
    )
    parser.add_argument(
        "--output-window",
        type=int,
        default=output_window,
        help=f"Number of future steps predicted per forward pass (default: {output_window}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.002,
        help="Initial learning rate (default: 0.002).",
    )
    parser.add_argument(
        "--future-steps",
        type=int,
        default=200,
        help="Number of future steps to roll out and plot (default: 200).",
    )
    parser.add_argument(
        "--plot-every",
        type=int,
        default=5,
        help="Save validation and rollout plots every N epochs (default: 5).",
    )
    parser.add_argument(
        "--calculate-loss-over-all-values",
        action="store_true",
        default=calculate_loss_over_all_values,
        help="Also include the observed prefix in the MSE loss instead of only the masked horizon.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("graph"),
        help="Directory where plots are saved (default: graph).",
    )
    parser.add_argument(
        "--feature-size",
        type=int,
        default=64,
        help="Transformer embedding dimension d_model (default: 64).",
    )
    parser.add_argument(
        "--nhead",
        type=int,
        default=4,
        help="Number of attention heads (default: 4).",
    )
    parser.add_argument(
        "--dim-feedforward",
        type=int,
        default=256,
        help="Hidden size of the feedforward network (default: 256).",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="Number of Transformer encoder layers (default: 1).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device to run on (default: auto).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not 1 <= args.output_window < input_window:
        raise ValueError(f"--output-window must be between 1 and {input_window - 1}.")

    torch.manual_seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    device = get_device(args.device)
    print(
        f"Using device: {device} | dataset: {args.dataset} | "
        f"output_window: {args.output_window}"
    )

    train_data, val_data = get_data(
        dataset=args.dataset,
        input_window=input_window,
        output_window=args.output_window,
        train_size=train_size,
        device=device,
    )
    model = TransAm(
        feature_size=args.feature_size,
        num_layers=args.num_layers,
        nhead=args.nhead,
        dim_feedforward=args.dim_feedforward,
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.95)

    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()
        train(
            model,
            train_data,
            optimizer,
            criterion,
            scheduler,
            epoch,
            args.batch_size,
            output_window=args.output_window,
            loss_over_all_values=args.calculate_loss_over_all_values,
        )
        if epoch % args.plot_every == 0 or epoch == args.epochs:
            val_loss = plot_and_loss(
                model,
                val_data,
                criterion,
                epoch,
                output_window=args.output_window,
                loss_over_all_values=args.calculate_loss_over_all_values,
                output_dir=args.output_dir,
            )
            predict_future(
                model,
                val_data,
                args.future_steps,
                input_window=input_window,
                output_window=args.output_window,
                output_dir=args.output_dir,
            )
        else:
            val_loss = evaluate(
                model,
                val_data,
                criterion,
                output_window=args.output_window,
                loss_over_all_values=args.calculate_loss_over_all_values,
            )

        print("-" * 89)
        print(
            f"| end of epoch {epoch:3d} | time: {time.time() - epoch_start_time:5.2f}s | "
            f"valid loss {val_loss:5.5f} | valid rmse {math.sqrt(val_loss):5.5f}"
        )
        print("-" * 89)
        scheduler.step()


if __name__ == "__main__":
    main()
