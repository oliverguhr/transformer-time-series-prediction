# Transformer Time Series Prediction

Minimal, self-contained PyTorch examples showing how a small encoder-only Transformer can be trained from scratch for univariate (1D) time-series forecasting.

This repository is intended as an **educational minimal example** rather than a production forecasting library. Each script is self-contained and written to be read top-to-bottom.

> **Looking for a production-grade forecasting toolkit?** Consider libraries such as [Darts](https://github.com/unit8co/darts), [NeuralForecast](https://github.com/Nixtla/neuralforecast), [flow-forecast](https://github.com/AIStream-Peelout/flow-forecast), or pre-trained time-series foundation models (e.g., Chronos, TimesFM).

## Files

- `transformer-singlestep.py` — trains a single-step (next-value) forecasting model and evaluates both 1-step predictions and autoregressive multi-step rollouts.
- `transformer-multistep.py` — trains a masked-horizon multi-step forecasting model that predicts `output_window` (default: 5) future steps in a single forward pass.
- `daily-min-temperatures.csv` — daily minimum temperatures in Melbourne (1981–1990, 3,650 rows), included as a real-world alternative to the default synthetic sine dataset.

## Quickstart

```bash
git clone https://github.com/oliverguhr/transformer-time-series-prediction.git
cd transformer-time-series-prediction

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run either script with default settings (synthetic noisy sine wave, 20 epochs, ~30 seconds on CPU):

```bash
python transformer-singlestep.py
python transformer-multistep.py
```

Run on the included [daily minimum temperature dataset](./daily-min-temperatures.csv):

```bash
python transformer-singlestep.py --dataset temperatures --epochs 50
python transformer-multistep.py --dataset temperatures --epochs 50
```

Both scripts automatically use CUDA or Apple Silicon (MPS) when available and fall back to CPU. Plots are saved to `graph/` without blocking training.

### Useful CLI Options

Run `python transformer-singlestep.py --help` or `python transformer-multistep.py --help` to see all options, including:

- `--dataset {sine,temperatures}` — choose between the synthetic noisy sine wave (default) and `daily-min-temperatures.csv`
- `--epochs N` — number of training epochs (default: `20`)
- `--output-window N` — forecast horizon per forward pass in `transformer-multistep.py` (default: `5`)
- `--feature-size`, `--nhead`, `--dim-feedforward`, `--num-layers` — adjust model size (defaults: `64`, `4`, `256`, `1`, ~50K parameters)
- `--calculate-loss-over-all-values` — (`transformer-multistep.py`) include reconstruction loss on the observed prefix instead of computing MSE only over the masked future horizon
- `--device {auto,cpu,cuda,mps}` — override automatic device selection

## How It Works

### Model Architecture (`TransAm`)

Both scripts use the same compact encoder-only Transformer (~50K parameters by default):

1. **Input projection:** `nn.Linear(1, d_model)` maps each scalar value into the Transformer embedding dimension (`d_model = 64`).
2. **Positional encoding:** Standard sinusoidal `PositionalEncoding` injects sequence order.
3. **Causal Transformer encoder:** A `nn.TransformerEncoder` with an upper-triangular causal attention mask (`-inf` above the main diagonal) ensures position `t` can only attend to positions `<= t`.
4. **Output head:** `nn.Linear(d_model, 1)` projects each position back to a scalar prediction.

> **Why `nn.TransformerEncoder` instead of `nn.TransformerDecoder`?** In PyTorch, `nn.TransformerEncoderLayer` consists of self-attention + feedforward, whereas `nn.TransformerDecoderLayer` adds a cross-attention sublayer for an encoder's `memory`. Combining `nn.TransformerEncoder` with a causal attention mask is therefore architecturally equivalent to a **decoder-only** Transformer (like GPT), without unnecessary cross-attention overhead.

Data is split chronologically (80% train / 20% validation) **before** fitting `MinMaxScaler(-1, 1)` on the training split only, avoiding test-set data leakage.

### Single-step vs. Multi-step Formulation

- **Single-step (`transformer-singlestep.py`):** Given a 100-step window `[x_t, ..., x_{t+99}]`, the target is shifted by 1 step `[x_{t+1}, ..., x_{t+100}]`. To forecast 200 steps into the future, `predict_future()` feeds the model's own prediction back into the sliding window one step at a time.
- **Multi-step (`transformer-multistep.py`):** Given a 100-step window with `output_window = 5`, the last 5 entries are replaced with `0` placeholders (`[x_t, ..., x_{t+94}, 0, 0, 0, 0, 0]`) and the model predicts `[x_{t+95}, ..., x_{t+99}]` in one forward pass (relying on positional encodings to distinguish the 5 masked future slots). `predict_future()` rolls out 200 steps in chunks of `output_window` steps per pass.

### Educational Simplifications & Limitations

To keep the code small and easy to follow, several real-world forecasting techniques are intentionally omitted:

- Univariate input only (no calendar features such as day-of-year, which would help long-horizon weather forecasts).
- Autoregressive rollouts accumulate errors over long horizons, especially on noisy real-world data like daily temperatures.
- Simple zero-masking in `transformer-multistep.py` assumes `0` is a neutral placeholder after `[-1, 1]` scaling; production models typically use a dedicated learned mask token or encoder-decoder / direct multi-horizon heads.

## Generated Plots & Examples

Every `--plot-every` epochs (and on the final epoch), the scripts write two plots into `graph/`:

- `transformer-*-epoch<N>.png`: validation ground truth (blue), forecast (red), and error `pred - truth` (green).
- `transformer-*-future200.png`: initial 100-step input window (blue), 200-step rollout prediction (red), and actual future ground truth (dashed gray).

Below are example outputs generated with the default 50K-parameter single-step model (20 epochs):

1. Training progress on the [daily minimum temperature dataset](./daily-min-temperatures.csv) (`--dataset temperatures`, blue: ground truth, red: 1-step prediction, green: error):

![Single-step validation progress on daily minimum temperatures](docs/result.gif)

2. 200-step autoregressive rollout on the synthetic sine wave given 100 input steps (blue: input window, red: 200-step prediction, dashed gray: actual future values), showing that the model picks up both the oscillation and the slower long-term trend:

![200-step rollout on synthetic sine wave](docs/transformer-future200.png)

## License

MIT — see [license.txt](./license.txt).
