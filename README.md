# Time-Series Data Generation using GANs

This repository explores synthetic multivariate time-series generation using Generative Adversarial Networks (GANs). It includes experiments on real-world datasets and evaluates generated sequences using statistical similarity measures and downstream predictive utility.

## Project objectives

- Generate synthetic time-series data using GAN-based models.
- Preserve important statistical characteristics and temporal patterns of real data.
- Evaluate synthetic data using distributional metrics and downstream machine-learning performance.
- Compare Bolt-GAN with established GAN-based approaches.

## Models and current experiment

The Energy Appliances experiment uses:

- **Bolt-GAN:** LSTM generator and discriminator with a KL-divergence-based feedback mechanism.
- **TimeGAN-style baseline:** A compact PyTorch implementation for sequential data.
- **CGAN:** Conditional LSTM GAN.
- **CTGAN:** An optional tabular-data baseline. CTGAN is not a sequential generator, so its results should be interpreted separately from sequence-based models.

The current experiment uses 24-timestep windows, a chronological 80:20 training/test split, and a TSTR (Train on Synthetic, Test on Real) evaluation setup. It reports MAE, RMSE, R², Wasserstein distance, and Jensen–Shannon (JS) divergence.

> **Note:** The included Energy Appliances run is a five-epoch, single-seed pilot. It is intended as a reproducible starting point, not as a final benchmark or a claim of statistically significant superiority. Increase the number of epochs and repeat the experiment with multiple random seeds before using results in a research publication.

## Repository structure

```text
Time-Series-Data-Generation-using-GANs/
│
├── dataset/
│   └──                 # Time-series datasets used in experiments
│
├── README.md
├── requirements.txt
├── .gitignore
│
└── BoltGAN_EnergyAppliances_LSTM_KL.py
                         # LSTM Bolt-GAN (KL feedback), CGAN and
                         # TimeGAN-style baseline experiment
```

The repository may also contain notebooks and other dataset-specific experiments.

**Similar experiments can run on different time-series data that are present in the `dataset` folder.** For a new dataset, update the data-loading path and, where necessary, the target-column name and preprocessing settings in the experiment script to match that dataset's structure.

## Dataset

The Energy Appliances experiment uses the Appliances Energy Prediction dataset. The expected CSV filename for the included script is:

```text
KAG_energydata_complete.csv
```

The script currently reads this filename from the project root directory. If you store the file inside `dataset/`, update the `pd.read_csv(...)` path in the script accordingly.

For other datasets:
1. Place the dataset in the `dataset/` folder.
2. Update the CSV path in the script.
3. Ensure the dataset contains numeric time-series features.
4. Update the target column (`Appliances` in the Energy Appliances example) if your dataset uses a different target.
5. Check the time column and chronological ordering before training.

Use datasets that you are permitted to share. Do not upload private, confidential, or personally identifiable information.

## Installation

Python 3.9 or later is recommended.

Clone the repository and enter the project directory:

```bash
git clone https://github.com/hiraZahid-1/Time-Series-Data-Generation-using-GANs.git
cd Time-Series-Data-Generation-using-GANs
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### Optional: CTGAN baseline

CTGAN is an optional dependency. Install it separately if you want to run the CTGAN comparison:

```bash
pip install ctgan
```

## Run the Energy Appliances experiment

Place `KAG_energydata_complete.csv` in the project root (or update the input path in the script), then run:

```bash
python BoltGAN_EnergyAppliances_LSTM_KL.py
```

The script automatically selects CUDA when available; otherwise, it runs on CPU.

### Main configuration

The experiment settings can be changed near the top of the Python script:

| Parameter | Current setting | Description |
|---|---:|---|
| `SEQ_LEN` | 24 | Number of time steps in each sequence |
| `STRIDE` | 12 | Sliding-window step size |
| `EPOCHS` | 5 | Training epochs per model (pilot setting) |
| `BATCH_SIZE` | 64 | Training batch size |
| `HIDDEN` | 32 | LSTM hidden dimension |
| `LATENT` | 16 | Latent noise dimension |
| `SEED` | 42 | Random seed |

For more reliable experimental results, use a larger epoch count and run the experiment with several independent seeds. Keep the data split and evaluation procedure consistent across models.

## Outputs

The experiment creates a `BoltGAN_EnergyAppliances_Results/` directory containing:

- Synthetic data generated by Bolt-GAN, CGAN, and TimeGAN-style models.
- Model training-history CSV files.
- Bolt-GAN KL-feedback history.
- Distribution metrics, including Wasserstein distance and JS divergence.
- TSTR evaluation metrics (MAE, RMSE, and R²).
- Training-loss and model-comparison plots.
- A JSON file summarizing the run configuration.

CTGAN outputs are generated only when the `ctgan` package is installed.

## Evaluation

The experiment uses two complementary evaluation perspectives:

1. **Distributional similarity:** Mean and standard-deviation differences, Wasserstein distance, and JS divergence compare synthetic and real feature distributions.
2. **Downstream utility (TSTR):** A predictive model is trained on synthetic sequences and evaluated on held-out real sequences. MAE and RMSE measure prediction error, while R² measures explained variance.

CTGAN is a tabular synthesizer and does not inherently preserve sequence order. Its output should therefore not be interpreted as equivalent to a time-series generator.

## Reproducibility and research notes

- The data split is chronological to reduce temporal leakage.
- The scaler is fitted on the training portion only.
- Random seeds and main experiment parameters are defined in the script.
- The included TimeGAN-style baseline is a compact PyTorch implementation and is **not** the official implementation released by the original TimeGAN authors.
- The current script is a pilot implementation. Validate the architecture, feedback formulation, convergence, and evaluation protocol before reporting results as final research findings.

## Citation

If you use or build upon this repository, please cite or acknowledge the repository:

```text
Zahid, H. Time-Series Data Generation using GANs.
GitHub: https://github.com/hiraZahid-1/Time-Series-Data-Generation-using-GANs
```

## Author

**Hira Zahid**

GitHub: [hiraZahid-1](https://github.com/hiraZahid-1)

---

For questions, suggestions, or improvements, please use the GitHub Issues section of this repository.
