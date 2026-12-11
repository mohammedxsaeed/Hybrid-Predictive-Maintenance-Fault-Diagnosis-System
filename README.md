# Hybrid Predictive Maintenance & Fault Diagnosis System

A physics-informed machine-learning application for predictive maintenance on the AI4I 2020 manufacturing dataset. The project combines documented failure rules, engineered physical features, a machine-learning model ensemble, and an autoencoder anomaly score in an interactive Streamlit dashboard.

## Key features

- Live failure-risk prediction from product type and five sensor readings.
- CSV upload for batch inference using the same feature-engineering pipeline.
- Physics-informed features for angular speed, mechanical power, temperature difference, and wear/torque strain.
- Explicit AI4I failure-rule features for tool wear, heat dissipation, power, and overstrain risks.
- Model comparison, ablation results, operating points, rule checks, feature importance, generalization results, and fault-type confusion output.
- Retraining workflow for new labelled AI4I-format data from the Streamlit interface.
- Reproducible training scripts and an included trained model bundle for immediate deployment.

## Model zoo and evaluation strategy

The training pipeline now evaluates eight deliberately different model configurations rather than sending identical features and settings to every estimator:

1. Logistic Regression using raw sensor and physics features as an interpretable linear baseline.
2. Distance-weighted KNN using the complete engineered feature set.
3. RBF SVM with class weighting and probability calibration.
4. Balanced Random Forest with constrained depth and feature subsampling.
5. Subsampled, regularized XGBoost with shallow trees.
6. PyTorch MLP (NN), a compact two-hidden-layer neural network.
7. Deep Neural Network, a deeper batch-normalized/dropout/AdamW model with class-weighted loss.
8. Hybrid Autoencoder + Random Forest, which adds an out-of-fold anomaly score.

Each model has its own feature subset or hyperparameters, so the comparison captures meaningful model diversity. The dashboard reports Accuracy, Recall, Precision, F1, and PR-AUC. Since failures are only about 3.39% of the dataset, Accuracy alone is not used for model selection. Thresholds are selected from out-of-fold training scores, and `results/operating_points.csv` shows the trade-off between higher recall and more false alarms.

## Tech stack

- Python 3.11+ (tested in this environment on Python 3.12)
- pandas, NumPy, scikit-learn, XGBoost, PyTorch, SHAP, Matplotlib, joblib
- Streamlit for the web application
- Docker for reproducible container deployment

## Repository layout

```text
.
├── app.py                 # Streamlit dashboard
├── core.py                # Data loading, cleaning, features, model inference
├── pipeline.py            # Training pipeline and model evaluation
├── train.py               # Full training and EDA run
├── seed_check.py          # Repeated-seed stability check
├── run_project.ipynb      # Exploratory notebook
├── requirements.txt       # Python dependencies
├── data/                  # Source dataset and upload example
├── models/                # Trained model bundle and autoencoder weights
├── results/               # Metrics, diagnostics, and EDA output
├── Dockerfile             # CPU-oriented production container
├── .env.example           # Non-secret configuration template
└── LICENSE                # MIT License
```

The `data/`, `models/`, and `results/` directories are intentionally retained because the deployed application reads the included dataset, trained weights, and evaluation assets at runtime. Generated caches, local environments, secrets, logs, and packaging output are excluded by `.gitignore`.

## Local installation

1. Clone the repository and enter it:

   ```bash
   git clone https://github.com/mohammedxsaeed/Hybrid-Predictive-Maintenance-Fault-Diagnosis-System.git
   cd Hybrid-Predictive-Maintenance-Fault-Diagnosis-System
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

4. Optionally copy `.env.example` to `.env` and adjust local runtime settings. The application currently works with its defaults and does not require credentials.

5. Start the dashboard:

   ```bash
   streamlit run app.py
   ```

   Open the URL printed by Streamlit, normally `http://localhost:8501`.

## Training and validation

The repository includes trained assets, so the dashboard can start without retraining. To rebuild the models and diagnostic outputs from the included dataset:

```bash
python train.py
```

For a repeated-seed stability check:

```bash
python seed_check.py
```

Training rewrites files under `models/`, `results/`, and the sample upload file under `data/`. The evaluation protocol uses a stratified 80/20 hold-out, out-of-fold threshold selection on the training portion, and a separate test portion for reporting.

The current regenerated evaluation includes distinct results for the linear, SVM, neural-network, and hybrid configurations. Tree-based models can still converge to similar decisions because the documented AI4I rules are highly predictive; that agreement is a property of the dataset, not duplicated model code.

## Run with Docker

Build and run the CPU-oriented image:

```bash
docker build -t predictive-maintenance .
docker run --rm -p 8501:8501 -e PORT=8501 predictive-maintenance
```

Then open `http://localhost:8501`. The Dockerfile installs the CPU PyTorch wheel instead of pulling CUDA runtime packages, which keeps the deployment suitable for ordinary cloud containers.

## Deploy to Streamlit Community Cloud

1. Create or select the GitHub repository containing this project.
2. In Streamlit Community Cloud, choose **New app**.
3. Select the repository, branch `main`, and main file `app.py`.
4. Deploy with Python 3.11 or another supported Python version.
5. Keep `data/`, `models/`, `results/`, the Python source files, and `requirements.txt` in the repository because the app reads them at runtime.

The included `Dockerfile` also supports container hosts such as Render, Railway, Fly.io, Azure Container Apps, or any platform that can expose port `8501`.

## Input format

For prediction, CSV files should include these columns:

- `Type`: `L`, `M`, or `H`
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

The retraining workflow additionally expects the labelled AI4I failure columns, including `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`.

## Security and repository hygiene

No credentials are required by the application. Secret-like pattern scanning was performed before publication. `.env` files, Streamlit secrets, private keys, virtual environments, caches, logs, and build artifacts are excluded from version control. Use deployment-platform secret management for any future credentials rather than committing them to the repository.

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Mohammed Saeed.
