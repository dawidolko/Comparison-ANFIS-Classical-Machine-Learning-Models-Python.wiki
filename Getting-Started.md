# Getting Started

## Prerequisites

- Python 3.10 or newer per the README, in a version TensorFlow 2.20 supports (see [[FAQ]])
- 4 GB RAM minimum, 8 GB recommended ([`MANUAL_INSTRUCTION.md`](https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/blob/main/MANUAL_INSTRUCTION.md))
- The datasets are committed in `data/`

## Clone

```bash
git clone https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python.git
cd Comparison-ANFIS-Classical-Machine-Learning-Models-Python
```

## Full setup and run

```bash
chmod +x setup.sh
./setup.sh        # macOS / Linux
```

```bat
setup.bat         :: Windows
```

The script creates `venv/`, installs `requirements.txt` and then runs:

```bash
python3 data_preprocessing.py
python3 train_anfis.py --datasets concrete all red white --memb 2 3 --epochs 20 --cv
python3 visualize_membership_functions.py --datasets concrete all red white --memb 2 3
python3 data_exploration.py
python3 train_comparison_models.py
python3 compare_all_models.py
streamlit run app.py
```

The app opens on http://localhost:8501. `monitor.sh` can watch a running setup through `setup_full.log`, if you redirect the setup output there.

![Home page of the Streamlit app with both problems and the ANFIS architecture](https://raw.githubusercontent.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/main/docs/readme/app-home.webp)

## Pipeline without the setup script

```bash
pip install -r requirements.txt
python main.py
streamlit run app.py
```

`main.py` runs exploration, preprocessing, `train_anfis.py` (with its defaults), the baselines, the membership plots and the comparison, one script after another.

## Single steps

```bash
python data_preprocessing.py                     # .npy splits in data/, scalers in models/
python train_anfis.py --datasets all red --memb 2 --epochs 20 [--cv] [--batch-size 32]
python train_comparison_models.py                # SVM, Random Forest, dense NN
python compare_all_models.py                     # comparison charts
python visualize_membership_functions.py --datasets all --memb 2
python view_npy.py results/mf_sigmas_before_all_2memb.npy   # inspect a saved array
```

`train_anfis.py` options: `--datasets` (`concrete`, `all`, `red`, `white`; default `all`), `--memb` (default `2 3`), `--epochs` (default 20), `--batch-size` (default 32), `--cv`.

## Docker

```bash
cd .tools/docker
docker compose up --build
```

This only serves the Streamlit app on port 8501, with `results/` mounted from the host and `data/` mounted read-only. It does not train anything; generate the results on the host first. The Docker README is in Polish.

There are no tests or lint configuration in the repository.
