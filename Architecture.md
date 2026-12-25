# Architecture

## Files

```text
Comparison-ANFIS-Classical-Machine-Learning-Models-Python/
├── anfis.py                           ANFISModel and its Keras layers
├── data_preprocessing.py              binarise wine quality, split, scale, save .npy and scalers
├── data_exploration.py                distribution and pair plots into results/
├── train_anfis.py                     ANFIS training, CV, MF snapshots, rule export
├── train_comparison_models.py         SVM, Random Forest, dense NN baselines
├── compare_all_models.py              comparison bar charts and overfitting analysis
├── visualize_membership_functions.py  MF plots before/after training
├── app.py                             Streamlit app
├── main.py                            runs the scripts in order
├── utils.py, scaller.py, view_npy.py  model/result loading, scaler loading, .npy viewer
├── setup.sh, setup.bat, monitor.sh
├── data/                              wine CSVs, Concrete_Data.csv, datasets_summary.json
├── models/, results/                  generated (only .gitkeep committed)
└── docs/                              theory, walkthrough, defence notes, documentation
```

## ANFIS model (`anfis.py`)

`ANFISModel(n_input, n_memb, batch_size, regression)` wires five layers:

| Layer | Role |
| --- | --- |
| `FuzzyLayer` | Gaussian membership degree for each input and fuzzy set, with learned centres and widths |
| `RuleLayer` | Firing strength of every combination of fuzzy sets |
| `NormLayer` | Normalises firing strengths |
| `DefuzzLayer` | Linear (Sugeno, first order) consequent per rule |
| `SummationLayer` | Weighted sum to one output |

The number of rules is `n_memb ** n_input` (`_rules_count` in `train_anfis.py`). `get_membership_functions` and `to_rules_json` read the trained parameters back out.

![Gaussian membership functions learned by ANFIS for six wine features, three functions per feature](https://raw.githubusercontent.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/main/docs/readme/membership-wine.webp)

![Accuracy and loss of ANFIS with 2 membership functions during training on all wines](https://raw.githubusercontent.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/main/docs/readme/anfis-training.webp)

## Preprocessing

- Wine: red and white CSVs merged with a `wine_type` column; `quality > 5` becomes class 1. For each subset (`all`, `red`, `white`) an 80/20 stratified split (seed 42), then a `StandardScaler` fitted on the training part only.
- Concrete: the last column is the target; 80/20 split (seed 42) and a scaler fitted on the training part.

## Data flow

```mermaid
flowchart LR
    W[wine CSVs] --> P[data_preprocessing.py]
    C[Concrete_Data.csv] --> P
    P --> N[data/*.npy + models/scaler*.pkl]
    N --> A[train_anfis.py]
    N --> B[train_comparison_models.py]
    A --> R1[results/anfis_*_results.json, mf_*.npy, rules JSON, plots]
    A --> M1[models/anfis_*.weights.h5]
    B --> R2[results/svm_*, rf_*, nn_* JSON]
    R1 --> V[visualize_membership_functions.py]
    R1 & R2 --> X[compare_all_models.py]
    R1 & R2 & V & X --> S[app.py Streamlit]
```
