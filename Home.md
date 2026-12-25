# ANFIS vs Classical Machine Learning

![ANFIS vs Classical Machine Learning: a picture of the project above a band with its logo, its name and dawidolko.pl](https://raw.githubusercontent.com/wiki/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/images/banner.jpg)

A university project that compares an Adaptive Neuro-Fuzzy Inference System (ANFIS) with classical models on two datasets:

- **Wine Quality** (red and white combined, plus each type on its own): binary classification, quality above 5 counts as good
- **Concrete Compressive Strength**: regression of strength in MPa

ANFIS is implemented from scratch as Keras layers in `anfis.py` (Gaussian membership functions, rule layer, normalisation, first-order Sugeno consequents, summation). Its membership parameters stay accessible after training, so the project can plot the learned fuzzy sets and export the rules as JSON. The baselines are an SVM, a Random Forest and a small dense neural network. A Streamlit app presents the results.

Video demo: [YouTube](https://youtu.be/O3X3MsWPVi8). The project runs locally only.

**Authors** (listed in the app's sidebar): Dawid Olko, Piotr Smoła, Jakub Opar, Michał Pilecki.

## Data

From [`data/datasets_summary.json`](https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/blob/main/data/datasets_summary.json) (80/20 stratified split, seed 42):

| Wine subset | Rows | Train / test | Class 0 / class 1 |
| --- | --- | --- | --- |
| all | 6,497 | 5,197 / 1,300 | 2,384 / 4,113 |
| red | 1,599 | 1,279 / 320 | 744 / 855 |
| white | 4,898 | 3,918 / 980 | 1,640 / 3,258 |

Concrete: 1,030 rows and 8 features in `data/concrete-strength/Concrete_Data.csv`, split 80/20.

No trained models or metrics are committed (`models/` and `results/` hold only `.gitkeep`), so this wiki quotes no scores.

![Histogram of the wine quality scores and the two classes, 2,384 low and 4,113 high](https://raw.githubusercontent.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/main/docs/readme/wine-classes.webp)

## Features

- ANFIS with 2 or 3 membership functions per input, for each dataset variant (`concrete`, `all`, `red`, `white`)
- Optional 5-fold cross-validation of ANFIS (`--cv`)
- Membership functions saved before and after training and plotted by `visualize_membership_functions.py`
- Rule export to JSON (`ANFISModel.to_rules_json`)
- Baselines: SVC/SVR in `make_pipeline(StandardScaler(), ...)`, Random Forest classifier and regressor, and a Keras dense network for wine
- Comparison charts and an overfitting analysis (`compare_all_models.py`)
- Streamlit app with five sections: Home, ANFIS results, rules and history, model comparison, data analysis (labels in Polish)

![Model comparison page of the Streamlit app with train and test accuracy of the five wine models](https://raw.githubusercontent.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/main/docs/readme/app-comparison.webp)

## Tech stack

From [`requirements.txt`](https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/blob/main/requirements.txt): TensorFlow 2.20.0, NumPy 2.0+, pandas 2.2+, scikit-learn 1.5+, Matplotlib 3.9+, seaborn 0.13+, Streamlit 1.39+, Pillow 10+.

Theory notes, a walkthrough and defence notes (Polish) are in [`docs/`](https://github.com/dawidolko/Comparison-ANFIS-Classical-Machine-Learning-Models-Python/tree/main/docs).

## Pages

- [[Getting Started|Getting-Started]]
- [[Architecture]]
- [[FAQ]]
- [[Support]]
