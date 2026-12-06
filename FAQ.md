# FAQ

### Which Python version should I use?

The documents disagree. The README says 3.10 or newer; `MANUAL_INSTRUCTION.md` says 3.8 to 3.12 and refers to TensorFlow 2.17; `requirements.txt` pins TensorFlow 2.20.0. Use a Python version that TensorFlow 2.20.0 publishes wheels for (the Docker image uses 3.12).

### Why is training with 3 membership functions on wine so slow?

ANFIS creates one rule per combination of fuzzy sets: `n_memb ** n_input`. Wine uses all 11 features, so 2 sets give 2,048 rules and 3 sets give 177,147 rules. Concrete has 8 features (256 or 6,561 rules). `train_anfis.py` prints the rule count before training. Start with `--memb 2` if memory or time is tight.

### Is there anything to look at without training?

No metrics or models are committed. Run `./setup.sh` (or `python main.py`) once; the Streamlit app only reads what the scripts wrote into `results/` and `models/`.

### The Docker container shows an empty app.

The image only runs `streamlit run app.py`. It does not train models, and `data/` is mounted read-only. Generate `results/` on the host first; the compose file mounts it into the container.

### What does `setup.sh` do differently from `main.py`?

`setup.sh` trains ANFIS on all four dataset variants with 2 and 3 membership functions and cross-validation. `main.py` calls `train_anfis.py` with its defaults, which only covers the combined wine set (`all`) with 2 and 3 functions and no cross-validation.

### How is wine quality turned into two classes?

`quality > 5` is class 1 (good), everything else class 0. The combined set ends up with 4,113 good and 2,384 other wines.

### Are the baselines only SVM and Random Forest?

The README names those two, but `train_comparison_models.py` also trains a small Keras dense network (32-16-1) on wine and saves its results as `nn_wine_results.json`.

### Why is the app in Polish?

The Streamlit labels, plot titles, console messages and the `docs/` notes are in Polish; the README and code comments are in English.
