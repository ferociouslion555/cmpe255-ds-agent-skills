# Data

| file | rows | source |
|---|---|---|
| `titanic.csv` | 891 | Kaggle "Titanic: Machine Learning from Disaster" train set (mirror: github.com/datasciencedojo/datasets) |
| `adult.csv` | 48,842 | UCI Adult / Census Income, train + test combined (mirror: github.com/jbrownlee/Datasets, `adult-all.csv`) |

Both files are committed so every run is reproducible. The pipeline makes its own
stratified 80/20 split (seed 42); the original UCI train/test division is not used.
