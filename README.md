# Flight Satisfaction Analysis

Predicting whether an airline passenger is satisfied from their survey ratings and trip details,
and finding which survey questions matter most.

## Data

Source: Kaggle — TODO: add competition link.
Download `train.csv`, `test.csv` and `sample_submission.csv` into `flight_data/` (not tracked in git).

- `train.csv`: 699,635 passengers, 21 features, target `satisfaction` (True/False)
- `test.csv`: 299,844 passengers, no labels (used only for Kaggle submissions)

## Project structure

```
flight_data/      raw Kaggle CSVs (not in git)
notebooks/
  preprocessing.py              shared data cleaning: prep()
  evaluation.py                 shared model scoring: evaluate()
  01_eda.ipynb                  exploratory data analysis
  02_linear_models.ipynb        linear regression, perceptron, logistic regression
  03_nonlinear_models.ipynb     KNN, SVM, trees, random forest, AdaBoost
  04_unsupervised.ipynb         PCA, k-means
  05_survey_and_fairness.ipynb  survey length analysis, subgroup fairness
figures/          saved plots for the report
submissions/      Kaggle submission files
report/           slides and write-up
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order.

## Results

TODO

## Team

TODO
