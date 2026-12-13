import time

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def evaluate(model, X_train, y_train, X_val, y_val):
    """Fit any model and return its validation scores as a dict."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    if hasattr(model, "predict_proba"):
        score, cutoff = model.predict_proba(X_val)[:, 1], 0.5   # probability of satisfied
    elif hasattr(model, "decision_function"):
        score, cutoff = model.decision_function(X_val), 0.0     # e.g. SVM, perceptron: signed distance to the boundary
    else:
        score, cutoff = model.predict(X_val), 0.5               # e.g. LinearRegression: raw score
    pred = (score > cutoff).astype(int)

    return {
        "accuracy": accuracy_score(y_val, pred),
        "precision": precision_score(y_val, pred),
        "recall": recall_score(y_val, pred),
        "F1": f1_score(y_val, pred),
        "AUC": roc_auc_score(y_val, score),
        "fit time (s)": fit_seconds,
    }
