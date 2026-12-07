"""Five classifiers with different inductive biases, all on the same scaled inputs."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from shiftlab.data import SEED


def build_models(seed: int = SEED) -> dict[str, Pipeline]:
    """Each model is a pipeline, so the scaler is fit on training data only."""
    base = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Gaussian naive Bayes": GaussianNB(),
        "SVM (RBF)": SVC(kernel="rbf", random_state=seed),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=seed),
    }
    return {name: make_pipeline(StandardScaler(), model) for name, model in base.items()}
