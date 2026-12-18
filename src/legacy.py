from core import *

d = X.shape[1]
gamma = lambda s: 1 / (2 * s**2)
models = {
    "Fine tree": DecisionTreeClassifier(max_leaf_nodes=100, random_state=0),
    "Medium tree": DecisionTreeClassifier(max_leaf_nodes=20, random_state=0),
    "Coarse tree": DecisionTreeClassifier(max_leaf_nodes=4, random_state=0),
    "Linear SVM": SVC(kernel="linear"),
    "Quadratic SVM": SVC(kernel="poly", degree=2, gamma="scale", coef0=1),
    "Cubic SVM": SVC(kernel="poly", degree=3, gamma="scale", coef0=1),
    "Fine Gaussian": SVC(kernel="rbf", gamma=gamma(np.sqrt(d) / 4)),
    "Medium Gaussian": SVC(kernel="rbf", gamma=gamma(np.sqrt(d))),
    "Coarse Gaussian": SVC(kernel="rbf", gamma=gamma(np.sqrt(d) * 4)),
    "Fine KNN": KNeighborsClassifier(1),
    "Medium KNN": KNeighborsClassifier(10),
    "Coarse KNN": KNeighborsClassifier(100),
    "Cosine KNN": KNeighborsClassifier(10, metric="cosine", algorithm="brute"),
    "Cubic KNN": KNeighborsClassifier(10, p=3),
    "Weighted KNN": KNeighborsClassifier(10, weights="distance"),
    "AdaBoost": AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=1),
        n_estimators=30,
        learning_rate=0.1,
        random_state=0,
    ),
    "Bagged trees": BaggingClassifier(
        DecisionTreeClassifier(), n_estimators=30, random_state=0
    ),
    "Subspace LDA": BaggingClassifier(
        LinearDiscriminantAnalysis(),
        n_estimators=30,
        max_features=0.5,
        bootstrap=False,
        random_state=0,
    ),
    "Subspace KNN": BaggingClassifier(
        KNeighborsClassifier(1),
        n_estimators=30,
        max_features=0.5,
        bootstrap=False,
        random_state=0,
    ),
}
