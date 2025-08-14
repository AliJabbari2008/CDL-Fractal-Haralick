from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

def train_eval_classifier(X_train, y_train, X_test, y_test):
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(max_iter=10000, tol=1e-4)
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    return acc, f1, clf
