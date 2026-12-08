from feature_extraction import features_for_file
from recordings import CLASSES, read_recordings
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

recordings = read_recordings()


def load_split(name):
    clips = [(path, label) for path, label, split in recordings if split == name]
    if {label for _, label in clips} != set(CLASSES):
        raise ValueError(f"{name}: include both car and tram before evaluation")
    return [features_for_file(path) for path, _ in clips], [CLASSES.index(label) for _, label in clips]


X_train, y_train = load_split("train")
X_val, y_val = load_split("validation")
X_test, y_test = load_split("test")

# Scale
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Train
clf = SVC(
    kernel="rbf",
    C=1.0
)

clf.fit(X_train, y_train)

# Validation
val_pred = clf.predict(X_val)

print("Validation Results")
print(
    classification_report(
        y_val,
        val_pred,
        target_names=["Car", "Tram"]
    )
)

# Final test
test_pred = clf.predict(X_test)

print("Test Results")
print(
    classification_report(
        y_test,
        test_pred,
        target_names=["Car", "Tram"]
    )
)

print("Confusion Matrix")
print(confusion_matrix(y_test, test_pred))
