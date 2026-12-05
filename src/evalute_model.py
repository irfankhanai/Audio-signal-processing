from feature_extraction import extract_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load datasets
X_train, y_train = extract_dataset(
    "data/train/car",
    "data/train/tram"
)

X_val, y_val = extract_dataset(
    "data/validation/car",
    "data/validation/tram"
)

X_test, y_test = extract_dataset(
    "data/test/car",
    "data/test/tram"
)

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