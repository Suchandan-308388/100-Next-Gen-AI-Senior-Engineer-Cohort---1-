

# -------------------------------------------------
# Diabetes Prediction Using Artificial Neural Network
# -------------------------------------------------

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential


# -------------------------------------------------
# 1. Project paths
# -------------------------------------------------

# Folder containing diabetes_ann.py
BASE_DIR = Path(__file__).resolve().parent

# diabetes.csv must be in the same folder
DATASET_PATH = BASE_DIR / "diabetes.csv"

# All graph images will be saved in this folder
OUTPUT_DIR = BASE_DIR / "graphs"

# Create the graphs folder automatically
OUTPUT_DIR.mkdir(exist_ok=True)

print("Project folder:")
print(BASE_DIR)

print("\nDataset path:")
print(DATASET_PATH)

print("\nGraphs will be saved in:")
print(OUTPUT_DIR)


# -------------------------------------------------
# 2. Set random seeds
# -------------------------------------------------

np.random.seed(42)
tf.random.set_seed(42)


# -------------------------------------------------
# 3. Load the dataset
# -------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATASET_PATH}\n"
        "Place diabetes.csv in the same folder as diabetes_ann.py."
    )

df = pd.read_csv(DATASET_PATH)

# Remove unwanted spaces from column names
df.columns = df.columns.str.strip()


# Required dataset columns
required_columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]


# Check whether any required column is missing
missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "The dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )


print("\nFirst five records:")
print(df.head())


# -------------------------------------------------
# 4. Explore the dataset
# -------------------------------------------------

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nOutcome distribution:")
print(df["Outcome"].value_counts())


# -------------------------------------------------
# 5. Handle medically invalid zero values
# -------------------------------------------------

columns_with_invalid_zeros = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


# Replace invalid zeros with NaN
df[columns_with_invalid_zeros] = (
    df[columns_with_invalid_zeros].replace(0, np.nan)
)


print("\nMissing values after replacing invalid zeros:")
print(df.isnull().sum())


# Fill missing values using the median
for column in columns_with_invalid_zeros:
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)


print("\nMissing values after median imputation:")
print(df.isnull().sum())


# -------------------------------------------------
# 6. Separate features and target
# -------------------------------------------------

X = df.drop("Outcome", axis=1)
y = df["Outcome"]


print("\nFeature shape:")
print(X.shape)

print("\nTarget shape:")
print(y.shape)


# -------------------------------------------------
# 7. Train-test split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


print("\nTraining feature shape:")
print(X_train.shape)

print("\nTesting feature shape:")
print(X_test.shape)

print("\nTraining target shape:")
print(y_train.shape)

print("\nTesting target shape:")
print(y_test.shape)


# -------------------------------------------------
# 8. Feature scaling
# -------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed.")


# -------------------------------------------------
# 9. Build the ANN model
# -------------------------------------------------

model = Sequential(
    [
        # Input layer
        Input(
            shape=(X_train_scaled.shape[1],)
        ),

        # First hidden layer
        Dense(
            units=16,
            activation="relu",
            name="first_hidden_layer",
        ),

        # Second hidden layer
        Dense(
            units=8,
            activation="relu",
            name="second_hidden_layer",
        ),

        # Output layer
        Dense(
            units=1,
            activation="sigmoid",
            name="output_layer",
        ),
    ]
)


# -------------------------------------------------
# 10. Compile the model
# -------------------------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)


print("\nModel architecture:")
model.summary()


# -------------------------------------------------
# 11. Configure early stopping
# -------------------------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=15,
    restore_best_weights=True,
)


# -------------------------------------------------
# 12. Train the model
# -------------------------------------------------

history = model.fit(
    X_train_scaled,
    y_train,
    validation_split=0.20,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    shuffle=True,
    verbose=1,
)


# -------------------------------------------------
# 13. Display training results
# -------------------------------------------------

final_training_accuracy = history.history["accuracy"][-1]

final_validation_accuracy = history.history[
    "val_accuracy"
][-1]

epochs_completed = len(
    history.history["loss"]
)


print(
    "\nFinal training accuracy:",
    round(final_training_accuracy * 100, 2),
    "%",
)

print(
    "Final validation accuracy:",
    round(final_validation_accuracy * 100, 2),
    "%",
)

print(
    "Number of epochs completed:",
    epochs_completed,
)


# -------------------------------------------------
# 14. Save accuracy graph
# -------------------------------------------------

fig_accuracy, ax_accuracy = plt.subplots(
    figsize=(8, 5)
)

ax_accuracy.plot(
    history.history["accuracy"],
    label="Training Accuracy",
)

ax_accuracy.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy",
)

ax_accuracy.set_xlabel("Epoch")
ax_accuracy.set_ylabel("Accuracy")

ax_accuracy.set_title(
    "Training and Validation Accuracy"
)

ax_accuracy.legend()
ax_accuracy.grid()


accuracy_graph_path = (
    OUTPUT_DIR
    / "training_validation_accuracy.png"
)


fig_accuracy.savefig(
    accuracy_graph_path,
    dpi=300,
    bbox_inches="tight",
)


print("\nAccuracy graph saved at:")
print(accuracy_graph_path)


plt.show()
plt.close(fig_accuracy)


# -------------------------------------------------
# 15. Save loss graph
# -------------------------------------------------

fig_loss, ax_loss = plt.subplots(
    figsize=(8, 5)
)

ax_loss.plot(
    history.history["loss"],
    label="Training Loss",
)

ax_loss.plot(
    history.history["val_loss"],
    label="Validation Loss",
)

ax_loss.set_xlabel("Epoch")
ax_loss.set_ylabel("Loss")

ax_loss.set_title(
    "Training and Validation Loss"
)

ax_loss.legend()
ax_loss.grid()


loss_graph_path = (
    OUTPUT_DIR
    / "training_validation_loss.png"
)


fig_loss.savefig(
    loss_graph_path,
    dpi=300,
    bbox_inches="tight",
)


print("\nLoss graph saved at:")
print(loss_graph_path)


plt.show()
plt.close(fig_loss)


# -------------------------------------------------
# 16. Evaluate the model
# -------------------------------------------------

test_loss, test_accuracy = model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0,
)


print(
    "\nTest loss:",
    round(test_loss, 4),
)

print(
    "Test accuracy:",
    round(test_accuracy * 100, 2),
    "%",
)


# -------------------------------------------------
# 17. Generate predictions
# -------------------------------------------------

y_pred_probabilities = model.predict(
    X_test_scaled,
    verbose=0,
)


# Convert probabilities into 0 or 1
y_pred = (
    y_pred_probabilities >= 0.5
).astype(int).flatten()


# -------------------------------------------------
# 18. Calculate accuracy score
# -------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred,
)


print(
    "\nAccuracy score:",
    round(accuracy * 100, 2),
    "%",
)


# -------------------------------------------------
# 19. Generate confusion matrix
# -------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
)


print("\nConfusion Matrix:")
print(cm)


cm_df = pd.DataFrame(
    cm,
    index=[
        "Actual: No Diabetes",
        "Actual: Diabetes",
    ],
    columns=[
        "Predicted: No Diabetes",
        "Predicted: Diabetes",
    ],
)


print("\nLabelled Confusion Matrix:")
print(cm_df)


# -------------------------------------------------
# 20. Classification report
# -------------------------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Diabetes",
            "Diabetes",
        ],
    )
)


# -------------------------------------------------
# 21. Save confusion matrix graph
# -------------------------------------------------

fig_cm, ax_cm = plt.subplots(
    figsize=(7, 5)
)


cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Diabetes",
        "Diabetes",
    ],
)


cm_display.plot(
    ax=ax_cm
)


ax_cm.set_title(
    "Confusion Matrix: Diabetes Prediction"
)


confusion_matrix_graph_path = (
    OUTPUT_DIR
    / "confusion_matrix.png"
)


fig_cm.savefig(
    confusion_matrix_graph_path,
    dpi=300,
    bbox_inches="tight",
)


print("\nConfusion matrix graph saved at:")
print(confusion_matrix_graph_path)


plt.show()
plt.close(fig_cm)


# -------------------------------------------------
# 22. Final result
# -------------------------------------------------

print("\nProgram completed successfully.")

print("\nSaved graph files:")

print(
    "1.",
    accuracy_graph_path,
)

print(
    "2.",
    loss_graph_path,
)

print(
    "3.",
    confusion_matrix_graph_path,
)