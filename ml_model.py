import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

# ========== 1) Load the data ==========
df = sns.load_dataset("titanic")

# ========== 2) Prepare the data ==========
# Keep only the columns we need
df = df[["survived", "pclass", "sex", "age", "fare"]].copy()

# Fill missing ages with the median
df["age"] = df["age"].fillna(df["age"].median())

# Models only understand numbers, so convert sex to numbers
df["sex"] = df["sex"].map({"male": 0, "female": 1})

# ========== 3) Split features (X) and target (y) ==========
X = df[["pclass", "sex", "age", "fare"]]  # inputs the model learns from
y = df["survived"]                        # what we want to predict

# 80% for training, 20% for testing (random_state makes results repeatable)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Train size:", len(X_train), "| Test size:", len(X_test))

# ========== 4) Train the model ==========
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ========== 5) Evaluate the model ==========
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 1), "%")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")

# ========== 6) Predict for a new passenger ==========
# A 25-year-old woman, 1st class, ticket price 80
new_passenger = pd.DataFrame(
    [[1, 1, 25, 80]], columns=["pclass", "sex", "age", "fare"]
)
chance = model.predict_proba(new_passenger)[0][1]
print("Survival chance:", round(chance * 100, 1), "%")
