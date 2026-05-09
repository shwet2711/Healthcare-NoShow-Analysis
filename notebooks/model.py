# =====================================
# STEP 7: MACHINE LEARNING MODEL (IMPROVED)
# Healthcare Appointment No-Show Project
# =====================================

# 1️⃣ Import required libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =====================================
# 2️⃣ Load cleaned dataset
# =====================================
df = pd.read_csv("data/final_cleaned_no_show_data.csv")

print("Dataset Loaded Successfully")
print("Dataset Shape:", df.shape)

# =====================================
# 3️⃣ Select Features (X) and Target (y)
# =====================================
X = df[['Gender', 'Age', 'Scholarship', 'Hypertension',
        'Diabetes', 'Alcoholism', 'Handicap',
        'SMS_received', 'Waiting_Days']].copy()   # ✅ FIX: use .copy()

y = df['No-show']

# =====================================
# 4️⃣ Encode Categorical Variables
# =====================================
le = LabelEncoder()
X.loc[:, 'Gender'] = le.fit_transform(X['Gender'])  # ✅ FIXED warning

# =====================================
# 5️⃣ Train-Test Split
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # ✅ keeps class balance in train & test
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# =====================================
# 6️⃣ Train Logistic Regression Model (IMPROVED)
# =====================================
model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'   # ✅ KEY improvement for No-show prediction
)

model.fit(X_train, y_train)

print("Model Training Completed")

# =====================================
# 7️⃣ Make Predictions
# =====================================
y_pred = model.predict(X_test)

# =====================================
# 8️⃣ Evaluate Model Performance
# =====================================
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================================
# END OF STEP 7
# =====================================
import pickle

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)
