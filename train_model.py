# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load the dataset
df = pd.read_csv("heart.csv")

# Display the first 5 rows (optional)
print(df.head())

# Separate input features (X) and target (y)
X = df.drop("target", axis=1)   # All columns except 'target'
y = df["target"]                # Target column

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Create the Random Forest model
model = RandomForestClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Save the trained model
joblib.dump(model, "heart_model.pkl")

print("Model trained successfully!")
print("Model saved as heart_model.pkl")