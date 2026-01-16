"""
Credit Card Fraud Detection using Machine Learning with SMOTE
Author: Shreya Mishra
"""

# Importing necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# Loading the dataset
data = pd.read_csv('cdd.csv')  # Ensure 'cdd.csv' is in the same directory or provide the full path

# Splitting the dataset into input features (X) and target (y)
X = data.drop('Class', axis=1)  # All columns except 'Class' are features
y = data['Class']                # The 'Class' column is the target variable

# Split the data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Applying SMOTE to balance the training data
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Standardizing the data while keeping feature names
scaler = StandardScaler()
X_train_smote = pd.DataFrame(scaler.fit_transform(X_train_smote), columns=X_train.columns)  # Keep feature names
X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)                        # Keep feature names

# Random Forest Model Implementation with SMOTE
random_forest_model = RandomForestClassifier(random_state=42)
random_forest_model.fit(X_train_smote, y_train_smote)  # Train the model
y_pred_rf = random_forest_model.predict(X_test)        # Make predictions on the test data

# Evaluate the Random Forest Model
accuracy_rf = accuracy_score(y_test, y_pred_rf)
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
classification_rep_rf = classification_report(y_test, y_pred_rf)
print("Random Forest Model (with SMOTE):")
print(f"Accuracy: {accuracy_rf:.2f}")
print(f"Confusion Matrix:\n{conf_matrix_rf}")
print(f"Classification Report:\n{classification_rep_rf}")
print("-" * 50)

# Logistic Regression Model Implementation with SMOTE
logistic_regression_model = LogisticRegression(random_state=42, max_iter=1000)
logistic_regression_model.fit(X_train_smote, y_train_smote)  # Train the model
y_pred_lr = logistic_regression_model.predict(X_test)        # Make predictions on the test data

# Evaluate the Logistic Regression Model
accuracy_lr = accuracy_score(y_test, y_pred_lr)
conf_matrix_lr = confusion_matrix(y_test, y_pred_lr)
classification_rep_lr = classification_report(y_test, y_pred_lr)
print("Logistic Regression Model (with SMOTE):")
print(f"Accuracy: {accuracy_lr:.2f}")
print(f"Confusion Matrix:\n{conf_matrix_lr}")
print(f"Classification Report:\n{classification_rep_lr}")
print("-" * 50)

# Support Vector Machine (SVM) Model Implementation with SMOTE
svm_model = SVC(random_state=42)
svm_model.fit(X_train_smote, y_train_smote)  # Train the model
y_pred_svm = svm_model.predict(X_test)        # Make predictions on the test data

# Evaluate the SVM Model
accuracy_svm = accuracy_score(y_test, y_pred_svm)
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
classification_rep_svm = classification_report(y_test, y_pred_svm)
print("Support Vector Machine (SVM) Model (with SMOTE):")
print(f"Accuracy: {accuracy_svm:.2f}")
print(f"Confusion Matrix:\n{conf_matrix_svm}")
print(f"Classification Report:\n{classification_rep_svm}")
print("-" * 50)

# K-Nearest Neighbors (KNN) Model Implementation with SMOTE
knn_model = KNeighborsClassifier()
knn_model.fit(X_train_smote, y_train_smote)  # Train the model
y_pred_knn = knn_model.predict(X_test)        # Make predictions on the test data

# Evaluate the KNN Model
accuracy_knn = accuracy_score(y_test, y_pred_knn)
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
classification_rep_knn = classification_report(y_test, y_pred_knn)
print("K-Nearest Neighbors (KNN) Model (with SMOTE):")
print(f"Accuracy: {accuracy_knn:.2f}")
print(f"Confusion Matrix:\n{conf_matrix_knn}")
print(f"Classification Report:\n{classification_rep_knn}")

# Now take inputs from the user to detect fraud or not
print("Please enter values for the features to predict the class:")
feature_names = X.columns.tolist()  # Get the feature names
user_input = []

for feature in feature_names:
    value = float(input(f"Enter value for {feature}: "))  # User inputs feature values
    user_input.append(value)

# Convert the user input to a DataFrame with proper feature names
user_input_df = pd.DataFrame([user_input], columns=feature_names)

# Model accuracies
model_accuracies = {
    "Random Forest": accuracy_rf,
    "Logistic Regression": accuracy_lr,
    "SVM": accuracy_svm,
    "KNN": accuracy_knn
}

# Find the model with the highest accuracy
best_model_name = max(model_accuracies, key=model_accuracies.get)
print(f"The best model is: {best_model_name} with an accuracy of {model_accuracies[best_model_name]:.2f}")

# Predicting using the best model
if best_model_name == "Random Forest":
    predicted_class = random_forest_model.predict(user_input_df)
elif best_model_name == "Logistic Regression":
    predicted_class = logistic_regression_model.predict(user_input_df)
elif best_model_name == "SVM":
    predicted_class = svm_model.predict(user_input_df)
elif best_model_name == "KNN":
    predicted_class = knn_model.predict(user_input_df)

# Display the predicted class
print(f"The predicted class using {best_model_name} is: {predicted_class[0]}")

if predicted_class[0] == 1:
    print("So it is Fraud.")
else:
    print("No Fraud detected.")
