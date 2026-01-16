## CREDIT CARD FRAUD DETECTION USING MACHINE LEARNING

A machine learning project focused on detecting fraudulent credit card transactions using multiple models. The project addresses the problem of imbalanced data using SMOTE and predicts whether a transaction is fraudulent based on user-provided inputs.

### Project Overview

Credit card fraud detection is a critical application of machine learning due to the highly imbalanced nature of transaction data. This project applies multiple machine learning algorithms to identify fraudulent transactions and compares their performance to select the most effective model.

### Key Highlights

• Implements Random Forest, Logistic Regression, Support Vector Machine (SVM), and K-Nearest Neighbors (KNN)  
• Handles imbalanced data using SMOTE (Synthetic Minority Over-sampling Technique)  
• Applies feature scaling to improve model performance  
• Evaluates models using accuracy, confusion matrix, and classification report  
• Allows user input for real-time fraud prediction  

### Technologies Used

• Python  
• Pandas – data manipulation and preprocessing  
• Scikit-learn – machine learning models and evaluation  
• Imbalanced-learn (SMOTE) – handling imbalanced data  

### Project Files

• `creditcard.py` – Python script for data preprocessing, model training, evaluation, and prediction  
• `cdd.csv` – Dataset containing credit card transaction records  
• `README.md` – Project documentation  

### How to Run the Project

```bash
git clone https://github.com/ShreyaMishra21/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install pandas scikit-learn imbalanced-learn
python creditcard.py
```

### Output

The program trains multiple machine learning models, compares their performance, selects the best-performing model, and predicts whether a given transaction is fraudulent based on user input.

### Author

Shreya Mishra

GitHub: https://github.com/ShreyaMishra21


