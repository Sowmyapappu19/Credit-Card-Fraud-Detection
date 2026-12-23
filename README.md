# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project develops a machine learning classification system to identify potentially fraudulent credit card transactions.

The project explores transaction data, handles class imbalance, trains and evaluates classification models, and compares their ability to distinguish fraudulent transactions from legitimate ones.

## Problem Statement

Credit card fraud detection is a binary classification problem in which each transaction is classified as:

- **0 – Legitimate transaction**
- **1 – Fraudulent transaction**

The dataset is highly imbalanced, with fraudulent transactions representing only a small proportion of all transactions. Therefore, accuracy alone is not sufficient to evaluate model performance.

## Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset details:

- Original transactions: 284,807
- Features: 30
- Target variable: `Class`
- Legitimate transactions after duplicate removal: 283,253
- Fraudulent transactions after duplicate removal: 473
- Dataset shape after duplicate removal: 283,726 rows and 31 columns

The features `V1` to `V28` are anonymized PCA-transformed features. The dataset also contains `Time` and `Amount`.

### Dataset Setup

1. Download the dataset from Kaggle.
2. Extract the downloaded archive.
3. Place `creditcard.csv` inside `data/raw/`.

The dataset is not included in this repository.

## Project Workflow

1. **Data Inspection:** Examined dataset structure, data types, missing values, and duplicate records.
2. **Data Cleaning:** Removed 1,081 duplicate rows.
3. **Exploratory Data Analysis:** Analyzed class distribution, transaction amounts, transaction time, feature correlations, and potential outliers.
4. **Preprocessing:** Separated input features and target variable, split the data, and scaled `Amount` and `Time` for Logistic Regression.
5. **Class Imbalance:** Investigated the imbalanced target distribution and used class weighting in the Random Forest model.
6. **Model Training:** Trained Logistic Regression and Random Forest classifiers.
7. **Threshold Selection:** Compared classification thresholds using validation data and selected 0.40 for Random Forest based on F1-score.
8. **Evaluation:** Evaluated both models using an untouched test dataset.
9. **Feature Importance:** Examined the Random Forest model's feature importance values.
10. **Sample Data Generation:** Generated sample transaction data for testing the trained model.
11. **Prediction:** Used the trained Random Forest model to predict fraud probabilities and classify transactions.

## Models Used

### 1. Logistic Regression
Used as a baseline classification algorithm.

### 2. Random Forest
Used with class weighting (`balanced_subsample`) to address class imbalance.

## Model Performance

Final results on the held-out test dataset:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 99.9119% | 99.9471% |
| Precision | 84.62% | 89.16% |
| Recall | 57.89% | 77.89% |
| F1-score | 68.75% | 83.15% |
| Average Precision | 69.20% | 80.69% |

Random Forest performed better across all five reported metrics in this experiment.

At a classification threshold of 0.40, Random Forest identified 74 of the 95 fraudulent transactions in the test set, with 9 legitimate transactions incorrectly classified as fraudulent.

### Random Forest Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 56,642 | 9 |
| Fraudulent | 21 | 74 |

- True Negatives (TN): 56,642
- False Positives (FP): 9
- False Negatives (FN): 21
- True Positives (TP): 74


## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   └── processed/
│       └── .gitkeep
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── src/
│   ├── check_dataset.py
│   ├── train_model.py
│   └── predict.py
│
├── create_sample_input.py
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Sowmyapappu19/Credit-Card-Fraud-Detection.git
```

### 2. Navigate into the project folder

```bash
cd Credit-Card-Fraud-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate.bat
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Download and place the dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract the downloaded ZIP file and place `creditcard.csv` inside the following location:

`data/raw/creditcard.csv`

The dataset is not included in this GitHub repository and must be downloaded separately.


### 7. Run the training script

```bash
python src/train_model.py
```
## How to Make Predictions

After training the models, follow these steps to generate predictions for transaction data.

### 1. Generate sample transaction data

Run the following command from the project root directory:

```bash
python create_sample_input.py
```

This creates `data/new_transactions.csv` containing sample transaction records.

### 2. Run the prediction script

Execute:

```bash
python src/predict.py
```

The script loads the trained Random Forest model, calculates fraud probabilities, and classifies transactions using a threshold of 0.40.

### 3. View prediction results

The prediction results are saved to:

`reports/prediction_results.csv`

The output contains:

- **Fraud_Probability:** Estimated probability that a transaction is fraudulent.
- **Prediction:** Final classification (`0` = Legitimate, `1` = Fraudulent).

The input CSV must contain the 30 expected transaction features (`Time`, `V1`–`V28`, and `Amount`) in the correct order.

## Key Learning Outcomes

- Data cleaning and preprocessing
- Exploratory data analysis
- Imbalanced classification
- Logistic Regression and Random Forest
- Classification threshold selection
- Model evaluation using precision, recall, F1-score, and confusion matrix
- Feature importance analysis

## Limitations

- The dataset contains anonymized features, limiting direct interpretation of individual PCA features.
- The project uses a historical dataset and does not represent a real-time production fraud detection system.
- Model performance on this dataset does not guarantee performance on new or real-world transactions.
- Sample prediction records are derived from the original dataset for demonstration purposes and are not an independent evaluation of model performance.
