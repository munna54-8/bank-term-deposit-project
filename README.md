# 🏦 Bank Term Deposit Prediction

A machine learning application to predict whether bank customers will subscribe to term deposits.

## 📚 Project Overview

This project uses multiple machine learning algorithms to predict customer subscription likelihood based on banking data. Users can compare different algorithms and make predictions through an interactive Streamlit web interface.

## 🎯 Features

- **Multi-Algorithm Support**: Compare 6 different ML algorithms
  - K-Nearest Neighbors (KNN)
  - Decision Tree
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Naive Bayes
  - Random Forest

- **Simplified 4-Feature Model**: Fast predictions using only essential features
  - Age
  - Account Balance
  - Housing Loan Status
  - Personal Loan Status

- **Interactive Web Interface**: Built with Streamlit for easy predictions
- **Model Comparison**: View accuracy metrics for different algorithms
- **Collapsible Model Information**: Clean, organized UI with hidden model details

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip or conda

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/bank-term-deposit-project.git
cd bank-term-deposit-project
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501`

## 📊 Model Performance

Algorithm accuracies on test set (4-feature model):

| Algorithm | Accuracy |
|-----------|----------|
| SVM | 64.31% ⭐ |
| Logistic Regression | 63.59% |
| Naive Bayes | 63.46% |
| KNN | 61.71% |
| Random Forest | 60.23% |
| Decision Tree | 59.70% |

## 📁 Project Structure

```
bank-term-deposit-project/
├── app.py                          # Streamlit web application
├── model_training.ipynb            # Model training notebook
├── data_preprocessor.py            # Input validation & preprocessing
├── bank.csv                        # Training dataset
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
├── README.md                       # This file
│
├── Models & Metadata:
├── model_knn.pkl                   # KNN model
├── model_decision_tree.pkl         # Decision Tree model
├── model_logistic_regression.pkl   # Logistic Regression model
├── model_svm.pkl                   # SVM model
├── model_naive_bayes.pkl           # Naive Bayes model
├── model_random_forest.pkl         # Random Forest model
├── scaler_simple.pkl               # Feature scaler
└── models_metadata.json            # Model registry & metadata
```

## 🔄 Workflow

1. **Input Data**: User enters customer information via web interface
2. **Preprocessing**: Data is validated and scaled using trained scaler
3. **Prediction**: Selected algorithm generates prediction
4. **Output**: Displays prediction result with confidence scores

## 💾 Model Training

Models are trained in `model_training.ipynb` using scikit-learn. To retrain:

1. Open the notebook
2. Run all cells
3. Models will be saved as `.pkl` files
4. Metadata will be updated in `models_metadata.json`

## 🛠️ Technologies Used

- **Machine Learning**: scikit-learn
- **Web Framework**: Streamlit
- **Data Processing**: pandas, numpy
- **Model Serialization**: joblib
- **Visualization**: matplotlib, seaborn

## 📝 Usage Example

1. Navigate to the web app (localhost:8501)
2. Click "🤖 Model Information" to expand and select an algorithm
3. Fill in customer information:
   - Age slider (18-95)
   - Account Balance (₹)
   - Housing Loan (Yes/No)
   - Personal Loan (Yes/No)
4. Click "Predict"
5. View prediction and confidence scores

## 🔍 Notes

- Currency displayed (₹) is for reference only - the model treats balance as a numeric value
- The simplified 4-feature model provides fast, reliable predictions
- SVM shows the best accuracy for this dataset

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

## 📄 License

This project is open source and available under the MIT License.
