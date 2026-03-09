# 🏦 Bank Term Deposit Prediction System

A machine learning application that predicts whether bank customers will subscribe to term deposits using 6 different algorithms.

## ✨ Features

- **6 Machine Learning Algorithms**: Compare KNN, Decision Tree, Logistic Regression, SVM, Naive Bayes, and Random Forest
- **Model Selection**: Easy dropdown to choose different algorithms
- **Professional UI**: Clean, gradient-based interface built with Streamlit
- **User Summary**: Display all customer inputs in an easy-to-read format
- **Prediction Details**: Shows subscription prediction with confidence scores
- **Simple 4-Feature Model**: Uses age, balance, housing loan, and personal loan status

## 📊 Algorithm Performance

| Algorithm | Accuracy |
|-----------|----------|
| SVM | 64.31% ⭐ Best |
| Logistic Regression | 63.59% |
| Naive Bayes | 63.46% |
| KNN | 61.71% |
| Random Forest | 60.23% |
| Decision Tree | 59.70% |

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip or conda

### Installation

1. Clone the repository:
```bash
git clone https://github.com/munna54-8/bank-term-deposit-project.git
cd bank-term-deposit-project
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
bank-term-deposit-project/
├── app.py                      # Main Streamlit application
├── data_preprocessor.py        # Data validation and preprocessing
├── model_training.ipynb        # Jupyter notebook for model training
├── bank.csv                    # Training dataset
├── models_metadata.json        # Central registry of all 6 models
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── Model Files (6 algorithms):
├── model_svm.pkl              # SVM model (best accuracy)
├── model_logistic_regression.pkl
├── model_naive_bayes.pkl
├── model_knn.pkl
├── model_random_forest.pkl
├── model_decision_tree.pkl
│
└── Preprocessing:
    └── scaler_simple.pkl      # Feature scaler for normalization
```

## 📝 Features Used

All models are trained on the same 4 simplified features:

1. **Age** (18-95 years)
2. **Balance** (account balance in ₹)
3. **Housing** (0 = No, 1 = Yes)
4. **Personal Loan** (0 = No, 1 = Yes)

## 🎯 How to Use

1. **Select Algorithm** (optional):
   - Click "Model Information" to expand
   - Choose a different ML algorithm from the dropdown
   - See algorithm accuracy and details

2. **Enter Customer Information**:
   - Age (18-95)
   - Account Balance (₹)
   - Housing Loan status (Yes/No)
   - Personal Loan status (Yes/No)

3. **Get Prediction**:
   - Click "Predict" button
   - View prediction result (Will/Won't Subscribe)
   - See confidence score and probabilities
   - Review customer summary

## 💾 Models

All 6 models have been trained on bank customer data using scikit-learn. The best performing model is **SVM** with 64.31% accuracy.

- Models are stored as `model_*.pkl` files
- All models use the same feature set and scaler
- Central registry in `models_metadata.json` for easy management

## 🔧 Development

### Training New Models

To retrain models with different parameters, edit and run:
```bash
jupyter notebook model_training.ipynb
```

This will:
1. Load and preprocess the bank.csv data
2. Train all 6 ML algorithms
3. Evaluate and save models
4. Update models_metadata.json

### Adding New Algorithms

1. Train the new model in `model_training.ipynb`
2. Save it as `model_newname.pkl`
3. Add entry to `models_metadata.json`:
```json
"New Algorithm": {
    "file": "model_newname.pkl",
    "accuracy": 0.XXXX,
    "model_type": "New Algorithm"
}
```

## 📋 Data Preprocessing

The `data_preprocessor.py` module handles:
- Input validation (age, balance, loan status)
- Feature scaling using fitted scaler
- Data preparation for predictions

## 🏪 Requirements

```
numpy==1.24.3
scipy==1.11.0
scikit-learn==1.3.0
streamlit
pandas
matplotlib
seaborn
joblib
```

## 🐛 Troubleshooting

**Models not found error**:
- Ensure you've run `model_training.ipynb` first
- Check that all `.pkl` files exist in the project directory

**Import errors**:
- Reinstall dependencies: `pip install -r requirements.txt`
- Create fresh virtual environment

**Prediction errors**:
- Verify input values are within valid ranges
- Age should be 18-95
- Balance can be negative or positive

## 📚 Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Models](https://scikit-learn.org/)
- [Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing)

## 🤝 Contributing

Feel free to submit issues, create pull requests, or suggest improvements!

## 📄 License

This project is open source and available for educational purposes.

---

**Built with ❤️ using Python, Streamlit, and Machine Learning**
