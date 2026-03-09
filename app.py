import streamlit as st
import numpy as np
import joblib
import json
from data_preprocessor import DataPreprocessor

# ============================================================
# LOAD ALL ALGORITHM MODELS
# ============================================================
try:
    with open('models_metadata.json', 'r') as f:
        models_metadata = json.load(f)
    
    # Load scaler
    scaler = joblib.load(models_metadata['scaler'])
    
    # Load all models
    all_models = {}
    for algo_name, model_info in models_metadata['models'].items():
        model = joblib.load(model_info['file'])
        all_models[algo_name] = {
            'model': model,
            'accuracy': model_info['accuracy']
        }
    
except FileNotFoundError:
    st.error("❌ Error: Models not found! Please run model_training.ipynb first.")
    st.stop()

# Initialize session state for model selection
if 'selected_algorithm' not in st.session_state:
    st.session_state.selected_algorithm = 'Random Forest'

# ============================================================
# PAGE CONFIGURATION & STYLING
# ============================================================
st.set_page_config(page_title="Bank Deposit Prediction", layout="wide")

st.title("🏦 Bank Term Deposit Prediction")

# Beautiful header
st.markdown("""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; color: white; text-align: center; margin-bottom: 20px;'>
    <h3 style='margin: 0;'>🎯 Predict Customer Subscription</h3>
    <p style='margin: 10px 0 0 0; font-size: 14px;'>Using 6 ML algorithms to forecast term deposit subscriptions</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# MODEL SELECTION (COLLAPSIBLE)
# ============================================================
with st.expander("🤖 Model Information", expanded=False):
    st.subheader("Select Algorithm")
    
    selected_algo = st.selectbox(
        "Choose which algorithm to use:",
        options=list(all_models.keys()),
        index=list(all_models.keys()).index(st.session_state.selected_algorithm),
        key="algo_select"
    )
    st.session_state.selected_algorithm = selected_algo
    
    # Display algorithm metrics
    algo_info = all_models[selected_algo]
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("📊 Accuracy", f"{algo_info['accuracy']:.2%}")
    with col2:
        st.metric("🎯 Algorithm", selected_algo)
    with col3:
        st.metric("⚙️ Features", "4")
    
    st.info(f"**{selected_algo}** - Accuracy: **{algo_info['accuracy']:.2%}**\n\nThis algorithm has been trained on customer banking data to predict subscription likelihood.")

# ============================================================
# INPUT SECTION
# ============================================================
st.header("📋 Customer Information")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Numeric Features")
    age = st.slider("👤 Age", 18, 95, 35, help="Customer age in years")
    balance = st.number_input(
        "💰 Account Balance (₹)",
        min_value=-100000.0,
        value=50000.0,
        step=1000.0,
        help="Current account balance in Indian Rupees"
    )

with col2:
    st.subheader("Loan Status")
    housing = st.selectbox("🏠 Housing Loan", ["No", "Yes"], index=0)
    housing_encoded = 1 if housing == "Yes" else 0
    
    loan = st.selectbox("🏦 Personal Loan", ["No", "Yes"], index=0)
    loan_encoded = 1 if loan == "Yes" else 0

# ============================================================
# PREDICTION
# ============================================================
st.header("🎯 Prediction")

if st.button("📊 Predict", type="primary", use_container_width=True):
    try:
        # Prepare input
        data = DataPreprocessor.prepare_simple_input(age, balance, housing_encoded, loan_encoded)
        data_scaled = DataPreprocessor.scale_input(data, scaler)
        
        # Get selected model
        selected_model = all_models[st.session_state.selected_algorithm]['model']
        
        # Make prediction
        prediction = selected_model.predict(data_scaled)[0]
        prediction_proba = selected_model.predict_proba(data_scaled)[0]
        
        # Display results
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success("✅ Customer WILL Subscribe to Term Deposit")
            else:
                st.error("❌ Customer will NOT Subscribe to Term Deposit")
        
        with col2:
            confidence = max(prediction_proba) * 100
            st.metric("🎯 Confidence", f"{confidence:.1f}%")
        
        # Show probabilities
        st.subheader("📈 Prediction Probabilities")
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            st.metric("Will NOT Subscribe", f"{prediction_proba[0]:.2%}")
        with prob_col2:
            st.metric("Will Subscribe", f"{prediction_proba[1]:.2%}")
        
        # User summary
        st.divider()
        st.subheader("📝 Customer Summary")
        
        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
        
        with summary_col1:
            st.metric("👤 Age", f"{age} years")
        with summary_col2:
            st.metric("💰 Balance", f"₹{balance:,.0f}")
        with summary_col3:
            st.metric("🏠 Housing", housing)
        with summary_col4:
            st.metric("🏦 Personal", loan)
        
        st.info(f"**Algorithm Used:** {st.session_state.selected_algorithm}")
        
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
    <p>🏦 Bank Term Deposit Prediction | 📊 6 Machine Learning Algorithms | 🎯 4-Feature Model</p>
    <p>Models: KNN, Decision Tree, Logistic Regression, SVM, Naive Bayes, Random Forest</p>
</div>
""", unsafe_allow_html=True)
        