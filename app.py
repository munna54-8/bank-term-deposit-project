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
    <h3 style='margin: 0;'>🎯 Smart Subscription Prediction</h3>
    <p style='margin: 10px 0 0 0; font-size: 14px;'>AI-powered analysis to identify customer interest in term deposits</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# MODEL SELECTION (COLLAPSIBLE)
# ============================================================
with st.expander("⚙️ Advanced Settings", expanded=False):
    st.subheader("Prediction Model")
    
    selected_algo = st.selectbox(
        "Select prediction model:",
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
        st.metric("📌 Model", selected_algo)
    with col3:
        st.metric("📊 Reliability", f"{algo_info['accuracy']:.0%}")
    
    st.caption(f"This model achieves {algo_info['accuracy']:.1%} accuracy in predicting customer subscription behavior.")

# ============================================================
# INPUT SECTION
# ============================================================
st.header("📋 Customer Information")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Demographics")
    age = st.slider("Age", 18, 95, 35, help="Customer's current age")
    balance = st.number_input(
        "Account Balance (₹)",
        min_value=-100000.0,
        value=50000.0,
        step=1000.0,
        help="Current savings balance"
    )

with col2:
    st.subheader("Financial Profile")
    housing = st.selectbox("Housing Loan", ["No", "Yes"], index=0)
    housing_encoded = 1 if housing == "Yes" else 0
    
    loan = st.selectbox("Personal Loan", ["No", "Yes"], index=0)
    loan_encoded = 1 if loan == "Yes" else 0

# ============================================================
# PREDICTION
# ============================================================
st.header("📊 Analysis Results")

if st.button("Analyze Profile", type="primary", use_container_width=True):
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
                st.success("✅ High Interest in Term Deposit")
            else:
                st.warning("⊘ Low Interest in Term Deposit")
        
        with col2:
            confidence = max(prediction_proba) * 100
            st.metric("Confidence Score", f"{confidence:.1f}%")
        
        # Show probabilities
        st.subheader("Prediction Breakdown")
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            st.metric("May Not Interested", f"{prediction_proba[0]:.2%}")
        with prob_col2:
            st.metric("Likely Interested", f"{prediction_proba[1]:.2%}")
        
        # User summary
        st.divider()
        st.subheader("Customer Profile")
        
        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
        
        with summary_col1:
            st.metric("Age", f"{age} yrs")
        with summary_col2:
            st.metric("Balance", f"₹{balance:,.0f}")
        with summary_col3:
            st.metric("Housing Loan", housing)
        with summary_col4:
            st.metric("Personal Loan", loan)
        
        st.caption(f"Analyzed with {st.session_state.selected_algorithm} model")
        
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown("""
<div style='text-align: center; color: gray; font-size: 11px; padding: 10px;'>
    <p>🏦 <strong>Bank Term Deposit Prediction</strong> | Powered by AI & Machine Learning</p>
    <p style='font-size: 10px; margin: 5px 0;'>Data-driven insights to optimize customer targeting · © 2026</p>
</div>
""", unsafe_allow_html=True)
