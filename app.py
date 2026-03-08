import streamlit as st
import pickle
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
    
    print(f"✅ Loaded {len(all_models)} algorithm models successfully")
    
except FileNotFoundError as e:
    st.error(f"❌ Error: Models not found! Please run model_training.ipynb first.")
    st.stop()

# Initialize session state for model selection
if 'selected_algorithm' not in st.session_state:
    st.session_state.selected_algorithm = 'Random Forest'

# ============================================================
# OLD CODE (commented - original 30+ feature version):
# ============================================================
# import streamlit as st
# import pickle
# import numpy as np
# import joblib
#
# # Load model and scaler
# model = joblib.load("model.pkl")
# scaler = joblib.load("scaler.pkl")
#
# st.title("Bank Term Deposit Prediction")
#
# age = st.slider("Age",18,95)
# balance = st.number_input("Account Balance")
#
# housing = st.selectbox("Housing Loan",[0,1])
# loan = st.selectbox("Personal Loan",[0,1])
#
# if st.button("Predict"):
#
#     data = np.array([[age,balance,housing,loan]])
#     
#     # Scale the data using the same scaler from training
#     data_scaled = scaler.transform(data)
#     
#     prediction = model.predict(data_scaled)
#
#     if prediction[0] == 1:
#         st.success("Customer will subscribe")
#     else:
#         st.error("Customer will not subscribe")

# ============================================================
# IMPROVED APP INTERFACE
# ============================================================

st.set_page_config(page_title="Bank Deposit Prediction", layout="wide")

st.title("🏦 Bank Term Deposit Prediction")

# Beautiful gradient header
st.markdown("""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 20px; border-radius: 10px; color: white; text-align: center; margin-bottom: 20px;'>
    <h3 style='margin: 0;'>🎯 Customer Subscription Prediction Model</h3>
    <p style='margin: 10px 0 0 0; font-size: 14px;'>💡 Using AI to predict if customers will subscribe to term deposits</p>
    <p style='margin: 8px 0 0 0; font-size: 12px; opacity: 0.9;'><b>💷 Note:</b> Currency (₹) is for display only - the model processes pure numeric values</p>
</div>
"""
, unsafe_allow_html=True)

# ============================================================
# MODEL INFORMATION SECTION (COLLAPSIBLE)
# ============================================================

with st.expander("🤖 Model Information", expanded=False):
    
    # Algorithm selector dropdown
    selected_algo = st.selectbox(
        "Select Algorithm for Prediction:",
        options=list(all_models.keys()),
        index=list(all_models.keys()).index(st.session_state.selected_algorithm),
        key="algo_select",
        help="Choose which machine learning algorithm to use for prediction"
    )
    st.session_state.selected_algorithm = selected_algo
    
    # Display algorithm information
    algo_info = all_models[selected_algo]
    accuracy = algo_info['accuracy']
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="📊 Accuracy",
            value=f"{accuracy:.2%}",
            help="How often this algorithm makes correct predictions"
        )
    
    with col2:
        st.metric(
            label="🎯 Model Type",
            value=selected_algo,
            help="The algorithm being used"
        )
    
    with col3:
        st.metric(
            label="⚙️ Features",
            value="4",
            help="Number of input features: age, balance, housing, loan"
        )
    
    # Show algorithm description
    st.info(f"""
**{selected_algo}** - Accuracy: **{accuracy:.2%}**

This algorithm has been trained on customer banking data to predict subscription likelihood.
Switch algorithms above to compare predictions across different models!
""")


# ============================================================
# INPUT SECTION
# ============================================================
st.header("📋 Customer Information")

# Explanation box
st.markdown("""
<div style='background-color: #fff3cd; padding: 12px; border-left: 4px solid #ffc107; border-radius: 5px; margin-bottom: 15px;'>
<p style='margin: 0; color: #856404;'><b>ℹ️ Important:</b> The machine learning model processes the balance as a pure <b>numeric value</b>. Whether you enter it in Rupees (₹), Euros (€), or any other currency, the model treats it the same way. The currency symbol is just for your reference.</p>
</div>
"""
, unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Numeric Features")
    age = st.slider("Age", 18, 95, 35, help="Customer age in years")
    balance = st.number_input(
        "Account Balance (₹)", 
        min_value=-100000.0, 
        value=50000.0,
        step=1000.0,
        help="Current account balance in Indian Rupees (₹). Model treats this as just a NUMBER - currency is only for display!"
    )

with col2:
    st.subheader("Binary Features")
    housing = st.selectbox("Housing Loan", ["No", "Yes"], index=0, help="Has housing loan?")
    housing_encoded = 1 if housing == "Yes" else 0
    
    loan = st.selectbox("Personal Loan", ["No", "Yes"], index=0, help="Has personal loan?")
    loan_encoded = 1 if loan == "Yes" else 0

# ============================================================
# RESERVED SECTION: Additional inputs for full-feature model
# ============================================================
# The following section is PREPARED but COMMENTED OUT
# Uncomment when expanding to full feature set (30+ features)
# This requires retraining the model with full preprocessing pipeline
# 
# st.header("📋 Additional Information (Optional)")
# st.info("ℹ️ These fields are prepared for future expansion to full feature set")
#
# col3, col4, col5 = st.columns(3)
#
# with col3:
#     st.subheader("Personal Info")
#     job = st.selectbox(
#         "Job Type",
#         DataPreprocessor.JOB_CATEGORIES,
#         help="Customer occupation"
#     )
#     marital = st.selectbox(
#         "Marital Status",
#         DataPreprocessor.MARITAL_CATEGORIES,
#         help="Customer marital status"
#     )
#
# with col4:
#     st.subheader("Education & Contact")
#     education = st.selectbox(
#         "Education Level",
#         DataPreprocessor.EDUCATION_CATEGORIES,
#         help="Customer education level"
#     )
#     contact = st.selectbox(
#         "Contact Type",
#         DataPreprocessor.CONTACT_CATEGORIES,
#         help="How was the customer contacted?"
#     )
#
# with col5:
#     st.subheader("Campaign Info")
#     month = st.selectbox(
#         "Contact Month",
#         DataPreprocessor.MONTHS,
#         help="Month when customer was contacted"
#     )
#     poutcome = st.selectbox(
#         "Previous Campaign Outcome",
#         DataPreprocessor.POUTCOME_CATEGORIES,
#         help="Result of previous marketing campaign"
#     )

# ============================================================
# PREDICTION SECTION
# ============================================================

st.header("🎯 Prediction")

if st.button("Predict", type="primary", use_container_width=True):
    # Get the selected algorithm model
    selected_model_data = all_models[st.session_state.selected_algorithm]
    model = selected_model_data['model']
    
    try:
        # Prepare input
        data = DataPreprocessor.prepare_simple_input(age, balance, housing_encoded, loan_encoded)
        
        # Scale the data
        data_scaled = DataPreprocessor.scale_input(data, scaler)
        
        # Make prediction
        prediction = model.predict(data_scaled)[0]
        prediction_proba = model.predict_proba(data_scaled)[0]
        
        # Display results
        st.divider()
        
        # Show which algorithm was used
        st.info(f"🤖 **Algorithm Used:** {st.session_state.selected_algorithm}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.success("✅ Customer WILL Subscribe")
            else:
                st.error("❌ Customer will NOT Subscribe")
        
        with col2:
            st.metric(
                "Confidence",
                f"{max(prediction_proba) * 100:.1f}%"
            )
        
        # Show probabilities
        st.subheader("Prediction Probabilities")
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            st.metric("Will NOT Subscribe", f"{prediction_proba[0]:.2%}")
        
        with prob_col2:
            st.metric("Will Subscribe", f"{prediction_proba[1]:.2%}")
        
        # Display input summary
        st.divider()
        st.subheader("📝 Input Summary")
        
        col_age, col_balance, col_housing, col_loan = st.columns(4)
        
        with col_age:
            st.metric(
                label="👤 Age",
                value=f"{age}",
                delta="years"
            )
        
        with col_balance:
            st.metric(
                label="💰 Balance",
                value=f"₹{balance:,.2f}",
                delta="INR"
            )
        
        with col_housing:
            st.metric(
                label="🏠 Housing Loan",
                value=housing,
                delta="Status"
            )
        
        with col_loan:
            st.metric(
                label="🏦 Personal Loan",
                value=loan,
                delta="Status"
            )
        
    except ValueError as e:
        st.error(f"❌ Input Error: {str(e)}")
    except Exception as e:
        st.error(f"❌ Prediction Error: {str(e)}")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown("""
<div style='text-align: center'>
    <small>
    <b>Model Information:</b> 
    This model uses 4 features (age, balance, housing loan, personal loan) 
    for fast and reliable predictions. | 
    <b>Data Source:</b> Bank Marketing Dataset
    </small>
</div>
""", unsafe_allow_html=True)
