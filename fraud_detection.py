import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging

# Set up logger
logger = logging.getLogger('fraud_detection_app')
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# Load the model
model = joblib.load("fraud_detection_pipeline.pkl")

# Load dataset for visualizations
@st.cache_data
def load_data():
    df = pd.read_csv("AIML Dataset.csv")
    return df

df = load_data()

# Set page config
st.set_page_config(page_title="Fraud Detection App", page_icon="🔍", layout="wide")

# Custom CSS for beautiful styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

    body {
        font-family: 'Roboto', sans-serif;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #333;
    }

    .main-header {
        font-size: 3rem;
        color: #ffffff;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f093fb 0%, #f5576c 100%);
        color: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .stButton>button {
        background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 107, 107, 0.6);
    }

    .prediction-result {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 1.5rem;
        border-radius: 15px;
        margin-top: 1rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .fraud {
        background: linear-gradient(45deg, #ff9a9e, #fecfef);
        color: #d63031;
        border: 2px solid #e17055;
    }

    .not-fraud {
        background: linear-gradient(45deg, #a8edea, #fed6e3);
        color: #00b894;
        border: 2px solid #00cec9;
    }

    .card {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
        backdrop-filter: blur(4px);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }

    .metric-card {
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .stSelectbox, .stNumberInput, .stFileUploader {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 10px;
        padding: 0.5rem;
        margin: 0.5rem 0;
    }

    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .footer {
        text-align: center;
        color: white;
        margin-top: 2rem;
        font-style: italic;
    }

    .welcome-text {
        font-size: 1.2rem;
        line-height: 1.6;
        color: #ffffff;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.5);
        font-weight: bold;
    }

    .feature-list {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-around;
        margin: 2rem 0;
    }

    .feature-item {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem;
        text-align: center;
        flex: 1 1 200px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    .feature-item h3 {
        color: #000;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }

    .feature-item p {
        color: #000;
        font-size: 0.9rem;
    }

    .viz-container {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.37);
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Predict", "Calculator", "Visualize", "Retraining", "History"])

if page == "Home":
    # Add logo
    try:
        st.image("fd.jpg", width=200)
    except Exception:
        st.write("Logo not found or invalid. Please add a valid fd.jpg to the directory.")

    st.markdown('<h1 class="main-header">🔍 Fraud Detection Prediction App</h1>', unsafe_allow_html=True)
    st.markdown('<p class="welcome-text">Welcome to the Fraud Detection App! This application uses machine learning to predict whether a financial transaction is fraudulent or not.</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="feature-list">
        <div class="feature-item">
            <h3>🔮 Predict</h3>
            <p>Input transaction details and get instant predictions</p>
        </div>
        <div class="feature-item">
            <h3>🧮 Calculator</h3>
            <p>Calculate balance changes manually</p>
        </div>
        <div class="feature-item">
            <h3>📊 Visualize</h3>
            <p>Explore data insights and fraud patterns</p>
        </div>
        <div class="feature-item">
            <h3>🔄 Retraining</h3>
            <p>Retrain the model with new data</p>
        </div>
        <div class="feature-item">
            <h3>📋 History</h3>
            <p>View past predictions</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="welcome-text"><strong>How it works:</strong> Our model analyzes transaction type, amount, and balance changes to detect potential fraud.</p>', unsafe_allow_html=True)

    # Quick stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><h3>{len(df)}</h3><p>Total Transactions</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h3>{df["isFraud"].sum()}</h3><p>Fraud Cases</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h3>{df["isFraud"].mean()*100:.2f}%</h3><p>Fraud Rate</p></div>', unsafe_allow_html=True)

elif page == "Predict":
    st.markdown('<h1 class="main-header">🔮 Transaction Prediction</h1>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p>Enter the transaction details below and click \'Predict\' to check for fraud.</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card"><h3>Transaction Details</h3>', unsafe_allow_html=True)
        transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
                                        help="Select the type of transaction")
        amount = st.number_input("Amount", min_value=0.0, value=1000.0, step=0.01,
                                 help="Transaction amount in currency units")
        oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0, step=0.01,
                                        help="Sender's balance before transaction")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><h3>Balance Changes</h3>', unsafe_allow_html=True)
        newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=9000.0, step=0.01,
                                         help="Sender's balance after transaction")
        oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0, step=0.01,
                                         help="Receiver's balance before transaction")
        newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0, step=0.01,
                                         help="Receiver's balance after transaction")
        st.markdown('</div>', unsafe_allow_html=True)

    if st.button("Predict Fraud"):
        try:
            input_data = pd.DataFrame([{
                "type": transaction_type,
                "amount": amount,
                "oldbalanceOrg": oldbalanceOrg,
                "newbalanceOrig": newbalanceOrig,
                "oldbalanceDest": oldbalanceDest,
                "newbalanceDest": newbalanceDest,
                "balanceDiffOrig": oldbalanceOrg - newbalanceOrig,
                "balanceDiffDest": newbalanceDest - oldbalanceDest
            }])

            prediction = model.predict(input_data)[0]
            probability = model.predict_proba(input_data)[0][1]

            st.subheader("Prediction Result")
            if prediction == 1:
                st.markdown(f'<div class="prediction-result fraud">⚠️ This transaction is predicted to be FRAUDULENT</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="prediction-result not-fraud">✅ This transaction appears to be LEGITIMATE</div>',
                            unsafe_allow_html=True)

            st.write(f"**Fraud Probability:** {probability:.2%}")

            # Store prediction in session state for history
            if 'predictions' not in st.session_state:
                st.session_state.predictions = []
            st.session_state.predictions.append({
                'type': transaction_type,
                'amount': amount,
                'prediction': 'Fraud' if prediction == 1 else 'Legitimate',
                'probability': probability
            })

            # Log the request
            logger.info(f"Prediction made: Type={transaction_type}, Amount={amount}, Prediction={'Fraud' if prediction == 1 else 'Legitimate'}, Probability={probability:.2%}")

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            logger.error(f"Prediction error: {str(e)}")

    # Batch Prediction Section
    st.markdown("---")
    st.markdown('<div class="card"><h3>Batch Prediction</h3><p>Upload a CSV file with transaction data to predict fraud for multiple transactions at once.</p></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.markdown('<div class="card"><h4>Uploaded data preview:</h4>', unsafe_allow_html=True)
        st.dataframe(batch_df.head())
        st.markdown('</div>', unsafe_allow_html=True)

        if st.button("Predict on Batch"):
            required_cols = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
            if all(col in batch_df.columns for col in required_cols):
                # Calculate balance differences
                batch_df["balanceDiffOrig"] = batch_df["oldbalanceOrg"] - batch_df["newbalanceOrig"]
                batch_df["balanceDiffDest"] = batch_df["newbalanceDest"] - batch_df["oldbalanceDest"]

                predictions = model.predict(batch_df[required_cols + ["balanceDiffOrig", "balanceDiffDest"]])
                probabilities = model.predict_proba(batch_df[required_cols + ["balanceDiffOrig", "balanceDiffDest"]])[:, 1]
                batch_df["Prediction"] = ["Fraud" if p == 1 else "Legitimate" for p in predictions]
                batch_df["Fraud Probability"] = probabilities
                st.markdown('<div class="card"><h4>Prediction Results:</h4>', unsafe_allow_html=True)
                st.dataframe(batch_df)
                st.markdown('</div>', unsafe_allow_html=True)

                # Store batch predictions in history
                if 'predictions' not in st.session_state:
                    st.session_state.predictions = []
                for _, row in batch_df.iterrows():
                    st.session_state.predictions.append({
                        'type': row['type'],
                        'amount': row['amount'],
                        'prediction': row['Prediction'],
                        'probability': row['Fraud Probability']
                    })
            else:
                st.error("CSV must contain columns: type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest")

elif page == "Calculator":
    st.markdown('<h1 class="main-header">🧮 Balance Calculator</h1>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p>Enter transaction details to calculate balance changes manually.</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card"><h3>Transaction Details</h3>', unsafe_allow_html=True)
        transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
                                        help="Select the type of transaction")
        amount = st.number_input("Amount", min_value=0.0, value=1000.0, step=0.01,
                                 help="Transaction amount in currency units")
        oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0, step=0.01,
                                        help="Sender's balance before transaction")
        oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0, step=0.01,
                                         help="Receiver's balance before transaction")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><h3>Calculated Balances</h3>', unsafe_allow_html=True)
        if st.button("Calculate Balances"):
            if transaction_type in ["PAYMENT", "TRANSFER", "CASH_OUT"]:
                newbalanceOrig = oldbalanceOrg - amount
                newbalanceDest = oldbalanceDest + amount
                if newbalanceOrig < 0:
                    st.warning("Warning: Sender's balance would go negative!")
            elif transaction_type == "CASH_IN":
                newbalanceOrig = oldbalanceOrg + amount
                newbalanceDest = oldbalanceDest - amount
                if newbalanceDest < 0:
                    st.warning("Warning: Receiver's balance would go negative!")
            else:  # DEBIT
                newbalanceOrig = oldbalanceOrg - amount
                newbalanceDest = oldbalanceDest
                if newbalanceOrig < 0:
                    st.warning("Warning: Sender's balance would go negative!")

            st.markdown(f"<p><strong>New Balance (Sender):</strong> {newbalanceOrig:.2f}</p>", unsafe_allow_html=True)
            st.markdown(f"<p><strong>New Balance (Receiver):</strong> {newbalanceDest:.2f}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Visualize":
    st.markdown('<h1 class="main-header">📊 Data Visualization</h1>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p>Explore various data visualizations to understand fraud patterns and transaction insights.</p></div>', unsafe_allow_html=True)

    viz_option = st.selectbox("Choose Visualization", [
        "Transaction Types",
        "Fraud Rate by Type",
        "Amount Distribution",
        "Fraud Over Time",
        "Correlation Matrix",
        "Feature Importance"
    ])

    st.markdown('<div class="viz-container">', unsafe_allow_html=True)
    if viz_option == "Transaction Types":
        fig, ax = plt.subplots()
        df["type"].value_counts().plot(kind="bar", ax=ax, color="skyblue")
        ax.set_title("Transaction Types")
        ax.set_xlabel("Transaction Type")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    elif viz_option == "Fraud Rate by Type":
        fraud_by_type = df.groupby("type")["isFraud"].mean().sort_values(ascending=False)
        fig, ax = plt.subplots()
        fraud_by_type.plot(kind="bar", ax=ax, color="salmon")
        ax.set_title("Fraud Rate by Type")
        ax.set_ylabel("Fraud Rate")
        st.pyplot(fig)

    elif viz_option == "Amount Distribution":
        fig, ax = plt.subplots()
        sns.histplot(np.log1p(df["amount"]), bins=100, kde=True, ax=ax, color="green")
        ax.set_title("Transaction Amount Distribution (log scale)")
        ax.set_xlabel("Log(Amount +1)")
        st.pyplot(fig)

    elif viz_option == "Fraud Over Time":
        frauds_per_step = df[df["isFraud"] == 1]["step"].value_counts().sort_index()
        fig, ax = plt.subplots()
        ax.plot(frauds_per_step.index, frauds_per_step.values, label="Frauds per Step")
        ax.set_xlabel("Step (Time)")
        ax.set_ylabel("Number of Frauds")
        ax.set_title("Frauds Over Time")
        ax.grid(True)
        st.pyplot(fig)

    elif viz_option == "Correlation Matrix":
        corr = df[["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        ax.set_title("Correlation Matrix")
        st.pyplot(fig)

    elif viz_option == "Feature Importance":
        try:
            if hasattr(model.named_steps['clf'], 'feature_importances_'):
                feature_names = model.named_steps['prep'].get_feature_names_out()
                importances = model.named_steps['clf'].feature_importances_
                feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
                feature_importance_df = feature_importance_df.sort_values('importance', ascending=False)
                fig, ax = plt.subplots()
                feature_importance_df.plot(kind='bar', x='feature', y='importance', ax=ax, color='purple')
                ax.set_title("Feature Importance")
                ax.set_ylabel("Importance")
                plt.xticks(rotation=45, ha='right')
                st.pyplot(fig)
            else:
                st.write("Model does not support feature importance.")
        except Exception as e:
            st.write(f"Error displaying feature importance: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "Retraining":
    st.markdown('<h1 class="main-header">🔄 Model Retraining</h1>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p>Upload new data to retrain the fraud detection model.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    uploaded_retrain_file = st.file_uploader("Upload new training data (CSV)", type="csv", key="retrain")
    if uploaded_retrain_file is not None:
        new_df = pd.read_csv(uploaded_retrain_file)
        st.markdown('<h4>Uploaded data preview:</h4>', unsafe_allow_html=True)
        st.dataframe(new_df.head())

        if st.button("Retrain Model"):
            try:
                # Preprocess new data similar to updated_analysis.py
                new_df["balanceDiffOrig"] = new_df["oldbalanceOrg"] - new_df["newbalanceOrig"]
                new_df["balanceDiffDest"] = new_df["newbalanceDest"] - new_df["oldbalanceDest"]
                new_df_model = new_df.drop(["nameOrig", "nameDest", "isFlaggedFraud", "step"], axis=1, errors='ignore')

                y_new = new_df_model["isFraud"]
                X_new = new_df_model.drop("isFraud", axis=1)

                # Retrain the model
                model.named_steps['clf'].fit(model.named_steps['prep'].transform(X_new), y_new)

                # Save the updated model
                joblib.dump(model, "fraud_detection_pipeline.pkl")

                st.success("Model retrained successfully!")
                logger.info("Model retrained with new data")

            except Exception as e:
                st.error(f"Error retraining model: {str(e)}")
                logger.error(f"Retraining error: {str(e)}")
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "History":
    st.markdown('<h1 class="main-header">📋 Prediction History</h1>', unsafe_allow_html=True)
    st.markdown('<div class="card"><p>View your past fraud predictions and summary statistics.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    if 'predictions' in st.session_state and st.session_state.predictions:
        history_df = pd.DataFrame(st.session_state.predictions)
        st.dataframe(history_df)

        # Summary stats
        total_predictions = len(history_df)
        fraud_predictions = (history_df['prediction'] == 'Fraud').sum()
        st.markdown(f"<p><strong>Total Predictions:</strong> {total_predictions}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Predicted as Fraud:</strong> {fraud_predictions}</p>", unsafe_allow_html=True)
        st.markdown(f"<p><strong>Predicted as Legitimate:</strong> {total_predictions - fraud_predictions}</p>", unsafe_allow_html=True)
    else:
        st.write("No predictions made yet. Go to the Predict page to start!")
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit and scikit-learn. Model trained on synthetic financial data.")
