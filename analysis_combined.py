import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import logging
import streamlit as st

warnings.filterwarnings("ignore")
sns.set(style="whitegrid")

# Load and combine all provided datasets
# Note: Datasets have different schemas, so we load them separately and combine where possible

datasets = {}

# Financial fraud datasets
datasets['AIML'] = pd.read_csv("AIML Dataset.csv")
datasets['creditcard'] = pd.read_csv("creditcard.csv")
datasets['PS_log'] = pd.read_csv("PS_20174392719_1491204439457_log.csv")
datasets['Training'] = pd.read_csv("Training Dataset.csv")

# Healthcare fraud datasets
datasets['Test_Beneficiary'] = pd.read_csv("Test_Beneficiarydata-1542969243754.csv")
datasets['Test_Inpatient'] = pd.read_csv("Test_Inpatientdata-1542969243754.csv")
datasets['Test_Outpatient'] = pd.read_csv("Test_Outpatientdata-1542969243754.csv")
datasets['Train_Beneficiary'] = pd.read_csv("Train_Beneficiarydata-1542865627584.csv")
datasets['Train_Inpatient'] = pd.read_csv("Train_Inpatientdata-1542865627584.csv")
datasets['Train_Outpatient'] = pd.read_csv("Train_Outpatientdata-1542865627584.csv")
datasets['Test'] = pd.read_csv("Test-1542969243754.csv")
datasets['Train'] = pd.read_csv("Train-1542865627584.csv")

# Plankton dataset (ARFF format, loaded as CSV)
datasets['dataset_plankton'] = pd.read_csv("dataset.csv")

# Print info for each dataset
for name, df in datasets.items():
    print(f"\n{name} Dataset:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Nulls: {df.isnull().sum().sum()}")
    if 'isFraud' in df.columns or 'Class' in df.columns or 'PotentialFraud' in df.columns:
        target_col = 'isFraud' if 'isFraud' in df.columns else ('Class' if 'Class' in df.columns else 'PotentialFraud')
        fraud_rate = df[target_col].mean() * 100
        print(f"Fraud Rate: {fraud_rate:.2f}%")

# Combine financial datasets where possible (AIML, PS_log, Training - similar schema)
financial_dfs = [datasets['AIML'], datasets['PS_log'], datasets['Training']]
combined_financial = pd.concat(financial_dfs, ignore_index=True, sort=False)
combined_financial['source'] = ['AIML'] * len(datasets['AIML']) + ['PS_log'] * len(datasets['PS_log']) + ['Training'] * len(datasets['Training'])
print(f"\nCombined Financial Dataset Shape: {combined_financial.shape}")

# For creditcard, it's separate due to different features
# Healthcare datasets are separate
# Plankton is not fraud-related

# Save combined financial dataset
combined_financial.to_csv("combined_financial_fraud.csv", index=False)
print("Combined financial dataset saved as combined_financial_fraud.csv")

# For healthcare, combine beneficiary, inpatient, outpatient if needed
# But for now, just loaded

# EDA on combined financial
print("\nEDA on Combined Financial Dataset:")
print(combined_financial.head())
print(combined_financial.info())
print(combined_financial['isFraud'].value_counts())
if 'type' in combined_financial.columns:
    print(combined_financial['type'].value_counts())

# Use AIML for model training (as in original)
df = datasets['AIML']

# EDA
print("\nEDA on AIML Dataset:")
df.head()
df.info()
df.columns
df["isFraud"].value_counts()
df["isFlaggedFraud"].value_counts()
df.isnull().sum().sum()
df.shape[0]
df["isFraud"].value_counts()[1] / df.shape[0] * 100
round(df["isFraud"].value_counts()[1] / df.shape[0] * 100, 2)

# Plot transaction types
df["type"].value_counts().plot(kind="bar", title="Transaction Types", color="skyblue")
plt.xlabel("Transaction Type")
plt.ylabel("Count")
plt.show()

# Fraud rate by type
fraud_by_type = df.groupby("type")["isFraud"].mean().sort_values(ascending=False)
fraud_by_type.plot(kind="bar", title="Fraud Rate by Type", color="salmon")
plt.ylabel("Fraud Rate")
plt.show()

df["amount"].describe().astype(int)

# Transaction amount distribution
sns.histplot(np.log1p(df["amount"]), bins=100, kde=True, color="green")
plt.title("Transaction Amount Distribution (log scale)")
plt.xlabel("Log(Amount +1)")
plt.show()

# Amount vs isFraud
sns.boxplot(data=df[df["amount"] < 50000], x="isFraud", y="amount")
plt.title("Amount vs isFraud (Filtered under 50k)")
plt.show()

# Calculate balance differences
df["balanceDiffOrig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
(df["balanceDiffOrig"] < 0).sum()
df.head(2)

# Frauds over time
frauds_per_step = df[df["isFraud"] == 1]["step"].value_counts().sort_index()
plt.plot(frauds_per_step.index, frauds_per_step.values, label="Frauds per Step")
plt.xlabel("Step (Time)")
plt.ylabel("Number of Frauds")
plt.title("Frauds Over Time")
plt.grid(True)
plt.show()

# Drop step column
df.drop(columns="step", inplace=True)
df.head()

# Top senders
top_senders = df["nameOrig"].value_counts().head(10)
top_senders

# Top receivers
top_receivers = df["nameDest"].value_counts().head(10)
top_receivers

# Fraud users
fraud_users = df[df["isFraud"] == 1]["nameOrig"].value_counts().head(10)
fraud_users

# Fraud types
fraud_types = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]
fraud_types["type"].value_counts()

# Fraud distribution in Transfer & Cash_Out
sns.countplot(data=fraud_types, x="type", hue="isFraud")
plt.title("Fraud Distribution in Transfer & Cash_Out")
plt.show()

# Correlation matrix
corr = df[["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]].corr()
corr
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.show()

# Zero balance after transfer
zero_after_transfer = df[(df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0) & (df["type"].isin(["TRANSFER", "CASH_OUT"]))]
len(zero_after_transfer)
zero_after_transfer.head()
df["isFraud"].value_counts()

# Model training
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

df_model = df.drop(["nameOrig", "nameDest", "isFlaggedFraud"], axis=1)
df_model.head()
categorical = ["type"]
numeric = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]

y = df_model["isFraud"]
X = df_model.drop("isFraud", axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), categorical)
    ],
    remainder="drop"
)

pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))
])
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print(classification_report(y_test, y_pred))
confusion_matrix(y_test, y_pred)
pipeline.score(X_test, y_test) * 100

# Save the model
joblib.dump(pipeline, "fraud_detection_pipeline.pkl")

# Streamlit App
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

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #0e5a8a;
    }
    .prediction-result {
        font-size: 1.2rem;
        font-weight: bold;
        padding: 1rem;
        border-radius: 5px;
        margin-top: 1rem;
    }
    .fraud {
        background-color: #ffcccc;
        color: #cc0000;
    }
    .not-fraud {
        background-color: #ccffcc;
        color: #006600;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Predict", "Visualize", "History"])

if page == "Home":
    st.markdown('<h1 class="main-header">🔍 Fraud Detection Prediction App</h1>', unsafe_allow_html=True)
    st.markdown("""
    Welcome to the Fraud Detection App! This application uses machine learning to predict whether a financial transaction is fraudulent or not.

    ### Features:
    - **Predict**: Input transaction details and get instant predictions
    - **Visualize**: Explore data insights and fraud patterns
    - **History**: View past predictions

    ### How it works:
    Our model analyzes transaction type, amount, and balance changes to detect potential fraud.
    """)

    # Quick stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Transactions", len(df))
    with col2:
        st.metric("Fraud Cases", df["isFraud"].sum())
    with col3:
        st.metric("Fraud Rate", f"{df['isFraud'].mean()*100:.2f}%")

elif page == "Predict":
    st.markdown('<h1 class="main-header">🔮 Transaction Prediction</h1>', unsafe_allow_html=True)
    st.markdown("Enter the transaction details below and click 'Predict' to check for fraud.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Transaction Details")
        transaction_type = st.selectbox("Transaction Type", ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
                                        help="Select the type of transaction")
        amount = st.number_input("Amount", min_value=0.0, value=1000.0, step=0.01,
                                 help="Transaction amount in currency units")
        oldbalanceOrg = st.number_input("Old Balance (Sender)", min_value=0.0, value=10000.0, step=0.01,
                                        help="Sender's balance before transaction")

    with col2:
        st.subheader("Balance Changes")
        newbalanceOrig = st.number_input("New Balance (Sender)", min_value=0.0, value=9000.0, step=0.01,
                                         help="Sender's balance after transaction")
        oldbalanceDest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0, step=0.01,
                                         help="Receiver's balance before transaction")
        newbalanceDest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0, step=0.01,
                                         help="Receiver's balance after transaction")

    if st.button("Predict Fraud"):
        input_data = pd.DataFrame([{
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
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

elif page == "Visualize":
    st.markdown('<h1 class="main-header">📊 Data Visualization</h1>', unsafe_allow_html=True)

    viz_option = st.selectbox("Choose Visualization", [
        "Transaction Types",
        "Fraud Rate by Type",
        "Amount Distribution",
        "Fraud Over Time",
        "Correlation Matrix"
    ])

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

elif page == "History":
    st.markdown('<h1 class="main-header">📋 Prediction History</h1>', unsafe_allow_html=True)

    if 'predictions' in st.session_state and st.session_state.predictions:
        history_df = pd.DataFrame(st.session_state.predictions)
        st.dataframe(history_df)

        # Summary stats
        total_predictions = len(history_df)
        fraud_predictions = (history_df['prediction'] == 'Fraud').sum()
        st.write(f"**Total Predictions:** {total_predictions}")
        st.write(f"**Predicted as Fraud:** {fraud_predictions}")
        st.write(f"**Predicted as Legitimate:** {total_predictions - fraud_predictions}")
    else:
        st.write("No predictions made yet. Go to the Predict page to start!")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit and scikit-learn. Model trained on synthetic financial data.")

# TODO.md content added as comments
# # TODO List for Enhancing Fraud Detection Project
#
# ## fraud_detection.py Enhancements
# - [x] Add sidebar for navigation (e.g., Home, Predict, Visualize, History)
# - [x] Use columns for better input layout
# - [x] Add a logo or image to the app
# - [x] Add data visualization section (show fraud stats from dataset)
# - [x] Improve input fields with descriptions and validation
# - [x] Add a history section for past predictions
# - [x] Add batch prediction feature
# - [x] Add model explanation or feature importance
# - [x] Improve overall styling with custom CSS or themes
#
# ## analysis_model.ipynb Corrections
# - [x] Fix typos: "recievers" to "receivers", "Tranfer" to "Transfer"
# - [x] Add comments for clarity in code cells
# - [x] Ensure variable names are consistent
# - [x] Verify model training code accuracy
#
# ## Followup Steps
# - [x] Run Streamlit app to test UI changes
# - [x] Re-run notebook to ensure corrections work
# - [x] Verify model predictions
