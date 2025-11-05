import pandas as pd
import joblib

# Load data and model
df = pd.read_csv('AIML Dataset.csv')
model = joblib.load('fraud_detection_pipeline.pkl')

# Test multiple samples including fraud ones
fraud_samples = df[df['isFraud'] == 1].sample(5, random_state=42)
legit_samples = df[df['isFraud'] == 0].sample(5, random_state=42)
samples = pd.concat([fraud_samples, legit_samples])

for i, row in samples.iterrows():
    input_data = pd.DataFrame([{
        'type': row['type'],
        'amount': row['amount'],
        'oldbalanceOrg': row['oldbalanceOrg'],
        'newbalanceOrig': row['newbalanceOrig'],
        'oldbalanceDest': row['oldbalanceDest'],
        'newbalanceDest': row['newbalanceDest'],
        'balanceDiffOrig': row['oldbalanceOrg'] - row['newbalanceOrig'],
        'balanceDiffDest': row['newbalanceDest'] - row['oldbalanceDest']
    }])
    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]
    print(f'Sample {i}: Actual={row["isFraud"]}, Pred={pred}, Prob={prob:.4f}')
