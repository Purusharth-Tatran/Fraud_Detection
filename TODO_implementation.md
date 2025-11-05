# TODO Implementation Steps

## Step 1: Add Logo to Home Page
- Add st.image("logo.png") in Home page, with try-except for missing file.

## Step 2: Add Calculator Page
- Add "Calculator" to sidebar radio options.
- Implement Calculator page with input fields for transaction type, amount, old balances.
- Calculate and display new balances for sender and receiver based on transaction type.

## Step 3: Implement Batch Prediction
- In Predict page, add a section for uploading CSV file.
- Process the uploaded file, make predictions on each row, display results in a table.

## Step 4: Add Feature Importance
- In Visualize page, add "Feature Importance" to selectbox.
- If model has feature_importances_, plot a bar chart; else, show message.

## Step 5: Test the App
- Run streamlit run fraud_detection.py to verify all features work.
