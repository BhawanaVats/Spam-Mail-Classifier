import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load the dataset
try:
    raw_mail_data = pd.read_csv('mail_data.csv')
except FileNotFoundError:
    st.error("Error: 'mail_data.csv' not found. Please add it to the app's root directory.")
    st.stop()
    
mail_data = raw_mail_data.where((pd.notnull(raw_mail_data)), '')

# Label encoding: spam -> 0, ham -> 1
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

# Get a preview of the data for the expander later
data_head = mail_data.head()

# Separate features (X) and labels (Y)
X = mail_data['Message']
Y = mail_data['Category'].astype('int')

# Split data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Feature extraction using TF-IDF Vectorizer
feature_extraction = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
X_train_features = feature_extraction.fit_transform(X_train)
X_test_features = feature_extraction.transform(X_test)

# Train the Logistic Regression model
model = LogisticRegression()
model.fit(X_train_features, Y_train)

# Calculate and store accuracy in session state
prediction_on_test_data = model.predict(X_test_features)
accuracy = accuracy_score(Y_test, prediction_on_test_data)
st.session_state.accuracy = accuracy

# --- Main Page UI ---

# Title and Subheader
st.title("📧 Spam Mail Classifier")
st.markdown("---")
st.subheader("Is your email safe or suspicious? Paste it below to find out!")

# Input Text Area
input_mail = st.text_area(
    "Type or paste your email content here:",
    height=250,
    placeholder="Example: Congratulations! You've won a $1,000,000 lottery..."
)

# Prediction button
btn = st.button("Classify Email", type="primary")
st.markdown("---")

# Prediction Logic
if btn:
    if input_mail:
        # 1. Transform the input text
        input_data_features = feature_extraction.transform([input_mail])

        # 2. Make a prediction
        prediction = model.predict(input_data_features)
        
        # 3. Get prediction probability
        prediction_proba = model.predict_proba(input_data_features)

        # Display Result
        if prediction[0] == 1:
            st.success("✅ This looks like a **Ham Mail** (Not Spam).", icon="🎉")
        else:
            st.error("🚨 This looks like a **Spam Mail**.", icon="🚫")
    else:
        st.warning("Please enter some email text to classify.", icon="⚠️")


# --- Sidebar ---
st.sidebar.header("About This App")
st.sidebar.markdown("""
This app uses a Machine Learning model to classify emails as **spam** or **ham** (not spam).

It was built using Streamlit, Pandas, and Scikit-learn.
""")

st.sidebar.subheader("🤖 Model Details")
st.sidebar.markdown(f"""
- **Model Type:** Logistic Regression
- **Feature Extraction:** TF-IDF Vectorizer
- **Test Accuracy:** `{st.session_state.accuracy * 100:.2f}%`
""")

st.sidebar.info("The model was trained on a public dataset of thousands of emails.")

# Accuracy in sidebar
st.sidebar.markdown("---")
if 'accuracy' in st.session_state:
    st.sidebar.metric(label="Model Accuracy on Test Set", value=f"{st.session_state.accuracy*100:.2f}%")
else:
    st.sidebar.info("Accuracy calculation pending.")

# Expander for examples
with st.expander("🤔 Not sure what to test? Try these examples!"):
    st.markdown("#### Ham Example")
    st.code(
        "Subject: Project Update\n\nHi team,\n\nJust a reminder that our weekly project sync is tomorrow at 10 AM. Please come prepared with your updates.\n\nSee you then,\nAlex",
        language=None
    )
    
    st.markdown("#### Spam Example")
    st.code(
        "Subject: URGENT: Your Account is Suspended!!\n\nDear Customer,\n\nWe detected unusual activity on your account. For your safety, we have suspended it. You must verify your identity IMMEDIATELY to avoid permanent closure.\n\nClick here: http://bit.ly/fake-link-123\n\nThank you,\nYour Bank Security Team",
        language=None
    )

# Expander for data preview
with st.expander("Show me a preview of the training data"):
    st.write("Here are the first 5 rows of the dataset used (1 = Ham, 0 = Spam):")
    st.dataframe(data_head)