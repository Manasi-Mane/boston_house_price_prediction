import streamlit as st
import numpy as np
import joblib

st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(to right, #f8f9fa, #e3f2fd);
}

/* Title */
h1 {
    color: #0d47a1;
    text-align: center;
}

/* Sidebar */
.css-1d391kg {
    background-color: #e3f2fd;
}

/* Buttons */
.stButton>button {
    background-color: #1976d2;
    color: white;
    border-radius: 10px;
    padding: 0.6em 1.2em;
    font-size: 16px;
}

/* Prediction card */
.metric-container {
    background-color: #e8f5e9;
    padding: 20px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


st.set_page_config(
    page_title="Boston House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("💰 Boston House Price Prediction App")

st.markdown("""
This application predicts **median house prices** in Boston using a
**Linear Regression model** trained on the Boston Housing dataset.

**Tech Stack:** Python | Scikit-learn | Streamlit
""")


# Load trained model
model = joblib.load("boston_model.pkl")

st.success("Model loaded successfully and ready for prediction.")


st.title("Boston House Price Predictor")

st.sidebar.header("Input Features")

with st.sidebar:
    CRIM = st.slider("Crime Rate (CRIM)", 0.0, 90.0, 0.1)
    ZN = st.slider("Residential Land % (ZN)", 0, 100, 0)
    INDUS = st.slider("Industrial Area % (INDUS)", 0.0, 30.0, 5.0)
    CHAS = st.selectbox("Near River (CHAS)", [0, 1])
    NOX = st.slider("Air Pollution (NOX)", 0.3, 0.9, 0.5)
    RM = st.slider("Average Rooms (RM)", 3.0, 9.0, 6.0)
    AGE = st.slider("Old Houses % (AGE)", 0, 100, 50)
    DIS = st.slider("Distance to Employment (DIS)", 1.0, 12.0, 5.0)
    RAD = st.slider("Highway Access (RAD)", 1, 24, 5)
    TAX = st.slider("Property Tax (TAX)", 100, 800, 300)
    PTRATIO = st.slider("Student-Teacher Ratio", 12.0, 25.0, 18.0)
    B = st.slider("Black Population Ratio (B)", 0.0, 400.0, 350.0)
    LSTAT = st.slider("Lower Status % (LSTAT)", 1.0, 40.0, 12.0)

with st.expander("ℹ️ Feature Descriptions"):
    st.markdown("""
- **CRIM**: Per capita crime rate by town  
- **ZN**: Residential land zoned for large plots  
- **INDUS**: Industrial land proportion  
- **CHAS**: Near Charles River (1 = Yes)  
- **NOX**: Nitric oxide concentration  
- **RM**: Average number of rooms  
- **AGE**: Percentage of older houses  
- **DIS**: Distance to employment centers  
- **RAD**: Highway accessibility index  
- **TAX**: Property tax rate  
- **PTRATIO**: Student–teacher ratio  
- **B**: Black population ratio  
- **LSTAT**: Lower economic status percentage  
""")
    
st.info("📌 Adjust the sliders in the sidebar and click **Predict House Price** to get an estimate.")


if st.button("Predict House Price"):
    input_data = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS,
                            RAD, TAX, PTRATIO, B, LSTAT]])
    
    prediction = model.predict(input_data)[0]

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:
        st.metric(
            label="💰 Predicted Median House Price",
            value=f"${prediction:.2f} (in $1000s)"
        )

st.markdown("## 📊 Model Information")
st.write("""
- Algorithm: Linear Regression  
- Dataset: Boston Housing Dataset  
- Number of Input Features: 13  
- Target Variable: Median House Price (MEDV)  
""")

st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>"
    "Developed by <b>Manasi Mane</b> | T.E. Computer Engineering | Streamlit ML App"
    "</p>",
    unsafe_allow_html=True
)


