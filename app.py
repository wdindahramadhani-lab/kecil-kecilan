import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ===== PAGE CONFIG =====
st.set_page_config(page_title="Diamond Price Predictor 💎", layout="centered")

# ===== STYLE =====
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#6a8dff,#a777e3);
}

.title{
text-align:center;
font-size:40px;
color:white;
font-weight:bold;
}

.subtitle{
text-align:center;
color:white;
margin-bottom:30px;
}

.card{
background:white;
padding:25px;
border-radius:15px;
box-shadow:0px 5px 15px rgba(0,0,0,0.2);
margin-bottom:20px;
}

.result{
background:white;
padding:20px;
border-radius:15px;
text-align:center;
font-size:26px;
font-weight:bold;
color:#333;
box-shadow:0px 8px 20px rgba(0,0,0,0.25);
margin-top:20px;
}

.price{
font-size:25px;
color:#4b3bff;
font-weight:bold;
}
            
button[kind="primary"]{
background: linear-gradient(45deg,#6a8dff,#a777e3);
color:white;
border:none;
border-radius:10px;
height:45px;
font-size:18px;
}

</style>
""", unsafe_allow_html=True)

# ===== LOAD MODEL =====
model = joblib.load("model_diamond.pkl")

# ===== HEADER =====
st.markdown("<div style='text-align:center;font-size:80px;'>💎✨</div>", unsafe_allow_html=True)

st.markdown("<div class='title'>Diamond Price Predictor</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Predict diamond prices using Machine Learning</div>", unsafe_allow_html=True)

# ===== INPUT CARD =====

col1, col2 = st.columns(2)

with col1:
    carat = st.number_input("Carat", min_value=0.0)
    depth = st.number_input("Depth", min_value=0.0)
    table = st.number_input("Table", min_value=0.0)

with col2:
    x = st.number_input("Length (x)", min_value=0.0)
    y = st.number_input("Width (y)", min_value=0.0)
    z = st.number_input("Height (z)", min_value=0.0)

cut = st.selectbox("Cut", ["Fair","Good","Very Good","Premium","Ideal"])
color = st.selectbox("Color", ["D","E","F","G","H","I","J"])
clarity = st.selectbox("Clarity", ["I1","SI2","SI1","VS2","VS1","VVS2","VVS1","IF"])

predict = st.button("Predict Price 💎")

st.markdown("</div>", unsafe_allow_html=True)

# ===== PREDICTION =====
if predict:

    input_data = pd.DataFrame({
        "carat":[carat],
        "depth":[depth],
        "table":[table],
        "x":[x],
        "y":[y],
        "z":[z],
        "cut":[cut],
        "color":[color],
        "clarity":[clarity]
    })

    input_data = pd.get_dummies(input_data)

    model_features = model.get_booster().feature_names
    input_data = input_data.reindex(columns=model_features, fill_value=0)

    prediction = model.predict(input_data)

    st.markdown(
    f"""
    <div class='result'>
        💎 Estimated Diamond Price <br>
        <span class='price'>${prediction[0]:,.2f}</span>
    </div>
    """,
    unsafe_allow_html=True
)