import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os

# Set page config
st.set_page_config(page_title="Sleep Quality Analysis", layout="wide", page_icon="😴")

# Title and description
st.title("Sleep Quality Analysis & Prediction 🌙")
st.markdown("""
This application analyzes factors affecting sleep quality, visualizes the relationships between features, 
compares machine learning models, and predicts your sleep quality score based on personal inputs.
""")

# Load data and models
@st.cache_data
def load_data():
    if os.path.exists('sleep_data.csv'):
        return pd.read_csv('sleep_data.csv')
    return None

@st.cache_resource
def load_model():
    if os.path.exists('best_model.pkl'):
        return joblib.load('best_model.pkl')
    return None

@st.cache_data
def load_metrics():
    if os.path.exists('model_metrics.json'):
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    return None

df = load_data()
model = load_model()
metrics = load_metrics()

if df is None:
    st.warning("Data not found. Please run the data generator script first.")
    st.stop()

# Create tabs for different sections
tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "📈 Model Comparison", "🔮 Live Prediction"])

# --- TAB 1: EDA ---
with tab1:
    st.header("Exploratory Data Analysis")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset Sample")
        st.dataframe(df.head(10))
        
        st.subheader("Missing Values Count")
        st.write(df.isnull().sum()[df.isnull().sum() > 0])
        
    with col2:
        st.subheader("Data Summary")
        st.write(df.describe())

    st.markdown("---")
    
    st.subheader("Visualizations")
    
    # Select feature for distribution
    st.markdown("**Feature Distributions**")
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    dist_col = st.selectbox("Select a numerical feature to view its distribution:", num_cols)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(df[dist_col], kde=True, ax=ax, color='skyblue')
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Correlation Heatmap
    st.markdown("**Correlation Heatmap**")
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax2)
    st.pyplot(fig2)
    
    st.markdown("---")
    
    # Boxplot
    st.markdown("**Sleep Quality by Categorical Feature**")
    box_col = st.selectbox("Select a categorical feature:", cat_cols)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    sns.boxplot(x=df[box_col], y=df['Sleep Quality Score'], ax=ax3, palette='Set2')
    st.pyplot(fig3)

# --- TAB 2: Model Comparison ---
with tab2:
    st.header("Machine Learning Model Comparison")
    
    if metrics:
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.highlight_max(subset=['R2'], color='lightgreen')
                                        .highlight_min(subset=['RMSE', 'MAE'], color='lightgreen'))
        
        st.markdown("""
        **Evaluation Metrics Explained:**
        - **RMSE (Root Mean Squared Error):** Lower is better. Measures the average magnitude of the errors.
        - **MAE (Mean Absolute Error):** Lower is better. Measures the average absolute magnitude of the errors.
        - **R² (R-Squared):** Higher is better (closer to 1). Represents the proportion of variance in the dependent variable explained by the model.
        """)
        
        # Plotting metrics
        fig_metrics, ax_metrics = plt.subplots(1, 3, figsize=(15, 4))
        
        metrics_df['RMSE'].plot(kind='bar', ax=ax_metrics[0], color='salmon', title='RMSE')
        metrics_df['MAE'].plot(kind='bar', ax=ax_metrics[1], color='orange', title='MAE')
        metrics_df['R2'].plot(kind='bar', ax=ax_metrics[2], color='lightgreen', title='R² Score')
        
        for ax in ax_metrics:
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
            
        st.pyplot(fig_metrics)
    else:
        st.warning("Model metrics not found. Please train the models first.")

# --- TAB 3: Live Prediction ---
with tab3:
    st.header("Predict Your Sleep Quality")
    
    if model:
        with st.form("prediction_form"):
            st.markdown("Please enter your details below:")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30)
                gender = st.selectbox("Gender", ["Male", "Female", "Other"])
                sleep_duration = st.slider("Sleep Duration (hours)", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
            
            with col2:
                stress_level = st.slider("Stress Level (1-10)", min_value=1, max_value=10, value=5)
                activity_level = st.selectbox("Physical Activity Level", ["Low", "Medium", "High"])
                heart_rate = st.number_input("Resting Heart Rate (bpm)", min_value=40, max_value=120, value=70)
                
            with col3:
                bmi_category = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obese"])
                daily_steps = st.number_input("Daily Steps", min_value=0, max_value=50000, value=5000)
                
            submit_button = st.form_submit_button(label="Predict Sleep Quality")
            
        if submit_button:
            # Create a dataframe for the input
            input_data = pd.DataFrame({
                'Age': [age],
                'Gender': [gender],
                'Sleep Duration': [sleep_duration],
                'Stress Level': [stress_level],
                'Physical Activity Level': [activity_level],
                'Heart Rate': [heart_rate],
                'BMI Category': [bmi_category],
                'Daily Steps': [daily_steps]
            })
            
            # Predict
            prediction = model.predict(input_data)[0]
            
            # Bound prediction between 1 and 10 just in case
            prediction = max(1.0, min(10.0, prediction))
            
            st.markdown("---")
            st.subheader(f"Your Predicted Sleep Quality Score: **{prediction:.1f} / 10**")
            
            # Progress bar for visual effect
            st.progress(prediction / 10)
            
            # Suggestions
            st.markdown("### Suggestions to Improve Your Sleep:")
            suggestions = []
            
            if sleep_duration < 7:
                suggestions.append("- 🛏️ **Increase Sleep Duration:** Try to aim for 7-9 hours of sleep per night for optimal recovery.")
            if stress_level >= 7:
                suggestions.append("- 🧘 **Manage Stress:** Your stress levels are high. Consider relaxation techniques like meditation, deep breathing, or reading before bed.")
            if activity_level == "Low" or daily_steps < 5000:
                suggestions.append("- 🏃 **Increase Activity:** Regular physical activity can help you fall asleep faster and enjoy deeper sleep. Try adding a 30-minute walk to your daily routine.")
            if bmi_category in ["Overweight", "Obese"]:
                suggestions.append("- 🥗 **Maintain a Healthy Diet:** A balanced diet can positively impact sleep. Avoid heavy meals close to bedtime.")
            if heart_rate > 80:
                suggestions.append("- 💓 **Monitor Heart Rate:** A high resting heart rate can indicate stress or lack of fitness. Ensure you are winding down before sleep and managing caffeine intake.")
                
            if not suggestions:
                st.success("Great job! Your habits seem well-aligned for good sleep quality. Keep it up!")
            else:
                for suggestion in suggestions:
                    st.markdown(suggestion)
    else:
        st.warning("Trained model not found. Please run the model trainer script first.")
