import requests
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
from sklearn.linear_model import LinearRegression
import numpy as np
import os

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))


st.set_page_config(page_title="BI Agent", layout="wide")
st.title("Business Insights Agent")


#NLP word extraction
def extract_keywords(text, top_k=5):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    words = [word for word in text.split() if word not in stop_words]
    cleaned_text = ' '.join(words)

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.toarray().flatten()
    
    keyword_scores = list(zip(feature_names, scores))
    keyword_scores.sort(key=lambda x: x[1], reverse=True)

    return [kw for kw, score in keyword_scores[:top_k]]


#upload CSV
file = st.file_uploader("Upload a CSV file", type=["csv"])

if file:
    df = pd.read_csv(file)
    st.success("File Uploaded Successfully.")

    tab1, tab2, tab3 = st.tabs(["Data Viewer", "BI Agent", "Foracasting"])

    with tab1:
        st.subheader("Preview of Data")
        st.dataframe(df.head())

        if st.checkbox("Show Summary Statistics"):
            st.write(df.describe(include='all'))

        st.markdown("### 📈 Create a Chart")
        x_axis = st.selectbox("X-axis", options=df.columns, key="x")
        y_axis = st.selectbox("Y-axis", options=df.columns, key="y")
        chart_type = st.radio("Chart Type", ["Line", "Bar", "Boxplot", "Histogram"])

        if st.button("Plot Chart"):
            fig, ax = plt.subplots()
            if chart_type == "Line":
                sns.lineplot(data=df, x=x_axis, y=y_axis, ax=ax)
            elif chart_type == "Bar":
                sns.barplot(data=df, x=x_axis, y=y_axis, ax=ax)
            elif chart_type == "Boxplot":
                sns.boxplot(data=df, x=x_axis, y=y_axis, ax=ax)
            elif chart_type == "Histogram":
                sns.histplot(df[y_axis], bins=30, kde=True, ax=ax)
            plt.xticks(rotation=45)
            st.pyplot(fig)

    with tab2:
        st.subheader("BI Agent")
        question = st.text_input("Ask a Business Insight Question")
        if question:
            keywords = extract_keywords(question)
            st.markdown("Extracted Keywords:")
            st.write(keywords)

            summary = df.describe(include='all').to_string()
            column_list = ', '.join(df.columns)

            prompt = f"""
You are a Business Intelligence agent. Analyze the dataset and answer the user's question.

### User's Question:
{question}

Detected important keywords: {', '.join(keywords)}

### Dataset Columns:
{column_list}

### Dataset Summary:
{summary}

Respond with insights, trends, and any interesting findings.
"""
            with st.spinner("Asking the local Mistral model..."):
                try:
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": "mistral", "prompt": prompt, "stream": False}
                    )
                    answer = response.json()['response']
                    st.markdown("Insight from Mistral")
                    st.write(answer)
                except Exception as e:
                    st.error(f"Failed to contact LLM: {e}")    

    with tab3:
        st.subheader("Forecast Future Metrics")
        time_col = st.selectbox("Data/Time Column", options=df.columns, key="time")
        metric_col = st.selectbox("Metric to Forecast", options=df.columns, key="metric")

        if st.button("Run Forecast"):
            try:
                df[time_col] = pd.to_datetime(df[time_col])
                df = df.sort_values(by=time_col).dropna(subset=[metric_col])
                df['TimeIndex'] = range(len(df))
                X = df[['TimeIndex']]
                y = df[metric_col]

                model = LinearRegression()
                model.fit(X, y)

        # Predict next 3 future points
                future_idx = np.array([[len(df) + i] for i in range(1, 4)])
                predictions = model.predict(future_idx)

                forecast_df = pd.DataFrame({
                    time_col: [f"Future {i+1}" for i in range(3)],
                    metric_col: predictions
                })

                st.write("Forecast for Next 3 Time Points:")
                st.dataframe(forecast_df)

        # Combine and plot
                fig, ax = plt.subplots()
                sns.lineplot(data=df, x='TimeIndex', y=metric_col, label='Historical', ax=ax)
                sns.lineplot(x=future_idx.flatten(), y=predictions, label='Forecast', linestyle='--', ax=ax)
                plt.title("Forecasted Trend")
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Forecasting failed: {e}")
