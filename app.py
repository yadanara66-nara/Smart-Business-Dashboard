import pandas as pd

df = pd.read_csv("downloaded_superstore_data.csv")
print(df.head())

import streamlit as st

st.title("AI Smart Retail Dashboard")

# st.sidebar.header("Filters")

# state = st.sidebar.selectbox("State", ["All"] + list(df['State'].unique()))
# category = st.sidebar.selectbox("Category", ["All"] + list(df['Category'].unique()))

st.sidebar.header("Date Filter")

start_date = st.sidebar.date_input("Start Date", df['Order Date'].min())
end_date = st.sidebar.date_input("End Date", df['Order Date'].max())

filtered_df = df[
    (df['Order Date'] >= str(start_date)) &
    (df['Order Date'] <= str(end_date))
]


from textblob import TextBlob

st.subheader("Dataset Sentiment Analysis")

sample_reviews = df['Review'].sample(5)

for review in sample_reviews:
    sentiment = TextBlob(review).sentiment.polarity
    
    if sentiment > 0:
        st.write(f"{review} → Positive")
    elif sentiment < 0:
        st.write(f"{review} → Negative")
    else:
        st.write(f"{review} → Neutral")
# filtered_df = df.copy()

# if state != "All":
#     filtered_df = filtered_df[filtered_df['State'] == state]

# if category != "All":
#     filtered_df = filtered_df[filtered_df['Category'] == category]

# if state == "All" and category == "All":
#     st.subheader("📊 Overall Business Performance")
# else:
#     st.subheader(f"📊 Data for {state} - {category}")



col1, col2, col3 = st.columns(3)

col1.metric("Total Sales", int(filtered_df['Sales'].sum()))
col2.metric("Total Profit", int(filtered_df['Profit'].sum()))
col3.metric("Total Orders", len(filtered_df))

import plotly.express as px

fig = px.bar(filtered_df, x='Category', y='Sales')
st.plotly_chart(fig)

st.subheader("Profit by Region")
fig2 = px.pie(filtered_df, names='Region', values='Profit')
st.plotly_chart(fig2)

st.subheader("Discount vs Profit (Box Plot)")

fig3 = px.box(filtered_df, x='Discount', y='Profit', color='Category')
st.plotly_chart(fig3)

st.subheader("Top 5 Products by Sales")

top_products = filtered_df.groupby('Sub-Category')['Sales'].sum().nlargest(5)

fig4 = px.bar(top_products, x=top_products.index, y=top_products.values)
st.plotly_chart(fig4)

st.subheader("Average Rating by Category")

avg_rating = filtered_df.groupby('Category')['Rating'].mean().reset_index()

fig = px.bar(avg_rating, x='Category', y='Rating', color='Category')
st.plotly_chart(fig)

st.subheader("Rating Distribution")

fig = px.histogram(filtered_df, x='Rating')
st.plotly_chart(fig)


if st.button("Generate Insights"):
    top_state = filtered_df.groupby('State')['Sales'].sum().idxmax()
    top_category = filtered_df.groupby('Category')['Profit'].sum().idxmax()

    st.write(f"🔹 Top performing state: {top_state}")
    st.write(f"🔹 Most profitable category: {top_category}")

    if filtered_df['Discount'].mean() > 0.3:
        st.warning("⚠️ High discount may reduce profit")

from textblob import TextBlob

text = st.text_input("Enter review")

if text:
    result = TextBlob(text)

    if result.sentiment.polarity > 0:
        st.success("Positive")
    elif result.sentiment.polarity < 0:
        st.error("Negative")
    else:
        st.info("Neutral")

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[['Sales', 'Discount', 'Quantity']]
y = df['Profit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

from sklearn.metrics import r2_score

pred = model.predict(X_test)
r2 = r2_score(y_test, pred)

st.write("R2 Score:", r2)

import numpy as np

sales = st.number_input("Sales")
discount = st.number_input("Discount")
quantity = st.number_input("Quantity")

if st.button("Predict"):
    result = model.predict(np.array([[sales, discount, quantity]]))
    st.success(result[0])


st.subheader("🧠 Ask Questions (NLP)")

query = st.text_input(
    "Ask something:",
    placeholder="e.g. Show sales by category"
)

if query:
    query = query.lower()

if query:

    # 1. Sales by Category
    if "sales by category" in query:
        data = filtered_df.groupby('Category')['Sales'].sum().reset_index()
        fig = px.bar(data, x='Category', y='Sales', color='Category')
        st.plotly_chart(fig)

    # 2. Sales by Region
    elif "sales by region" in query:
        data = filtered_df.groupby('Region')['Sales'].sum().reset_index()
        fig = px.bar(data, x='Region', y='Sales', color='Region')
        st.plotly_chart(fig)

    # 3. Top 5 Products
    elif "top 5" in query:
        data = filtered_df.groupby('Sub-Category')['Profit'].sum().nlargest(5).reset_index()
        fig = px.bar(data, x='Sub-Category', y='Profit')
        st.plotly_chart(fig)

    # 4. Lowest Sales Category
    elif "lowest sales" in query:
        data = filtered_df.groupby('Category')['Sales'].sum()
        lowest = data.idxmin()
        st.write(f"Lowest sales category is: {lowest}")

    # 5. Monthly Revenue (if you added date)
    elif "monthly" in query:
        filtered_df['Month'] = pd.to_datetime(filtered_df['Order Date']).dt.month
        data = filtered_df.groupby('Month')['Sales'].sum().reset_index()
        fig = px.line(data, x='Month', y='Sales')
        st.plotly_chart(fig)

    # 6. Low-rated products (if rating exists)
    elif "low rated" in query:
        low = filtered_df[filtered_df['Rating'] <= 2]
        st.write(low[['Sub-Category', 'Rating']].head())

    # Default
    else:
        st.warning("Sorry, I didn't understand your question.")