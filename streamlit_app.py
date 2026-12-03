import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Web Page Title & Layout Configurations
st.set_page_config(page_title="Stock Price Predictor", layout="centered")
st.title("📈 Stock Price Prediction Web App")
st.write("Enter a stock ticker symbol to fetch real-time market data and see next-day price predictions.")

# User Input Form on the Web Layout
ticker = st.text_input("Enter Stock Ticker Symbol (e.g., AAPL, TSLA, RELIANCE.NS)", "AAPL").strip().upper()

if st.button("Predict Stock Price"):
    with st.spinner(f"Fetching market data for {ticker}..."):
        # Fetch historical stock data
        df = yf.download(ticker, period="2y", interval="1d")
        
        if df.empty:
            st.error("Error: Invalid Ticker Symbol or Data Unavailable.")
        else:
            # Handle multi-index columns if yfinance returns them
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # 2. Feature Engineering
            df['MA10'] = df['Close'].rolling(window=10).mean()
            df['MA50'] = df['Close'].rolling(window=50).mean()
            df['Target'] = df['Close'].shift(-1)
            df.dropna(inplace=True)
            
            # 3. Define Features (X) and Target (y)
            X = df[['Close', 'Open', 'High', 'Low', 'Volume', 'MA10', 'MA50']]
            y = df['Target']
            
            latest_features = X.iloc[[-1]]
            X_model = X[:-1]
            y_model = y[:-1]
            
            X_train, X_test, y_train, y_test = train_test_split(X_model, y_model, test_size=0.2, shuffle=False)
            
            # 4. Model Training
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            # Evaluate Model Performance
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            # 5. Make Next-Day Price Prediction
            next_day_pred = model.predict(latest_features)[0]
            current_price = df['Close'].iloc[-1]
            
            # 6. Display Dashboard Metrics
            st.subheader(f"📊 Model Results for {ticker}")
            
            col1, col2 = st.columns(2)
            col1.metric(label="Current Latest Price", value=f"₹{current_price:.2f}")
            col2.metric(label="Predicted Next Day Price", value=f"₹{next_day_pred:.2f}")
            
            col3, col4 = st.columns(2)
            col3.metric(label="Model R² Accuracy Score", value=f"{r2:.4f}")
            col4.metric(label="Model RMSE", value=f"₹{rmse:.2f}")
            
            # 7. Render Graph Component
            st.subheader("📈 Actual vs Predicted Price Trend")
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(df.index[-len(y_test):], y_test.values, label="Actual Price", color="blue", linewidth=2)
            ax.plot(df.index[-len(y_test):], y_pred, label="Predicted Price", color="orange", linestyle="--", linewidth=2)
            ax.set_xlabel("Date")
            ax.set_ylabel("Price")
            ax.legend()
            ax.grid(True, linestyle=":", alpha=0.6)
            
            # Streamlit displays matplotlib figures natively without converting to base64
            st.pyplot(fig)
