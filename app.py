import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta

# --- Page Configuration ---
st.set_page_config(
    page_title="Stock Market Insights",
    page_icon="📈",
    layout="wide"
)

# --- Functions ---

# Function to load data for a specific ticker
# @st.cache_data is a Streamlit decorator to cache the data,
# so it doesn't re-download every time you interact with the app.
@st.cache_data
def load_data(ticker, start_date, end_date):
    """Downloads stock data from Yahoo Finance."""
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        if data.empty:
            return None
        return data
    except Exception as e:
        st.error(f"Error fetching data for {ticker}: {e}")
        return None

# --- Main App ---

st.title("Stock Market Insights Dashboard")
st.markdown("Analyze historical stock data, view key metrics, and see a simple price prediction.")

# --- Sidebar for User Inputs ---
with st.sidebar:
    st.header("Dashboard Controls")
    ticker = st.text_input("Enter Stock Ticker", "AAPL").upper()
    
    # Dynamic date inputs
    start_date = st.date_input("Start Date", value=date.today() - timedelta(days=3*365))
    end_date = st.date_input("End Date", value=date.today())

# --- Data Loading and Validation ---
if ticker and start_date < end_date:
    data = load_data(ticker, start_date, end_date)
else:
    st.warning("Please enter a valid ticker and ensure the start date is before the end date.")
    data = None # Ensure data is None if inputs are invalid

if data is not None and not data.empty:
    st.header(f"Analysis for {ticker}")

    # --- Feature Engineering ---
    # 1. Moving Averages (MA)
    data['MA50'] = data['Close'].rolling(window=50).mean()
    data['MA200'] = data['Close'].rolling(window=200).mean()

    # 2. Daily Returns
    data['Daily_Return'] = data['Close'].pct_change()

    # 3. Volatility (rolling standard deviation of daily returns)
    data['Volatility'] = data['Daily_Return'].rolling(window=50).std()

    # --- Display Metrics & Data ---
    st.subheader("Recent Data & Calculated Features")
    st.dataframe(data.tail())

    # --- Visualization with Plotly ---
    st.subheader("Price History & Moving Averages")
    
    # Create a new Figure for a Candlestick chart
    fig = go.Figure()

    # Add Candlestick trace
    fig.add_trace(go.Candlestick(x=data.index,
                    open=data['Open'],
                    high=data['High'],
                    low=data['Low'],
                    close=data['Close'],
                    name='Price'))

    # Add traces for MA50 and MA200
    fig.add_trace(go.Scatter(x=data.index, y=data['MA50'], mode='lines', name='50-Day MA', line=dict(color='orange', width=1.5)))
    fig.add_trace(go.Scatter(x=data.index, y=data['MA200'], mode='lines', name='200-Day MA', line=dict(color='firebrick', width=1.5)))

    fig.update_layout(
        title=f'{ticker} Stock Price History',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        legend_title='Legend',
        template='plotly_dark',  # Use a dark theme to match Streamlit's default
        xaxis_rangeslider_visible=False # Hide the bulky rangeslider
    )
    st.plotly_chart(fig, use_container_width=True)

    # Visualize Volatility
    st.subheader("Volatility")
    vol_fig = go.Figure()
    vol_fig.add_trace(go.Scatter(x=data.index, y=data['Volatility'], mode='lines', name='Volatility', fill='tozeroy', line=dict(color='purple')))
    vol_fig.update_layout(
        title=f'{ticker} 50-Day Rolling Volatility',
        xaxis_title='Date',
        yaxis_title='Standard Deviation',
        template='plotly_dark' # Use a dark theme
    )
    st.plotly_chart(vol_fig, use_container_width=True)

    # --- Model Building ---
    st.subheader("Short-Term Price Prediction")
    
    with st.expander("About the Prediction Model"):
        st.info(
            """
            **Disclaimer:** This is a very basic Linear Regression model and should **NOT** be used for financial advice. Stock market prediction is extremely complex.
            - **Features Used:** Close Price, 50-Day MA, 200-Day MA, and 50-Day Volatility.
            - **Target:** The closing price of the next trading day.
            - **Method:** The model is trained on the first 80% of the historical data and tested on the remaining 20% to simulate a more realistic forecasting scenario.
            """
        )

    df_prediction = data[['Close', 'MA50', 'MA200', 'Volatility']].copy()
    df_prediction.dropna(inplace=True) # Remove rows with NaN values

    # We want to predict the 'Close' price for the next day
    df_prediction['Prediction'] = df_prediction['Close'].shift(-1)
    
    # Create the feature set (X) and target set (y)
    X = np.array(df_prediction.drop(['Prediction'], axis=1))[:-1] # All columns except prediction, remove last row
    y = np.array(df_prediction['Prediction'])[:-1] # The prediction column, remove last row

    # --- CORRECTED: Time-Series Split ---
    # For time-series data, we should not shuffle. We train on the past and test on the future.
    split_index = int(len(X) * 0.8) # 80% for training
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    # Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Get the last row of features to predict the next day
    last_row_features = np.array(df_prediction.drop(['Prediction'], axis=1).tail(1))
    next_day_prediction = model.predict(last_row_features)
    
    # Display prediction and performance
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            label=f"Predicted Close for Next Trading Day",
            value=f"${next_day_prediction[0]:.2f}"
        )
    with col2:
        test_predictions = model.predict(X_test)
        r2 = r2_score(y_test, test_predictions)
        st.metric(
            label="Model R-squared on Test Data",
            value=f"{r2:.2f}"
        )

else:
    if ticker: # Only show error if a ticker was actually entered
        st.error("No data found for the given ticker and date range. Please check the symbol and dates.")

