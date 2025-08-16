# Importing Libraries and necessary tools
import pandas as pd
import streamlit as st
import plotly.express as px
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from io import BytesIO
import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error

def set_page(page: str) -> None:
    st.session_state.page = page
    st.session_state["flag"] = 1

def get_column_selection(df, file_name):
    column_names = df.columns.tolist()
    column_names.insert(0, "Select a column")

    date_col = st.selectbox(f"\n\nFrom {file_name} choose TimeStamp Column Name:", options=column_names)
    if date_col == "Select a column":
        return None, None

    value_columns = [col for col in column_names if col != date_col and col != "Select a column"]
    if not value_columns:
        st.error("No valid columns to select for values.")
        return date_col, None

    value_col = st.radio("Select Entity Against Date", options=value_columns)
    return date_col, value_col

def page1():
    for key in ["dataframe", "date", "date_against", "files", "selected_file"]:
        if key not in st.session_state:
            st.session_state[key] = None if key != "files" else []

    st.markdown("<h1 style='text-align: center'>Upload CSV files</h1>", unsafe_allow_html=True)
    st.markdown("---", unsafe_allow_html=True)

    # 🔁 Always show uploader so more files can be added
    new_files = st.file_uploader("Upload CSV Files", type=['csv'], accept_multiple_files=True)
    if new_files:
        # Append new files if not already in session state
        for file in new_files:
            if file.name not in [f.name for f in st.session_state["files"]]:
                st.session_state["files"].append(file)

    # Show current uploaded files
    if st.session_state["files"]:
        file_names = [file.name for file in st.session_state["files"]]
        selected_file = st.selectbox("Select a file to use", options=file_names)

        # Load selected file
        file_obj = next(f for f in st.session_state["files"] if f.name == selected_file)
        try:
            df = pd.read_csv(BytesIO(file_obj.getvalue()))
            df.columns = df.columns.str.strip()  # Clean column names
            st.session_state["dataframe"] = df
            st.session_state["selected_file"] = selected_file

            st.subheader("📄 Preview of Uploaded Data")
            st.dataframe(df.head(20), use_container_width=True)
        except Exception as e:
            st.error(f"Failed to read file: {e}")
            return

        # Column selection
        date_col, value_col = get_column_selection(df, selected_file)
        if date_col and value_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            df.dropna(subset=[date_col], inplace=True)

            df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
            df[value_col].fillna(df[value_col].median(), inplace=True)

            st.session_state.update({
                "dataframe": df,
                "date": date_col,
                "date_against": value_col
            })

            st.button("Next", on_click=lambda: set_page("page2"))


def page2():
    st.title("Data Visualization")
    df = st.session_state['dataframe']
    date_col = st.session_state['date']
    value_col = st.session_state['date_against']

    df[value_col].fillna('', inplace=True)
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df[date_col] = df[date_col].dt.strftime('%d/%m/%Y')
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')
    df[value_col].fillna(df[value_col].median(), inplace=True)

    result = seasonal_decompose(df[value_col], model='additive', period=12)

    df['Trend'] = result.trend
    df['Seasonality'] = result.seasonal
    df['Residual'] = result.resid

    line_colors = {
        value_col: 'blue', 'Trend': 'yellow', 'Seasonality': 'red', 'Residual': 'green'
    }

    fig = px.line(df, x=date_col, y=[value_col, 'Trend', 'Seasonality', 'Residual'])
    for line in fig['data']:
        line['line']['color'] = line_colors.get(line['name'], 'black')
    st.plotly_chart(fig, use_container_width=True)

    for component in ['Trend', 'Seasonality', 'Residual']:
        st.subheader(f"*{component}*")
        comp_fig = px.line(df, x=date_col, y=component)
        comp_fig.update_traces(line=dict(color=line_colors[component]))
        st.plotly_chart(comp_fig, use_container_width=True)

    st.button("Previous", on_click=lambda: set_page("page1"))
    st.button("Next", on_click=lambda: set_page("page3"))

from sklearn.metrics import mean_squared_error

def page3():
    st.title("📊 Forecast")

    df = st.session_state['dataframe']
    date_col = st.session_state['date']
    value_col = st.session_state['date_against']

    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    time_series = df[[value_col, date_col]].dropna()
    time_series.set_index(date_col, inplace=True)

    st.subheader('📈 Original Data')
    st.line_chart(time_series)

    if len(time_series) < 20:
        st.warning("Not enough data for ARIMA forecast. Minimum 20 rows recommended.")
        return

    # ARIMA model
    model = ARIMA(time_series, order=(1, 1, 1))
    results = model.fit()

    # Forecast
    forecast_steps = 10
    forecast = results.forecast(steps=forecast_steps)
    forecast_index = pd.date_range(start=time_series.index[-1] + pd.Timedelta(days=1), periods=forecast_steps, freq='D')
    forecast.index = forecast_index

    st.subheader("🔮 Forecasted Values")
    st.line_chart(forecast)

    # Accuracy metrics
    if len(time_series) >= forecast_steps * 2:
        actual = time_series[-forecast_steps:]
        predicted = results.predict(start=actual.index[0], end=actual.index[-1])

        rmse = mean_squared_error(actual, predicted, squared=False)
        mae = mean_absolute_error(actual, predicted)

        col1, col2 = st.columns(2)
        col1.metric("📏 RMSE (last 10 days)", f"{rmse:.2f}")
        col2.metric("📐 MAE (last 10 days)", f"{mae:.2f}")

    # Forecast output
    forecast_df = pd.DataFrame({
        "Date": forecast.index.date,
        "Forecasted Value": forecast.values
    })

    st.dataframe(forecast_df)

    csv = forecast_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Forecast as CSV",
        data=csv,
        file_name="forecast.csv",
        mime="text/csv"
    )

    st.button("Previous", on_click=lambda: set_page("page2"))


def navigation():
    if 'page' not in st.session_state:
        st.session_state['page'] = 'page1'

    if st.session_state['page'] == 'page1':
        page1()
    elif st.session_state['page'] == 'page2':
        page2()
    elif st.session_state['page'] == 'page3':
        page3()

if __name__ == '__main__':
    st.set_page_config(page_title="TimeSeries Forecasting", page_icon="📈")
    navigation()
