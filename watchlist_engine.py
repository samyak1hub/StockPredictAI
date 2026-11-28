
import pandas as pd
import yfinance as yf
import streamlit as st

from database_engine import (
    add_to_watchlist,
    get_watchlist,
    remove_from_watchlist
)


@st.cache_data(ttl=300, show_spinner=False)
def get_stock_quote(ticker):

    try:

        data = yf.Ticker(ticker).history(
            period="5d",
            auto_adjust=False
        )

        prices = data["Close"].dropna()

        if len(prices) < 2:
            return None

        current = float(prices.iloc[-1])
        previous = float(prices.iloc[-2])

        change = current - previous

        change_pct = (
            change / previous
        ) * 100

        return {
            "Current Price": round(current, 2),
            "Previous Close": round(previous, 2),
            "Change": round(change, 2),
            "Change (%)": round(change_pct, 2),
            "Price Date": str(prices.index[-1].date())
        }

    except Exception:

        return None


def get_watchlist_overview():

    watchlist = get_watchlist()

    records = []

    for _, stock in watchlist.iterrows():

        ticker = stock["ticker"]

        quote = get_stock_quote(ticker)

        record = {
            "Company": stock["company"],
            "Ticker": ticker,
            "Market": stock["market"],
            "Currency": "INR" if ticker.endswith(".NS")
                        else "USD"
        }

        if quote is not None:

            record.update(quote)

            record["Status"] = "Available"

        else:

            record.update({
                "Current Price": None,
                "Previous Close": None,
                "Change": None,
                "Change (%)": None,
                "Price Date": None,
                "Status": "Data unavailable"
            })

        records.append(record)

    return pd.DataFrame(records)


def get_watchlist_summary():

    data = get_watchlist_overview()

    if data.empty:

        return {
            "Total Stocks": 0,
            "Gainers": 0,
            "Losers": 0,
            "Unchanged": 0,
            "Unavailable": 0
        }

    return {
        "Total Stocks": len(data),
        "Gainers": int((data["Change (%)"] > 0).sum()),
        "Losers": int((data["Change (%)"] < 0).sum()),
        "Unchanged": int((data["Change (%)"] == 0).sum()),
        "Unavailable": int(data["Change (%)"].isna().sum())
    }


if __name__ == "__main__":

    print("WATCHLIST OVERVIEW")

    print(
        get_watchlist_overview().to_string(index=False)
    )

    print("\nWATCHLIST SUMMARY")

    print(get_watchlist_summary())
