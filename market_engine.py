
import pandas as pd
import streamlit as st

from watchlist_engine import get_stock_quote


# ==========================================
# 1. SUPPORTED STOCK MARKETS
# ==========================================

MARKETS = {

    "Indian Market": {

        "Reliance Industries": "RELIANCE.NS",
        "TCS": "TCS.NS",
        "Infosys": "INFY.NS",
        "State Bank of India": "SBIN.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "ICICI Bank": "ICICIBANK.NS"

    },

    "International Market": {

        "Apple": "AAPL",
        "Microsoft": "MSFT",
        "Google": "GOOGL",
        "Tesla": "TSLA",
        "Amazon": "AMZN",
        "NVIDIA": "NVDA"

    }

}


# ==========================================
# 2. MARKET OVERVIEW
# ==========================================

@st.cache_data(ttl=300, show_spinner=False)
def get_market_overview(market="Indian Market"):

    if market not in MARKETS:

        raise ValueError("Invalid market selected.")

    records = []

    for company, ticker in MARKETS[market].items():

        quote = get_stock_quote(ticker)

        record = {

            "Company": company,

            "Ticker": ticker,

            "Market": market,

            "Currency": (
                "INR" if market == "Indian Market"
                else "USD"
            )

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

                "Status": "Unavailable"

            })

        records.append(record)

    data = pd.DataFrame(records)

    return data.sort_values(

        "Change (%)",

        ascending=False,

        na_position="last"

    ).reset_index(drop=True)


# ==========================================
# 3. TOP GAINERS
# ==========================================

def get_top_gainers(market="Indian Market", limit=5):

    data = get_market_overview(market)

    gainers = data[

        data["Change (%)"] > 0

    ]

    return gainers.sort_values(

        "Change (%)",

        ascending=False

    ).head(limit).reset_index(drop=True)


# ==========================================
# 4. TOP LOSERS
# ==========================================

def get_top_losers(market="Indian Market", limit=5):

    data = get_market_overview(market)

    losers = data[

        data["Change (%)"] < 0

    ]

    return losers.sort_values(

        "Change (%)",

        ascending=True

    ).head(limit).reset_index(drop=True)


# ==========================================
# 5. MARKET SUMMARY
# ==========================================

def get_market_summary(market="Indian Market"):

    data = get_market_overview(market)

    available = data[

        data["Status"] == "Available"

    ]

    gainers = int(

        (available["Change (%)"] > 0).sum()

    )

    losers = int(

        (available["Change (%)"] < 0).sum()

    )

    unchanged = int(

        (available["Change (%)"] == 0).sum()

    )

    average_change = (

        float(available["Change (%)"].mean())

        if not available.empty

        else None

    )

    if available.empty:

        trend = "Data Unavailable"

    elif gainers > losers:

        trend = "Bullish"

    elif losers > gainers:

        trend = "Bearish"

    else:

        trend = "Neutral"

    return {

        "Market": market,

        "Total Stocks": len(data),

        "Available Stocks": len(available),

        "Gainers": gainers,

        "Losers": losers,

        "Unchanged": unchanged,

        "Unavailable": len(data) - len(available),

        "Average Change (%)": (

            round(average_change, 2)

            if average_change is not None

            else None

        ),

        "Market Trend": trend

    }


# ==========================================
# 6. TEST MARKET ENGINE
# ==========================================

if __name__ == "__main__":

    for market in MARKETS:

        print("\n" + "=" * 60)

        print(market.upper())

        print("=" * 60)

        print("\nMARKET OVERVIEW\n")

        print(

            get_market_overview(market)
            .to_string(index=False)

        )

        print("\nTOP GAINERS\n")

        print(

            get_top_gainers(market)
            .to_string(index=False)

        )

        print("\nTOP LOSERS\n")

        print(

            get_top_losers(market)
            .to_string(index=False)

        )

        print("\nMARKET SUMMARY\n")

        print(get_market_summary(market))
