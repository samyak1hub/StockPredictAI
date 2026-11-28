
import pandas as pd
import numpy as np

from database_engine import (
    add_holding,
    get_portfolio,
    remove_holding,
    update_holding
)

from watchlist_engine import get_stock_quote


# ==========================================
# 1. PORTFOLIO OVERVIEW
# ==========================================

def get_portfolio_overview():

    portfolio = get_portfolio()

    records = []

    for _, holding in portfolio.iterrows():

        ticker = holding["ticker"]

        quantity = float(holding["quantity"])

        purchase_price = float(
            holding["purchase_price"]
        )

        invested = quantity * purchase_price

        quote = get_stock_quote(ticker)

        record = {
            "Holding ID": int(holding["id"]),
            "Company": holding["company"],
            "Ticker": ticker,
            "Market": holding["market"],
            "Currency": (
                "INR" if ticker.endswith(".NS")
                else "USD"
            ),
            "Quantity": quantity,
            "Purchase Price": purchase_price,
            "Purchase Date": holding["purchase_date"],
            "Invested Amount": round(invested, 2)
        }

        if quote is not None:

            current_price = quote["Current Price"]

            current_value = quantity * current_price

            profit_loss = current_value - invested

            return_pct = (
                profit_loss / invested
            ) * 100

            record.update({
                "Current Price": current_price,
                "Current Value": round(current_value, 2),
                "Profit/Loss": round(profit_loss, 2),
                "Return (%)": round(return_pct, 2),
                "Price Date": quote["Price Date"],
                "Status": "Available"
            })

        else:

            record.update({
                "Current Price": np.nan,
                "Current Value": np.nan,
                "Profit/Loss": np.nan,
                "Return (%)": np.nan,
                "Price Date": None,
                "Status": "Data unavailable"
            })

        records.append(record)

    return pd.DataFrame(records)


# ==========================================
# 2. PORTFOLIO SUMMARY
# ==========================================

def get_portfolio_summary():

    data = get_portfolio_overview()

    if data.empty:

        return pd.DataFrame()

    summaries = []

    for currency, group in data.groupby("Currency"):

        available = group[
            group["Status"] == "Available"
        ]

        invested = group["Invested Amount"].sum()

        valued_investment = available[
            "Invested Amount"
        ].sum()

        current_value = available[
            "Current Value"
        ].sum()

        profit_loss = current_value - valued_investment

        return_pct = (
            profit_loss / valued_investment * 100
            if valued_investment > 0
            else np.nan
        )

        summaries.append({

            "Currency": currency,

            "Total Holdings": len(group),

            "Total Invested": round(invested, 2),

            "Valued Investment": round(
                valued_investment, 2
            ),

            "Current Value": (
                round(current_value, 2)
                if not available.empty
                else np.nan
            ),

            "Profit/Loss": (
                round(profit_loss, 2)
                if not available.empty
                else np.nan
            ),

            "Return (%)": round(return_pct, 2),

            "Profitable Holdings": int(
                (available["Profit/Loss"] > 0).sum()
            ),

            "Loss Making Holdings": int(
                (available["Profit/Loss"] < 0).sum()
            ),

            "Unavailable Holdings": (
                len(group) - len(available)
            )

        })

    return pd.DataFrame(summaries)


# ==========================================
# 3. PORTFOLIO ALLOCATION
# ==========================================

def get_portfolio_allocation():

    data = get_portfolio_overview()

    if data.empty:

        return pd.DataFrame()

    data = data[
        data["Status"] == "Available"
    ].copy()

    if data.empty:

        return pd.DataFrame()

    allocation = data.groupby(
        ["Currency", "Company", "Ticker"],
        as_index=False
    )["Current Value"].sum()

    totals = allocation.groupby(
        "Currency"
    )["Current Value"].transform("sum")

    allocation["Allocation (%)"] = (
        allocation["Current Value"] / totals * 100
    ).round(2)

    return allocation


# ==========================================
# 4. TEST PORTFOLIO ENGINE
# ==========================================

if __name__ == "__main__":

    print("\nACTUAL PORTFOLIO OVERVIEW\n")

    print(
        get_portfolio_overview().to_string(index=False)
    )

    print("\nPORTFOLIO SUMMARY\n")

    print(
        get_portfolio_summary().to_string(index=False)
    )

    print("\nPORTFOLIO ALLOCATION\n")

    print(
        get_portfolio_allocation().to_string(index=False)
    )
