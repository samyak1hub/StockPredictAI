
import pandas as pd
import numpy as np

from database_engine import (
    add_price_alert,
    get_price_alerts,
    remove_price_alert,
    reset_price_alert,
    check_price_alerts
)

from watchlist_engine import get_stock_quote


# ==========================================
# 1. GET ALERT OVERVIEW
# ==========================================

def get_alert_overview():

    alerts = get_price_alerts()

    records = []

    for _, alert in alerts.iterrows():

        ticker = alert["ticker"]

        target_price = float(alert["target_price"])

        quote = get_stock_quote(ticker)

        record = {
            "Alert ID": int(alert["id"]),
            "Company": alert["company"],
            "Ticker": ticker,
            "Currency": (
                "INR" if ticker.endswith(".NS")
                else "USD"
            ),
            "Target Price": target_price,
            "Condition": alert["condition"],
            "Status": alert["status"],
            "Created At": alert["created_at"],
            "Triggered At": alert["triggered_at"]
        }

        if quote is not None:

            current_price = quote["Current Price"]

            difference = target_price - current_price

            difference_pct = (
                difference / current_price
            ) * 100

            record.update({

                "Current Price": current_price,

                "Price Difference": round(
                    difference, 2
                ),

                "Target Distance (%)": round(
                    difference_pct, 2
                ),

                "Price Date": quote["Price Date"],

                "Data Status": "Available"

            })

        else:

            record.update({

                "Current Price": np.nan,

                "Price Difference": np.nan,

                "Target Distance (%)": np.nan,

                "Price Date": None,

                "Data Status": "Unavailable"

            })

        records.append(record)

    return pd.DataFrame(records)


# ==========================================
# 2. CHECK ACTIVE PRICE ALERTS
# ==========================================

def monitor_price_alerts():

    alerts = get_price_alerts(active_only=True)

    if alerts.empty:

        return pd.DataFrame()

    current_prices = {}

    for ticker in alerts["ticker"].unique():

        quote = get_stock_quote(ticker)

        if quote is not None:

            current_prices[ticker] = (
                quote["Current Price"]
            )

    triggered = check_price_alerts(
        current_prices
    )

    return triggered


# ==========================================
# 3. ALERT SUMMARY
# ==========================================

def get_alert_summary():

    alerts = get_price_alerts()

    if alerts.empty:

        return {

            "Total Alerts": 0,

            "Active Alerts": 0,

            "Triggered Alerts": 0

        }

    return {

        "Total Alerts": len(alerts),

        "Active Alerts": int(
            (alerts["status"] == "Active").sum()
        ),

        "Triggered Alerts": int(
            (alerts["status"] == "Triggered").sum()
        )

    }


# ==========================================
# 4. TEST ALERT ENGINE
# ==========================================

if __name__ == "__main__":

    print("\nSTOCK PRICE ALERTS\n")

    print(
        get_alert_overview().to_string(index=False)
    )

    print("\nCHECKING ACTIVE ALERTS\n")

    triggered = monitor_price_alerts()

    if triggered.empty:

        print("No new alerts triggered.")

    else:

        print(
            triggered.to_string(index=False)
        )

    print("\nALERT SUMMARY\n")

    print(get_alert_summary())
