
import os
import math
import sqlite3
import pandas as pd

from contextlib import contextmanager
from datetime import datetime


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DB_PATH = os.path.join(
    BASE_DIR,
    "stockpredict.db"
)


# Safe default for public deployments. Local persistence is opt-in.
STORAGE_MODE = os.environ.get("STOCKPREDICT_STORAGE", "session").strip().lower()
if STORAGE_MODE not in {"local", "session"}:
    raise ValueError("Invalid STOCKPREDICT_STORAGE mode")

SESSION_KEY = "_stockpredict_database_bytes"


def _create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS watchlist (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            ticker TEXT NOT NULL UNIQUE,

            company TEXT NOT NULL,

            market TEXT NOT NULL,

            added_at TEXT NOT NULL

        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS portfolio (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            ticker TEXT NOT NULL,

            company TEXT NOT NULL,

            market TEXT NOT NULL,

            quantity REAL NOT NULL CHECK(quantity > 0),

            purchase_price REAL NOT NULL
                CHECK(purchase_price > 0),

            purchase_date TEXT NOT NULL,

            added_at TEXT NOT NULL

        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_alerts (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            ticker TEXT NOT NULL,

            company TEXT NOT NULL,

            target_price REAL NOT NULL
                CHECK(target_price > 0),

            condition TEXT NOT NULL
                CHECK(condition IN ('Above', 'Below')),

            status TEXT NOT NULL DEFAULT 'Active',

            created_at TEXT NOT NULL,

            triggered_at TEXT

        )
    """)


@contextmanager
def get_connection():
    state = None
    if STORAGE_MODE == "local":
        connection = sqlite3.connect(DB_PATH, timeout=30)
    else:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is None:
            raise RuntimeError("Session storage requires a running Streamlit session.")
        state = st.session_state
        connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    try:
        if state is not None and SESSION_KEY in state:
            connection.deserialize(state[SESSION_KEY])
        _create_schema(connection)
        yield connection
        connection.commit()
        if state is not None:
            state[SESSION_KEY] = connection.serialize()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database():
    with get_connection():
        pass


# ==========================================
# 3. VALIDATION HELPERS
# ==========================================

def current_time():

    return datetime.now().isoformat(
        timespec="seconds"
    )


def validate_positive(value, name):

    value = float(value)

    if not math.isfinite(value) or value <= 0:

        raise ValueError(
            f"{name} must be positive and finite."
        )

    return value


def clean_ticker(ticker):

    ticker = str(ticker).strip().upper()

    if not ticker:

        raise ValueError("Ticker cannot be empty.")

    return ticker


# ==========================================
# 4. WATCHLIST MANAGEMENT
# ==========================================

def add_to_watchlist(ticker, company, market):

    ticker = clean_ticker(ticker)

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT OR IGNORE INTO watchlist
            (ticker, company, market, added_at)
            VALUES (?, ?, ?, ?)
        """, (

            ticker,

            company,

            market,

            current_time()

        ))

        return cursor.rowcount > 0


def get_watchlist():

    with get_connection() as conn:

        return pd.read_sql_query("""
            SELECT *
            FROM watchlist
            ORDER BY added_at DESC, id DESC
        """, conn)


def remove_from_watchlist(ticker):

    ticker = clean_ticker(ticker)

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM watchlist
            WHERE ticker = ?
        """, (ticker,))

        return cursor.rowcount > 0


# ==========================================
# 5. ACTUAL PORTFOLIO MANAGEMENT
# ==========================================

def add_holding(
    ticker,
    company,
    market,
    quantity,
    purchase_price,
    purchase_date
):

    ticker = clean_ticker(ticker)

    quantity = validate_positive(
        quantity,
        "Quantity"
    )

    purchase_price = validate_positive(
        purchase_price,
        "Purchase price"
    )

    purchase_date = datetime.strptime(
        str(purchase_date),
        "%Y-%m-%d"
    ).date()

    if purchase_date > datetime.now().date():

        raise ValueError(
            "Purchase date cannot be in the future."
        )

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO portfolio (

                ticker,

                company,

                market,

                quantity,

                purchase_price,

                purchase_date,

                added_at

            )

            VALUES (?, ?, ?, ?, ?, ?, ?)

        """, (

            ticker,

            company,

            market,

            quantity,

            purchase_price,

            purchase_date.isoformat(),

            current_time()

        ))

        return cursor.lastrowid


def get_portfolio():

    with get_connection() as conn:

        portfolio = pd.read_sql_query("""
            SELECT *
            FROM portfolio
            ORDER BY purchase_date DESC, id DESC
        """, conn)

    portfolio["Invested_Amount"] = (

        portfolio["quantity"]
        * portfolio["purchase_price"]

    )

    return portfolio


def remove_holding(holding_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM portfolio
            WHERE id = ?
        """, (int(holding_id),))

        return cursor.rowcount > 0


def update_holding(
    holding_id,
    quantity,
    purchase_price
):

    quantity = validate_positive(
        quantity,
        "Quantity"
    )

    purchase_price = validate_positive(
        purchase_price,
        "Purchase price"
    )

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE portfolio

            SET quantity = ?,
                purchase_price = ?

            WHERE id = ?

        """, (

            quantity,

            purchase_price,

            int(holding_id)

        ))

        return cursor.rowcount > 0


# ==========================================
# 6. STOCK PRICE ALERT MANAGEMENT
# ==========================================

def add_price_alert(
    ticker,
    company,
    target_price,
    condition
):

    ticker = clean_ticker(ticker)

    target_price = validate_positive(
        target_price,
        "Target price"
    )

    if condition not in ["Above", "Below"]:

        raise ValueError(
            "Condition must be Above or Below."
        )

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO price_alerts (

                ticker,

                company,

                target_price,

                condition,

                status,

                created_at

            )

            VALUES (?, ?, ?, ?, 'Active', ?)

        """, (

            ticker,

            company,

            target_price,

            condition,

            current_time()

        ))

        return cursor.lastrowid


def get_price_alerts(active_only=False):

    query = "SELECT * FROM price_alerts"

    if active_only:

        query += " WHERE status = 'Active'"

    query += " ORDER BY created_at DESC, id DESC"

    with get_connection() as conn:

        return pd.read_sql_query(
            query,
            conn
        )


def remove_price_alert(alert_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM price_alerts
            WHERE id = ?
        """, (int(alert_id),))

        return cursor.rowcount > 0


def reset_price_alert(alert_id):

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE price_alerts

            SET status = 'Active',
                triggered_at = NULL

            WHERE id = ?
        """, (int(alert_id),))

        return cursor.rowcount > 0


# ==========================================
# 7. CHECK PRICE ALERT CONDITIONS
# ==========================================

def check_price_alerts(current_prices):

    triggered = []

    with get_connection() as conn:

        alerts = conn.execute("""
            SELECT *
            FROM price_alerts
            WHERE status = 'Active'
        """).fetchall()

        for alert in alerts:

            ticker = alert["ticker"]

            if ticker not in current_prices:

                continue

            try:

                current_price = validate_positive(
                    current_prices[ticker],
                    "Current price"
                )

            except (ValueError, TypeError):

                continue

            target_price = alert["target_price"]

            condition = alert["condition"]

            reached = (

                condition == "Above"
                and current_price >= target_price

            ) or (

                condition == "Below"
                and current_price <= target_price

            )

            if reached:

                triggered_at = current_time()

                cursor = conn.execute("""
                    UPDATE price_alerts

                    SET status = 'Triggered',
                        triggered_at = ?

                    WHERE id = ?
                    AND status = 'Active'

                """, (

                    triggered_at,

                    alert["id"]

                ))

                if cursor.rowcount > 0:

                    triggered.append({

                        "Alert_ID": alert["id"],

                        "Ticker": ticker,

                        "Company": alert["company"],

                        "Current_Price": current_price,

                        "Target_Price": target_price,

                        "Condition": condition,

                        "Triggered_At": triggered_at

                    })

    return pd.DataFrame(triggered)


# ==========================================
# 8. DATABASE SUMMARY
# ==========================================

def get_database_summary():

    with get_connection() as conn:

        watchlist_count = conn.execute("""
            SELECT COUNT(*) FROM watchlist
        """).fetchone()[0]

        portfolio_count = conn.execute("""
            SELECT COUNT(*) FROM portfolio
        """).fetchone()[0]

        alert_count = conn.execute("""
            SELECT COUNT(*) FROM price_alerts
            WHERE status = 'Active'
        """).fetchone()[0]

        triggered_count = conn.execute("""
            SELECT COUNT(*) FROM price_alerts
            WHERE status = 'Triggered'
        """).fetchone()[0]

    return {

        "Watchlist Stocks": watchlist_count,

        "Portfolio Holdings": portfolio_count,

        "Active Alerts": alert_count,

        "Triggered Alerts": triggered_count

    }


# ==========================================
# 9. AUTOMATIC DATABASE INITIALIZATION
# ==========================================

# Initialize lazily on first use, never at module import.


if __name__ == "__main__":

    initialize_database()
    print("Database initialized successfully.")

    print("Storage mode:", STORAGE_MODE)
    if STORAGE_MODE == "local":
        print("Database location:", DB_PATH)

    print(get_database_summary())
