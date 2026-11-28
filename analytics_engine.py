
import time
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st


# ==========================================
# 1. DOWNLOAD STOCK DATA WITH AUTO RETRY
# ==========================================

@st.cache_data(ttl=900)
def get_comparison_data(tickers, period="1y"):

    prices = {}
    failed = []

    for ticker in tickers:

        success = False

        print(f"Downloading data for {ticker}...")

        for attempt in range(3):

            try:

                data = yf.download(
                    ticker,
                    period=period,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                    timeout=30
                )

                if not data.empty:

                    if isinstance(
                        data.columns, pd.MultiIndex
                    ):

                        data.columns = (
                            data.columns.get_level_values(0)
                        )

                    if "Close" in data.columns:

                        close = data["Close"].squeeze()

                        if isinstance(close, pd.Series):

                            close = pd.to_numeric(
                                close,
                                errors="coerce"
                            )

                            close = close.replace(
                                [np.inf, -np.inf],
                                np.nan
                            ).dropna()

                            close = close[close > 0]

                            close.index = pd.to_datetime(
                                close.index
                            )

                            if close.index.tz is not None:

                                close.index = (
                                    close.index.tz_localize(None)
                                )

                            close = close[
                                ~close.index.duplicated(
                                    keep="last"
                                )
                            ].sort_index()

                            if len(close) >= 3:

                                prices[ticker] = close

                                success = True

                                print(
                                    f"{ticker}: Download successful"
                                )

                                break

            except Exception as e:

                print(f"{ticker}: {e}")

            if attempt < 2:

                print(
                    f"Retrying {ticker} "
                    f"({attempt + 2}/3)..."
                )

                time.sleep(3 * (attempt + 1))

        if not success:

            # Alternative download method

            try:

                print(
                    f"Trying alternative method for {ticker}"
                )

                data = yf.Ticker(ticker).history(
                    period=period,
                    auto_adjust=True,
                    timeout=30
                )

                if not data.empty and "Close" in data.columns:

                    close = data["Close"].dropna()

                    close = close.replace(
                        [np.inf, -np.inf],
                        np.nan
                    ).dropna()

                    close = close[close > 0]

                    close.index = pd.to_datetime(
                        close.index
                    )

                    if close.index.tz is not None:

                        close.index = (
                            close.index.tz_localize(None)
                        )

                    close = close[
                        ~close.index.duplicated(
                            keep="last"
                        )
                    ].sort_index()

                    if len(close) >= 3:

                        prices[ticker] = close

                        success = True

                        print(
                            f"{ticker}: Alternative download successful"
                        )

            except Exception as e:

                print(
                    f"Alternative download failed: {e}"
                )

        if not success:

            failed.append(ticker)

    if failed:

        raise ValueError(
            "Unable to retrieve historical data for: "
            + ", ".join(failed)
            + ". Please retry later or select another stock."
        )

    if not prices:

        raise ValueError(
            "No stock data available."
        )

    combined = pd.DataFrame(prices)

    combined = combined.sort_index().dropna()

    if len(combined) < 3:

        raise ValueError(
            "Insufficient common historical data."
        )

    print("All stock data downloaded successfully.")

    return combined


# ==========================================
# 2. NORMALIZE STOCK PRICES
# ==========================================

def normalize_prices(prices):

    if prices.empty:

        raise ValueError("Price data is empty.")

    return (
        prices / prices.iloc[0]
    ) * 100


# ==========================================
# 3. CALCULATE DAILY RETURNS
# ==========================================

def calculate_returns(prices):

    returns = prices.pct_change(
        fill_method=None
    )

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return returns.dropna()


# ==========================================
# 4. ADVANCED RISK ANALYSIS
# ==========================================

def calculate_risk(close, risk_free_rate=0.0):

    close = close.dropna()

    returns = close.pct_change(
        fill_method=None
    ).dropna()

    if len(returns) < 2:

        raise ValueError(
            "Insufficient historical data."
        )

    # Total return

    total_return = (
        close.iloc[-1] / close.iloc[0]
    ) - 1

    # Annualized return

    annual_return = (
        (close.iloc[-1] / close.iloc[0])
        ** (252 / len(returns))
    ) - 1

    # Annualized volatility

    annual_volatility = (
        returns.std() * np.sqrt(252)
    )

    # Sharpe ratio

    sharpe_ratio = (
        (returns.mean() * 252 - risk_free_rate)
        / annual_volatility
        if annual_volatility > 0
        else np.nan
    )

    # Maximum drawdown

    running_max = close.cummax()

    drawdown = (
        close / running_max
    ) - 1

    maximum_drawdown = drawdown.min()

    # Historical Value at Risk

    historical_var = returns.quantile(0.05)

    # Conditional Value at Risk

    downside_returns = returns[
        returns <= historical_var
    ]

    historical_cvar = downside_returns.mean()

    return {

        "Total Return (%)":
            float(total_return * 100),

        "Annualized Return (%)":
            float(annual_return * 100),

        "Annualized Volatility (%)":
            float(annual_volatility * 100),

        "Sharpe Ratio":
            float(sharpe_ratio),

        "Maximum Drawdown (%)":
            float(maximum_drawdown * 100),

        "Daily VaR 95% (%)":
            float(historical_var * 100),

        "Daily CVaR 95% (%)":
            float(historical_cvar * 100)
    }


# ==========================================
# 5. MULTI-STOCK COMPARISON
# ==========================================

def compare_stocks(tickers, period="1y"):

    if len(tickers) < 2:

        raise ValueError(
            "Select at least two stocks."
        )

    if len(set(tickers)) != len(tickers):

        raise ValueError(
            "Duplicate stocks are not allowed."
        )

    prices = get_comparison_data(
        tickers,
        period
    )

    normalized = normalize_prices(prices)

    returns = calculate_returns(prices)

    correlation = returns.corr()

    records = []

    for ticker in prices.columns:

        metrics = calculate_risk(
            prices[ticker]
        )

        metrics["Stock"] = ticker

        records.append(metrics)

    summary = pd.DataFrame(records)

    columns = [
        "Stock",
        "Total Return (%)",
        "Annualized Return (%)",
        "Annualized Volatility (%)",
        "Sharpe Ratio",
        "Maximum Drawdown (%)",
        "Daily VaR 95% (%)",
        "Daily CVaR 95% (%)"
    ]

    summary = summary[columns]

    return (
        prices,
        normalized,
        correlation,
        summary
    )


# ==========================================
# 6. PORTFOLIO ANALYSIS
# ==========================================

def calculate_portfolio(
    tickers,
    weights,
    investment=100000,
    period="1y"
):

    if not tickers:

        raise ValueError(
            "Select at least one stock."
        )

    if len(tickers) != len(weights):

        raise ValueError(
            "Each stock must have one weight."
        )

    if len(set(tickers)) != len(tickers):

        raise ValueError(
            "Duplicate stocks are not allowed."
        )

    if not np.isfinite(investment) or investment <= 0:

        raise ValueError(
            "Investment must be positive and finite."
        )

    weights = np.asarray(
        weights,
        dtype=float
    )

    if not np.isfinite(weights).all():

        raise ValueError(
            "Weights must be finite."
        )

    if np.any(weights < 0):

        raise ValueError(
            "Negative weights are not supported."
        )

    if weights.sum() <= 0:

        raise ValueError(
            "Total weight must be positive."
        )

    # Normalize portfolio weights

    weights = weights / weights.sum()

    # Download stock prices

    prices = get_comparison_data(
        tickers,
        period
    )

    if set(prices.columns) != set(tickers):

        raise ValueError(
            "Data is missing for one or more stocks."
        )

    prices = prices[tickers]

    if len(prices) < 3:

        raise ValueError(
            "Insufficient portfolio data."
        )

    # Calculate investment allocation

    allocations = investment * weights

    # Buy-and-hold portfolio simulation

    relative_prices = (
        prices / prices.iloc[0]
    )

    portfolio_value = (
        relative_prices * allocations
    ).sum(axis=1)

    # Calculate portfolio performance

    final_value = float(
        portfolio_value.iloc[-1]
    )

    profit_loss = (
        final_value - investment
    )

    total_return = (
        profit_loss / investment
    ) * 100

    # Portfolio risk metrics

    risk_metrics = calculate_risk(
        portfolio_value
    )

    # Portfolio historical values

    results = pd.DataFrame({

        "Portfolio_Value":
            portfolio_value,

        "Initial_Investment":
            investment
    })

    results["Profit_Loss"] = (
        results["Portfolio_Value"]
        - investment
    )

    results["Return_Pct"] = (
        results["Profit_Loss"]
        / investment
    ) * 100

    # Individual stock allocation

    allocation_table = pd.DataFrame({

        "Stock":
            tickers,

        "Weight (%)":
            weights * 100,

        "Allocated_Amount":
            allocations,

        "Final_Value":
            relative_prices.iloc[-1].to_numpy()
            * allocations
    })

    allocation_table["Profit_Loss"] = (
        allocation_table["Final_Value"]
        - allocation_table["Allocated_Amount"]
    )

    # Portfolio summary

    summary = {

        "Initial Investment":
            float(investment),

        "Final Portfolio Value":
            final_value,

        "Profit/Loss":
            float(profit_loss),

        "Total Return (%)":
            float(total_return)
    }

    return (
        results,
        allocation_table,
        summary,
        risk_metrics
    )


# ==========================================
# 7. INVESTMENT CALCULATOR
# ==========================================

def calculate_investment(
    ticker,
    investment=100000,
    period="1y"
):

    if not np.isfinite(investment) or investment <= 0:

        raise ValueError(
            "Investment must be positive and finite."
        )

    prices = get_comparison_data(
        [ticker],
        period
    )

    close = prices[ticker]

    initial_price = float(close.iloc[0])

    final_price = float(close.iloc[-1])

    units = investment / initial_price

    final_value = units * final_price

    profit_loss = final_value - investment

    return {

        "Stock": ticker,

        "Initial Investment":
            float(investment),

        "Initial Price":
            initial_price,

        "Final Price":
            final_price,

        "Equivalent Adjusted Units":
            float(units),

        "Final Investment Value":
            float(final_value),

        "Profit/Loss":
            float(profit_loss),

        "Return (%)":
            float(
                profit_loss / investment * 100
            )
    }
