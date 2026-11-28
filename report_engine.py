
import os
import math
import json
import pandas as pd

from io import BytesIO
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image
)

from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.lineplots import LinePlot

from watchlist_engine import (
    get_stock_quote,
    get_watchlist_overview
)

from portfolio_engine import (
    get_portfolio_overview,
    get_portfolio_summary
)

from alert_engine import get_alert_overview

from analytics_engine import calculate_risk

import yfinance as yf


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR, "models"
)

styles = getSampleStyleSheet()


# ==========================================
# 1. FORMAT VALUES
# ==========================================

def format_value(value):

    if value is None:
        return "N/A"

    if isinstance(value, (int, float)):

        if not math.isfinite(value):
            return "N/A"

        return f"{value:,.2f}"

    return str(value).replace("₹", "INR ")


# ==========================================
# 2. CREATE PROFESSIONAL TABLE
# ==========================================

def create_table(data, width=700):

    if isinstance(data, dict):

        data = pd.DataFrame(
            list(data.items()),
            columns=["Metric", "Value"]
        )

    if data.empty:

        return Paragraph(
            "No records available.",
            styles["Normal"]
        )

    cell_style = styles["BodyText"].clone(
        "TableCell"
    )

    cell_style.fontSize = 7
    cell_style.leading = 9

    def cell(value):

        return Paragraph(
            escape(format_value(value)),
            cell_style
        )

    rows = [

        [cell(column) for column in data.columns]

    ]

    for row in data.itertuples(
        index=False, name=None
    ):

        rows.append(
            [cell(value) for value in row]
        )

    table = Table(

        rows,

        colWidths=[
            width / len(data.columns)
        ] * len(data.columns),

        repeatRows=1

    )

    table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#CBD5E1")),

        ("GRID", (0, 0), (-1, -1),
         0.4, colors.lightgrey),

        ("VALIGN", (0, 0), (-1, -1),
         "TOP"),

        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white,
          colors.HexColor("#F1F5F9")]),

        ("TOPPADDING", (0, 0), (-1, -1), 6),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 6)

    ]))

    return table


# ==========================================
# 3. REPORT HEADER AND FOOTER
# ==========================================

def page_footer(canvas, doc):

    canvas.saveState()

    width, height = landscape(A4)

    canvas.setStrokeColor(
        colors.HexColor("#CBD5E1")
    )

    canvas.line(
        36, 35, width - 36, 35
    )

    canvas.setFont("Helvetica", 8)

    canvas.drawString(
        36, 22,
        "StockPredict AI | Educational Financial Analytics"
    )

    canvas.drawRightString(
        width - 36, 22,
        f"Page {doc.page}"
    )

    canvas.restoreState()


def report_header(title):

    return [

        Paragraph(
            "StockPredict AI 6.0",
            styles["Title"]
        ),

        Paragraph(
            escape(title),
            styles["Heading1"]
        ),

        Paragraph(
            "Generated: " +
            datetime.now().strftime(
                "%d %B %Y, %H:%M"
            ),
            styles["Normal"]
        ),

        Spacer(1, 18)

    ]


def add_section(story, title, data):

    story.append(
        Paragraph(
            escape(title),
            styles["Heading2"]
        )
    )

    story.append(Spacer(1, 6))

    story.append(create_table(data))

    story.append(Spacer(1, 14))


# ==========================================
# 4. HISTORICAL PRICE CHART
# ==========================================

def create_price_chart(close):

    close = close.dropna()

    if len(close) < 2:

        return Paragraph(
            "Insufficient chart data.",
            styles["Normal"]
        )

    drawing = Drawing(700, 220)

    chart = LinePlot()

    chart.x = 65
    chart.y = 35
    chart.width = 600
    chart.height = 165

    chart.data = [

        [
            (i, float(price))
            for i, price in enumerate(close)
        ]

    ]

    chart.lines[0].strokeColor = (
        colors.HexColor("#2563EB")
    )

    chart.lines[0].strokeWidth = 1.5

    chart.xValueAxis.valueMin = 0

    chart.xValueAxis.valueMax = (
        len(close) - 1
    )

    chart.xValueAxis.valueStep = max(
        1, len(close) // 5
    )

    drawing.add(chart)

    return drawing


# ==========================================
# 5. MODEL PERFORMANCE
# ==========================================

def get_model_metrics(ticker):

    path = os.path.join(
        MODEL_DIR,
        f"{ticker}_metrics.json"
    )

    if not os.path.exists(path):

        return {
            "Status": "Trained model unavailable"
        }

    with open(
        path, "r", encoding="utf-8"
    ) as file:

        return json.load(file)


# ==========================================
# 6. BUILD PDF
# ==========================================

def build_pdf(story):

    buffer = BytesIO()

    document = SimpleDocTemplate(

        buffer,

        pagesize=landscape(A4),

        rightMargin=36,

        leftMargin=36,

        topMargin=36,

        bottomMargin=48

    )

    story.append(Spacer(1, 12))

    story.append(

        Paragraph(

            "Disclaimer: This report is for educational "
            "and research purposes only. Historical "
            "performance and AI predictions do not "
            "guarantee future returns. Market prices "
            "may be delayed. This is not investment advice.",

            styles["Normal"]

        )

    )

    document.build(

        story,

        onFirstPage=page_footer,

        onLaterPages=page_footer

    )

    return buffer.getvalue()


# ==========================================
# 7. STOCK ANALYSIS REPORT
# ==========================================

def generate_stock_report(
    ticker,
    company,
    prediction=None
):

    story = report_header(
        f"Stock Analysis Report - {company}"
    )

    quote = get_stock_quote(ticker)

    stock_info = {

        "Company": company,

        "Ticker": ticker,

        "Currency": (
            "INR" if ticker.endswith(".NS")
            else "USD"
        )

    }

    if quote:

        stock_info.update(quote)

    else:

        stock_info["Status"] = (
            "Price data unavailable"
        )

    add_section(
        story,
        "1. Stock Overview",
        stock_info
    )

    try:

        data = yf.Ticker(ticker).history(

            period="1y",

            auto_adjust=True

        )

        close = data["Close"].dropna()

    except Exception:

        close = pd.Series(dtype=float)

    story.append(

        Paragraph(
            "2. Historical Adjusted Price Chart",
            styles["Heading2"]
        )

    )

    if len(close) >= 2:

        story.append(
            create_price_chart(close)
        )

        story.append(

            Paragraph(

                f"Period: {close.index[0].date()} "
                f"to {close.index[-1].date()}. "
                "Horizontal axis represents trading sessions.",

                styles["Normal"]

            )

        )

        try:

            risk = calculate_risk(close)

        except Exception:

            risk = {
                "Status": "Risk calculation unavailable"
            }

    else:

        story.append(

            Paragraph(
                "Historical data unavailable.",
                styles["Normal"]
            )

        )

        risk = {
            "Status": "Insufficient historical data"
        }

    add_section(
        story,
        "3. Risk Analysis",
        risk
    )

    add_section(
        story,
        "4. Historical Model Performance",
        get_model_metrics(ticker)
    )

    add_section(

        story,

        "5. AI Prediction",

        prediction if prediction is not None else {

            "Status": "Prediction not supplied"

        }

    )

    story.append(

        Paragraph(

            "Model RMSE measures historical prediction "
            "error. Lower RMSE is better. It is not "
            "a percentage accuracy score.",

            styles["Normal"]

        )

    )

    return build_pdf(story)


# ==========================================
# 8. PORTFOLIO REPORT
# ==========================================

def generate_portfolio_report():

    story = report_header(
        "Personal Portfolio Report"
    )

    add_section(

        story,

        "1. Portfolio Summary",

        get_portfolio_summary()

    )

    portfolio = get_portfolio_overview()

    columns = [

        "Company",
        "Currency",
        "Quantity",
        "Purchase Price",
        "Invested Amount",
        "Current Price",
        "Current Value",
        "Profit/Loss",
        "Return (%)",
        "Price Date",
        "Status"

    ]

    if not portfolio.empty:

        portfolio = portfolio[columns]

    add_section(
        story,
        "2. Portfolio Holdings",
        portfolio
    )

    story.append(

        Paragraph(

            "INR and USD investments are reported "
            "separately. Returns exclude brokerage, "
            "taxes, dividends and corporate-action "
            "adjustments.",

            styles["Normal"]

        )

    )

    return build_pdf(story)


# ==========================================
# 9. WATCHLIST REPORT
# ==========================================

def generate_watchlist_report():

    story = report_header(
        "Personal Watchlist Report"
    )

    add_section(

        story,

        "Saved Stocks",

        get_watchlist_overview()

    )

    return build_pdf(story)


# ==========================================
# 10. PRICE ALERT REPORT
# ==========================================

def generate_alert_report():

    story = report_header(
        "Stock Price Alerts Report"
    )

    add_section(

        story,

        "Saved Price Alerts",

        get_alert_overview()

    )

    return build_pdf(story)


# ==========================================
# 11. TEST ALL REPORTS
# ==========================================

if __name__ == "__main__":

    report_dir = os.path.join(
        BASE_DIR, "reports"
    )

    os.makedirs(
        report_dir,
        exist_ok=True
    )

    reports = {

        "stock_analysis_report.pdf":

            generate_stock_report(
                "RELIANCE.NS",
                "Reliance Industries"
            ),

        "portfolio_report.pdf":

            generate_portfolio_report(),

        "watchlist_report.pdf":

            generate_watchlist_report(),

        "price_alert_report.pdf":

            generate_alert_report()

    }

    for filename, content in reports.items():

        path = os.path.join(
            report_dir, filename
        )

        with open(path, "wb") as file:

            file.write(content)

        print(
            "Report generated:", path
        )

    print("\nAll PDF reports generated successfully.")

