
import pandas as pd
import yfinance as yf
import streamlit as st

from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Load FinBERT only once

@st.cache_resource
def load_finbert():

    return pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        tokenizer="ProsusAI/finbert",
        device=-1
    )


# Load VADER

@st.cache_resource
def load_vader():

    return SentimentIntensityAnalyzer()


# Financial news analysis

@st.cache_data(ttl=900)
def analyze_news(ticker, engine="FinBERT"):

    news = yf.Ticker(ticker).news or []

    results = []

    for item in news[:15]:

        content = item.get("content") or item

        title = content.get("title", "")

        if not title:
            continue

        provider = content.get("provider") or {}

        publisher = provider.get(
            "displayName",
            content.get("publisher", "Unknown")
        )

        canonical = content.get("canonicalUrl") or {}

        link = canonical.get(
            "url",
            content.get("link", "")
        ) or ""

        date = content.get(
            "pubDate",
            content.get("providerPublishTime", "")
        )

        if engine == "FinBERT":

            model = load_finbert()

            output = model(
                title,
                truncation=True
            )[0]

            sentiment = output["label"].capitalize()

            confidence = float(output["score"])

            if sentiment == "Positive":
                score = confidence

            elif sentiment == "Negative":
                score = -confidence

            else:
                score = 0.0

        else:

            analyzer = load_vader()

            score = analyzer.polarity_scores(
                title
            )["compound"]

            confidence = None

            if score >= 0.05:
                sentiment = "Positive"

            elif score <= -0.05:
                sentiment = "Negative"

            else:
                sentiment = "Neutral"

        results.append({
            "Headline": title,
            "Publisher": publisher,
            "Sentiment": sentiment,
            "Score": score,
            "Confidence": confidence,
            "Link": link,
            "Date": date,
            "Engine": engine
        })

    return pd.DataFrame(results)
