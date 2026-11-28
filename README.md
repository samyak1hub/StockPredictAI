\# StockPredict AI 6.0



\### AI-Powered Stock Market Prediction and Financial Analytics Platform



StockPredict AI is an end-to-end Artificial Intelligence and Machine Learning project that combines deep learning, natural language processing, financial analytics and interactive data visualization.



\## Project Objectives



\- Predict stock prices using LSTM neural networks.

\- Analyze financial news using FinBERT and VADER.

\- Provide technical analysis and financial risk assessment.

\- Track investment portfolios and stock watchlists.

\- Generate downloadable financial reports.



\## Key Features



1\. Interactive Market Overview

2\. AI-Based Stock Price Prediction

3\. Technical Analysis using RSI, MACD, SMA and EMA

4\. Financial News Sentiment Analysis

5\. Model Performance Evaluation

6\. Historical Stock Market Data

7\. Future Forecasting for 1, 7, 15 and 30 Sessions

8\. Multi-Stock Comparison

9\. Financial Risk Analysis

10\. Portfolio Performance Simulator

11\. Personal Watchlist

12\. Actual Portfolio Tracker

13\. Stock Price Alerts

14\. Market Gainers and Losers

15\. Downloadable PDF Reports



\## Technologies Used



| Technology | Purpose |

|---|---|

| Python | Core programming language |

| PyTorch | Deep learning |

| LSTM | Time-series forecasting |

| FinBERT | Financial sentiment analysis |

| VADER | Rule-based sentiment analysis |

| Streamlit | Web application |

| Yahoo Finance | Market data |

| Pandas and NumPy | Data processing |

| Scikit-learn | Data preprocessing and evaluation |

| Plotly | Interactive visualization |

| SQLite | Local database management |

| ReportLab | PDF report generation |



\## Supported Stocks



\### Indian Market



\- Reliance Industries

\- Tata Consultancy Services

\- Infosys

\- State Bank of India

\- HDFC Bank

\- ICICI Bank



\### International Market



\- Apple

\- Microsoft

\- Google

\- Tesla

\- Amazon

\- NVIDIA



\## Deep Learning Architecture



The prediction system uses an advanced LSTM architecture:



\- Input sequence: 60 historical log returns

\- LSTM layers: 2

\- Hidden size: 64

\- Dropout: 0.2

\- Fully connected layers

\- Adam optimizer

\- Early stopping

\- Chronological training, validation and testing splits



\## Trained AI Models



Company-specific LSTM models are available for Apple, Reliance Industries, TCS, Infosys, SBI and HDFC Bank.



\## Model Performance



| Stock | LSTM RMSE | Baseline RMSE | Improvement |

|---|---:|---:|---:|

| Apple | 4.2532 | 4.2694 | +0.38% |

| Reliance | 18.5198 | 18.4926 | -0.15% |

| TCS | 43.4288 | 43.3697 | -0.14% |

| Infosys | 22.7297 | 22.6860 | -0.19% |

| SBI | 13.7893 | 13.8161 | +0.19% |

| HDFC Bank | 10.6450 | 10.6126 | -0.30% |



The LSTM models achieve performance close to the persistence baseline. These results demonstrate the difficulty of financial time-series prediction and do not establish reliable predictive superiority.



\## Project Architecture



Market Data → Data Preprocessing → LSTM Model → Price Forecasting



Financial News → FinBERT / VADER → Sentiment Analysis



Historical Prices → Financial Analytics → Risk and Portfolio Analysis



User Inputs → SQLite Database → Watchlist, Holdings and Alerts



All modules are integrated into a Streamlit dashboard.



\## Project Structure



\- app.py — Main Streamlit application

\- train\_models.py — LSTM model training

\- sentiment\_engine.py — Financial sentiment analysis

\- forecast\_engine.py — Future forecasting

\- analytics\_engine.py — Financial analytics

\- database\_engine.py — SQLite database management

\- watchlist\_engine.py — Personal watchlist

\- portfolio\_engine.py — Portfolio management

\- alert\_engine.py — Price alert monitoring

\- market\_engine.py — Market scanning

\- report\_engine.py — PDF report generation

\- models/ — Trained models, scalers and evaluation results

\- requirements.txt — Project dependencies



\## Installation and Execution



1\. Install Python 3.11.

2\. Download or clone the project repository.

3\. Open a terminal inside the project folder.

4\. Install dependencies using:



&#x20;  `python -m pip install -r requirements.txt`



5\. Launch the application using:



&#x20;  `python -m streamlit run app.py`



6\. Open http://localhost:8501 in a web browser.



\## Future Enhancements



\- Transformer-based stock forecasting

\- Sentiment-integrated prediction models

\- Automated price notifications

\- User authentication

\- Persistent cloud database

\- Real-time market data integration

\- Advanced portfolio optimization



\## Limitations



\- Stock market data may be delayed.

\- AI forecasts are experimental.

\- Sentiment analysis is separate from the current LSTM prediction models.

\- Price alerts require manual checking.

\- Local SQLite storage is designed for local use.

\- Market scans represent selected companies rather than the entire market.



\## Disclaimer



This project is developed for educational and research purposes. Predictions, sentiment scores and financial analytics should not be considered investment advice.

