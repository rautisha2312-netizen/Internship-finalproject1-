import sys
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QComboBox, QPushButton, 
                             QTextEdit, QTabWidget, QFrame, QGridLayout)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QPalette, QColor
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.dates as mdates

# Suppress warnings
warnings.filterwarnings("ignore")

class StockChart(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig, self.ax = plt.subplots(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.tight_layout()

    def plot_current_prices(self, df_current, timestamp):
        self.ax.clear()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        bars = self.ax.bar(df_current["Stock"], df_current["Price"], color=colors)
        
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            self.ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'${height:.2f}', ha='center', va='bottom', fontweight='bold')
        
        self.ax.set_title(f"Current Stock Prices - {timestamp.split(' ')[0]}", fontweight='bold')
        self.ax.set_ylabel("Price (USD)", fontweight='bold')
        self.ax.set_xlabel("Stock Symbol", fontweight='bold')
        self.ax.grid(axis="y", linestyle="--", alpha=0.7)
        self.fig.tight_layout()
        self.draw()

    def plot_prediction_results(self, symbol, dates_test, y_test, y_pred, pred_price, last_date):
        self.ax.clear()
        
        # Plot actual and predicted prices
        self.ax.plot(dates_test, y_test.values, color='#2E86AB', linewidth=2, label='Actual Price')
        self.ax.plot(dates_test, y_pred, color='#A23B72', linestyle='--', linewidth=2, label='Predicted Price')
        
        # Highlight the final prediction
        next_day = last_date + timedelta(days=1)
        self.ax.scatter(next_day, pred_price, color='#F18F01', s=150, zorder=5, 
                       label=f'Next Day Prediction: ${pred_price:.2f}')
        
        # Format x-axis for dates
        self.ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        self.ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.setp(self.ax.xaxis.get_majorticklabels(), rotation=45)
        
        self.ax.set_title(f'{symbol} - Actual vs. Predicted Prices', fontweight='bold')
        self.ax.set_xlabel('Date', fontweight='bold')
        self.ax.set_ylabel('Price (USD)', fontweight='bold')
        self.ax.legend()
        self.ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        self.fig.tight_layout()
        self.draw()

class StockAnalysisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.stocks = ["AAPL", "MSFT", "GOOG", "TSLA"]
        self.current_df = None
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.initUI()
        self.fetch_current_prices()
        
    def initUI(self):
        self.setWindowTitle('Stock Analysis Dashboard')
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Title
        title = QLabel('Stock Analysis Dashboard')
        title.setFont(QFont('Arial', 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("padding: 15px; background-color: #2E86AB; color: white;")
        main_layout.addWidget(title)
        
        # Control panel
        control_frame = QFrame()
        control_frame.setStyleSheet("background-color: #F8F9FA; padding: 10px;")
        control_layout = QHBoxLayout(control_frame)
        
        control_layout.addWidget(QLabel("Select Stock:"))
        self.stock_combo = QComboBox()
        self.stock_combo.addItems(self.stocks)
        control_layout.addWidget(self.stock_combo)
        
        self.refresh_btn = QPushButton("Refresh Data")
        self.refresh_btn.clicked.connect(self.refresh_data)
        control_layout.addWidget(self.refresh_btn)
        
        self.predict_btn = QPushButton("Run Prediction")
        self.predict_btn.clicked.connect(self.run_prediction)
        control_layout.addWidget(self.predict_btn)
        
        control_layout.addStretch()
        main_layout.addWidget(control_frame)
        
        # Tab widget for different views
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)
        
        # Current prices tab
        current_tab = QWidget()
        current_layout = QVBoxLayout(current_tab)
        
        self.current_chart = StockChart(self, width=10, height=6)
        current_layout.addWidget(self.current_chart)
        
        # Stats frame
        stats_frame = QFrame()
        stats_frame.setStyleSheet("background-color: #F8F9FA; padding: 10px;")
        stats_layout = QGridLayout(stats_frame)
        
        self.mean_label = QLabel("Mean Price: N/A")
        self.max_label = QLabel("Max Price: N/A")
        self.min_label = QLabel("Min Price: N/A")
        self.updated_label = QLabel("Last Updated: N/A")
        
        stats_layout.addWidget(self.mean_label, 0, 0)
        stats_layout.addWidget(self.max_label, 0, 1)
        stats_layout.addWidget(self.min_label, 1, 0)
        stats_layout.addWidget(self.updated_label, 1, 1)
        
        current_layout.addWidget(stats_frame)
        self.tabs.addTab(current_tab, "Current Prices")
        
        # Prediction tab
        prediction_tab = QWidget()
        prediction_layout = QVBoxLayout(prediction_tab)
        
        self.prediction_chart = StockChart(self, width=10, height=6)
        prediction_layout.addWidget(self.prediction_chart)
        
        # Prediction results frame
        results_frame = QFrame()
        results_frame.setStyleSheet("background-color: #F8F9FA; padding: 10px;")
        results_layout = QVBoxLayout(results_frame)
        
        self.prediction_label = QLabel("Select a stock and run prediction to see results")
        self.prediction_label.setAlignment(Qt.AlignCenter)
        self.mae_label = QLabel("")
        self.rmse_label = QLabel("")
        
        results_layout.addWidget(self.prediction_label)
        results_layout.addWidget(self.mae_label)
        results_layout.addWidget(self.rmse_label)
        
        prediction_layout.addWidget(results_frame)
        self.tabs.addTab(prediction_tab, "Predictions")
        
        # Log tab
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text)
        
        self.tabs.addTab(log_tab, "Log")
        
        self.log_message("Application started successfully.")
        self.log_message("Current prices loaded.")
    
    def log_message(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
    
    def fetch_current_prices(self):
        self.log_message("Fetching current stock prices...")
        prices = []
        valid_stocks = []
        
        for symbol in self.stocks:
            try:
                ticker = yf.Ticker(symbol)
                price = float(ticker.history(period="1d")["Close"].iloc[-1])
                prices.append(price)
                valid_stocks.append(symbol)
                self.log_message(f"Successfully fetched {symbol}: ${price:.2f}")
            except Exception as e:
                self.log_message(f"Error fetching {symbol}: {str(e)}")
                prices.append(np.nan)
        
        self.current_df = pd.DataFrame({"Stock": valid_stocks, "Price": prices}).dropna()
        self.current_df["Time"] = self.timestamp
        
        # Update UI
        self.update_current_prices_ui()
    
    def update_current_prices_ui(self):
        if not self.current_df.empty:
            # Update chart
            self.current_chart.plot_current_prices(self.current_df, self.timestamp)
            
            # Update stats
            mean_price = np.mean(self.current_df["Price"])
            max_price = np.max(self.current_df["Price"])
            min_price = np.min(self.current_df["Price"])
            
            self.mean_label.setText(f"Mean Price: ${mean_price:.2f}")
            self.max_label.setText(f"Max Price: ${max_price:.2f}")
            self.min_label.setText(f"Min Price: ${min_price:.2f}")
            self.updated_label.setText(f"Last Updated: {self.timestamp}")
    
    def refresh_data(self):
        self.log_message("Refreshing data...")
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.fetch_current_prices()
    
    def run_prediction(self):
        symbol = self.stock_combo.currentText()
        self.log_message(f"Running prediction for {symbol}...")
        
        try:
            # Fetch historical data
            data = yf.download(symbol, period="3y", auto_adjust=True, progress=False).reset_index()
            
            # Feature engineering
            data['MA_20'] = data['Close'].rolling(window=20).mean()
            data['MA_50'] = data['Close'].rolling(window=50).mean()

            delta = data['Close'].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)
            avg_gain = gain.ewm(com=13, adjust=False).mean()
            avg_loss = loss.ewm(com=13, adjust=False).mean()
            rs = avg_gain / avg_loss
            data['RSI'] = 100 - (100 / (1 + rs))

            data['Volatility'] = data['Close'].pct_change().rolling(window=20).std()

            exp1 = data['Close'].ewm(span=12, adjust=False).mean()
            exp2 = data['Close'].ewm(span=26, adjust=False).mean()
            data['MACD'] = exp1 - exp2

            # Create target variable
            data['target'] = data['Close'].shift(-1)
            data = data.dropna()

            # Prepare features
            features = ['MA_20', 'MA_50', 'RSI', 'Volatility', 'MACD', 'Close', 'Volume']
            X = data[features]
            y = data['target']

            # Split data
            train_size = int(len(data) * 0.85)
            X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
            y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
            dates_test = data['Date'].iloc[train_size:]

            # Train model
            model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1, max_depth=10)
            model.fit(X_train, y_train)

            # Evaluate model
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            # Final prediction
            last_features = X.iloc[[-1]]
            pred_price = model.predict(last_features)[0]
            last_close = data['Close'].iloc[-1]
            last_date = data['Date'].iloc[-1]

            # Update UI
            self.prediction_chart.plot_prediction_results(symbol, dates_test, y_test, y_pred, pred_price, last_date)
            
            self.prediction_label.setText(
                f"{symbol}: Last Close = ${last_close:.2f}, "
                f"Predicted Next Close = ${pred_price:.2f}"
            )
            self.mae_label.setText(f"Mean Absolute Error (MAE): ${mae:.2f}")
            self.rmse_label.setText(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
            
            self.log_message(f"Prediction completed for {symbol}. MAE: ${mae:.2f}, RMSE: ${rmse:.2f}")
            self.log_message(f"Predicted next close for {symbol}: ${pred_price:.2f}")
            
        except Exception as e:
            self.log_message(f"Error during prediction: {str(e)}")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(240, 240, 240))
    app.setPalette(palette)
    
    window = StockAnalysisApp()
    window.show()
    sys.exit(app.exec_())
    
    