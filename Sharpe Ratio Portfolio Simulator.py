import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

data = yf.download(['AAPL', 'GOOGL', 'MSFT'], period='1y', auto_adjust=True)
returns = data['Close'].pct_change().dropna()

num_assets = len(returns.columns)
weights = np.random.dirichlet(np.ones(num_assets), 1000)

mean_returns = returns.mean()
cov_matrix = returns.cov()

sharpe_ratios = []

for w in weights:
    portfolio_return = np.dot(w, mean_returns)
    portfolio_volatility = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
    sharpe_ratio = portfolio_return / portfolio_volatility
    sharpe_ratios.append(sharpe_ratio)

max_idx = np.argmax(sharpe_ratios)
max_sharpe_ratio = sharpe_ratios[max_idx]
max_sharpe_weights = weights[max_idx]

print("Max Sharpe Ratio:", max_sharpe_ratio)
print("Portfolio Weights:", max_sharpe_weights)

plt.figure(figsize=(10, 6))
plt.hist(sharpe_ratios, bins=50, color='skyblue', edgecolor='black')
plt.title("Distribution of Sharpe Ratios for Random Portfolios")
plt.xlabel("Sharpe Ratio")
plt.ylabel("Frequency")
plt.axvline(max_sharpe_ratio, color='red', linestyle='dashed', linewidth=2, label=f'Max Sharpe Ratio: {max_sharpe_ratio:.2f}')
plt.legend()

plt.show()
