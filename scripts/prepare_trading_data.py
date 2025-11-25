"""
Prepare training data for trading fine-tuning
This creates a sample dataset - replace with your real data later!
"""
import json
import os

# Sample trading scenarios for fine-tuning
training_data = [
    {
        "instruction": "Analyze this trading signal",
        "input": "BTC/USD: Price $45,000, RSI 32, MACD bullish crossover, Volume increasing 40%",
        "output": "Strong buy signal detected. RSI at 32 indicates oversold conditions with room for upward movement. MACD bullish crossover confirms momentum shift. 40% volume increase validates the signal strength. Recommended entry: $45,000-$45,500, Stop loss: $43,800 (2.7% risk), Take profit: $48,000 (6.7% gain). Risk-reward ratio: 1:2.5"
    },
    {
        "instruction": "Evaluate market conditions",
        "input": "ETH/USD: Price $2,850, RSI 68, 50-day MA above 200-day MA, Volume decreasing",
        "output": "Bullish structure remains intact with golden cross (50-day > 200-day MA). However, RSI at 68 approaching overbought territory and declining volume suggest weakening momentum. Strategy: Take partial profits on existing longs. Wait for pullback to $2,650-$2,700 support zone for re-entry. Not ideal for new long positions at current levels."
    },
    {
        "instruction": "Calculate position size",
        "input": "Account: $10,000, Risk per trade: 2%, Entry: $100, Stop loss: $95",
        "output": "Risk per trade: $200 (2% of $10,000). Risk per share: $5 ($100 - $95). Position size: 40 shares ($200 ÷ $5). Total position value: $4,000 (40 × $100). This represents 40% of portfolio - consider reducing to 20-30% maximum for better diversification."
    },
    {
        "instruction": "Interpret technical indicators",
        "input": "SOL/USD: Price $155, Bollinger Bands (Lower: $150, Upper: $165), Price touching lower band, Volume declining",
        "output": "Price at lower Bollinger Band suggests potential oversold bounce. However, declining volume indicates weak buying pressure - not confirming reversal yet. Wait for volume spike above 20-day average before entry. If volume confirms, target middle band at $157.50, then upper band at $165. Conservative approach: wait for break above $157 with volume."
    },
    {
        "instruction": "Risk assessment",
        "input": "Setup: Win rate 55%, Average win $150, Average loss $100, 100 trades planned",
        "output": "Expected value per trade: (0.55 × $150) - (0.45 × $100) = $82.50 - $45 = $37.50 profit. Over 100 trades: $3,750 expected profit. Risk of ruin is low with 1.5:1 reward-risk ratio. Maintain strict position sizing at 1-2% per trade. At 2% risk: Max drawdown could reach 20% during losing streaks. Recommended: Start with 1% risk until consistency proven."
    },
    {
        "instruction": "Market sentiment analysis",
        "input": "Fear & Greed Index: 22 (Extreme Fear), BTC dominance: 54%, Funding rates: Negative, Open interest: Declining",
        "output": "Extreme fear presents contrarian opportunity. High BTC dominance with negative funding rates indicates shorts are overextended - potential short squeeze setup. Declining open interest suggests capitulation phase nearing end. Strategy: DCA into quality assets (BTC, ETH) over 2-4 weeks. Avoid leverage until funding rates normalize. Historical patterns show strong rallies follow extreme fear with negative funding."
    },
    {
        "instruction": "Support and resistance identification",
        "input": "MATIC/USD: Current $0.85, Previous highs: $0.95, $1.10, Previous lows: $0.75, $0.65, Volume profile: High at $0.80",
        "output": "Key support levels: $0.80 (high volume node - strongest), $0.75 (recent low), $0.65 (major support). Resistance levels: $0.95 (immediate), $1.10 (major resistance). Current price at $0.85 is in neutral zone. Strategy: Wait for break above $0.95 with volume for long, or accumulate near $0.80 support with stop at $0.74. Risk-reward favors waiting for breakout confirmation."
    },
    {
        "instruction": "Trend analysis",
        "input": "DOT/USD: 200-day MA trending down, Lower highs: $8.5, $7.8, $7.2, Lower lows: $6.5, $6.0, Current: $6.8",
        "output": "Clear downtrend confirmed by descending 200-day MA and series of lower highs/lows. Current price $6.8 is below all major moving averages. Recommendation: Avoid long positions until trend reversal confirmed. Reversal signals needed: Break above $7.2 resistance, 50-day MA crossing above 200-day MA, volume increase. Conservative traders: Wait for higher low formation above $6.5."
    },
    {
        "instruction": "Breakout confirmation",
        "input": "AVAX/USD: Breaking $42 resistance, Volume 300% above average, RSI 58, Previous attempts failed at $42",
        "output": "Strong breakout confirmation with exceptional volume (300% above average). RSI at 58 shows momentum without being overextended. Multiple failed attempts at $42 make this breakout significant - likely to trigger stop losses and momentum buying. Entry: $42-$43, Stop loss: $40.50 (below breakout level), Targets: $46 (first), $50 (extended). Trail stop loss to $42 once $46 reached."
    },
    {
        "instruction": "Divergence analysis",
        "input": "ADA/USD: Price making lower lows, RSI making higher lows, MACD showing positive divergence, Volume stable",
        "output": "Bullish divergence detected - strong reversal signal. Price declining while momentum indicators improve indicates selling exhaustion. MACD positive divergence confirms. Strategy: Wait for price confirmation (higher high on smaller timeframe or break above resistance). Conservative entry: Wait for daily candle close above $0.35. Aggressive: Enter at current level with tight stop below recent low. Target: Previous resistance at $0.42."
    }
]

# Create data directory if needed
os.makedirs('../data', exist_ok=True)

# Save as JSONL format (one JSON object per line)
output_file = '../data/trading_data.jsonl'
with open(output_file, 'w') as f:
    for item in training_data:
        f.write(json.dumps(item) + '\n')

print("="*60)
print("📊 Training Dataset Created")
print("="*60)
print(f"✅ Created {len(training_data)} training examples")
print(f"✅ Saved to: {output_file}")
print(f"\n📝 Dataset covers:")
print("  - Technical analysis")
print("  - Risk management")
print("  - Position sizing")
print("  - Market sentiment")
print("  - Pattern recognition")
print("\n💡 For real trading model, gather 100-1000+ examples!")
print("="*60)
