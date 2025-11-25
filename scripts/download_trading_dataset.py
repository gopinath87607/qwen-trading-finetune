"""
Download and explore the trading-candles dataset
"""
from datasets import load_dataset
import pandas as pd

print("="*70)
print("DOWNLOADING TRADING DATASET")
print("="*70)

print("\n📥 Downloading dataset from Hugging Face...")
print("This may take 5-15 minutes depending on your internet speed...")

# Download the dataset
dataset = load_dataset("mrzlab630/trading-candles", split="train")

print(f"\n✅ Downloaded {len(dataset)} examples!")

# Show sample
print("\n📊 Sample data:")
print("-"*70)
for i in range(3):
    print(f"\nExample {i+1}:")
    for key, value in dataset[i].items():
        if isinstance(value, str) and len(value) > 100:
            print(f"  {key}: {value[:100]}...")
        else:
            print(f"  {key}: {value}")
    print("-"*70)

# Show dataset structure
print("\n📋 Dataset Info:")
print(f"  Total examples: {len(dataset):,}")
print(f"  Features: {list(dataset.features.keys())}")
print(f"  Dataset size: ~{len(dataset) * 0.001:.1f}K examples")

# Save a smaller subset for testing
print("\n💾 Creating subsets for testing...")

# Small subset (1000 examples) for quick testing
small_subset = dataset.select(range(1000))
small_subset.save_to_disk("../data/trading_small_1k")
print(f"  ✅ Small subset (1K): data/trading_small_1k/")

# Medium subset (10000 examples) for validation
medium_subset = dataset.select(range(10000))
medium_subset.save_to_disk("../data/trading_medium_10k")
print(f"  ✅ Medium subset (10K): data/trading_medium_10k/")

# Full dataset
dataset.save_to_disk("../data/trading_full_800k")
print(f"  ✅ Full dataset (800K): data/trading_full_800k/")

print("\n" + "="*70)
print("🎉 Dataset ready for training!")
print("="*70)
print("\n💡 Recommendation:")
print("  1. Start with 1K subset to test (~5 min)")
print("  2. Then 10K subset to validate (~30 min)")
print("  3. Finally full 800K for production (~6-8 hours)")
