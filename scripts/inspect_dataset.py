"""
Inspect the downloaded dataset structure
"""
from datasets import load_from_disk
import json

print("="*70)
print("DATASET INSPECTION")
print("="*70)

# Load small subset
dataset = load_from_disk("../data/trading_small_1k")

print(f"\n📊 Dataset size: {len(dataset)} examples")
print(f"📋 Features: {list(dataset.features.keys())}")

# Show 2 examples in detail
print("\n" + "="*70)
print("SAMPLE EXAMPLES")
print("="*70)

for i in range(2):
    print(f"\n{'='*70}")
    print(f"Example {i+1}:")
    print('='*70)
    example = dataset[i]
    print(json.dumps(example, indent=2, ensure_ascii=False)[:1000])
    print("...")
    print('='*70)

print("\n💡 Next: Adapt training script for this data format")
