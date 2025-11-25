import torch
print("="*60)
print("INSTALLATION VERIFICATION")
print("="*60)

# Check all packages
packages = {
    "Unsloth": "unsloth",
    "Transformers": "transformers", 
    "TRL": "trl",
    "PEFT": "peft",
    "Accelerate": "accelerate",
    "BitsAndBytes": "bitsandbytes",
    "Datasets": "datasets"
}

print("\n📦 Package Check:")
all_good = True
for name, module in packages.items():
    try:
        __import__(module)
        print(f"  ✅ {name}")
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        all_good = False

# Check PyTorch + CUDA
print(f"\n🔥 PyTorch {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  CUDA version: {torch.version.cuda}")
print(f"  GPU 0: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB)")

if all_good and torch.cuda.is_available():
    print("\n" + "="*60)
    print("🚀 ALL SYSTEMS GO! Ready for fine-tuning!")
    print("="*60)
else:
    print("\n⚠️  Some packages missing. Check errors above.")
