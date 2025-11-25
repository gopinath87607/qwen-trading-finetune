"""
Fine-tune Qwen 3-4B on trading-candles dataset
FIXED: Correct paths regardless of where you run it from
"""
import torch
from unsloth import FastLanguageModel
from datasets import load_from_disk
from trl import SFTTrainer
from transformers import TrainingArguments
import os
from pathlib import Path

print("="*70)
print("QWEN 3-4B TRADING-CANDLES FINE-TUNING")
print("="*70)

# Force GPU 0 (RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.cuda.set_device(0)

# ========================================
# CONFIGURATION - ADJUST THESE
# ========================================
DATASET_SIZE = "10k"  # Options: "1k", "10k", "800k"
NUM_EPOCHS = 3
MAX_SEQ_LENGTH = 2048
BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4

print(f"\n⚙️  Configuration:")
print(f"   Dataset: {DATASET_SIZE}")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Batch size: {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")

# ========================================
# FIX: Use absolute paths
# ========================================
PROJECT_ROOT = Path.home() / "qwen-trading-finetune"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / f"outputs_trading_{DATASET_SIZE}"

print(f"\n📁 Paths:")
print(f"   Data: {DATA_DIR}")
print(f"   Models: {MODELS_DIR}")
print(f"   Outputs: {OUTPUTS_DIR}")

# ========================================
# 1. LOAD MODEL
# ========================================
print("\n📦 Loading Qwen 3-4B model...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(MODELS_DIR / "qwen3-4b-trading-candles-1k-lora"),  # Your 1K model!
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

print(f"✅ Model loaded on {torch.cuda.get_device_name(0)}")
print(f"   VRAM used: {torch.cuda.memory_allocated(0)/1024**3:.2f} GB")

# ========================================
# 2. ADD LORA ADAPTERS
# ========================================
print("\n🔧 Adding LoRA adapters...")

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

print("✅ LoRA adapters added")

# ========================================
# 3. LOAD DATASET
# ========================================
print(f"\n📊 Loading {DATASET_SIZE} trading dataset...")

dataset_paths = {
    "1k": str(DATA_DIR / "trading_small_1k"),
    "10k": str(DATA_DIR / "trading_medium_10k"),
    "800k": str(DATA_DIR / "trading_full_800k")
}

dataset = load_from_disk(dataset_paths[DATASET_SIZE])
print(f"✅ Loaded {len(dataset):,} examples")
print(f"   Features: {list(dataset.features.keys())}")

# ========================================
# 4. FORMAT DATA FOR QWEN CHAT TEMPLATE
# ========================================
print("\n🔄 Formatting dataset for Qwen chat template...")

def format_trading_prompts(examples):
    texts = []
    
    for instruction, input_text, output in zip(
        examples["instruction"],
        examples["input"],
        examples["output"]
    ):
        if input_text and input_text.strip():
            user_message = f"{instruction}\n\n{input_text}"
        else:
            user_message = instruction
        
        text = f"""<|im_start|>system
You are an expert trading analyst with deep knowledge of technical analysis, candlestick patterns, market indicators, and trading strategies. Provide clear, accurate, and actionable trading insights.<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""
        
        texts.append(text)
    
    return {"text": texts}

dataset = dataset.map(
    format_trading_prompts,
    batched=True,
    batch_size=100,
    remove_columns=dataset.column_names
)

print(f"✅ Dataset formatted")
print(f"\n📋 Sample formatted prompt (first 400 chars):")
print(dataset[0]["text"][:400] + "...\n")

# ========================================
# 5. CALCULATE TRAINING METRICS
# ========================================
total_steps = (len(dataset) * NUM_EPOCHS) // (BATCH_SIZE * GRADIENT_ACCUMULATION)
estimated_time_sec = total_steps * 7
estimated_time_min = estimated_time_sec / 60
estimated_time_hours = estimated_time_min / 60

print("="*70)
print("📊 TRAINING PLAN")
print("="*70)
print(f"   Dataset size: {len(dataset):,} examples")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Batch size per device: {BATCH_SIZE}")
print(f"   Gradient accumulation: {GRADIENT_ACCUMULATION}")
print(f"   Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")
print(f"   Total training steps: ~{total_steps:,}")
print(f"   Estimated time: ", end="")
if estimated_time_hours >= 1:
    print(f"~{estimated_time_hours:.1f} hours")
else:
    print(f"~{estimated_time_min:.0f} minutes")
print(f"   Learning rate: {LEARNING_RATE}")
print("="*70)

if DATASET_SIZE in ["10k", "800k"]:
    response = input("\n⚠️  This will take significant time. Continue? (yes/no): ")
    if response.lower() != "yes":
        print("❌ Training cancelled.")
        exit()

# ========================================
# 6. SETUP TRAINER
# ========================================
print("\n⚙️  Setting up trainer...")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    dataset_num_proc=2,
    packing=False,
    
    args=TrainingArguments(
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        warmup_steps=min(100, total_steps // 10),
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        output_dir=str(OUTPUTS_DIR),  # FIXED PATH
        save_strategy="steps",
        save_steps=max(100, total_steps // 5),
        save_total_limit=2,
    ),
)

# ========================================
# 7. TRAIN THE MODEL
# ========================================
print("\n" + "="*70)
print("🚀 STARTING TRAINING")
print("="*70)

gpu_stats = torch.cuda.get_device_properties(0)
start_gpu_memory = torch.cuda.memory_reserved(0) / 1024**3
max_memory = gpu_stats.total_memory / 1024**3

print(f"\n📊 GPU Status:")
print(f"   Device: {gpu_stats.name}")
print(f"   Total VRAM: {max_memory:.2f} GB")
print(f"   Used VRAM: {start_gpu_memory:.2f} GB")
print(f"   Available: {max_memory - start_gpu_memory:.2f} GB")
print("\n⏱️  Training starting now...\n")
print("-"*70)

trainer_stats = trainer.train()

# ========================================
# 8. TRAINING COMPLETE
# ========================================
print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print("="*70)

print(f"\n📊 Final Statistics:")
print(f"   Total time: {trainer_stats.metrics['train_runtime']:.2f} seconds ({trainer_stats.metrics['train_runtime']/60:.1f} minutes)")
print(f"   Samples/second: {trainer_stats.metrics['train_samples_per_second']:.2f}")
print(f"   Steps/second: {trainer_stats.metrics['train_steps_per_second']:.3f}")
print(f"   Final loss: {trainer_stats.metrics['train_loss']:.4f}")

# ========================================
# 9. SAVE MODEL - FIXED PATHS
# ========================================
print("\n💾 Saving fine-tuned model...")

output_name = f"qwen3-4b-trading-candles-{DATASET_SIZE}"

# Save LoRA adapters
lora_path = MODELS_DIR / f"{output_name}-lora"
model.save_pretrained(str(lora_path))
tokenizer.save_pretrained(str(lora_path))
print(f"✅ LoRA adapters saved to: {lora_path}")

# Save merged model (skip for large datasets)
if DATASET_SIZE in ["1k"]:  # Only 1k for now
    print("\n💾 Saving merged model...")
    merged_path = MODELS_DIR / f"{output_name}-merged"
    model.save_pretrained_merged(
        str(merged_path),
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"✅ Merged model saved to: {merged_path}")
else:
    print("\n💡 Skipping merged model save (saves disk space & time)")
    print("   Use LoRA adapters for inference")

# ========================================
# 10. SUMMARY
# ========================================
print("\n" + "="*70)
print("🎉 ALL DONE!")
print("="*70)
print(f"\n📝 Training Summary:")
print(f"   Dataset: {len(dataset):,} examples from trading-candles")
print(f"   Epochs trained: {NUM_EPOCHS}")
print(f"   Time taken: {trainer_stats.metrics['train_runtime']/60:.1f} minutes")
print(f"   Model saved: {output_name}")
print(f"\n🧪 Next Steps:")
print(f"   1. Test model: python3 scripts/test_trading_model.py")
print(f"   2. Compare with base model")
print(f"   3. Train on larger dataset if results are good")
print("="*70)
