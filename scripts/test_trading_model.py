"""
Test your trading-candles fine-tuned model
"""
import torch
from unsloth import FastLanguageModel
import os

print("="*70)
print("TESTING TRADING-CANDLES FINE-TUNED MODEL")
print("="*70)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Load your fine-tuned model
MODEL_NAME = "qwen3-4b-trading-candles-1k-lora"  # Adjust based on what you trained

print(f"\n📦 Loading model: {MODEL_NAME}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=f"../models/{MODEL_NAME}",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
print("✅ Model loaded!\n")

# Test cases based on the dataset
test_cases = [
    {
        "question": "What are Japanese candlesticks?"
    },
    {
        "question": "identify candle: open: 38318.54, close: 38448.64, high: 38451.8, low: 38318.54"
    },
    {
        "question": "What is a bullish engulfing pattern?"
    },
    {
        "question": "identify candle: open: 50000.00, close: 49500.00, high: 50200.00, low: 49400.00"
    },
    {
        "question": "Explain the difference between a doji and a hammer candlestick"
    }
]

print("🧪 Running test cases...\n")
print("="*70)

for i, test in enumerate(test_cases, 1):
    print(f"\n📊 Test Case {i}")
    print("-"*70)
    print(f"Question: {test['question']}")
    print("-"*70)
    
    # Format prompt
    prompt = f"""<|im_start|>system
You are an expert trading analyst with deep knowledge of technical analysis, candlestick patterns, market indicators, and trading strategies. Provide clear, accurate, and actionable trading insights.<|im_end|>
<|im_start|>user
{test['question']}<|im_end|>
<|im_start|>assistant
"""
    
    # Generate response
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.3,  # Lower for more factual answers
        top_p=0.9,
        do_sample=True,
        use_cache=True,
    )
    
    # Extract response
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    if "<|im_start|>assistant" in full_response:
        response = full_response.split("<|im_start|>assistant")[-1]
        response = response.split("<|im_end|>")[0].strip()
        
        # Handle thinking mode
        if "<think>" in response and "</think>" in response:
            parts = response.split("</think>")
            answer = parts[1].strip() if len(parts) > 1 else parts[0]
            print(f"🤖 Answer:\n{answer}")
        else:
            print(f"🤖 Answer:\n{response}")
    else:
        print(f"🤖 Answer:\n{tokenizer.decode(outputs[0], skip_special_tokens=True)}")
    
    print("="*70)

print("\n✅ Testing complete!")
print("\n💡 Compare these answers with the base model to see improvement")
