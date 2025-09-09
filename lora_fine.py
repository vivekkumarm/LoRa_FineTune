import os
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
import json

import wandb
wandb.login(key="a7b9cc486aa0efcf6115c10192589cfa0f7c9d49")


class Config:
    # Model settings
    MODEL_NAME = "microsoft/DialoGPT-small"
    MAX_LENGTH = 256

    # LoRA settings
    LORA_R = 8
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.1
    TARGET_MODULES = ["c_attn", "c_proj"]

    # Training settings
    OUTPUT_DIR = "./lora-finetuned-model"
    EPOCHS = 3
    BATCH_SIZE = 4
    LEARNING_RATE = 5e-4
    GRADIENT_ACCUMULATION_STEPS = 4

    # Data settings
    TRAIN_SIZE = 1000


def create_sample_dataset():
    """Create a sample conversational dataset"""
    conversations = [
        {"input": "How do I learn programming?",
         "output": "Start with Python basics, practice coding daily, build small projects, and join coding communities."},
        {"input": "What's the best way to stay motivated?",
         "output": "Set small achievable goals, celebrate progress, find accountability partners, and remember your why."},
        {"input": "How can I improve my communication skills?",
         "output": "Practice active listening, read more books, engage in conversations, and seek feedback regularly."},
        {"input": "What are some good study habits?",
         "output": "Create a schedule, eliminate distractions, take regular breaks, and review material consistently."},
        {"input": "How do I build confidence?",
         "output": "Practice self-compassion, challenge negative thoughts, step out of comfort zone, and acknowledge achievements."}
    ]


    expanded_data = []
    for conv in conversations * 200:
        formatted_text = f"Human: {conv['input']}\nAssistant: {conv['output']}<|endoftext|>"
        expanded_data.append({"text": formatted_text})

    return Dataset.from_list(expanded_data[:Config.TRAIN_SIZE])


def setup_model_and_tokenizer():
    """Initialize the model and tokenizer"""
    print("Loading model and tokenizer...")


    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)


    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    model = AutoModelForCausalLM.from_pretrained(
        Config.MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None
    )

    return model, tokenizer


def setup_lora_config():
    """Configure LoRA parameters"""
    lora_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        target_modules=Config.TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    return lora_config


def preprocess_dataset(dataset, tokenizer):
    """Tokenize the dataset"""

    def tokenize_function(examples):

        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=Config.MAX_LENGTH,
            return_tensors=None
        )
        # For language modeling, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        tokenized["attention_mask"] = tokenized["attention_mask"]
        return tokenized


    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    return tokenized_dataset


def train_model():
    """Main training function"""
    print("🚀 Starting LoRA Fine-tuning Project")
    print("=" * 50)


    model, tokenizer = setup_model_and_tokenizer()


    print("Creating sample dataset...")
    dataset = create_sample_dataset()
    tokenized_dataset = preprocess_dataset(dataset, tokenizer)


    train_dataset = tokenized_dataset.select(range(int(len(tokenized_dataset) * 0.9)))
    eval_dataset = tokenized_dataset.select(range(int(len(tokenized_dataset) * 0.9), len(tokenized_dataset)))

    print(f"Training samples: {len(train_dataset)}")
    print(f"Evaluation samples: {len(eval_dataset)}")


    print("Configuring LoRA...")
    lora_config = setup_lora_config()
    model = get_peft_model(model, lora_config)


    model.print_trainable_parameters()


    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=Config.EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=Config.LEARNING_RATE,
        logging_steps=10,
        eval_steps=50,
        save_steps=50,
        # evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=False,
        push_to_hub=False,
        report_to=None,  # Disable wandb/tensorboard
        dataloader_pin_memory=False,
        remove_unused_columns=False,
    )


    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )


    print("Starting training...")
    trainer.train()


    print("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained(Config.OUTPUT_DIR)

    print(f"Model saved to {Config.OUTPUT_DIR}")

    return model, tokenizer


def test_model(model, tokenizer):
    """Test the fine-tuned model"""
    print("\nTesting the fine-tuned model")
    print("=" * 30)


    model.eval()


    test_prompts = [
        "Human: How do I start learning machine learning?",
        "Human: What's the secret to success?",
        "Human: How can I be more productive?",
        "Human: How to Analysis the data?"
    ]

    for prompt in test_prompts:
        print(f"\nPrompt: {prompt}")


        inputs = tokenizer.encode(prompt, return_tensors="pt")


        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=100,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )


        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"Response: {response[len(prompt):]}")


def main():
    """Main execution function"""
    try:

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")

        # Train the model
        model, tokenizer = train_model()

        # Test the model
        test_model(model, tokenizer)

        print("\n Fine-tuning completed successfully!")

        # Save configuration
        config_dict = {
            "model_name": Config.MODEL_NAME,
            "lora_r": Config.LORA_R,
            "lora_alpha": Config.LORA_ALPHA,
            "learning_rate": Config.LEARNING_RATE,
            "epochs": Config.EPOCHS,
            "batch_size": Config.BATCH_SIZE
        }

        with open(os.path.join(Config.OUTPUT_DIR, "training_config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    except Exception as e:
        print(f"Error during training: {str(e)}")
        raise


if __name__ == "__main__":
    main()


# Additional utility functions for advanced usage

def load_finetuned_model(model_path):
    """Load a previously fine-tuned model"""
    from peft import PeftModel

    # Load base model and tokenizer
    base_model = AutoModelForCausalLM.from_pretrained(Config.MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load LoRA weights
    model = PeftModel.from_pretrained(base_model, model_path)

    return model, tokenizer


def merge_and_save_full_model(lora_model_path, output_path):
    """Merge LoRA weights with base model and save full model"""
    from peft import PeftModel

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(Config.MODEL_NAME)

    # Load LoRA model
    model = PeftModel.from_pretrained(base_model, lora_model_path)

    # Merge weights
    merged_model = model.merge_and_unload()

    # Save merged model
    merged_model.save_pretrained(output_path)

    # Load and save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(lora_model_path)
    tokenizer.save_pretrained(output_path)

    print(f"Merged model saved to {output_path}")