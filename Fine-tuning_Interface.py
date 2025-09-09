import os
import json
import torch
import gradio as gr
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple
import logging
from scipy.stats import norm
# Core ML libraries
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    pipeline
)
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from huggingface_hub import login, logout, whoami
import accelerate
from bitsandbytes.optim import AdamW8bit

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import wandb
wandb.login(key="a7b9cc486aa0efcf6115c10192589cfa0f7c9d49")
class LoRAFineTuner:
    """Main class for LoRA fine-tuning operations"""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        self.trainer = None
        self.is_logged_in = False
        self.current_user = None

    def authenticate_huggingface(self, token: str) -> Tuple[bool, str]:
        """Authenticate with HuggingFace using token"""
        try:
            login(token=token, add_to_git_credential=True)
            user_info = whoami()
            self.is_logged_in = True
            self.current_user = user_info['name']
            return True, f"✅ Successfully logged in as: {self.current_user}"
        except Exception as e:
            self.is_logged_in = False
            self.current_user = None
            return False, f"❌ Authentication failed: {str(e)}"

    def logout_huggingface(self) -> str:
        """Logout from HuggingFace"""
        try:
            logout()
            self.is_logged_in = False
            self.current_user = None
            return "✅ Successfully logged out from HuggingFace"
        except Exception as e:
            return f"❌ Logout failed: {str(e)}"

    def load_model(self, model_name: str, use_4bit: bool = True) -> Tuple[bool, str]:
        """Load base model and tokenizer"""
        try:
            logger.info(f"Loading model: {model_name}")

            # Configure quantization for memory efficiency
            if use_4bit and torch.cuda.is_available():
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16
                )
            else:
                bnb_config = None

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
                padding_side="left"
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config if use_4bit else None,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32
            )

            return True, f"✅ Successfully loaded model: {model_name}"

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False, f"❌ Failed to load model: {str(e)}"

    def prepare_lora_config(self,
                            r: int = 8,
                            alpha: int = 32,
                            dropout: float = 0.1,
                            target_modules: Optional[List[str]] = None) -> LoraConfig:
        """Prepare LoRA configuration"""

        if target_modules is None:
            # Common target modules for different architectures
            # target_modules = [
            #     "q_proj", "v_proj", "k_proj", "o_proj",
            #     "gate_proj", "up_proj", "down_proj"
            # ]
            target_modules = ["c_attn","c_proj"]

        lora_config = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )

        return lora_config

    def prepare_dataset(self,
                        dataset_text: str,
                        dataset_type: str = "text",
                        max_length: int = 512) -> Dataset:
        """Prepare dataset for training"""

        if dataset_type == "text":
            # Simple text input
            data = [{"text": line.strip()} for line in dataset_text.split('\n') if line.strip()]
        elif dataset_type == "jsonl":
            # JSONL format
            data = []
            for line in dataset_text.split('\n'):
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")

        dataset = Dataset.from_list(data)

        def tokenize_function(examples):
            if "text" in examples:
                texts = examples["text"]
            elif "prompt" in examples and "completion" in examples:
                texts = [f"{p}\n{c}" for p, c in zip(examples["prompt"], examples["completion"])]
            else:
                texts = [str(ex) for ex in examples]

            tokenized = self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors=None
            )

            # Add labels for language modeling
            tokenized["labels"] = tokenized["input_ids"].copy()

            return tokenized

        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )

        return tokenized_dataset

    def start_training(self,
                       dataset_text: str,
                       output_dir: str = "./lora-output",
                       num_epochs: int = 3,
                       batch_size: int = 4,
                       learning_rate: float = 2e-4,
                       r: int = 16,
                       alpha: int = 32,
                       dropout: float = 0.1,
                       max_length: int = 512) -> Tuple[bool, str]:
        """Start LoRA fine-tuning process"""

        if self.model is None or self.tokenizer is None:
            return False, "❌ Please load a model first"

        if not dataset_text.strip():
            return False, "❌ Please provide training data"

        try:
            logger.info("Starting LoRA fine-tuning...")

            # Prepare LoRA configuration
            lora_config = self.prepare_lora_config(r=r, alpha=alpha, dropout=dropout)

            # Apply LoRA to model
            self.peft_model = get_peft_model(self.model, lora_config)
            self.peft_model.print_trainable_parameters()

            # Prepare dataset
            train_dataset = self.prepare_dataset(dataset_text, max_length=max_length)

            # Training arguments
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=1,
                # optim="paged_adamw_32bit",
                save_steps=500,
                logging_steps=50,
                learning_rate=learning_rate,
                weight_decay=0.001,
                # fp16=torch.cuda.is_available(),
                bf16=False,
                max_grad_norm=0.3,
                max_steps=-1,
                warmup_ratio=0.03,
                group_by_length=True,
                lr_scheduler_type="constant",
                report_to=None,
                save_strategy="steps",
                # evaluation_strategy="no",
                dataloader_pin_memory=False,
            )

            # Data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False,
            )

            # Initialize trainer
            self.trainer = Trainer(
                model=self.peft_model,
                train_dataset=train_dataset,
                args=training_args,
                data_collator=data_collator,
            )

            # Start training
            logger.info("Training started...")
            self.trainer.train()

            # Save the model
            self.trainer.save_model()
            self.tokenizer.save_pretrained(output_dir)

            return True, f"✅ Training completed! Model saved to: {output_dir}"

        except Exception as e:
            logger.error(f"Training failed: {e}")
            return False, f"❌ Training failed: {str(e)}"

    def test_model(self, prompt: str, max_new_tokens: int = 100) -> str:
        """Test the fine-tuned model with a prompt"""

        if self.peft_model is None:
            return "❌ No fine-tuned model available. Please complete training first."

        try:
            inputs = self.tokenizer(prompt, return_tensors="pt")

            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.peft_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.1,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            # Remove the input prompt from the generated text
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()

            return generated_text

        except Exception as e:
            return f"❌ Generation failed: {str(e)}"


# Initialize the fine-tuner
fine_tuner = LoRAFineTuner()


def create_gradio_interface():
    """Create the Gradio interface"""

    with gr.Blocks(title="LoRA Fine-tuning Interface", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🚀 LoRA Fine-tuning Interface")
        gr.Markdown("Fine-tune Large Language Models using LoRA technique with HuggingFace integration")

        # Authentication Section
        with gr.Tab("🔐 Authentication"):
            gr.Markdown("### HuggingFace Authentication")
            gr.Markdown("Enter your HuggingFace token to access private models and upload fine-tuned models.")

            with gr.Row():
                token_input = gr.Textbox(
                    label="HuggingFace Token",
                    type="password",
                    placeholder="hf_...",
                    scale=3
                )
                login_btn = gr.Button("Login", variant="primary")
                logout_btn = gr.Button("Logout", variant="secondary")

            auth_status = gr.Textbox(label="Status", interactive=False)

            login_btn.click(
                fn=fine_tuner.authenticate_huggingface,
                inputs=[token_input],
                outputs=[gr.State(), auth_status]
            )

            logout_btn.click(
                fn=fine_tuner.logout_huggingface,
                outputs=[auth_status]
            )

        # Model Loading Section
        with gr.Tab("📦 Model Loading"):
            gr.Markdown("### Load Base Model")

            with gr.Row():
                model_name = gr.Textbox(
                    label="Model Name",
                    value="microsoft/DialoGPT-medium",
                    placeholder="e.g., microsoft/DialoGPT-medium, meta-llama/Llama-2-7b-chat-hf",
                    scale=3
                )
                use_4bit = gr.Checkbox(label="Use 4-bit Quantization", value=True)
                load_model_btn = gr.Button("Load Model", variant="primary")

            model_status = gr.Textbox(label="Status", interactive=False)

            load_model_btn.click(
                fn=fine_tuner.load_model,
                inputs=[model_name, use_4bit],
                outputs=[gr.State(), model_status]
            )

        # Fine-tuning Section
        with gr.Tab("🎯 Fine-tuning"):
            gr.Markdown("### LoRA Fine-tuning Configuration")

            with gr.Row():
                with gr.Column(scale=2):
                    dataset_input = gr.Textbox(
                        label="Training Data",
                        lines=10,
                        placeholder="Enter your training data here...\nEach line should be a training example.",
                        value="Hello, how are you today?\nI'm doing great, thank you!\nWhat's your favorite color?\nI like blue and green."
                    )

                with gr.Column(scale=1):
                    gr.Markdown("#### Training Parameters")
                    num_epochs = gr.Slider(1, 10, value=3, step=1, label="Number of Epochs")
                    batch_size = gr.Slider(1, 16, value=4, step=1, label="Batch Size")
                    learning_rate = gr.Number(value=2e-4, label="Learning Rate")
                    max_length = gr.Slider(128, 2048, value=512, step=64, label="Max Sequence Length")

                    gr.Markdown("#### LoRA Parameters")
                    r = gr.Slider(1, 64, value=16, step=1, label="LoRA Rank (r)")
                    alpha = gr.Slider(1, 128, value=32, step=1, label="LoRA Alpha")
                    dropout = gr.Slider(0.0, 0.5, value=0.1, step=0.05, label="LoRA Dropout")

                    output_dir = gr.Textbox(
                        value="./lora-output",
                        label="Output Directory"
                    )

            train_btn = gr.Button("🚀 Start Training", variant="primary", size="lg")
            training_status = gr.Textbox(label="Training Status", interactive=False)

            train_btn.click(
                fn=fine_tuner.start_training,
                inputs=[
                    dataset_input, output_dir, num_epochs, batch_size,
                    learning_rate, r, alpha, dropout, max_length
                ],
                outputs=[gr.State(), training_status]
            )

        # Testing Section
        with gr.Tab("🧪 Testing"):
            gr.Markdown("### Test Fine-tuned Model")

            with gr.Row():
                test_prompt = gr.Textbox(
                    label="Test Prompt",
                    lines=3,
                    placeholder="Enter a prompt to test your fine-tuned model..."
                )
                max_tokens = gr.Slider(10, 500, value=100, step=10, label="Max New Tokens")

            test_btn = gr.Button("Generate", variant="primary")
            test_output = gr.Textbox(label="Generated Output", lines=5, interactive=False)

            test_btn.click(
                fn=fine_tuner.test_model,
                inputs=[test_prompt, max_tokens],
                outputs=[test_output]
            )



    return demo


if __name__ == "__main__":
    # Create and launch the Gradio interface
    demo = create_gradio_interface()
    demo.launch(
        share=False,
        inbrowser=True,
        show_error=True,
        server_name="0.0.0.0",
        server_port=7860
    )