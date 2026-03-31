import gc
import re
import os
import math
import json
import pandas as pd
import numpy as np
import torch
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from datasets import Dataset
import sacrebleu
from tqdm import tqdm
import shutil

from transformers import (
    AutoTokenizer, 
    AutoModelForImageTextToText,
    BitsAndBytesConfig,
    TrainingArguments,
    AutoProcessor
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from trl import SFTTrainer, SFTConfig
from huggingface_hub import login

# ==========================================
# Configuration
# ==========================================
class Config:
    MODEL_NAME = "google/translategemma-4b-it"
    
    # Gemma has a 256k context window, but for sentences 512 is plenty.
    MAX_SEQ_LENGTH = 2300
    
    # Training Params
    BATCH_SIZE = 1        # Smaller batch size for 4B model
    GRAD_ACCUMULATION = 4 # Accumulate to simulate larger batch
    EPOCHS = 3            # LLMs converge faster than T5
    LEARNING_RATE = 1e-4
    LR_SCHEDULER = "linear"
    WARM_UP_RATIO = 0.05
    
    # QLoRA Params
    LORA_R = 64
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05

    # full finetune flag
    FULL_FT = False
    
    timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%H-%M-%S")
    OUTPUT_DIR = f"./dpc/{MODEL_NAME.split('/')[-1]}_{timestamp}"
    
    # HF Token (From original notebook)
    HF_TOKEN = ""
    
    # Data Paths
    INPUT_DIR = "./raw_data"

    FULL_TRAIN = False

    

# ==========================================
# Argument Parsing
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma for Translation")

    # Model & Token
    parser.add_argument("--model_name", type=str, default=Config.MODEL_NAME, help="Hugging Face model ID")
    parser.add_argument("--hf_token", type=str, default=Config.HF_TOKEN, help="Hugging Face API Token")

    # Training Hyperparameters
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE, help="Batch size per device")
    parser.add_argument("--grad_accumulation", type=int, default=Config.GRAD_ACCUMULATION, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=Config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=Config.MAX_SEQ_LENGTH, help="Max sequence length")
    parser.add_argument("--warm_up_ratio", type=float, default=Config.WARM_UP_RATIO, help="Warm up ratio")

    # LoRA Hyperparameters
    parser.add_argument("--lora_r", type=int, default=Config.LORA_R, help="LoRA R dimension")
    parser.add_argument("--lora_alpha", type=int, default=Config.LORA_ALPHA, help="LoRA Alpha")
    parser.add_argument("--lora_dropout", type=float, default=Config.LORA_DROPOUT, help="LoRA Dropout")

    # Paths
    parser.add_argument("--input_dir", type=str, default=Config.INPUT_DIR, help="Path to input data folder")
    parser.add_argument("--output_base_dir", type=str, default="./dpc", help="Base directory for outputs")

    parser.add_argument("--full_ft", action='store_true')

    parser.add_argument("--full_train", action='store_true', help="Train on the complete dataset and skip evaluation.")

    return parser.parse_args()

# ==========================================
# Utils & Setup
# ==========================================
def seed_everything(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)

def setup_environment():
    login(token=Config.HF_TOKEN)
    seed_everything()

# ==========================================
# Data Processing
# ==========================================
def create_prompt_completion(sample):
    """
    Formatting Function: Standard prompt-completion.
    Formats the 'prompt' to look like a Gemma instruction so the model recognizes it.
    """
    prompt_text = f"<bos><start_of_turn>user\nDirectly output translation. Translate the following Old Akkadian transliteration text into English:\n{sample['transliteration']}<end_of_turn>\n<start_of_turn>model\n"
    completion_text = f"{sample['translation']}<end_of_turn>"
    
    return {
        "prompt": prompt_text,
        "completion": completion_text
    }

class OptimizedPreprocessor:
    # Initialize precompiled regex patterns
    def __init__(self):
        self.convert_map = {
            r"(\.\s*){3,}": "…",
            r"\{large break\}": "…",
            r"\{(.){,2}broken lines\}": "…",
        }

    # convert input text to only have … or x
    def preprocess_input_text(self, text):
        # making the text only have … or x
        text = text.replace("[", " ")  
        text = text.replace("]", " ")
        text = re.sub(r'\s+', ' ', text).strip()  # Remove extra

        text = text.replace(" n ", " x ")
        if text.startswith("n "):
            text = "x " + text[2:]
        if text.endswith(" n"):
            text = text[:-2] + " x"

        text = text.replace("<gap>", "x")
        text = text.replace("<big_gap>", "…")

        for pattern, replacement in self.convert_map.items():
            text = re.sub(pattern, replacement, text)
        
        # convert subscript numbers to normal numbers (e.g. x₁ to x1)
        SUBSCRIPT_MAP = {
        "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
        "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
        "ₓ": "x", "₁₀": "10"
        }
        for k, v in SUBSCRIPT_MAP.items():
            text = text.replace(k, v)

        # further convert for special syllables 
        syllable_map  = {
            'a2': 'á', 'A2': 'Á',
            'a3': 'à', 'A3': 'À',
            'e2': 'é', 'E2': 'É',
            'e3': 'è', 'E3': 'È',
            'i2': 'í', 'I2': 'Í',
            'i3': 'ì', 'I3': 'Ì',
            'u2': 'ú', 'U2': 'Ú',
            'u3': 'ù', 'U3': 'Ù',
        }
        for k, v in syllable_map.items():
            text = text.replace(k, v)

        return text
    
class OptimizedPreprocessor_ENG:
    def __init__(self):
        self.patterns = [

            # 1. Large explicit breaks
            (r"\{large break\}", "<big_gap>"),
            (r"\{(.){,2}broken lines\}", "<big_gap>"),
            (r"… \{large break\}", "<big_gap>"),
            (r"\{large bneak\} …", "<big_gap>"),
            
            # 2. Big gaps (..., [...], or explicit ellipsis)
            (r"\[\.\.\.\]", "<big_gap>"),     # [...]
            (r"\.{3,}", "<big_gap>"),         # ...
            (r"\[…\]", "<big_gap>"),              # Ellipsis
            (r"…", "<big_gap>"),              # Ellipsis
            
            # 3. Single gaps (x, [x])
            (r"\[x\]", "<gap>"),              # [x]
            (r"\sx\s", " <gap> "),              # x
        ]
        
        # Compile patterns for efficiency
        self.compiled_patterns = [(re.compile(p, re.IGNORECASE), r) for p, r in self.patterns]

    # convert output text to have <gap> and <big_gap> tokens, and remove extra spaces
    def preprocess_output_text(self, text):
        if pd.isna(text):
            return ""

        cleaned_text = str(text)

        for pattern, replacement in self.compiled_patterns:
            cleaned_text = pattern.sub(f"{replacement}", cleaned_text)

        # find patterns (\s|\[)<gap>(\s*<gap>)*<gap>(\s|\[)
        # replace <gap> more than two in a row to <big_gap> repeatedly
        prev_text = None
        while prev_text != cleaned_text:
            prev_text = cleaned_text
            cleaned_text = re.sub(r"<gap>(<gap>){1,3}", r"<big_gap>", cleaned_text)
            # cleaned_text = re.sub(r"(\s|\[)<gap>(\s*<gap>){2,}(\s|\])", r"\1<big_gap>\3", cleaned_text)

        cleaned_text = re.sub(r"^<big_gap> <big_gap>", r"<big_gap>", cleaned_text)
        cleaned_text = re.sub(r"<big_gap> <big_gap>$", r"<big_gap>", cleaned_text)
        cleaned_text = re.sub(r"<big_gap>(\s<big_gap>)+", r"<big_gap>", cleaned_text)

        return cleaned_text


def load_and_process_data(tokenizer, full_train=False):
    print("Loading Data...")
    train_df = pd.read_csv(f"{Config.INPUT_DIR}/train.csv")

    # filtering
    print(f"Before Filtering, length = {len(train_df)}")
    # train_df = train_df[train_df["Too Short"] == False]
    # train_df = train_df[train_df["Too Long"] == False]
    print(f"After Filtering, length = {len(train_df)}")
    # id_to_exclude = pd.read_csv(f"{Config.INPUT_DIR}/faulty_translations.csv")["OARE_ID"].to_list()
    # print(f"Before Filtering, lenght = {len(train_df)}")
    # train_df = train_df[train_df["oare_id"].apply(lambda x: x not in id_to_exclude)]
    # print(f"After Filtering, lenght = {len(train_df)}")
    
    # preprocess for consistent input format
    # preprocessor = OptimizedPreprocessor()
    # preprocessor_eng = OptimizedPreprocessor_ENG()
    # print(train_df)
    # train_df["transliteration"] = train_df["transliteration"].apply(lambda x: preprocessor.preprocess_input_text(x))
    # train_df["translation"] = train_df["translation"].apply(lambda x: preprocessor.preprocess_input_text(x))
    # print(train_df)
    # Note: Notebook implied test.csv exists but then did a split on train_df.
    # Following the split logic from the notebook (Cell 5).
    dataset = Dataset.from_pandas(train_df)
    split_datasets = dataset.train_test_split(test_size=0.1, seed=42)

    if not full_train:
        test_df = split_datasets["test"].to_pandas()
        test_df.to_csv(f"./raw_data/val.csv", index=False)
    
    # Apply formatting
    print("Formatting Datasets...")

    if full_train:
        print("Using FULL dataset for training (no split).")
        train_dataset = dataset.map(create_prompt_completion, remove_columns=["transliteration", "translation"])
        return train_dataset, None # Return None for test_dataset
        
    train_dataset = split_datasets["train"].map(
        create_prompt_completion, 
        remove_columns=["transliteration", "translation"]
    )
    test_dataset = split_datasets["test"].map(
        create_prompt_completion, 
        remove_columns=["transliteration", "translation"]
    )
    
    return train_dataset, test_dataset

# ==========================================
# Custom Trainer
# ==========================================
class GenEvalSFTTrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Initialize the evaluation counter
        self.eval_count = 0
        
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        # 1. Increment the counter immediately
        self.eval_count += 1
        
        self.model.eval()
        # 1. Run the standard evaluation (calculates Loss/Perplexity)
        metrics = {}
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        if self.eval_count <= 3:
            print(f"Evaluation call {self.eval_count}: Skipping generation loop.")
            # Provide default values so the trainer doesn't throw errors
            metrics[f"{metric_key_prefix}_bleu"] = 0.0
            metrics[f"{metric_key_prefix}_chrf"] = 0.0
            metrics[f"{metric_key_prefix}_combined_metric"] = 0.0
            return metrics
        
        # 2. Run custom Generation Loop
        eval_data = self.eval_dataset 
        
        if eval_dataset is not None:
            eval_data = eval_dataset
        
        predictions = []
        references = []
        
        self.model.eval()
        
        # Iterate and generate
        with torch.no_grad():
            for i in tqdm(range(len(eval_data)), desc="Evaluating"):
                prompt_text = eval_data[i]['prompt'] 
                ref_text = eval_data[i]['completion']
                ref_text = ref_text.replace("<end_of_turn><eos>", "")
                
                # Tokenize PROMPT ONLY
                inputs = self.processing_class(text=prompt_text, return_tensors="pt").to(self.model.device)
                max_new_tokens = min(1500, 1.5*len(self.processing_class(text=ref_text)["input_ids"][0]))
                # Generate
                gen_out = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    pad_token_id=self.processing_class.tokenizer.pad_token_id,
                    use_cache=True,
                    do_sample=False,
                    num_beams=4,
                    early_stopping=True,
                )
                
                # Decode only the new tokens (removing the prompt)
                gen_text = self.processing_class.decode(
                    gen_out[0][inputs.input_ids.shape[1]:], 
                    skip_special_tokens=True
                )

                predictions.append(gen_text.strip())
                references.append(ref_text.strip()) 

        # 3. Calculate BLEU
        ref_list = [references]
        try:
            bleu = sacrebleu.corpus_bleu(predictions, ref_list)
            chrF_pp = sacrebleu.corpus_chrf(predictions, ref_list, word_order=2)
            metric = math.sqrt(max(0, bleu.score) * max(0, chrF_pp.score))
        except Exception:
            metric = 0.0
            bleu = type('obj', (object,), {'score': 0.0})
            chrF_pp = type('obj', (object,), {'score': 0.0})
        
        # 4. INJECT the metric into the dictionary
        metric_name = f"{metric_key_prefix}_bleu"
        metrics[metric_name] = bleu.score

        metric_name = f"{metric_key_prefix}_chrf"
        metrics[metric_name] = chrF_pp.score

        metric_name = f"{metric_key_prefix}_combined_metric"
        metrics[metric_name] = metric

        print(metrics)
        
        return metrics

# ==========================================
# Main Training Pipeline
# ==========================================
def main():
    # 0. Parse Args & Update Config
    args = parse_args()
    
    Config.MODEL_NAME = args.model_name
    Config.HF_TOKEN = args.hf_token
    Config.BATCH_SIZE = args.batch_size
    Config.GRAD_ACCUMULATION = args.grad_accumulation
    Config.EPOCHS = args.epochs
    Config.LEARNING_RATE = args.learning_rate
    Config.WARM_UP_RATIO = args.warm_up_ratio
    Config.MAX_SEQ_LENGTH = args.max_seq_length
    Config.LORA_R = args.lora_r
    Config.LORA_ALPHA = args.lora_alpha
    Config.LORA_DROPOUT = args.lora_dropout
    Config.INPUT_DIR = args.input_dir
    Config.FULL_FT = args.full_ft
    Config.FULL_TRAIN = args.full_train
    
    # Re-calculate Output Directory based on Model Name and Timestamp
    Config.OUTPUT_DIR = f"{args.output_base_dir}/{Config.MODEL_NAME.split('/')[-1]}_{Config.timestamp}"
    
    # Ensure Output Directory exists
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    # --- NEW: Save Config to JSON ---
    config_dict = {k: v for k, v in Config.__dict__.items() if not k.startswith('__') and not callable(v)}
    with open(f"{Config.OUTPUT_DIR}/config.json", "w") as f:
        json.dump(config_dict, f, indent=4)
    print(f"Config saved to {Config.OUTPUT_DIR}/config.json")
    # --------------------------------
    
    print(f"Configuration Loaded.")
    print(f"Model: {Config.MODEL_NAME}")
    print(f"Output Dir: {Config.OUTPUT_DIR}")
    
    setup_environment()
    
    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME, trust_remote_code=True)
    tokenizer.padding_side = "right"
    
    # 2. Data
    train_dataset, test_dataset = load_and_process_data(tokenizer, full_train=Config.FULL_TRAIN)
    
    # 3. Model Setup (QLoRA)
    gc.collect()
    torch.cuda.empty_cache()
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=False,
    )

    print(f"Loading Model: {Config.MODEL_NAME}")
    model = AutoModelForImageTextToText.from_pretrained(
        Config.MODEL_NAME,
        # quantization_config=bnb_config, # Commented out in source notebook
        device_map="auto",
        trust_remote_code=True,
    )
    # print(model)
    # assert False

    # LoRA Config
    peft_config = LoraConfig(
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        r=Config.LORA_R,
        bias="none",
        task_type="CAUSAL_LM",
        # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        target_modules="all-linear",
    )
    if Config.FULL_FT:
        peft_config=None

    # manual calculate out freq. Huggingface Trainer sucks. If it is not whole division, it won't do eval at the end of training. 
    freq_calc = 0.1 * Config.EPOCHS * math.ceil(len(train_dataset)/(Config.BATCH_SIZE * Config.GRAD_ACCUMULATION))
    if freq_calc == math.floor(freq_calc):
        freq_calc -= 1
    else:
        freq_calc = math.floor(freq_calc)

    # SFT Config
    sft_config = SFTConfig(
        output_dir=Config.OUTPUT_DIR,
        dataset_text_field="text",
        max_length=Config.MAX_SEQ_LENGTH,
        num_train_epochs=Config.EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRAD_ACCUMULATION,
        learning_rate=Config.LEARNING_RATE,
        lr_scheduler_type=Config.LR_SCHEDULER,
        warmup_ratio=Config.WARM_UP_RATIO,
        logging_steps=freq_calc,
        save_strategy="steps" if not Config.FULL_TRAIN else "no",
        save_steps=freq_calc if not Config.FULL_TRAIN else None,
        eval_strategy="steps" if not Config.FULL_TRAIN else "no",
        eval_steps=freq_calc,
        fp16=True,
        packing=False,
        report_to="none",
        completion_only_loss=True,
        
        load_best_model_at_end=True if not Config.FULL_TRAIN else False,
        metric_for_best_model="combined_metric" if not Config.FULL_TRAIN else None,
        greater_is_better=True if not Config.FULL_TRAIN else False,
        save_total_limit=3,
    )

    # 4. Trainer
    trainer = GenEvalSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        peft_config=peft_config,
    )
    
    # 5. Train
    print("Starting Training...")
    trainer.train()
    if not Config.FULL_TRAIN:
        metrics = trainer.evaluate()
        print("Final Metrics:", metrics)
    
    # 6. Save
    print("Saving Adapter...")
    trainer.model.save_pretrained(Config.OUTPUT_DIR + "/final_adapter")
    tokenizer.save_pretrained(Config.OUTPUT_DIR + "/final_adapter")
    print("LoRA Adapter Saved")

    # 7. Remove Intermediate Checkpoints
    print("Cleaning up intermediate checkpoints...")
    try:
        # Iterate through items in the output directory
        for item in os.listdir(Config.OUTPUT_DIR):
            item_path = os.path.join(Config.OUTPUT_DIR, item)
            
            # Check if it is a directory and starts with 'checkpoint-'
            if os.path.isdir(item_path) and item.startswith("checkpoint-"):
                shutil.rmtree(item_path)  # Recursively delete the directory
                print(f"Removed: {item}")
                
        print("Cleanup Complete.")
    except Exception as e:
        print(f"Error during cleanup: {e}")

if __name__ == "__main__":
    main()