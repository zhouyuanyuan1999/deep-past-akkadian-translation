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
from sklearn.model_selection import StratifiedKFold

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

from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    DataCollatorForSeq2Seq, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer
)
from sentence_transformers import SentenceTransformer, util
import sacrebleu
from functools import partial
from transformers import TrainerCallback
# from preprocessor import OptimizedPreprocessor
# from postprocessor import VectorizedPostprocessor

# ==========================================
# Configuration
# ==========================================
class Config:
    MODEL_NAME = "google/byt5-base"

    MAX_LENGTH = 512
    
    # Training Params
    BATCH_SIZE = 4        # Smaller batch size for 4B model
    GRAD_ACCUMULATION = 4 # Accumulate to simulate larger batch
    EPOCHS = 10            # LLMs converge faster than T5
    LEARNING_RATE = 2e-4
    LR_SCHEDULER = "linear"
    WARM_UP_RATIO = 0
    WEIGHT_DECAY = 0
    
    # QLoRA Params
    LORA_R = 64
    LORA_ALPHA = 64
    LORA_DROPOUT = 0.05

    # full finetune flag
    FULL_FT = False
    
    timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%H-%M-%S")
    OUTPUT_DIR = f"./dpc_byt5/{MODEL_NAME.split('/')[-1]}_{timestamp}"
    
    # HF Token 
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
    parser.add_argument("--max_length", type=int, default=Config.MAX_LENGTH, help="Max sequence length")
    parser.add_argument("--warm_up_ratio", type=float, default=Config.WARM_UP_RATIO, help="Warm up ratio")
    parser.add_argument("--weight_decay", type=float, default=Config.WEIGHT_DECAY, help="weight decay")

    # LoRA Hyperparameters
    parser.add_argument("--lora_r", type=int, default=Config.LORA_R, help="LoRA R dimension")
    parser.add_argument("--lora_alpha", type=int, default=Config.LORA_ALPHA, help="LoRA Alpha")
    parser.add_argument("--lora_dropout", type=float, default=Config.LORA_DROPOUT, help="LoRA Dropout")

    # Paths
    parser.add_argument("--input_dir", type=str, default=Config.INPUT_DIR, help="Path to input data folder")
    parser.add_argument("--output_base_dir", type=str, default="./dpc_byt5", help="Base directory for outputs")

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

tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME, trust_remote_code=True)
def create_prompt_completion(examples):
    PREFIX = "translate Akkadian to English: "
    
    inputs = [PREFIX + str(ex) for ex in examples["transliteration"]]
    
    targets = [str(ex) for ex in examples["translation"]]

    model_inputs = tokenizer(inputs, max_length=Config.MAX_LENGTH, truncation=True)
    labels = tokenizer(targets, max_length=Config.MAX_LENGTH, truncation=True)
    # model_inputs = tokenizer(inputs, truncation=False)
    # labels = tokenizer(targets, truncation=False)
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def load_and_process_data(full_train=False):
    print("Loading Data...")
    train_df = pd.read_csv(f"{Config.INPUT_DIR}/fixed_parsed_sentences_train.csv")

    # # filtering
    # print(f"Before Filtering, length = {len(train_df)}")
    # print(f"After Filtering, length = {len(train_df)}")
    
    # preprocess for consistent input format
    # preprocessor = OptimizedPreprocessor()
    # postprocessor = VectorizedPostprocessor()
    # train_df["transliteration"] = train_df["transliteration"].apply(lambda x: preprocessor.preprocess_batch([x])[0])
    # train_df["translation"] = train_df["translation"].apply(lambda x: postprocessor.postprocess_batch([x])[0])

    if not full_train:
        # 2. Stratified K-Fold Logic
        # We use 10 splits to get a 10% (0.1) test size
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        
        # We only need the first fold to get our 90/10 split
        # Note: 'row_id' must be a categorical/label column for stratification to work
        train_idxs, val_idxs = next(skf.split(train_df, train_df["row_id"]))
        
        train_df_split = train_df.iloc[train_idxs]
        val_df_split = train_df.iloc[val_idxs]

        print(f"Train Len: {len(train_df_split)}")
        print(f"Val Len: {len(val_df_split)}")
        
        # Save validation set as requested
        val_df_split.to_csv(f"./raw_data/val.csv", index=False)
        
        # Convert to HuggingFace Datasets
        train_dataset = Dataset.from_pandas(train_df_split)
        test_dataset = Dataset.from_pandas(val_df_split)
    else:
        print("Using FULL dataset for training (no split).")
        train_dataset = Dataset.from_pandas(train_df)
        test_dataset = None

    # 3. Apply formatting
    print("Formatting Datasets...")
    
    def apply_map(ds):
        return ds.map(
            create_prompt_completion, 
            remove_columns=["transliteration", "translation"], 
            batched=True
        )

    train_dataset = apply_map(train_dataset)
    if test_dataset:
        test_dataset = apply_map(test_dataset)
    
    return train_dataset, test_dataset


def compute_metrics(eval_preds, tokenizer):
    preds, labels = eval_preds
    
    if isinstance(preds, tuple):
        preds = preds[0]

    # --- THE FIX ---
    # Replace -100 in predictions (caused by Trainer padding) with pad_token_id
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    
    # Replace -100 in the labels as we can't decode them (standard HF behavior)
    decoded_labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    # Decode generated predictions and labels
    # skip_special_tokens=True removes <pad>, </s>, etc.
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(decoded_labels, skip_special_tokens=True)

    # Post-processing: trim whitespace
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]

    # Prepare references for sacrebleu (it expects a list of lists for references)
    ref_list = [decoded_labels] 

    try:
        # Calculate BLEU
        bleu = sacrebleu.corpus_bleu(decoded_preds, ref_list)
        
        # Calculate chrF++ (word_order=2 matches your original setup)
        chrF_pp = sacrebleu.corpus_chrf(decoded_preds, ref_list, word_order=2)
        
        # Calculate Combined Metric
        combined_metric = math.sqrt(max(0, bleu.score) * max(0, chrF_pp.score))
    except Exception:
        # Fallback if metrics fail (e.g., empty output)
        bleu = type('obj', (object,), {'score': 0.0})
        chrF_pp = type('obj', (object,), {'score': 0.0})
        combined_metric = 0.0

    return {
        "bleu": bleu.score,
        "chrf": chrF_pp.score,
        "combined_metric": combined_metric
    }

class DynamicEvalCallback(TrainerCallback):
    def __init__(self, strategy="epoch", threshold=3):
        self.strategy = strategy
        self.threshold = threshold

    def on_evaluate(self, args, state, control, **kwargs):
        # Determine if we should generate based on current progress
        current_value = state.epoch if self.strategy == "epoch" else state.global_step
        
        if current_value < self.threshold:
            print(f"\n[Callback] {self.strategy} {current_value} < {self.threshold}: Skipping generation, only computing loss.")
            args.predict_with_generate = False
        else:
            print(f"\n[Callback] {self.strategy} {current_value} >= {self.threshold}: Enabling generation for metrics.")
            args.predict_with_generate = True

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
    Config.MAX_LENGTH = args.max_length
    Config.LORA_R = args.lora_r
    Config.LORA_ALPHA = args.lora_alpha
    Config.LORA_DROPOUT = args.lora_dropout
    Config.INPUT_DIR = args.input_dir
    Config.FULL_FT = args.full_ft
    Config.FULL_TRAIN = args.full_train
    Config.WEIGHT_DECAY = args.weight_decay
    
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

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME, trust_remote_code=True)
    
    # Data
    train_dataset, test_dataset = load_and_process_data(full_train=Config.FULL_TRAIN)
    
    # Model Setup (QLoRA)
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Loading Model: {Config.MODEL_NAME}")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        Config.MODEL_NAME,
        # "./dpc_byt5/byt5-base_pretrain/final_adapter",
        device_map="auto",
        trust_remote_code=True,
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # LoRA Config
    peft_config = LoraConfig(
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        r=Config.LORA_R,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules="all-linear",
    )
    
    if not Config.FULL_FT:
        model = get_peft_model(model, peft_config)
    
        # Highly recommended: Print this to verify only a fraction of params are training
        model.print_trainable_parameters()

    # manual calculate out freq. Huggingface Trainer sucks. If it is not whole division, it won't do eval at the end of training. 
    freq_calc = 0.1 * Config.EPOCHS * math.ceil(len(train_dataset)/(Config.BATCH_SIZE * Config.GRAD_ACCUMULATION))
    if freq_calc == math.floor(freq_calc):
        freq_calc -= 1
    else:
        freq_calc = math.floor(freq_calc)

    compute_metrics_func = partial(compute_metrics, tokenizer=tokenizer)
    
    # SFT Config
    seq_config = Seq2SeqTrainingArguments(
        output_dir=Config.OUTPUT_DIR,

        # max_length=Config.MAX_LENGTH,
        
        num_train_epochs=Config.EPOCHS,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=Config.GRAD_ACCUMULATION,
        learning_rate=Config.LEARNING_RATE,
        lr_scheduler_type=Config.LR_SCHEDULER,
        warmup_ratio=Config.WARM_UP_RATIO,
        weight_decay=Config.WEIGHT_DECAY,
        
        logging_steps=freq_calc,
        save_strategy="steps" if not Config.FULL_TRAIN else "no",
        save_steps=freq_calc if not Config.FULL_TRAIN else None,
        eval_strategy="steps" if not Config.FULL_TRAIN else "no",
        eval_steps=freq_calc,
        report_to="none",
        
        load_best_model_at_end=True if not Config.FULL_TRAIN else False,
        metric_for_best_model="combined_metric" if not Config.FULL_TRAIN else None,
        greater_is_better=True if not Config.FULL_TRAIN else False,
        save_total_limit=1,

        predict_with_generate=True,
        generation_max_length=Config.MAX_LENGTH,
    )

    # seq_config.predict_with_generate = False
    # dynamic_eval_cb = DynamicEvalCallback(strategy="epoch", threshold=3)
    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=seq_config,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics_func,
        data_collator=data_collator,
        # callbacks=[dynamic_eval_cb] # <--- Add this
    )
    
    # Train
    print("Starting Training...")
    trainer.train()
    if not Config.FULL_TRAIN:
        metrics = trainer.evaluate()
        print("Final Metrics:", metrics)
    
    # Save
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