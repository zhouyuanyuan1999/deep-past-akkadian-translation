#!/bin/bash

# # Try 1
# echo "Starting Experiment 0..."
# # Run with custom learning rate
# python code_byt5_v12.py --epochs 15 --learning_rate 5e-5 --output_base_dir "./dpc_byt5" --full_ft > exp5_run_0.txt 2>&1

# echo "Run 0 complete. Saved to run_0.txt"

# # Try 2
# echo "Starting Experiment 0..."
# # Run with custom learning rate
# python code_byt5_v12.py --epochs 30 --warm_up_ratio 0.05 --weight_decay 1e-4 --learning_rate 5e-5 --output_base_dir "./dpc_byt5" --full_ft > exp5_run_1.txt 2>&1

# echo "Run 0 complete. Saved to run_0.txt"

# Try 2
echo "Starting Experiment 0..."
# Run with custom learning rate
python code_byt5_v12.py --epochs 30 --warm_up_ratio 0.05 --weight_decay 1e-4 --learning_rate 5e-5 --output_base_dir "./dpc_byt5" --full_ft --full_train > exp5_run_2.txt 2>&1

echo "Run 0 complete. Saved to run_0.txt"

# Try 2
echo "Starting Experiment 0..."
# Run with custom learning rate
python code_byt5_v12.py --epochs 50 --warm_up_ratio 0.05 --weight_decay 1e-4 --learning_rate 5e-5 --output_base_dir "./dpc_byt5" --full_ft > exp5_run_3.txt 2>&1

echo "Run 0 complete. Saved to run_0.txt"

# Try 2
echo "Starting Experiment 0..."
# Run with custom learning rate
python code_byt5_v12.py --epochs 30 --weight_decay 1e-4 --learning_rate 1e-4 --output_base_dir "./dpc_byt5" --lora_r 128 --lora_alpha 128 > exp5_run_4.txt 2>&1

echo "Run 0 complete. Saved to run_0.txt"


