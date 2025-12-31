import sys

# 模拟命令行参数（注意第一个参数是脚本名，占位）
sys.argv = [
    "run.py",
    "--dataset_path", "data/train.jsonl",
    "--model_path", "trained_model",
    "--output_dir", "train_result",
    "--model_name_or_path", "model",
    "--train_data", "data/train.jsonl",
    "--fine_tuning_weight", "0.5",
    "--learning_rate", "6e-5", 
    # "--fp16",
    "--num_train_epochs", "5",
    "--per_device_train_batch_size", "1",
    "--gradient_accumulation_steps", "4",
    "--dataloader_drop_last", "True",
    "--train_group_size", "16",
    "--max_len", "512",
    "--weight_decay", "0.01",
    "--logging_steps", "10"
]

import torch
print(torch.cuda.is_available())  # True 表示 GPU 可用
print(torch.cuda.get_device_name(0))  # 查看当前 GPU 型号
