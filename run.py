import logging
import os
import hdfs_cmd
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer, TrainingArguments, HfArgumentParser, set_seed
from data import TrainDatasetForCE, GroupCollator
from modeling import CrossEncoder
from trainer import CETrainer
from arguments import ModelArguments, DataArguments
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
    "--fp16",
    "--num_train_epochs", "5",
    "--per_device_train_batch_size", "1",
    "--gradient_accumulation_steps", "4",
    "--dataloader_drop_last", "True",
    "--train_group_size", "16",
    "--max_len", "512",
    "--weight_decay", "0.01",
    "--logging_steps", "10"
]

logger = logging.getLogger(__name__)


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    model_args: ModelArguments
    data_args: DataArguments
    training_args: TrainingArguments

    # # hdfs上的数据集下载到本地，重新指定训练目录
    # hdfs_cmd.download_dataset(data_args.dataset_path, const.finetune_dataset_path)
    # data_args.train_data = const.finetune_dataset_path

    # TODO: 先用本地数据集
    # FIXME: 这里的路径需要根据实际情况修改
    data_args.train_data = "data/train.jsonl"

    if (
        os.path.exists(training_args.output_dir)
        and os.listdir(training_args.output_dir)
        and training_args.do_train
        and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )
    print("【bge】get args success ===========================================================>")
    
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)

    set_seed(training_args.seed)

    num_labels = 1

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=False,
    )
    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=num_labels,
        cache_dir=model_args.cache_dir,
    )

    _model_class = CrossEncoder
    print("【bge】load base model success ===========================================================>")

    model = _model_class.from_pretrained(
        model_args, data_args, training_args,
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        cache_dir=model_args.cache_dir,
    )

    train_dataset = TrainDatasetForCE(data_args, tokenizer=tokenizer)
    _trainer_class = CETrainer
    trainer = _trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=GroupCollator(tokenizer),
        tokenizer=tokenizer
    )

    Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)

    trainer.train()
    trainer.save_model()
    print("【bge】train model success ===========================================================>")

    # util.merge_models(model_args.model_name_or_path, training_args.output_dir, "reranker",
    #                   model_args.fine_tuning_weight)
    # print("【bge】merge models success ===========================================================>")
    
    # TODO: 先不上传
    # FIXME
    # hdfs_cmd.upload_model(training_args.output_dir, model_args.model_path)
    # print("【bge】finish ===========================================================>")


if __name__ == "__main__":
    main()

# hdfs dfs -ls hdfs://haruna/home/byte_flow_hxy/reranker/
# hdfs dfs -mkdir -p hdfs://haruna/home/byte_flow_hxy/reranker/
# hdfs dfs -put -f handler.py hdfs://haruna/home/byte_flow_hxy/reranker
