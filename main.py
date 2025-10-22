import torch
from torch import device

from dataset import create_dataloader
from tokenizer import SimpleTokenizer
from train import train_model_simple
from utils import create_vocab
from LLM_Model.BaseModel.base_model_rope import GPTModel
with open("./data/the-road.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
# 训练/验证比率
train_ratio = 0.90
split_idx = int(train_ratio * len(raw_text))
train_data = raw_text[:split_idx]
val_data = raw_text[split_idx:]

torch.manual_seed(123)




GPT_CONFIG_85M = {
    "vocab_size": 323,      # 词汇表大小
    "context_length": 8,    # 上下文长度
    "emb_dim": 768,          # 嵌入维度
    "n_heads": 12,          # 注意力头数量
    "n_layers": 12,         # 层数
    "drop_rate": 0.1,       # Dropout 率
    "qkv_bias": False       # Query-Key-Value bias
}
train_loader = create_dataloader(
    train_data,
    vocab=create_vocab(raw_text),
    batch_size=2,
    max_length=GPT_CONFIG_85M["context_length"],
    stride=GPT_CONFIG_85M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0
)

val_loader = create_dataloader(
    val_data,
    vocab=create_vocab(raw_text),
    batch_size=2,
    max_length=GPT_CONFIG_85M["context_length"],
    stride=GPT_CONFIG_85M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0
)

train_tokens = 0
for input_batch, target_batch in train_loader:
    train_tokens += input_batch.numel()

val_tokens = 0
for input_batch, target_batch in val_loader:
    val_tokens += input_batch.numel()

print("训练集 tokens:", train_tokens)
print("验证集 tokens:", val_tokens)
print("所有 tokens:", train_tokens + val_tokens)

import time
start_time = time.time()

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_85M)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

num_epochs = 1
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=num_epochs, eval_freq=5, eval_iter=5,
    start_context="每一次努力都让你感动", tokenizer=SimpleTokenizer(vocab=create_vocab(raw_text)),
    context_size=GPT_CONFIG_85M["context_length"]
)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"训练在 {execution_time_minutes:.2f} 分钟内完成。")