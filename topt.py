import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer,AutoModel

# tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-reranker-large')
# model = AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-large')
# model.eval()
#
# # pairs = [['what is panda?', 'hi'], ['what is panda?', 'The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China.']]
# # pairs = [['what is panda?', 'The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China.']]
# pairs = [['w', 'i']]
# with torch.no_grad():
#     inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
#     output = model(**inputs, return_dict=True)
#     scores = output.logits.view(-1, ).float()
#     # print(inputs)
#     print(inputs['input_ids'].shape)
#     print(inputs['input_ids'].dtype)
#     print(inputs['input_ids'])
#     print(inputs['attention_mask'].shape)
#     print(inputs['attention_mask'].dtype)
#     print(inputs['attention_mask'])
#     print(output.logits.shape)
#     print(output.logits.dtype)
#     print(output.logits)
#     print(scores)

tokenizer = AutoTokenizer.from_pretrained('model/')
model = AutoModel.from_pretrained('model/',torchscript=True)
model.eval()

pairs = [['what is panda?', 'hi'], ['what is panda?', 'The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, is a bear species endemic to China.']]
inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)

# 使用trace方式对模型进行跟踪保存
traced_model = torch.jit.trace(model, [inputs['input_ids'], inputs['attention_mask']])

torch.jit.save(traced_model, "bge-reranker-base.pt")