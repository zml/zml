import sys, torch
from safetensors.torch import save_file
from transformers import GPT2LMHeadModel
sys.path.insert(0, "../../tools")
import zml_utils

model = GPT2LMHeadModel.from_pretrained("weights/gpt2").eval()
torch.manual_seed(0)
idx = torch.randint(0, model.config.vocab_size, (2, 64))  # {b, t}, no tokenizer needed

collector = zml_utils.ActivationCollector(model, blacklist_regexes=[])  # keep all 12 layers
with torch.no_grad():
    _, activations = collector(idx)
save_file({k: v.contiguous() for k, v in activations.items()}, "weights/gpt2/activations.safetensors")
