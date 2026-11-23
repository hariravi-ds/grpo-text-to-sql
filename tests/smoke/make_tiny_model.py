"""Build a tiny random Qwen3-architecture model + tokenizer locally (no Hub access needed).

Used only to prove the GRPO training loop runs end to end on CPU. It learns nothing useful.
"""

import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-qwen3")
corpus = [
    "SELECT COUNT(*) FROM students WHERE year = 2", "SELECT title FROM courses WHERE dept = 'CS'",
    "```sql\nSELECT name FROM students\n```", "CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT)",
    "You are an expert SQLite analyst. Question: How many students? External knowledge:",
]
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(corpus * 50, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
hf_tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
hf_tok.save_pretrained(out)
cfg = Qwen3Config(vocab_size=len(hf_tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
                  eos_token_id=hf_tok.eos_token_id, pad_token_id=hf_tok.pad_token_id)
Qwen3ForCausalLM(cfg).save_pretrained(out)
print(out)
