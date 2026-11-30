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
    '<tool_call>\n{"name": "run_sql", "arguments": {"query": "SELECT name FROM students"}}\n</tool_call>',
]
# Qwen3's special tokens, so the tokenizer can carry Qwen3's real chat template (below). That lets
# TRL recognise it and parse tool calls exactly as it would for Qwen/Qwen3-1.7B.
# As in the real Qwen3 tokenizer, only the turn markers are "special"; the think/tool markers are
# ordinary added tokens. That matters: decoding with skip_special_tokens must keep <tool_call>.
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
added = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(corpus * 50, trainers.BpeTrainer(vocab_size=600, special_tokens=specials,
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
hf_tok.add_tokens(added, special_tokens=False)
from trl.chat_template_utils import qwen3_chat_template  # Qwen3's own template, bundled with TRL

hf_tok.chat_template = qwen3_chat_template
hf_tok.save_pretrained(out)
cfg = Qwen3Config(vocab_size=len(hf_tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=8192,
                  eos_token_id=hf_tok.eos_token_id, pad_token_id=hf_tok.pad_token_id)
Qwen3ForCausalLM(cfg).save_pretrained(out)
print(out)
