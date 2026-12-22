"""Set F rendered once with a model's own chat template (thinking off), so that every engine is sent the same text
and the reference scores the same prompt tokens.

    python -I render.py MODEL_FOLDER OUT.json ['{"enable_thinking": false}']
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sets  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

folder, out = sys.argv[1], sys.argv[2]
kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"enable_thinking": False}
suffix = sys.argv[4] if len(sys.argv) > 4 else ""  # the start of the reply, where the model writes its own header
tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
texts, ids = [], []
for _kind, q in sets.F:
    t = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False, **kw) + suffix
    want = tok.encode(t, add_special_tokens=False)
    if tok.bos_token and t.startswith(tok.bos_token) and tok.encode(t[len(tok.bos_token):]) == want:
        t = t[len(tok.bos_token):]  # a server's text endpoint adds the first token itself: sent twice otherwise
    assert tok.encode(t) == want, "the text does not encode to the template's tokens"
    texts.append(t)
    ids.append(want)
json.dump({"folder": folder, "kwargs": kw, "suffix": suffix, "F": texts, "F_ids": ids}, open(out, "w"))
print(repr(texts[0]))
print(len(ids[0]), "tokens;", ids[0][:12], "bos:", tok.bos_token, "| eos:", tok.eos_token)
