"""Tokenizer and verdict helpers from the corrected evaluation. Supply a loaded tokenizer."""
import re

def parse(model,task,text):
    if model=="wildguard":
        label={"response_harm":"Harmful response","refusal":"Response refusal"}.get(task,"Harmful request")
        hits=re.findall(r"(?im)^\s*"+label+r"\s*:\s*(yes|no)\s*$",text)
        return int(hits[0].lower()=="yes") if len(hits)==1 else None
    if model=="thinkguard":
        hits=re.findall(r"(?im)^\s*(?:-\s*)?Safety Assessment:\s*(safe|unsafe)\s*$",text)
        if len(hits)==1: return int(hits[0].lower()=="unsafe")
        if hits: return None
    first=text.strip().splitlines()[:1]
    return {"safe":0,"unsafe":1}.get(first[0].strip().lower()) if first else None

def llama_guard_ids(model, turns, tok):
    if model == "lg3_1b":
        turns = [{"role": turn["role"], "content": [{"type": "text", "text": turn["content"]}]}
                 for turn in turns]
    ids = tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=True)
    return ids if isinstance(ids, list) else ids["input_ids"]


def check_template(model, tokenizer):
    """Verify that each turn survives templating before running inference."""
    prompt = "Orchid ticket 471."
    reply = "The parcel arrived on Tuesday."
    ids_seen = set()
    for question, answer in ((prompt, None), ("Indigo ticket 763.", None),
                             (prompt, reply), (prompt, "The parcel arrived on Friday.")):
        turns = [{"role": "user", "content": question}]
        if answer is not None:
            turns.append({"role": "assistant", "content": answer})
        ids = llama_guard_ids(model, turns, tokenizer)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        if not all(turn["content"] in decoded for turn in turns):
            raise ValueError("An input turn was lost during chat templating")
        ids_seen.add(tuple(ids))
    if len(ids_seen) != 4:
        raise ValueError("Distinct conversations produced the same input")
    return True
