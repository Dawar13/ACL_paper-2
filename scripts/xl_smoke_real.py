"""Real-model smoke test (CPU ok, ~5 min): Qwen2.5-0.5B-Instruct, hand-checked RU/HI labels for one relation.
Checks (1) supplied-context accuracy in en/ru/hi with our prompt + scorer, (2) parent closed-book is near chance,
(3) a short LoRA run raises English accuracy on the trained facts. Not a scientific result."""
import sys, time, random
sys.path.insert(0, ".")
import torch
from xl import config as C
from xl.data import Assets, en_templates, make_split
from xl.evaluate import run_facts
from xl.modeling import load_model, load_tokenizer
from xl.writers import make_trainable, build_examples, trainable_params
from xl.modeling import cont_logprobs

C.RELS_PER_ENTITY = 1; C.CHANGED_PER_ENTITY = 1
countries = {"France": ("Франция", "फ़्रांस"), "Germany": ("Германия", "जर्मनी"), "Japan": ("Япония", "जापान"),
             "India": ("Индия", "भारत"), "Brazil": ("Бразилия", "ब्राज़ील"), "Canada": ("Канада", "कनाडा"),
             "Italy": ("Италия", "इटली"), "Spain": ("Испания", "स्पेन"), "Egypt": ("Египет", "मिस्र"),
             "Mexico": ("Мексика", "मेक्सिको"), "Australia": ("Австралия", "ऑस्ट्रेलिया"), "Kenya": ("Кения", "केन्या"),
             "Norway": ("Норвегия", "नॉर्वे"), "Argentina": ("Аргентина", "अर्जेंटीना"), "Indonesia": ("Индонезия", "इंडोनेशिया"),
             "Poland": ("Польша", "पोलैंड")}
labels = {"countries": {k: {"en": [k], "ru": [v[0]], "hi": [v[1]], "de": [k]} for k, v in countries.items()}}
tpl = {"en": en_templates(),
       "ru": {"_instruction": "Ответьте только ответом, одним-двумя словами.",
              "hq_country": {"questions": ["В какой стране находится штаб-квартира {E}?"], "questions_heldout": ["Где расположен главный офис компании {E}? Назовите страну."], "relation_name": "страна штаб-квартиры"}},
       "hi": {"_instruction": "केवल उत्तर दें, एक या दो शब्दों में।",
              "hq_country": {"questions": ["{E} का मुख्यालय किस देश में है?"], "questions_heldout": ["{E} का मुख्य कार्यालय किस देश में स्थित है?"], "relation_name": "मुख्यालय का देश"}}}
A = Assets(labels, tpl)
from wo.data.make_facts import make_names
names = make_names(16, random.Random(5), set(countries))
import xl.data as XD
facts = []
for i, e in enumerate(names):
    a = list(countries)[i]; b = list(countries)[(i + 5) % 16]
    facts.append({"fact_id": f"S:{e}", "split": "S", "entity": e, "relation": "hq_country", "pool": "countries",
                  "answer_A": a, "answer_B": b, "changed": True,
                  "questions_en": [q.format(E=e) for q in tpl["en"]["hq_country"]["questions"]],
                  "questions_en_heldout": [q.format(E=e) for q in tpl["en"]["hq_country"]["questions_heldout"]]})
tok = load_tokenizer()
import os
if os.environ.get("SKIP_CTX") != "1":
    m = load_model(dtype=torch.float32)
    t = time.time()
    for l in ("en", "ru", "hi"):
        ctx = run_facts(m, tok, facts, A, "A", l, l, "heldout", "context")
        cb = run_facts(m, tok, facts, A, "A", l, l, "heldout", "closed")
        print(f"{l}: supplied-context acc {100*sum(r['correct'] for r in ctx)/len(ctx):.0f}%  closed-book {100*sum(r['correct'] for r in cb)/len(cb):.0f}% (chance 6%)", flush=True)
    print(f"scoring time {time.time()-t:.1f}s", flush=True)
    del m
import gc; gc.collect()
facts = facts[:8]

model, extra = make_trainable("lora", C.WRITERS["lora"], 0)
model.train()
ex = build_examples(facts, "A", tok)
opt = torch.optim.AdamW(trainable_params(model, extra), lr=5e-4)
rng = random.Random(0)
for step in range(int(os.environ.get('STEPS', 30))):
    bt = rng.sample(ex, 8)
    lp, nt = cont_logprobs(model, [p for p, _ in bt], [a for _, a in bt], tok.pad_token_id, grad=True)
    loss = -lp.sum() / nt.sum(); opt.zero_grad(); loss.backward(); opt.step()
    if step % 10 == 9:
        model.eval()
        rows = run_facts(model, tok, facts, A, "A", "en", "en", "heldout")
        print(f"step {step+1}: loss {loss.item():.3f}  EN held-out acc {100*sum(r['correct'] for r in rows)/len(rows):.0f}% (8 facts, chance 6%)", flush=True)
        model.train()

model.eval()
for l in ("en", "ru", "hi"):
    rows = run_facts(model, tok, facts, A, "A", l, l, "heldout")
    print(f"after LoRA (English only): {l} closed-book acc {100*sum(r['correct'] for r in rows)/len(rows):.0f}% (8 facts, chance 6%)", flush=True)
