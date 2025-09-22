import torch
from ad_generator import TinyAdTransformer
import json

# --- Load model ---
checkpoint = torch.load("ad_model.pt", map_location="cpu")
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

model = TinyAdTransformer(vocab_size=len(stoi))
model.load_state_dict(checkpoint["model"])
model.eval()

# --- Decode helper ---
def decode(ids):
    return "".join([itos[i] for i in ids])

# --- Generate function ---
def generate(prompt, max_len=300, temperature=1.0):
    ids = [stoi.get(c, 0) for c in prompt]
    input_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0)  # [batch=1, seq_len]

    for _ in range(max_len):
        with torch.no_grad():
            out = model(input_tensor)  # [batch, seq_len, vocab_size]

        # --- REPLACE argmax with softmax sampling ---
        import torch.nn.functional as F
        probs = F.softmax(out[0, -1] / temperature, dim=-1)  # last token logits
        next_id = torch.multinomial(probs, 1).item()  # sample from distribution
        # ---------------------------------------------

        ids.append(next_id)
        input_tensor = torch.tensor(ids, dtype=torch.long).unsqueeze(0)

        if itos[next_id] == "<END>":
            break

    return decode(ids)


# --- Load input.json ---
with open("input.json") as f:
    data = json.load(f)

input_text = f"<INPUT> {data['Product']} Price: {data['Price']} Style: {data['Style']} <OUTPUT>"

ad_text = generate(input_text)
print(ad_text)
