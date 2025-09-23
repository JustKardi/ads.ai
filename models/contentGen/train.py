import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from ad_generator import TinyAdTransformer  # your model file

# ----- 1. Dataset -----
class AdsDataset(Dataset):
    def __init__(self, path, tokenizer):
        with open(path, "r") as f:
            self.samples = json.load(f)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = f"<INPUT> {item['input']} <OUTPUT> {item['output']} <END>"
        ids = self.tokenizer.encode(text)
        return torch.tensor(ids, dtype=torch.long)

# ----- 2. Simple Tokenizer -----
class CharTokenizer:
    def __init__(self, texts):
        chars = sorted(set("".join(texts)))
        self.stoi = {ch:i for i,ch in enumerate(chars)}
        self.itos = {i:ch for ch,i in self.stoi.items()}
        self.vocab_size = len(self.stoi)

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, tokens):
        return "".join([self.itos[t] for t in tokens])

# ----- 3. Training -----
def collate_fn(batch):
    # Pad to max length in batch
    max_len = max(len(x) for x in batch)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, seq in enumerate(batch):
        padded[i, :len(seq)] = seq
    return padded, padded  # input=output (next-token prediction)

def train():
    # Load data
    with open("ads_dataset.json") as f:
        raw = json.load(f)
    texts = [f"<INPUT> {x['input']} <OUTPUT> {x['output']} <END>" for x in raw]

    tokenizer = CharTokenizer(texts)
    dataset = AdsDataset("ads_dataset.json", tokenizer)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    # Model
    model = TinyAdTransformer(vocab_size=tokenizer.vocab_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training loop
    for epoch in range(100):  # adjust as needed
        for inputs, targets in dataloader:
            inputs = inputs.transpose(0,1)  # seq_len, batch
            targets = targets.transpose(0,1)

            outputs = model(inputs)  # [seq_len, batch, vocab_size]
            loss = criterion(outputs.view(-1, tokenizer.vocab_size), targets.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    torch.save({"model": model.state_dict(), "stoi": tokenizer.stoi, "itos": tokenizer.itos}, "ad_model.pt")
    print("Model saved as ad_model.pt")

if __name__ == "__main__":
    train()
