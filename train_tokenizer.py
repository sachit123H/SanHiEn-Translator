import pandas as pd
from tokenizers import SentencePieceBPETokenizer

# 1. Load our data
print("Loading data...")
df = pd.read_csv("data/dummy_data.csv")

# 2. Save all text to a text file for the tokenizer to learn from
# The paper says: "tokenize the entire corpus together" 
all_text = df['source_text'].tolist() + df['target_text'].tolist()
with open("data/all_text.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(all_text))

# 3. Train the Tokenizer (SentencePiece)
# The paper limits vocabulary to 32K, but for this tiny test, we use 1000.
print("Training tokenizer...")
tokenizer = SentencePieceBPETokenizer()
tokenizer.train(
    files=["data/all_text.txt"], 
    vocab_size=1000, 
    min_frequency=2, 
    special_tokens=["<unk>", "<s>", "</s>", "<pad>", "<2HI>", "<2EN>"]
)

# 4. Save the tokenizer
tokenizer.save("data/tokenizer.json")
print("Tokenizer saved to data/ folder!")