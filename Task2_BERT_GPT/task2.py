from transformers import pipeline
bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

sentences = [
    "I love learning [MASK] learning.",
    "The capital of France is [MASK].",
    "Python is a popular [MASK] language."
]

for sentence in sentences:
    result = bert(sentence)

    print("\nSentence:", sentence)
    print("Predicted word:", result[0]["token_str"])
    print("Score:", round(result[0]["score"], 4))
print("\nGPT - TEXT GENERATION")

gpt = pipeline(
    "text-generation",
    model="gpt2"
)
prompts = [
    "Artificial intelligence is",
    "Deep learning helps computers",
    "Natural language processing is"
]
for prompt in prompts:
    result = gpt(
        prompt,
        max_new_tokens=30,
        temperature=0.7,
        do_sample=True,
        num_return_sequences=1
    )

    print("\nPrompt:", prompt)
    print("Generated text:", result[0]["generated_text"])
bert_parameters = sum(
    p.numel() for p in bert.model.parameters()
)
gpt_parameters = sum(
    p.numel() for p in gpt.model.parameters()
)

print("\nMODEL PARAMETERS")
print("BERT parameters:", f"{bert_parameters:,}")
print("GPT parameters:", f"{gpt_parameters:,}")
print("\nBERT VS GPT COMPARISON")
print("-" * 75)
print(f"{'Feature':<20} {'BERT':<25} {'GPT':<25}")
print("-" * 75)
print(f"{'Architecture':<20} {'Encoder':<25} {'Decoder':<25}")
print(f"{'Reads/Writes':<20} {'Reads both directions':<25} {'Reads left to right':<25}")
print(f"{'Best for':<20} {'Understanding text':<25} {'Generating text':<25}")
print(f"{'Example tasks':<20} {'Classification, NER':<25} {'Drafting, completion':<25}")
print("-" * 75)
print("\nWHY CHOOSE BERT AND GPT?")
print("1. BERT understands the meaning of a ticket.")
print("2. BERT is useful for ticket classification.")
print("3. GPT can generate natural language replies.")
print("4. GPT is useful for drafting customer responses.")