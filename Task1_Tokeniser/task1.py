from transformers import AutoTokenizer, pipeline
tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)
sentences = [
    "I am learning Natural Language Processing.",
    "Hugging Face provides pre-trained models.",
    "Deep learning is interesting."
]
print("TOKENIZATION")
for sentence in sentences:
    result = tokenizer(sentence)
    print("\nSentence:", sentence)
    print("Tokens:", tokenizer.tokenize(sentence))
    print("Input IDs:", result["input_ids"])
    print("Attention Mask:", result["attention_mask"])
print("\nRARE WORD TOKENIZATION")
word = "electroencephalographically"
tokens = tokenizer.tokenize(word)
print("Word:", word)
print("Sub-word Tokens:", tokens)
print("\nSENTIMENT ANALYSIS")
sentiment = pipeline("sentiment-analysis")
reviews = [
    "I really love this product.",
    "This movie is very bad.",
    "The service was excellent.",
    "I am not happy with the experience.",
    "Today is a wonderful day."
]
results = sentiment(reviews)
for i in range(len(reviews)):
    print("\nSentence:", reviews[i])
    print("Label:", results[i]["label"])
    print("Score:", round(results[i]["score"], 4))
print("\nNAMED ENTITY RECOGNITION")
ner = pipeline(
    "ner",
    aggregation_strategy="simple"
)
text = "Ravi from Yoho Technologies paid Rs. 45000 in Chennai on 12 March"
entities = ner(text)
for entity in entities:
    print(
        "Entity:", entity["word"],
        "| Type:", entity["entity_group"],
        "| Score:", round(entity["score"], 4)
    )
print("\nZERO-SHOT CLASSIFICATION")
classifier = pipeline("zero-shot-classification")
ticket = "I am unable to make payment using my credit card."
categories = ["Billing", "Technical", "Account"]
result = classifier(
    ticket,
    candidate_labels=categories
)
print("Ticket:", ticket)
print("\nPredicted Category:", result["labels"][0])
for label, score in zip(result["labels"], result["scores"]):
    print(label, ":", round(score, 4))
print("\nCONCEPTS")
print("1. AutoTokenizer converts text into tokens and IDs.")
print("2. Sub-word tokenization splits rare words into smaller pieces.")
print("3. Sentiment analysis identifies positive or negative text.")
print("4. NER identifies names, organizations, locations and dates.")
print("5. Zero-shot classification assigns text to given categories.")