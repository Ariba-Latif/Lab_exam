import nltk
from nltk import word_tokenize, pos_tag, ne_chunk
from preprocessing import ensure_nltk_resources

def analyze_text(text):
    ensure_nltk_resources()
    try:
        nltk.download("punkt_tab", quiet=True)
        nltk.download("punkt", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        nltk.download("maxent_ne_chunker_tab", quiet=True)
        nltk.download("words", quiet=True)
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        tree = ne_chunk(tagged)
        entities = []
        for node in tree:
            if hasattr(node, "label"):
                entity = " ".join(word for word, tag in node.leaves())
                entities.append((entity, node.label()))
        return tokens, tagged, entities
    except Exception as exc:
        return [], [], [("NER/POS resource issue", str(exc))]

if __name__ == "__main__":
    sample = "Apple CEO Tim Cook visited London on Monday."
    tokens, tags, entities = analyze_text(sample)
    print("Tokens:", tokens)
    print("POS tags:", tags)
    print("Named entities:", entities)
