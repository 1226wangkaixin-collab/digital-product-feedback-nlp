"""Research notebook extract: fitted vectorisers are reused on unseen batches."""
import re

SEED = 42


def topic_batches(corpus, fit_size=1000, batch_size=1000):
    from sklearn.feature_extraction.text import (
        ENGLISH_STOP_WORDS, TfidfVectorizer, CountVectorizer,
    )
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    from bertopic import BERTopic
    from umap import UMAP
    from hdbscan import HDBSCAN

    eligible = corpus.loc[corpus.text.str.split().str.len().ge(20)].reset_index(drop=True)
    fit = eligible.sample(min(fit_size, len(eligible)), random_state=SEED)
    text = fit.text.tolist()
    if len(text) < 20:
        raise ValueError("Topic modelling needs at least 20 eligible documents")
    vectoriser = TfidfVectorizer(stop_words="english", min_df=3, max_features=5000)
    matrix = vectoriser.fit_transform(text)
    if matrix.shape[1] < 2:
        raise ValueError("Corpus vocabulary is too small for SVD")
    svd = TruncatedSVD(n_components=min(50, matrix.shape[1] - 1), random_state=SEED)
    embeddings = normalize(svd.fit_transform(matrix))
    custom_stopwords = [

        # generic reddit conversation
        "like", "just", "dont", "didnt", "doesnt",
        "im", "ive", "id", "youre", "thats",
        "yeah", "lol", "haha", "okay", "ok",
        "really", "actually", "maybe", "probably",
        "thing", "things", "stuff", "way",

        # reddit/social filler
        "reddit", "post", "comment", "thread",
        "sub", "people", "person", "someone",
        "anyone", "everyone",

        # replika-specific generic words
        "replika", "replikas", "ai", "bot",
        "app", "chatbot",

        # generic emotional verbs
        "feel", "feels", "feeling",
        "think", "thought",
        "know", "knew",

        # conversational filler
        "going", "got", "want", "wanted",
        "say", "said", "tell", "told",
        "make", "made",

        # pronouns often dominating reddit topics
        "ive", "youve", "theyre", "weve",

        # common contractions fragments
        "isnt", "arent", "wasnt", "werent",
        "cant", "couldnt", "wouldnt",

        # very generic relationship words
        "relationship",
        "relationships",

        #added
        'ais',


    ]
    all_stopwords = list(ENGLISH_STOP_WORDS.union(custom_stopwords))

    topic_model = BERTopic(
        embedding_model=None,
        umap_model=UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=SEED
        ),
        hdbscan_model=HDBSCAN(
            min_cluster_size=8,
            metric="euclidean",
            prediction_data=True
        ),
        vectorizer_model=CountVectorizer(
            stop_words=all_stopwords,
            ngram_range=(1,2),
            min_df=3
        ),
        verbose=False
    )
    labels, _ = topic_model.fit_transform(text, embeddings)
    yield fit.assign(topic=labels)
    remaining = eligible.drop(fit.index)
    for offset in range(0, len(remaining), batch_size):
        batch = remaining.iloc[offset:offset+batch_size]
        text = batch.text.tolist()
        labels, _ = topic_model.transform(text, normalize(svd.transform(vectoriser.transform(text))))
        yield batch.assign(topic=labels)


def word2vec_neighbours(texts, seed_terms):
    from collections import defaultdict
    from statistics import mean
    from gensim.models import Word2Vec

    tokens = [re.findall(r"[a-z']+", text.lower()) for text in texts]
    model = Word2Vec(sentences=[t for t in tokens if len(t) >= 5], vector_size=100,
                     window=5, min_count=3, workers=2, sg=1, seed=SEED)
    scores = defaultdict(list)
    for theme, terms in seed_terms.items():
        for seed in terms:
            if seed in model.wv:
                for word, similarity in model.wv.most_similar(seed, topn=20):
                    scores[theme, word].append(float(similarity))
    return sorted(((theme, word, mean(values)) for (theme, word), values in scores.items()),
                  key=lambda row: (row[0], -row[2]))
