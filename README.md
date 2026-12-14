# Replika Product Trust & Digital Intimacy

How do people describe an AI companion when the product changes? We combined digital ethnography and large-scale text analysis to track how one Reddit community discussed intimacy and feature restrictions.

## Research and evidence

The project used **993,492 cleaned posts and comments** from 2017–2026. A Python pipeline supported cleaning, temporal aggregation, BERTopic for exploratory themes, Word2Vec for related language, and multi-label dictionary matching. We reviewed candidate terms and manually validated the dictionary against coded examples. After refining ambiguous terms, **positive-class precision rose from 42.4% to 55.1%** between validation rounds. This is neither overall accuracy nor a measure of recall.

The analysis identifies patterns worth examining qualitatively. It does not represent every Replika user or establish that a specific product change caused the observed discourse. Quoting searchable text from a sensitive community would risk re-identification.

I handled the code, exploratory text analysis and integrated interpretation across topic modelling, embeddings and digital ethnography. Corpus and validation outcomes are shared research results.

## Run the public example

`python3 demo.py` runs offline with fictional product-feedback sentences. It demonstrates dictionary matching, aggregation and positive precision with transparent labels. The historical Reddit archive, dictionaries, annotations, author names and representative passages are excluded. BERTopic and Word2Vec describe the historical workflow; this small example does not train either model.
