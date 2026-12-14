# Replika Product Trust & Digital Intimacy

How do people describe an AI companion when the product changes? We combined digital ethnography and large-scale text analysis to track how one Reddit community discussed intimacy and feature restrictions.

## Research and evidence

The project used **993,492 cleaned posts and comments** from 2017–2026. A Python pipeline supported cleaning, temporal aggregation, BERTopic for exploratory themes, Word2Vec for related language, and multi-label dictionary matching. We reviewed candidate terms and manually validated the dictionary against coded examples. After refining ambiguous terms, **positive-class precision rose from 42.4% to 55.1%** between validation rounds. This is neither overall accuracy nor a measure of recall.

The analysis identifies patterns worth examining qualitatively. It does not represent every Replika user or establish that a specific product change caused the observed discourse. Quoting searchable text from a sensitive community would risk re-identification.

I handled the code, exploratory text analysis and integrated interpretation across topic modelling, embeddings and digital ethnography. Corpus and validation outcomes are shared research results.

## Technical walkthrough

The notebooks distinguish exploratory modelling from corpus-wide measurement. The preprocessing path assembles post titles and bodies, keeps comments separate, strips URLs and whitespace, drops empty or removed text and uses a five-word minimum for classification. The topic-model branch used a stricter 20-word minimum.

```mermaid
flowchart LR
    A[Permitted local posts and comments] --> B[Normalise and filter]
    B --> C[TF-IDF and SVD]
    C --> D[UMAP and HDBSCAN within BERTopic]
    B --> E[Skip-gram Word2Vec]
    D --> F[Close reading and candidate themes]
    E --> F
    F --> G[Reviewed phrase dictionary]
    G --> H[Chunked multi-label matching]
    H --> I[Yearly prevalence]
    H --> J[Manual review of predicted positives]
    J --> G
```

[topic_models.py](topic_models.py) preserves the research notebook's TF-IDF settings (5,000 features, minimum document frequency 3), 50-dimensional SVD where the vocabulary allows it, L2 normalisation, cosine UMAP, HDBSCAN and c-TF-IDF topic representations. It fits on a seeded sample of up to 1,000 documents, then transforms held-out batches with the same fitted objects. The study also explored a full-corpus notebook variant. The Word2Vec branch uses 100-dimensional skip-gram embeddings, a five-word context window, minimum count 3 and cosine neighbours of qualitative seeds. Averaging neighbour scores across seeds creates candidates for review rather than automatic labels.

[measurement.py](measurement.py) preserves the separate dictionary stage from the classification appendix: escaped, word-boundary-aware phrases, an independent binary decision for each category, annual denominators and precision on manually annotated predicted positives. The public adapter drops document fields that are unnecessary for aggregate measurement and reports data at theme/year level. It does not publish corpus IDs, salted or unsalted author hashes, passages or URLs. The classification export did not cover reviewed negatives, so precision cannot be used to infer recall.

### Historical results by theme

![Theme prevalence from the research report](theme-prevalence.svg)

These are whole-corpus counts from Table 1, available as [CSV](theme_prevalence.csv). A document may contribute to several themes. The report's time-series analysis found a sharp 2023 peak in the sexual-content category and increasing visibility of avatar personalisation. The annual point estimates are not distributed here. The trend endpoint computes new annual values for a permitted corpus rather than reading a prepared plot. Multi-label matches may reflect discussion of a product change rather than lived experiences. Ambiguous phrases and overlapping categories remained important error sources after refinement.

### Run with permitted data

Install `python3 -m pip install -r requirements.txt`. Run `python3 measurement.py local.jsonl reviewed_dictionary.json --annotations manual_review.csv`. The JSONL uses `created_utc` (Unix seconds), optional `id` and `source_type`, and either `title`/`selftext` or `body`. The dictionary maps a theme to phrases. The optional CSV uses `round,theme,manual_target_category` with a binary manual decision on a predicted positive.

To explore a permitted corpus in a notebook, import `prepare` and `topic_batches`, then pass the prepared DataFrame to the latter. It yields batches with topic labels. Import `word2vec_neighbours` to derive ranked candidate terms. This step fits models on local input and was not rerun on historical data for this release. Original Reddit data, fitted models, annotations and searchable representative documents are withheld. The small no-dependency example above remains as a smoke test only.

## Run the public example

`python3 demo.py` runs offline with fictional product-feedback sentences. It demonstrates dictionary matching, aggregation and positive precision with transparent labels. The historical Reddit archive, dictionaries, annotations, author names and representative passages are excluded. BERTopic and Word2Vec describe the historical workflow; this small example does not train either model.
