"""Feature stage: text -> vectors.

Three representations, mirroring the course progression:
  * TF-IDF         — sparse, count-based (Module Lab 1)
  * GloVe average  — dense, pretrained (Module Lab 3)
  * padded indices — ordered sequences for RNN/Transformer (Module Lab 4/5)
"""
from jira_nlp.features.glove import GloveVectorizer, load_glove
from jira_nlp.features.sequence import SequenceEncoder
from jira_nlp.features.tfidf import build_tfidf

__all__ = ["GloveVectorizer", "load_glove", "SequenceEncoder", "build_tfidf"]
