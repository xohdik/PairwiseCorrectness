# Lexical baselines

[Length only](length_only.py) and [directional TF-IDF](tfidf_directional.py) use paired inputs. To check the vocabulary boundary and the effect of reversing candidate order, install NumPy and scikit-learn and run the following from the repository root.

~~~bash
python baselines/tfidf_directional.py --self-test
~~~

The [matched solution runner](../reproduction/donors/README.md) builds the four training conditions for the TF-IDF comparisons in Table 2.
