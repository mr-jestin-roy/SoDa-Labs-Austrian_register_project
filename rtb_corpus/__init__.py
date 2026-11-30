"""RTB 1942 (Reichstelefonbuch) surname corpus: frequencies, provenance and handwriting-aware candidates.
Independent of any one parish pipeline. See README.md."""
from .confusions import align, explainable
from .corpus import Candidate, RTBCorpus
from .phonetics import koelner_phonetik

__all__ = ["RTBCorpus", "Candidate", "align", "explainable", "koelner_phonetik"]
