"""Load the MERFISH single-cell atlas."""
from iblatlas.genomics import merfish

df_cells, df_classes, df_subclasses, df_supertypes, df_clusters, _, df_neurotransmitters = merfish.load()
