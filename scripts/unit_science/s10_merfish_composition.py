"""MERFISH class composition of the 200 um voxel of every unit (independent of the unit model).

Writes ``m_class.npy`` ([N, n_classes], denoised class densities at each unit of ``units.pqt``) and
``m_class_names.npy`` (the class of each column), the inputs of the latent-class model (s13).
"""
import numpy as np

from _common import DATA, composition_at, units

df = units()
m, tab = composition_at(df[["x", "y", "z"]].to_numpy(), "class")
np.save(DATA / "m_class.npy", m.astype(np.float32))
np.save(DATA / "m_class_names.npy", tab["name"].to_numpy().astype(str))
print("MERFISH class composition", m.shape)
