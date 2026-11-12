# Video iteration retention

Keep only the latest successful video iteration in `build/media/`.
Render into a new run directory, validate both masters, then deliver to
`build/media/<run>/site/` using `media.delivery`. The delivery CLI automatically
removes superseded MP4s and capture directories after checking the new delivery
hashes. Both master captures must belong to the same run.

For manual cleanup, use `just media-clean --keep build/media/<run> --apply`.
`build/media/latest/site/` points to the retained delivery. Preserve scientific
inputs, runtime environments, asset provenance and audit reports. Do not retain
old video versions or create archives of them. A failed iteration must leave the
last successful delivery available.
