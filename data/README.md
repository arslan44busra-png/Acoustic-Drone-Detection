# Data policy

## Candidate sources

- **DADS (Drone Audio Detection Samples):** [candidate Hugging Face dataset repository](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples) for drone and background/no-drone recordings. Confirm that this is the intended release, then review its license, labels, source manifest, and provenance before acquisition.
- **ESC-50:** [project repository and documentation](https://github.com/karolpiczak/ESC-50) for curated environmental sound classes. Confirm the selected release's license and which recordings are valid No Drone examples; document the mapping.
- **UrbanSound8K:** [dataset page](https://urbansounddataset.weebly.com/urbansound8k.html), which links to the dataset and publication. Confirm the release terms, label mapping, and suitability for the binary task before acquisition.

Record the exact repository/release revision, license, access date, and any label mapping in experiment notes. These links identify candidate sources; they do not replace reviewing the selected release's terms and provenance. Dataset downloads are intentionally not part of repository setup.

## Storage policy

Place original archives and recordings under `data/raw/`, processed audio/features under `data/processed/`, and split manifests under `data/splits/`. These directories are ignored by Git. Do not commit audio, dataset archives, derived feature arrays, credentials, or access tokens. Keep `data/README.md`, code, configuration, and small, non-sensitive metadata or result summaries in version control. Follow each dataset's terms for storage, redistribution, attribution, and publication.

## Leakage and provenance risks

Never split short segments from the same source recording across train, validation, and test partitions. Keep all segments from one recording—and, where metadata permits, one recording session, device, site, or source group—in a single partition. Fit any data-dependent normalization using training data only, then apply those statistics unchanged to validation/test data. Keep a fixed, documented test split out of model selection.

DADS may contain recordings, excerpts, or environmental backgrounds that overlap with ESC-50 or UrbanSound8K, or that derive from common public recordings. Similar or identical source audio can inflate evaluation scores even when filenames differ. Before combining datasets, compare available source metadata and use audio fingerprinting or similarity checks to identify duplicates and near-duplicates. Record source dataset and original recording identifiers in manifests, and group cross-dataset matches into the same split. If overlap cannot be ruled out, report the limitation and evaluate on a provenance-separated test set.

Dataset-specific label mapping must also be explicit: environmental datasets are not automatically valid No Drone examples, since they may contain aircraft, rotor-like sounds, or ambiguous background audio.
