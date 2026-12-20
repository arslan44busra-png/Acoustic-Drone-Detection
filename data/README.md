# Data sources and handling

## Verified DADS source metadata

The selected source is [geronimobasso/drone-audio-detection-samples](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples). Its card documents one `train` split and features `audio` (Audio) and `label` (ClassLabel 0/1); it does not document duration, source-dataset, recording, or session columns. The card reports 180,320 examples: 16,729 No Drone (0) and 163,591 Drone (1). It describes mono, 16 kHz, 16-bit PCM WAV, with lengths from 0.5 seconds to several minutes. These are upstream card values; this repository has not independently scanned the audio.

The repository card declares MIT but also warns that source material has varying licenses. Review upstream terms per source; the repository tag does not override them. DADS names the following contributors:

- Drone positives: [Drone Audio Dataset](https://github.com/saraalemadi/DroneAudioDataset), [SPCup19 Egonoise](http://dregon.inria.fr/datasets/the-spcup19-egonoise-dataset/), [DREGON](http://dregon.inria.fr/datasets/dregon/), [DroneNoise Database](https://salford.figshare.com/articles/dataset/DroneNoise_Database/22133411), AUDROK, and a drone-fault dataset.
- No-Drone: [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html), TUT Acoustic Scenes 2017, [ESC-50](https://github.com/karolpiczak/ESC-50), and DNC.

ESC-50 and UrbanSound8K are therefore likely direct or derivative overlaps with DADS. Do not treat them as independent test sets after training on DADS without source-provenance exclusion. Neither will be downloaded in this preparation stage.

## Colab acquisition and resume

The notebook uses `datasets` streaming on Colab and casts the audio column to `Audio(decode=False)`, then decodes each row with SoundFile. The preparation module scans rows individually to audit invalid/duplicate rows and reservoir-sample each class without retaining the corpus in RAM. Full mode scans the source once; smoke mode scans at most 20,000 shuffled rows. Only selected mono/resampled full recordings are kept on Drive; the full parquet corpus is never extracted there. Partial scan state is checkpointed every 5,000 rows and resumes from the saved stream offset for the same pinned revision and config.

The full-mode target is 5,000 unique valid recordings per class. `data.samples_per_class` changes the quota; `data.smoke_samples_per_class` is 20. The notebook starts in smoke mode; switch `SMOKE_TEST` to `False` for the full source pass. Run smoke and full modes in separate Drive folders. Reruns reuse valid manifests, audio segments, feature cache entries, and train-only normalization statistics; the Hugging Face revision is part of the preparation/cache identity.

## Drive layout

Under `/content/drive/MyDrive/Acoustic-Drone-Detection/`:

- `data/raw/dads/{smoke,full}/`: selected full mono/resampled WAV recordings, balanced manifest, resumable scan state, and source summary.
- `data/splits/dads/{smoke,full}/`: train/validation/test manifests (70/15/15).
- `data/processed/dads/segments/{smoke,full}/`: at most one fixed-length segment per recording, created after split assignment.
- `data/processed/dads/features/{smoke,full}/`: config-keyed NumPy cache and train-only normalization statistics.
- `results/metrics/dads/{smoke,full}/`: source/subset analyses and split summary.
- `results/figures/dads/{smoke,full}/`: waveform, STFT, and Log-Mel PNGs.

Audio, processed files, and caches are ignored by Git. Small, non-sensitive summaries may be reviewed and committed.

## Leakage and sample statistics

No reliable source recording/session identifier is in the documented DADS schema. SHA-256 hashes of decoded mono waveform samples and their sample rates are used as group keys, preventing exact decoded-waveform matches from crossing splits. Hashes do **not** detect excerpts, re-encodings, related sessions, or shared recordings; reports state this limitation. Source-disjoint evaluation requires additional provenance or near-duplicate analysis.

Each source contributes at most one deterministic random crop, limiting long-recording overrepresentation. Clips shorter than the minimum valid fraction are rejected rather than padded with mostly silence. Complete recordings are assigned to splits before deterministic 0.5-second segments are created; validation/test remain unaugmented; normalization uses train features only.

Full mode reads the complete source stream to produce unbiased per-class reservoir samples and source-wide validity, duration, sample-rate, and exact-duplicate statistics; source audio is decoded row by row and is never retained wholesale in RAM. Smoke mode shuffles and scans at most 20,000 rows, so its source statistics are explicitly limited. Upstream card counts are documented separately from observed scan results.
