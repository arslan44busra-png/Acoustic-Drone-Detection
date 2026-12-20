# Acoustic Drone Detection

An academic research project for binary **Drone / No Drone** classification from environmental audio. The project is developed by **Büşra Arslan** and **Yağmur Damla Kara** using a focused, single-owner workflow to keep implementation fast and reproducible.

## Research scope

The study evaluates DADS, ESC-50, and UrbanSound8K. The signal-processing baseline uses mono audio at 16 kHz, fixed 0.5-second segments, STFT power or Log-Mel spectrograms, and train-only Z-score normalization. A lightweight convolutional neural network (CNN) will be implemented from scratch in PyTorch. No pretrained model or transfer learning is in scope. Data preparation and training run on Google Colab; local development and the Streamlit demonstration target Windows with VS Code.

No model performance has been measured.

## Pipeline

- `src/drone_detection/preprocessing.py`: SoundFile loading, mono conversion, resampling, fixed-length crops and invalid-audio checks.
- `src/drone_detection/features.py`: STFT power, Log-Mel, train-only per-frequency Z-score statistics and config-keyed disk cache.
- `src/drone_detection/splits.py`: group-aware split assignment and JSONL manifests.
- `src/drone_detection/dataset.py`: cached PyTorch Dataset and train/validation/test DataLoaders.
- `src/drone_detection/data_preparation.py`: streaming DADS validation, balanced subset sampling, audio audits, split manifests, and train-only normalization helpers.
- `src/drone_detection/augmentation.py`: optional waveform and SpecAugment transforms.
- `src/drone_detection/model.py`: scratch-built DroneNetCNN for STFT and Log-Mel inputs.
- `src/drone_detection/training.py`: PyTorch BCEWithLogitsLoss/AdamW training, validation F1 checkpointing, CSV history, and resume support.
- `src/drone_detection/evaluation.py`: classification metrics, confusion matrix/ROC/PR plots, model size and CPU latency evaluation.
- `src/drone_detection/analysis.py`: manifest audit CSV/JSON and waveform/spectrogram PNG output.
- `configs/baseline.yaml`: editable data, audio, feature, split, training, and augmentation presets.
- `notebooks/01_data_preparation.ipynb`: Colab data preparation workflow.
- `notebooks/02_model_training.ipynb`: Colab smoke and full model training workflow.
- `notebooks/03_evaluation.ipynb`: validation-only experiment selection and independent test reporting in Colab.

## Requirements and installation

Python 3.12 is required. On Windows, reuse an existing project `.venv`; otherwise create one:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The project declares one PyTorch/torchaudio release family. A standard Windows pip installation uses CPU wheels; CUDA is not needed locally. The Colab notebook checks the preinstalled torch/torchaudio and GPU state and does not replace PyTorch. Audio uses `Audio(decode=False)` and SoundFile, so decoding does not depend on torchcodec.

Run local synthetic checks with `python -m pytest -q`. The model uses 16, 32, and 64 convolution filters, global average pooling, dropout 0.3, and one binary logit; it is initialized from scratch and has fewer than 100,000 trainable parameters. Training uses BCEWithLogitsLoss, AdamW at 0.001, batch size 64, up to 30 epochs, early stopping patience 5, and validation F1 for checkpoint selection.

For Colab training, first finish `notebooks/01_data_preparation.ipynb` for the desired `smoke` or `full` run. Open `notebooks/02_model_training.ipynb`, mount Drive, run with `SMOKE_TEST = True` for the small training smoke check, then set it to `False` for full training. Training reads split manifests, feature cache, and matching train-only normalization statistics from `/content/drive/MyDrive/Acoustic-Drone-Detection/`. It writes the resumable checkpoint, best weights, CSV history, and training curves under `results/training/dads/{smoke,full}/`. Validation F1 selects weights; test manifests are not passed into model selection or training.

## Dataset and leakage notes

The selected DADS repository has one `train` split and `audio` and `label` columns. Its published card reports 180,320 examples (16,729 label 0; 163,591 label 1), MIT at the repository level, and standardized 16 kHz mono WAV. These are upstream card values, not a local audit. The card lists ESC-50 and UrbanSound8K as contributing No-Drone sources, so they are not independent holdout sets after training on DADS unless overlaps are excluded. See [data/README.md](data/README.md).

DADS documents no recording/session identifier. The preparation module groups exact decoded-waveform hashes before splitting; hashes do not detect excerpts, re-encodings, or shared provenance. Test manifests must remain outside training and hyperparameter selection.

## Colab workflow

1. Open `notebooks/01_data_preparation.ipynb` in Colab.
2. Run all cells once with `SMOKE_TEST = True` (20 records per class); check the split manifests, figures, normalization file, and DataLoader batch.
3. Set `SMOKE_TEST = False` and rerun all cells for the configured 5,000 records per class. Change `data.samples_per_class` in `configs/baseline.yaml` to adjust the target.
4. Drive mounts at `/content/drive/MyDrive/Acoustic-Drone-Detection/`. The notebook clones or fast-forward pulls the repository, preserves Colab's torch/torchaudio installation, streams DADS with `Audio(decode=False)`, and saves audio, manifests, feature cache, train-only statistics, and reports under separate `smoke` and `full` folders.
5. Review `source_analysis.json` and the report scopes. The preparation module scans the stream for class, duration, sample-rate, invalid-recording, and duplicate statistics; the notebook also records Hugging Face card metadata separately.

The sampler writes periodic Drive checkpoints and resumes from the saved stream offset; completed manifests, WAVs, segments, features, and normalization statistics are reused. Full mode makes one streaming pass over the source to calculate source-wide statistics and maintain a class-balanced reservoir; smoke mode scans at most 20,000 shuffled rows. Feature cache keys include audio content and feature configuration. The source contains no recording/session ID; exact waveform hashes cannot detect excerpts, re-encodes, or related sessions. The preparation notebook does not train a model or measure performance. The separate training notebook records measured metrics only when run in Colab.

## Evaluation in Colab

After training candidate Log-Mel, STFT, or augmentation experiments, open `notebooks/03_evaluation.ipynb`. Add each trained candidate with its weights and matching training normalizer. The notebook selects by validation F1 only, then evaluates the selected model on the independent test manifest. Metrics JSON/CSV and confusion matrix, ROC, and Precision-Recall PNG files are written under `results/evaluation/dads/{smoke,full}/`. CPU latency and parameter count are measured; weight file size is included when a path is supplied.


## Yerel Streamlit demosu

Model a??rl?klar? ve e?itimde kullan?lan normalizasyon dosyas? haz?r oldu?unda ikisini yerel makineye kopyalay?n. `.venv` etkinle?tirildikten sonra uygulamay? ba?lat?n:

```powershell
python -m pip install streamlit
python -m streamlit run app/streamlit_app.py
```

Uygulamada sol panelden a??rl?k ve normalizasyon dosyalar?n?n yollar?n?, ayr?ca e?itimde kullan?lan Log-Mel veya STFT t?r?n? se?in. Ses dosyas? y?kleyerek kayd? dinleyebilir, dalga bi?imi ve Log-Mel grafi?ini g?rebilir ve CPU ?zerinde segment/dosya tahminlerini ?al??t?rabilirsiniz. Hen?z model dosyalar? yoksa uygulama tahmin ?retmeden a??klay?c? bir uyar? g?sterir.
