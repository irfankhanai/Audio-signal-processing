# Vehicle sound classification

Tampere University · COMP.SGN.120 Audio Signal Processing

We chose **Option 1 (default)** for the course project. We will collect short recordings of cars and trams and investigate which audio features help a binary classifier distinguish between them.

## Developers

| Member | Name | Student ID |
| --- | --- | --- |
| Member 1 | Irfan Khan | 153218338 |
| Member 2 | Antti Metsämäki | 151066728 |

## Run the project

Use Python 3.12 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python project_khan_metsamaki.py sample/car_657153.wav
python project_khan_metsamaki.py --download
```

The sample command uses the saved model and prints a prediction with the contribution of every input feature to the tram log-odds. The download command restores the evaluation dataset as WAVs under `data/audio/` and regenerates `results/`. If the WAVs already exist, run the script with no arguments to repeat the evaluation. The original SVM experiment is in `src/evalute_model.py`.

## Data and method

`data/recordings.csv` lists the Freesound ID, uploader, license, class, split and preview URL for 135 recordings from the shared Moodle course dataset. We used up to ten eligible clips from each selected uploader's car and tram packs, ordered by Freesound ID among the eligible clips visible on the pack page. Each decoded high-quality MP3 preview lasts 5–6 seconds. The WAV conversion preserves the decoded audio for local processing. The dataset uses CC0 recordings from other course contributors. Team-owned recordings, recording-device details, and a clip-by-clip speech audit are still unverified.

| Split | Uploaders | Cars | Trams |
| --- | ---: | ---: | ---: |
| Training | 4 | 36 | 37 |
| Validation | 2 | 20 | 9 |
| Test | 2 | 13 | 20 |

The script converts audio to mono at 22,050 Hz and peak-normalizes each clip. It summarizes RMS, zero-crossing rate, spectral centroid and 13 MFCCs with a mean and standard deviation across frames. Standardization and logistic regression are fitted on training data. We compare the four families individually and together using validation balanced accuracy, then score the selected model on the held-out uploaders.

## Results

| Validation input | Balanced accuracy |
| --- | ---: |
| RMS | 83.9% |
| Zero-crossing rate | 64.4% |
| Spectral centroid | 69.4% |
| MFCC | **95.0%** |
| All four | 92.5% |

[Training feature figure](results/training_features.png) shows that cars tend to have higher zero-crossing rates and spectral centroids, while trams tend to have higher RMS relative to their own peak. The class distributions overlap. MFCC profiles differ visibly around coefficient 2, and the MFCC family scored highest on validation. The coefficients summarize the spectral envelope. Their individual model contributions can be inspected with the sample command.

The selected model correctly classified 32 of 33 test clips (**97.0% accuracy**). The one error was [Freesound clip 657157](https://freesound.org/s/657157/), a car predicted as a tram. The test set contains only two uploaders, so the score describes this particular split.

| Test class | Precision | Recall |
| --- | ---: | ---: |
| Car | 100.0% | 92.3% |
| Tram | 95.2% | 100.0% |

### Held-out test confusion matrix

| Actual class | Predicted car | Predicted tram |
| --- | ---: | ---: |
| Car | 12 | 1 |
| Tram | 0 | 20 |

See [metrics.json](results/metrics.json) for the confusion matrix and full metrics and [model.json](results/model.json) for the scaler and model coefficients.

## Submission files

Use `project_khan_metsamaki.py` with `src/feature_extraction.py`, `src/recordings.py`, `requirements.txt`, `results/model.json` and the single test signal `sample/car_657153.wav`. The test signal is a WAV converted from the CC0 preview of [Freesound clip 657153 by vhaavisto](https://freesound.org/s/657153/). The four-page report is prepared separately.
