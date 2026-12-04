# Vehicle sound classification

Tampere University · COMP.SGN.120 Audio Signal Processing

We chose **Option 1 (default)** for the course project. We will collect short recordings from two vehicle classes and investigate which audio features help a binary classifier distinguish between them.

## Developers

| Member | Name | Student ID |
| --- | --- | --- |
| Member 1 | Irfan Khan | 153218338 |
| Member 2 | Antti Metsämäki | 1510284369 |

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/recordings.csv` | One row per clip, including its Freesound ID, uploader, license, class, local path relative to `data/`, and dataset split. |
| `data/audio/` | Local recordings. Create this folder when collecting audio. |
| `data/processed/` | Local WAV conversions, normalized audio, and extracted features. |
| `src/` | Python source for the recording-to-results pipeline. |
| `report/` | Report, figures, and evaluation results selected for submission. |

## Course workflow

1. Choose two classes from tram, bus, car, motorcycle, and truck. Record 20–30 speech-free clips per class, 5–6 seconds each, from outside the vehicle as it passes or idles. Document the phone and microphone. Upload the recordings to Freesound and use the manifest to identify your own contributions and the shared clips used.
2. Convert the audio to WAV, normalize it, and analyze at least four audio features. Use representative examples to explain which features are worth taking forward.
3. Assign each uploader to exactly one of `train`, `validation`, or `test`. Use the same split when comparing feature choices. An existing implementation of a simple binary classifier is sufficient.
4. Evaluate on the held-out test set. Report overall accuracy and precision and recall for each vehicle class.
5. Submit `project_family_names.py`, one test signal for checking the script, and `project_family_names.pdf`, replacing `family_names` with the authors' surnames. Keep the report to four pages and cover the data, feature choices, model and split, results, challenges, and division of work. Include plots of dataset statistics and results.
