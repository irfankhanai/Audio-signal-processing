# Vehicle sound classification

Tampere University · COMP.SGN.120 Audio Signal Processing

We chose **Option 1 (default)** for the course project. We will collect short recordings of cars and trams and investigate which audio features help a binary classifier distinguish between them.

## Developers

| Member | Name | Student ID |
| --- | --- | --- |
| Member 1 | Irfan Khan | 153218338 |
| Member 2 | Antti Metsämäki | 151066728 |

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/recordings.csv` | One row per clip, including its Freesound ID, uploader, license, class, local path relative to `data/`, and dataset split. |
| `data/audio/` | Local recordings. Create this folder when collecting audio. |
| `data/processed/` | Local WAV conversions, normalized audio, and extracted features. |
| `src/` | Python source for the recording-to-results pipeline. |
| `report/` | Report, figures, and evaluation results selected for submission. |

## Five milestones

1. **Define the experiment (done).** Compare car and tram recordings. Ask which features describe a difference that we can hear or see. Keep one row per clip and keep each Freesound uploader in a single split.
2. **Prepare the recordings (in progress).** Collect 20–30 speech-free clips per class from outside passing or idling vehicles. Note the phone and microphone. Upload your recordings to Freesound and list their IDs and usernames. Use the shared course dataset for additional uploaders. Prepare a 5–6 second WAV per row, fill in the license and split, then run the check below. The manifest currently has only its header.
3. **Explain four features.** Use representative training clips to compare RMS (level relative to the clip peak), zero-crossing rate (sign changes), spectral centroid (brightness), and MFCCs (spectral envelope). The extractor already summarizes each across frames with a mean and standard deviation. Plot examples and explain overlap between classes before choosing features.
4. **Evaluate one classifier.** The existing SVM is a starting point. Use training and validation uploaders to choose features, then evaluate once on held-out uploaders. Report accuracy and per-class precision and recall with a confusion matrix. Explain a representative error.
5. **Write and package.** Submit the Python script and PDF as `project_family_names` with the appropriate extensions and surnames, plus one test signal. Explain collection, feature choices, split, model, results, limitations, and each member's contribution.

## Check the dataset

Install the dependencies with `python -m pip install -r requirements.txt`. From the repository root, run `python src/recordings.py`. It checks the manifest, verifies WAV durations, detects repeated file paths and Freesound IDs, and prints car/tram counts by split. Listen to clips to confirm the vehicle label and absence of speech. At least three uploaders are needed for disjoint training, validation and test sets.

## Report requirements

Moodle gives 5 points for implementation and evaluation and 5 for the report. Use exactly four pages, with the title and authors in the first-page header. Use justified Arial 11 body text, bold Arial 12 section headings and 2.5 cm margins. Include a results table and discuss each original figure with a caption, labeled axes and readable ticks. The deadline is **15 December 2026 at 23:59**. [Course Moodle](https://moodle.tuni.fi/course/view.php?id=63179)
