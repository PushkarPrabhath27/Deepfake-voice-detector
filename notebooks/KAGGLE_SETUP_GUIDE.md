# 📘 Kaggle Setup Guide — DeepFake Voice Detection Phase 1

## What is Kaggle and why use it?
Kaggle gives you **FREE GPU compute** (P100 or T4) with 30 GPU-hours/week.
You do NOT download datasets to your laptop — everything lives on Kaggle's servers.

---

## STEP 1 — Create a Kaggle Account
Go to **[kaggle.com](https://kaggle.com)** → Sign Up (free).
Verify your phone number (required to enable GPU and internet access).

---

## STEP 2 — Upload This Notebook to Kaggle

1. Go to **kaggle.com/code**
2. Click **"New Notebook"** (top right, blue button)
3. In the new notebook editor, click **File → Import Notebook**
4. Upload the file: `notebooks/kaggle_phase1_data_pipeline.ipynb`
5. The notebook opens with all cells ready to run

---

## STEP 3 — Add the Datasets (NO DOWNLOAD NEEDED)

Datasets on Kaggle are hosted on their servers.
You just "add" them to your notebook — they mount instantly.

### How to add a dataset:
1. In your notebook editor, look at the **right sidebar**
2. Click **"+ Add Data"** (or the "Add data" icon at the top right)
3. A search panel slides open
4. Type the dataset name in the search box
5. Click the dataset → then click **"Add"**
6. Done — it appears at `/kaggle/input/[dataset-name]/`

### Dataset 1 — WaveFake
- **Search:** `wavefake ljspeech`
- **Select:** "WaveFake and LJSpeech" by user **birdy654**
- **Direct URL:** kaggle.com/datasets/birdy654/wavefake-and-ljspeech
- **Size:** ~35 GB (mounts in seconds, no download to your laptop)
- **Mounts at:** `/kaggle/input/wavefake-and-ljspeech/`

**WaveFake directory structure after mounting:**
```
/kaggle/input/wavefake-and-ljspeech/
├── LJSpeech-1.1/
│   └── wavs/                    ← 13,100 REAL speech files (.wav)
└── generated_audio/
    ├── full_band_melgan/        ← Fake (vocoder 1)
    ├── hifiGAN/                 ← Fake (vocoder 2)
    ├── melgan/                  ← Fake (vocoder 3)
    ├── melgan_large/            ← Fake (vocoder 4)
    ├── multi_band_melgan/       ← Fake (vocoder 5)
    ├── parallel_wavegan/        ← Fake (vocoder 6)
    └── waveglow/                ← Fake (vocoder 7)
```

### Dataset 2 — ASVspoof 2019 LA
- **Search:** `asvspoof 2019 LA logical`
- **Select:** "ASVspoof 2019 Dataset" by user **awsaf49**
- **Direct URL:** kaggle.com/datasets/awsaf49/asvpoof-2019-dataset
- **Size:** ~14 GB
- **Mounts at:** `/kaggle/input/asvpoof-2019-dataset/`

**ASVspoof 2019 LA directory structure after mounting:**
```
/kaggle/input/asvpoof-2019-dataset/
└── LA/
    ├── ASVspoof2019_LA_train/
    │   └── flac/                ← 25,380 files (2,580 real + 22,800 fake)
    ├── ASVspoof2019_LA_dev/
    │   └── flac/                ← Dev/validation set
    ├── ASVspoof2019_LA_eval/
    │   └── flac/                ← Evaluation/test set
    └── ASVspoof2019_LA_cm_protocols/
        ├── ASVspoof2019.LA.cm.train.trn.txt   ← Labels + speaker IDs
        ├── ASVspoof2019.LA.cm.dev.trl.txt
        └── ASVspoof2019.LA.cm.eval.trl.txt
```

> **If the dataset slug is slightly different:** After adding it,
> run `!ls /kaggle/input/` in a cell to see the exact folder name,
> then update `ASVSPOOF_ROOT` in the CONFIG cell.

---

## STEP 4 — Enable GPU and Internet

1. In your notebook editor, click **"Settings"** (right sidebar, gear icon)
2. Under **Accelerator**, select **GPU P100** or **T4 x2**
3. Under **Internet**, toggle **"Internet"** to ON
4. Click Save

> GPU is needed for the fast spectrogram pre-extraction step.
> Internet is needed to install nnAudio (GPU-compatible CQT).

---

## STEP 5 — Run the Notebook

Click **"Run All"** (top menu → Run → Run All) or press **Shift+Enter** on each cell.

**Expected runtime:** 45–90 minutes (depending on GPU type and dataset size)

---

## STEP 6 — Save Outputs as a Kaggle Dataset

After the notebook finishes, the manifests are in `/kaggle/working/`.
To use them in Phase 2 (training notebook):

1. Click the **"Output"** tab in the right sidebar
2. You'll see your output files listed
3. Click **"New Dataset"** → this packages `/kaggle/working/` as a dataset
4. Name it: `deepfake-detector-phase1-manifests`
5. Make it **Private** → Publish
6. In Phase 2 notebook: Add this dataset → it mounts at
   `/kaggle/input/deepfake-detector-phase1-manifests/`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Dataset not found by search | Try alternative search terms or check kaggle.com/datasets directly |
| `/kaggle/input/wavefake-and-ljspeech` doesn't exist | Run `!ls /kaggle/input/` to see actual mount path, update CONFIG |
| `ModuleNotFoundError: nnAudio` | The install cell didn't run — run Cell 1 first |
| Codec test fails for `amr_nb` or `gsm` | Run `!apt-get install -y libavcodec-extra` manually in a cell |
| Out of disk space | Set `SAMPLE_FRACTION: 0.5` in CONFIG to use 50% of data |
| Session crashes | Reduce `BATCH_SIZE` in CONFIG from 64 to 32 |
