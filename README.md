# Music Recommender 🎧

A music recommendation project with a small **Streamlit website**. Choose songs
you enjoy and get up to ten recommendations based on historical listening patterns.

The main demo combines a **PyTorch autoencoder** with **co-listening recommendations**.
It uses the Echo Nest Taste Profile listening data and song metadata associated
with the Million Song Dataset. The full prepared catalogue contains **384,546 song IDs**
and histories from **1,019,318 users**.

## Try the local website

After starting the app, open **[http://localhost:8501](http://localhost:8501)**.
The equivalent address is **[http://127.0.0.1:8501](http://127.0.0.1:8501)**.

These addresses open the app running on **your own computer**. Start it using the
steps below before opening the link. A public online demo is not currently deployed.

### 1. Get the project

```bash
git clone https://github.com/nareavagyan/music-recommender.git
cd music-recommender
```

If GitHub requests authentication, sign in with an account that has access to the repository.

### 2. Obtain the saved model and prepared data

**The GitHub repository contains the source code, notebooks, and results. The large
datasets, prepared arrays, and trained model weights are excluded with `.gitignore`.**
Cloning the repository alone is therefore not enough to run the trained demo.

Ask the project author for the matching **prepared-data folder** and **saved inference
files**, and place them inside the cloned project like this:

```text
music-recommender/
├── improve_app.py
├── improve_ranker.py
├── requirements.txt
├── restart_data/
│   ├── manifest.json
│   ├── metadata.sqlite
│   ├── song_ids.json
│   ├── popularity.npy
│   ├── train_indptr.npy
│   ├── train_items.npy
│   ├── train_plays.npy
│   ├── validation_indptr.npy
│   ├── validation_items.npy
│   ├── validation_plays.npy
│   ├── test_indptr.npy
│   ├── test_items.npy
│   └── test_plays.npy
└── hybrid_improvement_v1/
    ├── selection.json
    └── serving.pt
```

Use the corresponding files together: the app checks that the model, data, and
ranking code match the saved selection. A downloadable inference bundle has not
yet been published in this repository. With these files installed, trying the
website does **not** require retraining the model or rerunning the notebooks.

### 3. Install the dependencies

Use Python **3.11 or newer**; the existing development environment uses Python
**3.14.7** and Streamlit **1.67.0**. The full-catalogue demo needs several GB of RAM.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -m venv .venv` and activate it in
PowerShell with `.venv\Scripts\Activate.ps1`, then run the same pip command.

### 4. Start the website

From the project folder, with the environment activated:

```bash
python -m streamlit run improve_app.py --server.address 127.0.0.1 --server.port 8501 -- --data restart_data --run hybrid_improvement_v1
```

Keep that terminal open and visit **[http://localhost:8501](http://localhost:8501)**.
The first load can take a little time while the saved model and listening data load.
Press **Ctrl+C** in the terminal to stop this manually started server.

### 5. Get recommendations

1. Type a song title or artist into **Search for a song or artist**.
2. Click matching songs to add them to **Your favourites**.
3. Choose **at least three songs**.
4. Click **Recommend ten songs**.
5. Read the ranked titles and artists; change your favourites to try another combination.

The app excludes the selected songs from its recommendations. It searches a
historical catalogue, so some newer songs may not be available. Recommendations
come from listening patterns; the app does not play music, analyse audio, or read lyrics.

## Automatic startup on the author's Mac

The project includes a VS Code folder-open task and `website_launcher.py`, which
start or reuse the saved website at **http://127.0.0.1:8501**. This setup requires
the model/data files above, a trusted project folder, and automatic tasks allowed
in VS Code. The included Mac launcher uses `/usr/local/bin/python3` and expects
the dependencies to be installed in that interpreter.

For a fresh installation or another operating system, use the manual virtual-environment
instructions above. See [WEBSITE_STARTUP.md](WEBSITE_STARTUP.md) for details of the
existing Mac setup and its log files.

## How the recommendation model works

- **Input:** a binary profile showing which songs were selected.
- **Neural model:** an autoencoder with layers
  `384546 → 128 → 64 → 128 → 384546` learns patterns in listening histories.
- **Co-listening:** recommends songs connected through users' shared listening histories.
- **Hybrid ranking:** the saved selection combines neural and co-listening ranks;
  the selected neural rank-fusion weight is 25%.
- **Display:** song metadata supplies titles and artists, with duplicate recordings
  and unsuitable metadata filtered for the interface.

## Main files

| File | Purpose |
| --- | --- |
| `improve_app.py` | Main Streamlit website for the selected hybrid recommender |
| `improve_ranker.py` | Shared ranking and display rules |
| `restart_network.py` | PyTorch autoencoder and checkpoint loading |
| `restart_neighbours.py` | Sparse co-listening calculations |
| `restart_prepare.py` | Prepare listening histories and metadata |
| `discovery_train.py` | Train/fine-tune using temporarily hidden training songs |
| `improve_compare.py` | Compare and select ranking methods using validation data |
| `03_music_recommender_restart.ipynb` | Main experiment notebook |
| `website_launcher.py` | Existing Mac background launcher with a fixed local address |

`app.py` and `recommender.py` belong to an earlier compact demo. The instructions
above use **`improve_app.py`**, the main full-catalogue website.

## If the website does not open

- **Missing model or data:** complete step 2; the required large files are not in GitHub.
- **Missing Python module:** activate `.venv` and install `requirements.txt` again.
- **Port 8501 already in use:** check whether the website is already running at the local link.
  To run a separate copy, change `--server.port 8501` to `--server.port 8502` and
  open `http://localhost:8502`.
- **Model/data/code mismatch:** obtain the matching inference files from the author.
  Keep the app's compatibility checks enabled.
