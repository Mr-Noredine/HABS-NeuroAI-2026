# HABS Neuro-AI Hackathon

**Build advanced AI models on real EEG data and contribute to the next generation of neurotechnology.**

Université Paris-Saclay · 2–30 November 2026 · [hackathon.habs.ai](https://hackathon.habs.ai/)

La version principale est maintenant le pipeline modulaire **HABS v3** :
extraction temporelle PREPROCESSED, ridge EEG/multimodal, règles apprises,
exceptions et point fixe NOESIS. Le profil GPU lit tous les participants et
essais admissibles et vise les douze émotions. Configuration :
[`configs/full_clean.json`](configs/full_clean.json) ; architecture et limites :
[`docs/architecture/HABS_V3.md`](docs/architecture/HABS_V3.md).

```bash
python process.py --data sample --out out/sample_v3
python process.py --data data --out out/v3 --config configs/full_clean.json
python process.py --legacy --data data --out out/historical
python -m unittest discover -s tests -q
```

Le workflow **HABS** vérifie les tests et l'archive du commit sur le sample avant
de soumettre. Lancement GPU manuel, ou push sur `main` d'un commit dont le
message commence explicitement par `HABS RUN: `. Les autres pushes ne lancent
que les vérifications. Les graphes et résultats de chaque pli, ainsi que le
graphe final de déploiement, sont conservés dans le répertoire de sortie HABS.

You write `process.py`. Run it on your own machine against data you download, or
send it to one of our H100s when you want one. **The GPU is optional** — a lot of
good work in this hackathon will never need it.

---

## 0 · Three accounts

All free, all quick. Make them before anything else.

|   |   |
| - | - |
| [**GitHub**](https://github.com/signup) | Your team's code lives here, and it is what a GPU run is authorised against. |
| [**Hugging Face**](https://huggingface.co/join) | Where you download the dataset from. |
| [**Slack**](https://join.slack.com/t/habshackathon-pmd8697/shared_invite/zt-4ey1iblfn-pGBe0yROKQY0oAKBvCcn3w) | Mentors, announcements, and where your team key comes back. |

## 1 · Setup, once

|   |   |
| - | - |
| **Copy this repo** | **Use this template** → *Create a new repository*. Call it anything, public or private. |
| **Join Slack** | [**habshackathon.slack.com**](https://join.slack.com/t/habshackathon-pmd8697/shared_invite/zt-4ey1iblfn-pGBe0yROKQY0oAKBvCcn3w) — mentors, announcements and everyone else are there. |
| **DM `@HABS Bot` your repo** | Send your repo link, or `your-name/your-repo`. One message per team. Your **team key** and **results link** come back in that DM. Tell us even if you never plan to use a GPU: it is also how we know where your results belong. |
| **Paste the key** | In [`.github/workflows/submit.yml`](.github/workflows/submit.yml), replace `PASTE-YOUR-TEAM-KEY-HERE`, keeping the quotes. Only needed for GPU runs. |

> **Do not rename or move the repository afterwards.** Your key is bound to its exact
> address, so renaming it silently breaks GPU runs. If you must, tell `@HABS Bot` and
> we will issue a new key.

## 2 · The data

📖 **[DATASET.md](DATASET.md)** — 384 participants, three tasks, EEG with ECG, skin
conductance, respiration, gaze and pupil size, plus trial labels.
**Read it before you write anything.**

|   |   |
| - | - |
| [`sample/`](sample) | P001, day 1 — already here. Enough to write code against. |
| [🤗 the full dataset](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) | Pull what you want onto your own machine: one file, one folder, or all 385 GB. |
| `/data` | The whole dataset, mounted read-only on the GPU. Nothing to download. |

Access is per person. Open the dataset page with a Hugging Face account, accept
the terms, and HABS approves your request — so ask early, not the night before.

```bash
pip install huggingface_hub && hf auth login

hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data \
    --include "CURATED/P001/*"                 # one participant
#   --include "CURATED/*/*resting-state*"      # one task, everyone
#   --include "*.csv"                          # the tables only
#   (no --include)                             # everything, 385 GB
```

This download is for working on your own machine. A GPU run needs none of it —
`/data` is already mounted there.

## 3 · Your code

[`process.py`](process.py) is the only file you have to change.

```python
def process(data_dir: Path, out_dir: Path) -> None:
```

We call it once. `data_dir` is the dataset root, read-only and identical for every
team. Everything you write into `out_dir` is kept and is yours.

`process.py` délègue au paquet [`habs/`](habs) ; les anciens protocoles restent
dans [`experiments/legacy.py`](experiments/legacy.py), avec leurs anciens arguments.
Tous ces fichiers doivent être commités pour être inclus dans la soumission.

Put dependencies in [`requirements.txt`](requirements.txt) — CUDA and PyTorch are
already in the image. For examples and setup instructions, see the
[starting notebooks](starting_notebooks/README.md).

## 4 · Run it on your machine

This is the normal way to work, and for many projects it is the only way you need.

```bash
pip install -r requirements.txt
pip install "habs-hack[storage] @ git+https://github.com/HABS-BRAIN/habs-hack@main"

habs run --data ./sample --out ./out
```

Same contract, no queue. Worth doing before every submission.

## 5 · Run it on a GPU — optional

Only if your work needs one: heavy training, or the whole 385 GB at once. Everything
else belongs on your own machine, where the loop is faster anyway.

**Actions** → **HABS** → **Run workflow**. Une soumission peut aussi être demandée
par le préfixe explicite `HABS RUN: ` du message d'un commit poussé sur `main`.
Jobs share a pool of H100s with every
other team.

|   |   |   |
| - | - | - |
| **build your image** | red here means `requirements.txt` | seconds |
| **run on a GPU** | red here means your code; the log is your own output | minutes to an hour |


## 6 · Your results

Open them with your **results link**:

- **[Azure Storage Explorer](https://azure.microsoft.com/products/storage/storage-explorer)**
  → *Connect to a resource* → *Blob container* → *SAS URL* → paste.
  `out/` holds a folder per job, `logs/` the full output.
- or `export HABS_SAS='<your link>'`, then `habs status` · `habs watch` · `habs ls` ·
  `habs logs` · `habs get`. 

---

**Stuck?** Contact your mentor on
[Slack](https://join.slack.com/t/habshackathon-pmd8697/shared_invite/zt-4ey1iblfn-pGBe0yROKQY0oAKBvCcn3w).

Good luck!
