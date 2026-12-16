# Automatic Road Extraction from Imagery

An academic GNU Octave/MATLAB-style image-processing project. The current entry
point combines local genetic-algorithm segmentation with optional **remote**
SegFormer inference through Hugging Face. It is not a fully local deep-learning
runtime. [CREDITS.md](CREDITS.md) distinguishes team implementation from external
data, pretrained architectures/weights, software and research papers.

## Current workflow

1. Load aerial/satellite images from `dataset/images/` and optional matching
   masks from `dataset/gt/`; preprocess and extract image features.
2. Run local GA segmentation through `segmentRoadMaskSC.m`. Additional fuzzy and
   neural-network helpers exist; the current main loop selects GA.
3. If the owner supplies `HF_TOKEN`, `hf_segformer.py` uploads the image to a
   Hugging Face inference provider using `nvidia/segformer-b5-finetuned-ade-640-640`.
   The remote result can be combined with the local result. Missing credentials
   or provider failure leave the main loop on its local fallback; no shared key exists.
4. Produce masks, boundaries, overlays and dataset-specific evaluation output.

Mask2Former is a historical/reference model credited in CREDITS, not an active
inference backend in the current entry point. Older descriptions of local HF
servers, Transformers scripts and unsupported filenames are superseded here.

## Run and optional BYOK

Install GNU Octave and the image/statistics/signal packages needed by the `.m`
files. Install the Python helper dependencies with `python -m pip install -r requirements.txt`.
Run `road_edge_detection` from the repository directory in Octave.

For optional remote inference, copy `.env.example` to ignored `.env` and fill in
your own Hugging Face token, or supply `HF_TOKEN` in the environment. The template
is blank. Keep the token local and do not put it into source, screenshots or logs.
Hugging Face/provider terms and account charges apply. Only use images you are
authorized to send to the chosen provider; do not use confidential imagery under
the assumption it stays on your machine. Local image/GA processing needs no API key.

The subprocess helper quotes each shell argument. POSIX filenames are protected
against shell expansion; Windows paths containing cmd.exe expansion/control
characters are rejected. Unsupported filenames must be renamed rather than
relaxing that validation.

## Dataset and measurement boundaries

Referenced download: [Road Segmentation Data](https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data),
shared by `rajsahu2004`. Images/masks are not bundled in this repository.
[Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/rajsahu2004/road-segmentation-data)
labels the dataset MIT and describes imagery acquired from **Google Maps**.
That uploader label does not verify rights to relicense the underlying imagery.
Consult [CREDITS.md](CREDITS.md) and original imagery terms before redistribution;
this project's MIT code license does not supply those permissions.

This is a research/teaching pipeline. GA optimization can use the supplied mask
as a fitness target, so metrics from the same image/mask are not an independent
held-out benchmark. Do not advertise generalization or production mapping accuracy
from these scores. Verify the evaluation protocol and compare on untouched images
before making performance claims.

## Credits and license

Contributors recorded in Git history include Sarthak Kulkarni, Harshad, Tanay-277
and Yash057P. Detailed model paper/checkpoint and runtime/library attribution is
in [CREDITS.md](CREDITS.md).

Original project code is under [MIT](LICENSE). The dataset, model weights and
external libraries retain their own terms. This license does not grant rights
to redistribute the Kaggle dataset or third-party checkpoints.

## Public project overview and QR card

Read the [public project overview](https://combustrrr.github.io/project-overviews/road-extraction/) or use the
[QR card and downloadable summary](docs/portfolio/README.md). Source-code
visibility, application licences and third-party rights remain unchanged.
