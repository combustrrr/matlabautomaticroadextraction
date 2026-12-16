# Credits and third-party resources

## Project contributors

Human author names recorded in this repository's Git history:

- Sarthak Kulkarni / Sarthak Prasad Kulkarni
- Harshad
- Tanay-277
- Yash057P

Names are reproduced from commit metadata; the history records individual
changes. It also contains commits attributed to `copilot-swe-agent[bot]`.
This list does not assign every component to a single person.

The team's work includes the application pipeline, integration, processing,
segmentation experiments, ensemble logic, automation, and evaluation. Established
algorithms, external data, pretrained architectures and weights, and software
dependencies remain the work of their respective creators. Implementing or
integrating a method does not claim invention of that method.

## Dataset

- **Road Segmentation Data**, shared on Kaggle by **rajsahu2004**:
  <https://www.kaggle.com/datasets/rajsahu2004/road-segmentation-data>.
  This is the project's referenced download source. The dataset is not bundled
  here. The [Kaggle metadata API](https://www.kaggle.com/api/v1/datasets/view/rajsahu2004/road-segmentation-data)
  reports `licenseName: MIT` when checked on 2026-12-16. Its description says the
  satellite/aerial imagery was acquired from **Google Maps** and that masks label
  road/background pixels. Credit that imagery source separately from the uploader
  and annotations. The uploader's MIT label does not establish permission to
  relicense underlying Google Maps imagery; consult the original
  [Google Maps terms](https://www.google.com/help/terms_maps/) and verify the exact
  imagery rights before redistributing. No dataset images are bundled here.

## Pretrained models and research

These references credit external model architectures and the checkpoints
referenced in the project documentation. Availability in documentation does not
imply that every model was executed in every experiment.

1. Enze Xie, Wenhai Wang, Zhiding Yu, Anima Anandkumar, Jose M. Alvarez, and
   Ping Luo. **SegFormer: Simple and Efficient Design for Semantic Segmentation
   with Transformers** (2021). <https://arxiv.org/abs/2105.15203>.
   Checkpoint: [NVIDIA SegFormer B5, ADE20K](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640).
   This checkpoint is referenced by `hf_segformer.py`.
2. Bowen Cheng, Ishan Misra, Alexander G. Schwing, Alexander Kirillov, and
   Rohit Girdhar. **Masked-attention Mask Transformer for Universal Image
   Segmentation** (CVPR 2022). <https://arxiv.org/abs/2112.01527>.
   Checkpoint: [Meta Mask2Former Swin Large, ADE semantic](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic).

Both checkpoint pages label their license as `other` when checked on
2026-12-16. Consult each model card and its linked license before downloading,
using, or redistributing weights. This repository's MIT license does not grant
rights to these weights. The project does not claim to have created or trained
these pretrained checkpoints.

## Runtime and libraries

- [GNU Octave](https://octave.org/), by the Octave developers:
  [GPL version 3 or later](https://octave.org/copyright/).
  Octave packages have their own notices and terms.
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
  and [Hugging Face Hub](https://github.com/huggingface/huggingface_hub):
  model integration and inference tools.
- [PyTorch](https://github.com/pytorch/pytorch),
  [Torchvision](https://github.com/pytorch/vision), and Transformers are historical
  integration references. The current helper uses Hugging Face Hub remote inference
  rather than running these model runtimes locally.
- [NumPy](https://github.com/numpy/numpy): array operations.
- [Pillow](https://github.com/python-pillow/Pillow): image input/output.

Consult the upstream license files for the versions installed. These packages
are external dependencies, not software authored by this project.

## License scope and reuse

The root [LICENSE](LICENSE) contains the MIT license for original project code.
Retain that notice when reusing covered code. It does not supersede copyright
notices or licenses on third-party code, data, weights, packages, or runtimes.
If incorporating third-party material into a future change, preserve its
original notices and record its source, affected files, and license here.

The README's measurements describe this project's experiments on the referenced
dataset; they do not establish general performance of the external models.


## Explicit external ownership and permission route

The satellite/Google Maps-derived imagery and external model weights are **not our original assets** and are not covered by our MIT application-code grant. See [docs/PERMISSIONS.md](docs/PERMISSIONS.md) for the dataset publisher, original imagery terms and provenance questions. No unverified redistribution permission is claimed.
