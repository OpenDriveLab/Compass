<p align="center">
  <img src="asset/compass_icon.png" alt="Compass 1 Logo" height="100">
</p>

<h1 align="center"><strong>Compass 1: Towards Open-World and Persistent Embodied Navigation from Monocular RGB Videos</strong></h1>

<div id="top" align="center">

<div>
  <a href="https://www.archon.tech/research/compass1"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2611.12087"><img src="https://img.shields.io/badge/arXiv-2611.12087-b31b1b" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-blue.svg" alt="CC BY-NC-ND 4.0 license"></a>
</div>

</div>

## 📖 Introduction

<p align="center">
  <img src="asset/teaser.png" alt="Compass 1 Open-world and persistent embodied navigation" width="100%">
</p>

We present **Compass 1**, the first embodied navigation foundation model to unify language understanding and video generation while enabling memory backtracking through nearly **two minutes** of visual history. Compass 1 achieves a dominant overall success rate of **79.4%** across open-world evaluations, compared to **17.8%** for the strongest baseline.

**Developers**: [Hai Zhang](https://betray12138.github.io/resume/) and [Siqi Liang](https://github.com/stdcat)

## 📢 News

- 🎉 **2026-11-10**: The [project page](https://www.archon.tech/research/compass1) is now available!
- 🎉 **2026-11-10**: The [arXiv preprint](https://arxiv.org/abs/2611.12087) is now available!
- 🎉 **2026-12-22**: [Our collected real-world training data](https://huggingface.co/datasets/OpenDriveLab/compass) with language, action and VQA supervision is now available!
- 🎉 **2026-12-22**: The [training code and training handbook](#training) are now available!
- 🎉 **2026-12-25**: The [checkpoint trained by our collected real-world data](https://huggingface.co/OpenDriveLab/Compass-1) is now available!
- 🎉 **2026-12-25**: The [inference engine](compass/inference) and [client](client) for deployment on the Unitree Go2 are now available!

## 📌 Table of Contents

- 📖 [Introduction](#-introduction)
- 📢 [News](#-news)
- 🔥 [Highlights](#-highlights)
- 🚀 [Quick start](#quick-start)
- ⚙️ [Training](#training)
- [WebSocket protocol](#websocket-protocol)
- 📝 [TODO List](#-todo-list)
- 📬 [Contact](#-contact)
- 📄 [License and Citation](#-license-and-citation)

## 🔥 Highlights

- **Keyframe-Level Unified Backbone & History Representation Map:** To our knowledge, we present the first keyframe-level foundation model built on a unified backbone for embodied navigation.
- **Structured VQA Supervision Protocol:** Three structured VQA categories are designed to fully utilize the history reasoning capability and resolve physical execution failure modes.
- **Cost-Effective Data Annotation Pipeline:** A massive navigation corpus featuring over 500 hours of real-world interactions and over 2,000 hours of annotated web videos.
- **Thorough Physical Evaluation & Zero-Shot Cross-Embodiment Generalization:** Compass 1 drastically outperforms strong baselines across all physical navigation tasks.

<p align="center">
  <img src="asset/architecture.png" alt="Overview of the history representation map and the architecture of Compass 1" width="100%">
</p>


## Quick start

Use Linux x86-64, [uv](https://docs.astral.sh/uv/), Python 3.12, an NVIDIA GPU with
native BF16 support and a CUDA 12.8-compatible driver.

```bash
git clone https://github.com/OpenDriveLab/Compass.git
cd Compass
uv sync --locked
```

Download the full Compass 1 model directory to `models/Compass-1/`, then run:

```bash
uv run python -m compass.server --checkpoint models/Compass-1
```

The server listens on `0.0.0.0:5811` and accepts one robot at a time. Connect to
`ws://<server-ip>:5811` on a trusted network, or `ws://127.0.0.1:5811` locally. The directory includes
`model.safetensors`, the tokenizer and processor files, and the frozen video autoencoder
under `vae/`. Inference runs offline. CUDA graphs are captured on first use. The optional
`--guidance` sets the classifier-free guidance scale (default: `1.5`).

See the [WebSocket protocol](#websocket-protocol) for request and response examples.

## Training

The training code fine-tunes Cosmos3-Edge on structured navigation question answering (QA)
and joint video-action generation (VA). After installing the environment above, download
the full training snapshot:

```bash
uv run hf download nvidia/Cosmos3-Edge --revision f54bf134c1cc77a2decd8f7c1bf1dcf6332b90ac --local-dir models/Cosmos3-Edge
```

### Data

Download and unpack the [Compass dataset](https://huggingface.co/datasets/OpenDriveLab/compass).
Point `--data.train-dir` at the directory containing both annotation files and `images/`,
or place them under `data/` as shown below. No video conversion or label generation is required.
Both JSON files are dictionaries indexed by the same 32-character episode IDs.

```text
data/
├── annotations.json
├── training_metadata.json
└── images/<episode_id>/000000.jpg, 000001.jpg, ...
```

`annotations.json` provides `instructions` (one English string in a list), `type` (`ifn`, `bvn` or `hbn`),
and `actions`. Each action moves frame *i* to *i + 1* in the current body frame:
`dx` forward and `dy` left in metres, `dyaw` counterclockwise in radians. The last
row is zero. Training uses every episode and reads JPEGs directly at 320 × 192.

`training_metadata.json` is required for six-question training. Each value has
exactly these four fields:

| Field | Meaning |
|---|---|
| `keyframes` | Increasing frame indices, starting at zero. |
| `stages` | Ordered descriptions, with stage IDs starting at one. |
| `stage_boundaries` | Last frame of each stage except the final one. |
| `detections` | One list of target-visible frame indices per stage. An empty list excludes grounding supervision for that stage. |

### Run

```bash
# First check: one QA update, three VA updates and one checkpoint
uv run python train.py --devices 1 --num-nodes 1 --data.batch-size 1 --max-steps 4 --data.epoch-windows 4 --save-every 4

# Single GPU
uv run python train.py --devices 1 --num-nodes 1 --data.batch-size 1

# Default recipe: four nodes, eight GPUs per node, global batch size 256.
# Run on every node with NODE_RANK set to 0, 1, 2 or 3 and MASTER_ADDR
# set to the address of node 0 (the same address on all nodes).
uv run torchrun --nnodes 4 --nproc-per-node 8 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500 train.py

# Single node, eight GPUs, global batch size 256
uv run torchrun --standalone --nproc-per-node 8 train.py --data.batch-size 16 --accumulate-grad-batches 2

# Logs
uv run tensorboard --logdir output
```

Defaults are 32 GPUs (four nodes of eight), a per-device batch size of 8 and
gradient accumulation of 1, giving a global batch size of 256. Under `torchrun`,
the launcher determines the actual GPU and node counts.

By default, each logical epoch has 1,024,000 global windows, rounded up to a
complete 1:3 QA:VA quota. The schedule shuffles the epoch on all ranks identically;
an optimizer step and its accumulation micro-batches use a single route. A global
batch of 256 gives 4,000 optimizer steps per epoch. Adjust the per-device batch
size and gradient accumulation to fit memory.

* **QA:** predict a sampled combination of stage, stop, plan, target history ID,
  target direction and explored directions. Stop is always asked; stage and plan
  are each independently sampled with 50% probability. A visible target
  outside the supplied history can yield `none`; an unannotated target cannot.
  On the final stage of an `hbn` episode with detection evidence, QA always asks
  the paired target history ID and direction questions.
* **VA:** the full six questions precede the video/action answer format. The clean
  current image conditions 12 future frames and 12 aligned actions. At the tail,
  repeat the last image and pad with raw zero actions before normalization.
* Both routes use at most 63 past keyframes, a numbered pose map, the current
  frame, and the previous frame's plan when available. The VA caption is dropped
  on 10% of training draws for classifier-free guidance.
* QA reserves 25% of its draws for stop-positive windows. Turn-core windows get
  five additional sampling entries in non-stop QA and in VA. Loss weights are
  30 for assistant-token cross entropy and 10 each for video and action flow.
  Action quantiles are fixed in `configs/data.py`.

The default schedule runs 60,000 optimizer steps. The base learning rate,
including the visual and language heads, stays at `1e-5`; action projections
warm up linearly from zero to `1e-4` over the first 1% of optimizer steps
(600 steps by default), then use cosine decay to `1e-5` over the remaining steps.
The schedule counts both QA and VA optimizer updates. Full Lightning checkpoints are
saved under `output/train-*/checkpoints/` every 2,000 steps and at the final step.
To resume, pass `--model.resume path/to/step-000002000.ckpt` with the same model,
data, schedule, effective batch and seed. Only load trusted training checkpoints.
Use `uv run python train.py --help` for available options. The four-step check
should produce one `checkpoints/step-000000004.ckpt` and TensorBoard series for
`train/qa_loss`, `train/video_loss`, `train/action_loss` and `train/weighted_loss`.

## WebSocket protocol

Send JSON messages over one WebSocket. The server keeps observations and results in memory
for the current episode only. Start with `reset` and use the returned `episode_id` in each
`step`, `query` and `flush`. Omit `stages` to use the instruction as a single stage.

```json
{"type":"reset","instruction":"Find the chair."}
```

```json
{"type":"step","episode_id":"<id>","step_id":1,"current_view":{"image":"<base64 JPEG>","pose":[0,0,0]},"keyframes":[],"current_is_keyframe":true}
```

`pose` is `[x, y, yaw]` in metres and radians in a common episode frame (+x forward,
+y left, positive yaw counterclockwise). `keyframes` contains only new intermediate views
in chronological order, in the same format as `current_view`. Set `current_is_keyframe` to
retain this view for future steps. The engine keeps the latest 63 historical keyframes.

Each successful step produces two replies with the same `episode_id` and `step_id`:

1. `type: actions` with `actions`: 12 body-frame `[dx, dy, dyaw]` increments (m, m, rad).
2. `type: stop` with `stop`: a boolean. Stop immediately on `true`; missing stop is not `false`.

Video latents and actions are predicted jointly. The engine reuses the prompt's key-value
cache to answer six navigation questions. Only the stop decision is transmitted, as soon
as it is decoded. One additional observation may queue
while QA finishes; inference starts only after the previous plan and history are updated.
Step IDs start at 1 and increase by one. `queue_full` means retry the same ID later.
`stop: true` or inference failure cancels queued steps. Stop motion on `type: error`,
timeout or disconnect. After reconnecting, use `query`
to inspect the in-memory result (`done`, available fields or `code`); poll if
incomplete and never execute a recovered action twice. `flush` ends the episode. A new
reset or server restart discards previous results.

```json
{"type":"query","episode_id":"<id>","step_id":1}
```

```json
{"type":"flush","episode_id":"<id>"}
```

## 📝 TODO List

- [x] Compass 1 Paper Release.
  - [x] arXiv preprint is now available!
  - [x] Project page and navigation demos are now available!
- [x] Compass 1 training code and dataset release.
- [x] Compass 1 deployment code and real-world model checkpoints.
  - [x] Release the inference engine and Unitree Go2 client.
  - [x] Publish the real-world deployment checkpoint.

## 📬 Contact

For further inquiries or assistance, please contact [zhanghenryhai12138@gmail.com](mailto:zhanghenryhai12138@gmail.com) or [liangsiqi@connect.hku.hk](mailto:liangsiqi@connect.hku.hk).

## 📄 License and Citation

All assets and code are under the [CC BY-NC-ND 4.0 International license](LICENSE) unless specified otherwise.

- Please consider citing our work if it helps your research.

```bibtex
@article{zhang2026compass,
  title={Compass 1: Towards Open-World and Persistent Embodied Navigation from Monocular RGB Videos},
  author={Zhang, Hai and Liang, Siqi and Guo, Yanjun and Zhang, Shoufeng and Wang, Yunhao and Du, Hangyu and Mai, Haoguang and Li, Hongchen and Yang, Jiazhi and Zeng, Jialong and others},
  journal={arXiv preprint arXiv:2611.12087},
  year={2026}
}

@inproceedings{zhang2026sparse,
  title={Sparse Video Generation Propels Real-World Beyond-the-View Vision-Language Navigation},
  author={Zhang, Hai and Liang, Siqi and Chen, Li and Li, Yuxian and Xu, Yukuan and Zhong, Yichao and Zhang, Fu and Li, Hongyang},
  booktitle={NeurIPS},
  year={2026},
}
```
