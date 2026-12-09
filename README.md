<div align="center">

# LC-Flow: Learning Local Continuous Optical Flow and Confidence from Events

**WACV 2027**

Gunwoo Jeon<sup>1</sup> · Chaesong Park<sup>1</sup> · Jongwoo Lim<sup>1,2</sup>

<sup>1</sup>IPAI & <sup>2</sup>Department of Mechanical Engineering, Seoul National University

[![arXiv](https://img.shields.io/badge/arXiv-2605.24604-b31b1b.svg)](https://arxiv.org/abs/2605.24604)

<img src="assets/teaser.gif" width="100%" alt="LC-Flow on MVSEC outdoor_day1">

<sub>MVSEC <i>outdoor_day1</i>. Left to right: local flow, confidence, aggregated flow, ground truth.</sub>

</div>

## Overview

Frame-based event-flow networks accumulate events over a fixed window and regress flow from globally aggregated features. They are accurate in the training domain, but the output is tied to the training-time window and the global scene priors transfer poorly to new scenes. Model-based local methods avoid this, but they are stateless and discard the temporal history between predictions.

**LC-Flow** estimates flow from **local events only**, so it does not learn scene-specific spatial priors.
- **Continuous inference.** Each local grid keeps a persistent GRU hidden state, updated with every incoming event. The state carries over across inference intervals, so flow can be queried at an arbitrary timestamp. Chunk size only schedules computation; it is not an accumulation window.
- **Joint confidence.** Local motion is ambiguous at uniform edges. LC-Flow predicts a confidence with each flow and filters unreliable estimates.
- **Confidence-guided aggregation.** Sparse local outputs are fused into a dense flow field when needed.

**Trained on a single outdoor sequence**, LC-Flow performs best among local methods and among all compared methods on MVSEC, including unseen indoor scenes. It also **transfers zero-shot to DSEC**.

<p align="center"><img src="assets/architecture.png" width="95%" alt="LC-Flow architecture"></p>

## Results

<details>
<summary><b>MVSEC: Sparse Local Flow</b></summary>

<table>
<thead>
<tr><th rowspan="2">Method</th><th rowspan="2">Type</th><th colspan="3">Outdoor1</th><th colspan="3">Indoor1</th><th colspan="3">Indoor2</th><th colspan="3">Indoor3</th></tr>
<tr><th>PEE↓</th><th>EPE↓</th><th>%Out↓</th><th>PEE</th><th>EPE</th><th>%Out</th><th>PEE</th><th>EPE</th><th>%Out</th><th>PEE</th><th>EPE</th><th>%Out</th></tr>
</thead>
<tbody>
<tr><td colspan="14"><i>Inference on MVSEC image frequency</i></td></tr>
<tr><td>Triplet</td><td>MB</td><td>–</td><td>0.90</td><td>3.1</td><td>–</td><td>1.10</td><td>2.9</td><td>–</td><td>1.70</td><td>13.4</td><td>–</td><td>–</td><td>–</td></tr>
<tr><td>VecKM</td><td>SL</td><td>0.88</td><td>–</td><td>–</td><td>0.97</td><td>–</td><td>–</td><td>1.09</td><td>–</td><td>–</td><td>1.04</td><td>–</td><td>–</td></tr>
<tr><td>ARMS</td><td>MB</td><td>–</td><td>2.75</td><td>–</td><td>–</td><td>1.52</td><td>–</td><td>–</td><td>1.59</td><td>–</td><td>–</td><td>1.89</td><td>–</td></tr>
<tr><td><b>Ours</b></td><td>SL</td><td><b>0.19</b></td><td><b>0.24</b></td><td><b>0.05</b></td><td><b>0.32</b></td><td><b>0.48</b></td><td><b>0.20</b></td><td><b>0.40</b></td><td><b>0.62</b></td><td><b>0.58</b></td><td><b>0.37</b></td><td><b>0.58</b></td><td><b>0.49</b></td></tr>
<tr><td colspan="14"><i>Inference on Δt = 0.05 s</i></td></tr>
<tr><td>TEGBP</td><td>MB</td><td>–</td><td>1.46</td><td>11.1</td><td>–</td><td>1.14</td><td>6.25</td><td>–</td><td>1.87</td><td>16.4</td><td>–</td><td>1.54</td><td>11.8</td></tr>
<tr><td><b>Ours</b></td><td>SL</td><td>–</td><td><b>0.93</b></td><td><b>1.76</b></td><td>–</td><td><b>0.98</b></td><td><b>1.46</b></td><td>–</td><td><b>1.56</b></td><td><b>8.03</b></td><td>–</td><td><b>1.43</b></td><td><b>7.30</b></td></tr>
</tbody>
</table>

</details>

<details>
<summary><b>MVSEC: Dense Flow</b></summary>

<table>
<thead>
<tr><th rowspan="2"></th><th rowspan="2">Method (dt=1)</th><th colspan="2">Outdoor1</th><th colspan="2">Indoor1</th><th colspan="2">Indoor2</th><th colspan="2">Indoor3</th><th rowspan="2">Avg. EPE</th><th rowspan="2">Avg. Out</th></tr>
<tr><th>EPE↓</th><th>%Out↓</th><th>EPE</th><th>%Out</th><th>EPE</th><th>%Out</th><th>EPE</th><th>%Out</th></tr>
</thead>
<tbody>
<tr><td rowspan="3">MB</td><td>Brebion et al.</td><td>0.53</td><td>0.20</td><td>0.52</td><td><u>0.10</u></td><td>0.98</td><td>5.50</td><td>0.71</td><td>2.10</td><td>0.69</td><td>1.98</td></tr>
<tr><td>Nagata et al.</td><td>0.77</td><td>-</td><td>0.62</td><td>-</td><td>0.93</td><td>-</td><td>0.84</td><td>-</td><td>0.79</td><td>-</td></tr>
<tr><td>MultiCM</td><td>0.30</td><td>0.10</td><td><u>0.42</u></td><td><u>0.10</u></td><td><u>0.60</u></td><td><u>0.59</u></td><td><b>0.50</b></td><td><u>0.28</u></td><td><u>0.46</u></td><td><u>0.27</u></td></tr>
<tr><td rowspan="3">USL</td><td>FireFlowNet</td><td>1.06</td><td>6.60</td><td>0.97</td><td>2.60</td><td>1.67</td><td>15.30</td><td>1.43</td><td>11.00</td><td>1.28</td><td>8.88</td></tr>
<tr><td>EV-MGRFlow</td><td>0.28</td><td><u>0.02</u></td><td>0.41</td><td>0.17</td><td>0.70</td><td>2.35</td><td>0.59</td><td>1.29</td><td>0.50</td><td>0.96</td></tr>
<tr><td>Zhu et al.</td><td>0.32</td><td><b>0.00</b></td><td>0.58</td><td><b>0.00</b></td><td>1.02</td><td>4.00</td><td>0.87</td><td>3.00</td><td>0.70</td><td>1.75</td></tr>
<tr><td rowspan="2">SSL</td><td>EV-FlowNet</td><td>0.49</td><td>0.20</td><td>1.03</td><td>2.20</td><td>1.72</td><td>15.10</td><td>1.53</td><td>11.90</td><td>1.19</td><td>7.35</td></tr>
<tr><td>STE-FlowNet</td><td>0.42</td><td><b>0.00</b></td><td>0.57</td><td><u>0.10</u></td><td>0.79</td><td>1.60</td><td>0.72</td><td>1.30</td><td>0.63</td><td>0.75</td></tr>
<tr><td rowspan="5">SL</td><td>Matrix-LSTM</td><td>-</td><td>-</td><td>0.82</td><td>0.53</td><td>1.19</td><td>5.59</td><td>1.08</td><td>4.81</td><td>1.03</td><td>3.64</td></tr>
<tr><td>E-RAFT</td><td>0.24</td><td><b>0.00</b></td><td>1.10</td><td>5.72</td><td>1.94</td><td>30.79</td><td>1.66</td><td>25.20</td><td>1.24</td><td>15.43</td></tr>
<tr><td>DCEIFlow</td><td><u>0.22</u></td><td><b>0.00</b></td><td>0.75</td><td>1.55</td><td>0.90</td><td>2.10</td><td>0.80</td><td>1.77</td><td>0.67</td><td>1.36</td></tr>
<tr><td>EDCFlow</td><td>0.23</td><td><b>0.00</b></td><td>0.97</td><td>2.19</td><td>1.49</td><td>10.79</td><td>1.38</td><td>8.98</td><td>1.02</td><td>5.49</td></tr>
<tr><td>TMA</td><td>0.25</td><td>0.07</td><td>1.06</td><td>3.63</td><td>1.81</td><td>27.29</td><td>1.58</td><td>23.26</td><td>1.18</td><td>13.56</td></tr>
<tr><td></td><td>Ours</td><td><b>0.21</b></td><td>0.04</td><td><b>0.40</b></td><td><b>0.00</b></td><td><b>0.55</b></td><td><b>0.30</b></td><td><b>0.50</b></td><td><b>0.14</b></td><td><b>0.42</b></td><td><b>0.12</b></td></tr>
</tbody>
</table>

</details>

<details>
<summary><b>DSEC: Zero-Shot Transfer</b></summary>

Trained on MVSEC, no fine-tuning. EPE\*: scale-aligned EPE. AE: angular error (°).

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="2">thun</th><th colspan="2">zc11</th><th colspan="2">zc05</th></tr>
<tr><th>EPE*</th><th>AE</th><th>EPE*</th><th>AE</th><th>EPE*</th><th>AE</th></tr>
</thead>
<tbody>
<tr><td>EV-FlowNet<sup>§</sup></td><td>4.51</td><td>47.2</td><td>4.17</td><td>50.0</td><td>6.24</td><td>50.0</td></tr>
<tr><td>E-RAFT</td><td>1.74</td><td>11.5</td><td>2.07</td><td>22.8</td><td>3.43</td><td>20.0</td></tr>
<tr><td>DCEIFlow<sup>†</sup></td><td>2.35</td><td>12.3</td><td>1.43</td><td>11.3</td><td>2.30</td><td>12.8</td></tr>
<tr><td>Multi-CM</td><td>1.84</td><td>15.1</td><td>2.17</td><td>23.0</td><td>3.56</td><td>27.5</td></tr>
<tr><td>Ours (Local)</td><td>2.29</td><td>22.2</td><td>2.00</td><td>21.4</td><td>2.25</td><td>20.7</td></tr>
<tr><td>Ours (Global)</td><td><b>1.49</b></td><td><b>7.5</b></td><td><b>1.30</b></td><td><b>8.0</b></td><td><b>1.90</b></td><td><b>10.2</b></td></tr>
</tbody>
</table>

</details>

## Code

### Setup

```bash
git clone https://github.com/GunwooJeon/LC-Flow.git && cd LC-Flow
pip install -r requirements.txt   # Python 3.11, PyTorch 2.x, CUDA GPU
```

Checkpoints are included in `checkpoints/` (`lcflow_local.pth`: local estimator, `lcflow_blend.pth`: aggregator).

### Data

Download the preprocessed MVSEC data from [Hugging Face](https://huggingface.co/datasets/gunw0/LC-Flow) into `data/`:

```bash
hf download gunw0/LC-Flow --repo-type dataset --local-dir data --include "events/*" "eval/*"   # inference and evaluation (7.7 GB)
hf download gunw0/LC-Flow --repo-type dataset --local-dir data --include "train/*"              # training (18.1 GB)
```

```
data/
├── events/event_list_<seq>.npy      # event slices per image interval
└── eval/mvsec_<seq>_eval.npz        # GT flow and event mask for evaluation
```

`<seq>`: `outdoor_day1`, `indoor_flying1`, `indoor_flying2`, `indoor_flying3`.

### Inference and evaluation

```bash
SEQ=indoor_flying3
# Local flow (sparse, one grid per pixel) + confidence
python scripts/infer_local.py  --seq $SEQ --events data/events --ckpt checkpoints/lcflow_local.pth --out out/$SEQ
# Global flow (stride-3 local grids + confidence-guided aggregation)
python scripts/infer_global.py --seq $SEQ --events data/events --ckpt checkpoints/lcflow_local.pth \
    --blend_ckpt checkpoints/lcflow_blend.pth --out out/$SEQ

python scripts/eval_mvsec.py --pred out/$SEQ/flow_local.npy  --eval_data data/eval/mvsec_${SEQ}_eval.npz
python scripts/eval_mvsec.py --pred out/$SEQ/flow_global.npy --eval_data data/eval/mvsec_${SEQ}_eval.npz
```

For `outdoor_day1`, add `--save_from 10146` to the inference commands to save only the evaluation window. Add `--vis` to save flow images.

### Training

Training data (MVSEC `outdoor_day2` events and GT flow per image interval) goes into `data/train/`:

```
data/train/outdoor_day2/             # events, GT flow, training-sample mask
```

```bash
# Local estimator (paper model = iteration 450K)
python scripts/train_local.py --train_dir data/train/outdoor_day2 --out_dir runs/local --max_iter 450000
# Aggregator (BlendCNN, 50 epochs) on top of the trained local estimator
python scripts/train_aggregator.py --data_root data/train/outdoor_day2 \
    --local_ckpt checkpoints/lcflow_local.pth --out_dir runs/aggregator
```

## Citation

```bibtex
@inproceedings{jeon2027lcflow,
  title     = {LC-Flow: Learning Local Continuous Optical Flow and Confidence from Events},
  author    = {Jeon, Gunwoo and Park, Chaesong and Lim, Jongwoo},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
