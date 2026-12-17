<h1 align="center">ResiSight</h1>

<h3 align="center">Adapting Decoders to Visual Token Compression<br>via On-Policy Self-Distillation</h3>

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="PyTorch 2.7.1" src="https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Transformers 5.14.1" src="https://img.shields.io/badge/Transformers-5.14.1-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black">
  <a href="https://huggingface.co/Qwen/Qwen3.5-9B"><img alt="Backbone: Qwen3.5-9B" src="https://img.shields.io/badge/Backbone-Qwen3.5--9B-7C3AED?style=for-the-badge"></a>
  <img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-22C55E?style=for-the-badge">
</p>

<p align="center">
  <b>A frozen compressor keeps only a few visual tokens.<br>ResiSight teaches the decoder to answer from what it can still see.</b>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.16368"><b>Paper (PDF)</b></a> &nbsp;•&nbsp;
  <a href="https://liang-zhengyang.github.io/resisight/"><b>Interactive Demo</b></a> &nbsp;•&nbsp;
  <a href="#-how-it-works">How it works</a> &nbsp;•&nbsp;
  <a href="#-results">Results</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick start</a> &nbsp;•&nbsp;
  <a href="#-repository">Repository</a>
</p>

<div align="center">
<table>
  <tr>
    <td align="center"><h3>12 / 12</h3><b>highest scores</b><br><sub>3 rankings × 4 benchmarks<br>at 11.1% retention</sub></td>
    <td align="center"><h3>+8.4 to +12.4</h3><b>points on average</b><br><sub>over the frozen model<br>at 11.1% retention</sub></td>
    <td align="center"><h3>9 / 9</h3><b>highest accuracies</b><br><sub>3 rankings × 3 hallucination<br>benchmarks at 1% retention</sub></td>
    <td align="center"><h3>1 LoRA</h3><b>3 token rankings</b><br><sub>trained with VisPruner, reused<br>with FastV and PyramidDrop</sub></td>
  </tr>
</table>
<sub>Qwen3.5-9B, among the compared methods. Full tables are in <a href="#-results">Results</a>.</sub>
</div>

<p align="center">
  <img src="assets/teaser.png" alt="Four ways to supervise a student under visual-token compression: SFT, GRPO, basic OPSD and ResiSight" width="82%">
</p>

<p align="center">
  <sub><b>Four ways to supervise a student under visual-token compression.</b> The student sees only the retained tokens,
  reads a dog patch as a toy and answers 1. SFT uses only the gold text, and GRPO's sequence reward blames all tokens equally.
  Basic OPSD's full-view teacher targets the unseen “dog”. ResiSight's CBCG gate γ lowers that target where the
  retained-view target (“pet”) disagrees, so the student learns from what it can see.</sub>
</p>

## 🧭 How it works

<p align="center">
  <img src="assets/overview.png" alt="ResiSight overview: the OPSD framework, the Cross-Budget Compatibility Gate and Paired Hellinger Rescue" width="100%">
</p>

- 🔁 **On-policy self-distillation.** The LoRA student answers from the retained tokens. An EMA teacher with a
  gold reference then scores each step of that response twice, with all visual tokens and with only the retained ones.
- 🚦 **Cross-Budget Compatibility Gate (CBCG).** Where the two teacher views disagree, the gate γ softens the
  full-view guidance. A floor keeps part of it, and the retained-view guidance stays untouched.
- 🎯 **Paired Hellinger Rescue (PHR).** Response positions get more weight when the intact image steadies
  their prediction against masked response tokens.
- 🧊 **Nothing else changes.** Only the decoder LoRA is trained, and inference needs just the LoRA and the compressor.

## 📊 Results

Results reported in our paper for **Qwen3.5-9B**. All adapters are trained on M3CoT with VisPruner-based token
selection. The FastV- and PyramidDrop-derived token rankings are used at test time without retraining.

### General benchmarks

<div align="center">
<table>
  <tr><th rowspan="2" align="left">Decoder</th><th colspan="3" align="center">VisPruner<br><sub>used in training</sub></th><th colspan="3" align="center">FastV<br><sub>unseen in training</sub></th><th colspan="3" align="center">PyramidDrop<br><sub>unseen in training</sub></th></tr>
  <tr><th align="center">11.1%</th><th align="center">22.2%</th><th align="center">33.3%</th><th align="center">11.1%</th><th align="center">22.2%</th><th align="center">33.3%</th><th align="center">11.1%</th><th align="center">22.2%</th><th align="center">33.3%</th></tr>
  <tr><td align="left">Frozen model</td><td align="center">66.90</td><td align="center">69.55</td><td align="center">71.37</td><td align="center">52.90</td><td align="center">58.57</td><td align="center">63.46</td><td align="center">59.18</td><td align="center">61.38</td><td align="center">63.89</td></tr>
  <tr><td align="left">+ SFT</td><td align="center">71.11</td><td align="center">74.02</td><td align="center">76.82</td><td align="center">59.81</td><td align="center">66.16</td><td align="center">70.68</td><td align="center">65.84</td><td align="center">68.12</td><td align="center">70.72</td></tr>
  <tr><td align="left">+ GRPO</td><td align="center">67.74</td><td align="center">70.64</td><td align="center">72.45</td><td align="center">54.51</td><td align="center">60.11</td><td align="center">65.24</td><td align="center">60.61</td><td align="center">63.56</td><td align="center">65.52</td></tr>
  <tr><td align="left">+ TCD</td><td align="center">69.56</td><td align="center">73.61</td><td align="center">76.47</td><td align="center">59.37</td><td align="center">65.10</td><td align="center">69.60</td><td align="center">63.82</td><td align="center">66.95</td><td align="center">69.11</td></tr>
  <tr><td align="left">+ LCD</td><td align="center">69.07</td><td align="center">73.85</td><td align="center">76.76</td><td align="center">59.71</td><td align="center">65.28</td><td align="center">69.38</td><td align="center">65.16</td><td align="center">67.84</td><td align="center">69.69</td></tr>
  <tr><td align="left">+ EM-KD</td><td align="center">69.81</td><td align="center">73.21</td><td align="center">74.83</td><td align="center">58.74</td><td align="center">64.25</td><td align="center">68.91</td><td align="center">64.61</td><td align="center">67.12</td><td align="center">68.78</td></tr>
  <tr><td align="left">+ OPSD</td><td align="center"><ins>74.34</ins></td><td align="center"><ins>77.41</ins></td><td align="center"><ins>79.44</ins></td><td align="center"><ins>63.11</ins></td><td align="center"><ins>67.99</ins></td><td align="center"><ins>72.49</ins></td><td align="center"><ins>67.07</ins></td><td align="center"><ins>70.30</ins></td><td align="center"><ins>72.21</ins></td></tr>
  <tr><td align="left"><b>+ ResiSight</b></td><td align="center"><b>75.27</b><br><sub>+8.37</sub></td><td align="center"><b>78.21</b><br><sub>+8.66</sub></td><td align="center"><b>79.77</b><br><sub>+8.40</sub></td><td align="center"><b>65.29</b><br><sub>+12.39</sub></td><td align="center"><b>70.34</b><br><sub>+11.77</sub></td><td align="center"><b>74.45</b><br><sub>+10.99</sub></td><td align="center"><b>69.11</b><br><sub>+9.93</sub></td><td align="center"><b>71.88</b><br><sub>+10.50</sub></td><td align="center"><b>74.01</b><br><sub>+10.12</sub></td></tr>
</table>
</div>

<p align="center">
  <sub>Average (%) of M3CoT, VQAv2-Lite, GQA and MME question accuracy when 11.1%, 22.2% or 33.3% of the visual tokens
are kept. <b>Bold</b>: best. <ins>Underlined</ins>: second best. Small numbers: gain over the frozen model.
With all visual tokens, the frozen model averages 74.60.</sub>
</p>

<details>
<summary><b>Each benchmark at 11.1% retention</b></summary>
<br>

<div align="center">
<table>
  <tr><th align="left">Decoder</th><th align="center">M3CoT</th><th align="center">VQAv2-Lite</th><th align="center">MME</th><th align="center">GQA</th></tr>
  <tr><th colspan="5" align="left">VisPruner</th></tr>
  <tr><td align="left">Frozen model</td><td align="center">40.98</td><td align="center">80.80</td><td align="center">2138.2</td><td align="center">60.76</td></tr>
  <tr><td align="left">+ SFT</td><td align="center">58.97 <sub>+17.99</sub></td><td align="center">78.00 <sub>−2.80</sub></td><td align="center">2197.4 <sub>+59.2</sub></td><td align="center">62.58 <sub>+1.82</sub></td></tr>
  <tr><td align="left">+ GRPO</td><td align="center">39.69 <sub>−1.29</sub></td><td align="center">83.20 <sub>+2.40</sub></td><td align="center">2145.7 <sub>+7.5</sub></td><td align="center">62.40 <sub>+1.65</sub></td></tr>
  <tr><td align="left">+ TCD</td><td align="center">53.28 <sub>+12.30</sub></td><td align="center">76.80 <sub>−4.00</sub></td><td align="center"><ins>2239.0</ins> <sub>+100.8</sub></td><td align="center">59.72 <sub>−1.03</sub></td></tr>
  <tr><td align="left">+ LCD</td><td align="center">48.88 <sub>+7.89</sub></td><td align="center">77.60 <sub>−3.20</sub></td><td align="center">2217.9 <sub>+79.7</sub></td><td align="center">62.15 <sub>+1.39</sub></td></tr>
  <tr><td align="left">+ EM-KD</td><td align="center">46.29 <sub>+5.31</sub></td><td align="center">83.20 <sub>+2.40</sub></td><td align="center">2197.9 <sub>+59.7</sub></td><td align="center">62.58 <sub>+1.82</sub></td></tr>
  <tr><td align="left">+ OPSD</td><td align="center"><ins>60.79</ins> <sub>+19.80</sub></td><td align="center"><ins>84.20</ins> <sub>+3.40</sub></td><td align="center">2235.4 <sub>+97.2</sub></td><td align="center"><ins>65.02</ins> <sub>+4.26</sub></td></tr>
  <tr><td align="left"><b>+ ResiSight</b></td><td align="center"><b>63.11</b> <sub>+22.13</sub></td><td align="center"><b>85.20</b> <sub>+4.40</sub></td><td align="center"><b>2300.9</b> <sub>+162.7</sub></td><td align="center"><b>65.11</b> <sub>+4.36</sub></td></tr>
  <tr><th colspan="5" align="left">FastV</th></tr>
  <tr><td align="left">Frozen model</td><td align="center">36.02</td><td align="center">57.20</td><td align="center">1442.1</td><td align="center">44.70</td></tr>
  <tr><td align="left">+ SFT</td><td align="center"><ins>48.45</ins> <sub>+12.42</sub></td><td align="center">60.60 <sub>+3.40</sub></td><td align="center">1761.4 <sub>+319.3</sub></td><td align="center">54.32 <sub>+9.62</sub></td></tr>
  <tr><td align="left">+ GRPO</td><td align="center">37.06 <sub>+1.04</sub></td><td align="center">59.40 <sub>+2.20</sub></td><td align="center">1476.2 <sub>+34.0</sub></td><td align="center">47.11 <sub>+2.42</sub></td></tr>
  <tr><td align="left">+ TCD</td><td align="center">45.30 <sub>+9.28</sub></td><td align="center">59.60 <sub>+2.40</sub></td><td align="center">1809.3 <sub>+367.2</sub></td><td align="center">50.45 <sub>+5.76</sub></td></tr>
  <tr><td align="left">+ LCD</td><td align="center">45.38 <sub>+9.36</sub></td><td align="center">60.00 <sub>+2.80</sub></td><td align="center">1768.3 <sub>+326.1</sub></td><td align="center">51.95 <sub>+7.25</sub></td></tr>
  <tr><td align="left">+ EM-KD</td><td align="center">40.94 <sub>+4.92</sub></td><td align="center">63.20 <sub>+6.00</sub></td><td align="center">1659.3 <sub>+217.2</sub></td><td align="center">51.88 <sub>+7.19</sub></td></tr>
  <tr><td align="left">+ OPSD</td><td align="center">44.69 <sub>+8.67</sub></td><td align="center"><ins>69.00</ins> <sub>+11.80</sub></td><td align="center"><ins>1852.3</ins> <sub>+410.1</sub></td><td align="center"><ins>55.55</ins> <sub>+10.85</sub></td></tr>
  <tr><td align="left"><b>+ ResiSight</b></td><td align="center"><b>51.68</b> <sub>+15.66</sub></td><td align="center"><b>70.40</b> <sub>+13.20</sub></td><td align="center"><b>1928.7</b> <sub>+486.5</sub></td><td align="center"><b>55.63</b> <sub>+10.93</sub></td></tr>
  <tr><th colspan="5" align="left">PyramidDrop</th></tr>
  <tr><td align="left">Frozen model</td><td align="center">38.01</td><td align="center">66.60</td><td align="center">1806.8</td><td align="center">52.30</td></tr>
  <tr><td align="left">+ SFT</td><td align="center"><ins>52.93</ins> <sub>+14.93</sub></td><td align="center">70.00 <sub>+3.40</sub></td><td align="center">1998.3 <sub>+191.5</sub></td><td align="center">59.46 <sub>+7.16</sub></td></tr>
  <tr><td align="left">+ GRPO</td><td align="center">37.06 <sub>−0.95</sub></td><td align="center">69.60 <sub>+3.00</sub></td><td align="center">1847.1 <sub>+40.4</sub></td><td align="center">54.93 <sub>+2.63</sub></td></tr>
  <tr><td align="left">+ TCD</td><td align="center">47.97 <sub>+9.97</sub></td><td align="center">65.00 <sub>−1.60</sub></td><td align="center"><ins>2062.3</ins> <sub>+255.5</sub></td><td align="center">56.34 <sub>+4.04</sub></td></tr>
  <tr><td align="left">+ LCD</td><td align="center">48.88 <sub>+10.87</sub></td><td align="center">68.60 <sub>+2.00</sub></td><td align="center">2029.3 <sub>+222.5</sub></td><td align="center">58.20 <sub>+5.91</sub></td></tr>
  <tr><td align="left">+ EM-KD</td><td align="center">43.44 <sub>+5.44</sub></td><td align="center">72.40 <sub>+5.80</sub></td><td align="center">1993.9 <sub>+187.2</sub></td><td align="center">58.47 <sub>+6.17</sub></td></tr>
  <tr><td align="left">+ OPSD</td><td align="center">47.28 <sub>+9.28</sub></td><td align="center"><ins>74.40</ins> <sub>+7.80</sub></td><td align="center">2057.3 <sub>+250.6</sub></td><td align="center"><ins>60.38</ins> <sub>+8.09</sub></td></tr>
  <tr><td align="left"><b>+ ResiSight</b></td><td align="center"><b>54.96</b> <sub>+16.95</sub></td><td align="center"><b>74.60</b> <sub>+8.00</sub></td><td align="center"><b>2124.9</b> <sub>+318.1</sub></td><td align="center"><b>61.28</b> <sub>+8.98</sub></td></tr>
</table>
</div>

<p align="center">
  <sub>Small numbers: gain over the frozen model. M3CoT: accuracy (%). MME: sum of the category-level Acc and Acc+ scores.
VQAv2-Lite and GQA: semantic accuracy (%) judged by Gemini 3.6 Flash.</sub>
</p>

</details>

### Hallucination benchmarks at 1% retention

<div align="center">
<table>
  <tr><th rowspan="2" align="left">Decoder</th><th colspan="3" align="center">VisPruner</th><th colspan="3" align="center">FastV</th><th colspan="3" align="center">PyramidDrop</th></tr>
  <tr><th align="center">POPE</th><th align="center"><sub>Hallusion<br>Bench</sub></th><th align="center">AMBER</th><th align="center">POPE</th><th align="center"><sub>Hallusion<br>Bench</sub></th><th align="center">AMBER</th><th align="center">POPE</th><th align="center"><sub>Hallusion<br>Bench</sub></th><th align="center">AMBER</th></tr>
  <tr><td align="left">OPSD</td><td align="center">61.23</td><td align="center">45.85</td><td align="center">52.76</td><td align="center">54.57</td><td align="center">43.95</td><td align="center">51.58</td><td align="center">57.17</td><td align="center">45.85</td><td align="center">51.69</td></tr>
  <tr><td align="left">+ CBCG</td><td align="center">62.27</td><td align="center"><ins>47.00</ins></td><td align="center">60.74</td><td align="center">55.43</td><td align="center"><ins>46.58</ins></td><td align="center"><ins>56.49</ins></td><td align="center">60.00</td><td align="center"><ins>47.11</ins></td><td align="center">56.65</td></tr>
  <tr><td align="left">+ <i>D<sub>K</sub></i></td><td align="center"><ins>63.40</ins></td><td align="center">46.69</td><td align="center"><ins>64.14</ins></td><td align="center"><ins>55.50</ins></td><td align="center">46.27</td><td align="center">55.87</td><td align="center"><ins>60.23</ins></td><td align="center">46.58</td><td align="center"><ins>56.79</ins></td></tr>
  <tr><td align="left"><b>+ PHR (ResiSight)</b></td><td align="center"><b>63.77</b><br><sub>+2.53</sub></td><td align="center"><b>51.63</b><br><sub>+5.78</sub></td><td align="center"><b>67.62</b><br><sub>+14.86</sub></td><td align="center"><b>55.87</b><br><sub>+1.30</sub></td><td align="center"><b>50.47</b><br><sub>+6.52</sub></td><td align="center"><b>64.14</b><br><sub>+12.57</sub></td><td align="center"><b>60.60</b><br><sub>+3.43</sub></td><td align="center"><b>53.52</b><br><sub>+7.68</sub></td><td align="center"><b>64.05</b><br><sub>+12.36</sub></td></tr>
</table>
</div>

<p align="center">
  <sub>Accuracy (%) of adapters trained at 1% retention, with the components added in turn. <i>D<sub>K</sub></i>: retained-view distillation.
Small numbers: gain over OPSD. POPE: Adversarial split. HallusionBench: questions with an image.
AMBER: mean of the existence, attribute and relation accuracies.</sub>
</p>

<p align="center">
  <img src="assets/pope_evidence.png" alt="POPE Yes rates for absent objects, and the gap between retained and pruned objects" width="62%">
</p>

<p align="center">
  <sub><b>Answers follow the retained evidence on POPE.</b> (a) “Yes” rate for objects that are not in the image.
  (b) “Yes” rate for present objects covered by the retained tokens minus that for present objects that were pruned away.</sub>
</p>

### A closer look

<p align="center">
  <img src="assets/gqa_case.png" alt="A selected GQA example where SFT and OPSD claim a bag that is not in the image, and GQA existence-question rates" width="100%">
</p>

<p align="center">
  <sub><b>A selected GQA example with VisPruner-based selection.</b> From the same 64 of 280 visual tokens, SFT and OPSD claim a bag
  that is not in the image (dashed ellipses), and ResiSight answers correctly. (c) “Yes” rates on GQA existence questions
  for absent (top) and present (bottom) objects.</sub>
</p>

### Other backbones at 1% retention

<div align="center">
<table>
  <tr><th rowspan="2" align="left">Benchmark</th><th colspan="2" align="center">Qwen3.5-4B</th><th colspan="2" align="center">LLaVA-OneVision-1.5-4B</th></tr>
  <tr><th align="center">Frozen</th><th align="center">ResiSight</th><th align="center">Frozen</th><th align="center">ResiSight</th></tr>
  <tr><td align="left">M3CoT</td><td align="center">33.22</td><td align="center"><b>43.87</b> <sub>+10.66</sub></td><td align="center">26.96</td><td align="center"><b>41.50</b> <sub>+14.54</sub></td></tr>
  <tr><td align="left">VQAv2-Lite</td><td align="center">41.40</td><td align="center"><b>48.20</b> <sub>+6.80</sub></td><td align="center">47.20</td><td align="center"><b>48.40</b> <sub>+1.20</sub></td></tr>
  <tr><td align="left">MME</td><td align="center">956.9</td><td align="center"><b>1348.3</b> <sub>+391.5</sub></td><td align="center">1229.2</td><td align="center"><b>1332.2</b> <sub>+103.1</sub></td></tr>
  <tr><td align="left">GQA</td><td align="center">36.44</td><td align="center"><b>40.51</b> <sub>+4.06</sub></td><td align="center">39.50</td><td align="center"><b>41.49</b> <sub>+2.00</sub></td></tr>
</table>
</div>

<p align="center">
  <sub>VisPruner-based selection. Same metrics as above. Small numbers: gain over the frozen model.
This repository contains the Qwen3.5-9B training code.</sub>
</p>

## 🚀 Quick start

```bash
# Install (first install PyTorch 2.7.1 built for your CUDA version)
pip install -e .

# 1. Download the 3,538 M3CoT training examples
python scripts/prepare_m3cot.py

# 2. Cache the frozen features and the visual-token ranking
torchrun --nproc_per_node=8 scripts/build_cache.py --config configs/resisight_multibudget.yaml

# 3. Train the decoder LoRA
torchrun --nproc_per_node=8 scripts/train.py --config configs/resisight_multibudget.yaml
```

| Configuration | Visual tokens kept | Used for |
|:--|:--:|:--|
| `configs/resisight_multibudget.yaml` | 100% · 33.3% · 22.2% · 11.1% | one decoder for many budgets |
| `configs/resisight_fixed_1pct.yaml` | 1% | the extreme 1% budget |

> [!TIP]
> Training runs on 1, 2, 4 or 8 GPUs with 48 GB each (we used NVIDIA L40S) and takes about
> 14 hours on 8 GPUs. If it stalls right after the weights load, set `NCCL_P2P_DISABLE=1`.

<details>
<summary><b>More options</b></summary>
<br>

- **Resume** an interrupted run with the same number of GPUs:
  `--resume outputs/resisight-multibudget/checkpoint-00001000`
- **Override** any setting: `--set training.output_dir=outputs/run2`
- **Log to Weights & Biases:** `pip install -e ".[tracking]"`, run `wandb login`, then add
  `--set training.tracking.wandb.enabled=true`
- **Faster kernels** for Qwen3.5's linear-attention layers: `pip install -e ".[kernels]"`
- **Use the trained LoRA:** it is saved in `outputs/<run>/final_adapter/` and loads with
  `peft.PeftModel.from_pretrained` on top of `Qwen/Qwen3.5-9B`

</details>

## 📁 Repository

```
ResiSight/
├── configs/          multi-budget and fixed-1% training configurations
├── data/             the M3CoT training IDs
├── scripts/          prepare data · build the cache · train
└── src/resisight/
    ├── compression/  training-free visual-token compressor
    ├── model/        backbone, LoRA and compressed sequences
    ├── data/         M3CoT records, prompts and feature cache
    └── training/     objective with CBCG and PHR, rollout, EMA teacher, trainer
```

## 🙏 Acknowledgements

Built on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B),
[M3CoT](https://aclanthology.org/2024.acl-long.446/),
[VisPruner](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Text-Visual_Attention_Exploiting_Visual_Cues_for_Effective_Token_Pruning_ICCV_2025_paper.html),
[🤗 Transformers](https://github.com/huggingface/transformers) and
[PEFT](https://github.com/huggingface/peft).

## 📜 License

Released under the Apache License 2.0. Qwen3.5-9B and M3CoT come with their own licenses.
