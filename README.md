# Does adversarial attack exploit interference? Superposition in a Llama 3.2 1B transcoder

This repository tests whether the interference caused by superposition is a usable adversarial vulnerability in a real language model. It is motivated by Anthropic's work on adversarial vulnerability as a consequence of superposition in a toy model (the adversarial-examples section of *Toy Models of Superposition*, 2022). Instead of a toy model, the attack here is run on a pretrained **single-layer transcoder** of **Llama 3.2 1B**.

Full write-up: [`MATS_Adversarial_Attack_final.pdf`](MATS_Adversarial_Attack_final.pdf) (17 pages, figures included).

## TL;DR

- **Attack:** a small perturbation δ is added in the sparse feature space of a transcoder at one token position, constrained to an L2 ball of radius ε and optimised with projected gradient descent (PGD).
- **Three attack styles:** maximise the error in a later layer's feature activations (`nif`, no interference reward); maximise that error while also rewarding interference (`if`); or optimise interference only (`onf`).
- **Interference is not the same as error.** Each attack mostly improves the objective it is given. Rewarding interference does not raise the feature error, and a large interference score does not collapse the later features' activations.
- **Interference still matters downstream.** An interference-only attack barely moves the target layer's features, yet it disturbs later activations and output distributions at a level comparable to attacks that optimise error directly (in the write-up's reading; see the caveats under Results).
- **Distributed attacks are stronger.** Running the interference-only attack across several layers produced a much larger target-layer error (up to about 10⁶ in one saved run) than any single-layer attack.
- **Direct logit attack.** When the goal is to make a chosen token the top prediction, cross-feature interference matters most at layers 11–13, and per-feature (diagonal) miscalibration matters more by layer 15.

## Repository contents

All files are in the repository root. Each notebook is a Colab notebook (T4 GPU) that can be downloaded and run.

| File | What it does | Colab |
|---|---|---|
| `adversarial_attack_llama_3_2_1b_(2).ipynb` | Main single-layer experiment: PGD attack in transcoder feature space (attack layer 2, target layer 10) with `if` / `nif` / `onf` modes, 3 ε values, 5 seeds, 30 epochs; training-dynamics plots | [Open](https://colab.research.google.com/github/Surya-2006-gif/Adversarial-Attack-using-superposition/blob/main/adversarial_attack_llama_3_2_1b_%282%29.ipynb) |
| `adversarial_attack_downstream_effect (3).ipynb` | Downstream effect of the single-layer attacks: MSE, cosine similarity and KL divergence at a later residual stream and at the logits | [Open](https://colab.research.google.com/github/Surya-2006-gif/Adversarial-Attack-using-superposition/blob/main/adversarial_attack_downstream_effect%20%283%29.ipynb) |
| `adversarial_attack_llama_3_2_1b_distributed.ipynb` | Distributed interference-only attack across layers 2, 4, 6 and 8 (sequential, layer-by-layer with residual caching) | [Open](https://colab.research.google.com/github/Surya-2006-gif/Adversarial-Attack-using-superposition/blob/main/adversarial_attack_llama_3_2_1b_distributed.ipynb) |
| `adversarial_attack_logits_with_attribution_final.ipynb` | Logit-targeted attack, and the cross-feature vs self-feature ablation test | [Open](https://colab.research.google.com/github/Surya-2006-gif/Adversarial-Attack-using-superposition/blob/main/adversarial_attack_logits_with_attribution_final.ipynb) |
| `MATS_Adversarial_Attack_final.pdf` | The write-up | |

## Method

### Setup

- **Model:** `meta-llama/Llama-3.2-1B` (16 layers, d_model 2048), loaded through TransformerLens (`TransformerBridge`).
- **Transcoders:** `mntss/transcoder-Llama-3.2-1B` on Hugging Face, one single-layer transcoder per layer, dictionary size 131,072. The transcoder replaces the MLP output at the attack layer with `W_dec · features + W_skip · x + b_dec`, so even an unperturbed run is a transcoder-substituted model. All "baseline" numbers below compare against this transcoder-reconstruction baseline.
- **Data:** a toy dataset of 12 prompts, `What month comes after {month}? ` for the 12 months.

### The perturbation

A perturbation vector `s` (one value per transcoder feature) is added to the post-ReLU feature activations at one token position (position 6 of the tokenised prompt in all experiments) of the attack layer. It is constrained to an L2 ball of radius ε, and optimised with PGD (learning rate 1e-3). `s` starts as a tiny random vector, because the interference objective has zero gradient exactly at `s = 0`.

### Interference

With `W_dec` the decoder matrix and `G = W_dec W_decᵀ` its Gram matrix, the interference of a perturbation is

```
interference(s) = || G s − s ||₂
```

This equals the sum of two terms (the notebooks decompose it this way for the logit attack): a **cross-feature** term (the off-diagonal part of G acting on s) and a **self** term, `(‖d_i‖² − 1) · s_i`, the per-feature (diagonal) miscalibration when decoder directions are not unit norm.

### Attack modes (`exploit_interference`)

| Label | Meaning | Loss |
|---|---|---|
| `nif` | No interference reward | −MSE of the target layer's pre-ReLU feature activations (perturbed vs original) |
| `if` | Interference reward | −MSE − 0.01 · interference |
| `onf` | Interference only | −0.01 · interference |
| `rp` | Random perturbation baseline in the same ε-ball | not optimised |

Run names have the form `a_{attack layer}_t_{target layer}_e_{ε}_{mode}`, for example `a_2_t_10_e_0.5_onf`. The write-up's legend labels (`0.5_nif`, `1_if`, `2_onf`, ...) use the same ε-then-mode scheme, with ε taken from the run name.

### Experiments

1. **Single-layer attack** (attack layer 2, target layer 10, position 6): 3 ε values (0.5, 1, 2) × 3 modes, 5 seeds each, 30 epochs, batch size 1.
2. **Downstream effect:** for each saved perturbation, compare the true model with the transcoder-substituted model at the layer-10 residual stream (MSE and cosine similarity) and at the last position's logits (KL divergence over the top-100 tokens of the clean distribution).
3. **Distributed attack:** the interference-only attack applied at layers 2, 4, 6 and 8 with ε = 2. The notebook uses a proxy: layers are optimised one at a time in ascending order, each fitted against the frozen, already-perturbed output of earlier layers (cached), so only one transcoder is in GPU memory at a time. This is coordinate ascent, not joint optimisation.
4. **Logit attack:** a perturbation in one transcoder layer is optimised so that a chosen token becomes the top prediction (hinge loss on the margin to the best other token), with interference rewarded (`reward`) or ignored (`off`). ε = 2.
5. **Causal ablation test:** take the perturbation from every training epoch and zero out 20% of its entries, chosen as (a) the entries contributing most to the cross-feature term, (b) the entries contributing most to the self term, or (c) a random 20%. Measure how much the margin loss gets worse. 5 seeds, layers 11–15, both interference conditions.

## Tests done

| Test | What it checks |
|---|---|
| Training dynamics for `if` / `nif` / `onf` (loss, interference, norms) | Does each mode optimise what it is told to, and are the two objectives linked? |
| Random-perturbation baseline (`rp`) | Is the optimised perturbation better than a random one in the same ε-ball? |
| Downstream MSE, cosine similarity and KL | Does the effect of a single-layer attack propagate? |
| Distributed attack over layers 2, 4, 6, 8 | Does stacking layers amplify the effect? |
| Logit-target attack with interference rewarded vs off | Can interference be used to make an arbitrary token the top prediction? |
| Cross vs self vs random 20% ablation | Is interference what makes the logit attack work, or merely present alongside it? |

## Results

Numbers marked ≈ were read off the notebooks' saved plots; the other numbers are printed in the notebooks' saved outputs.

### 1. Single-layer attack (attack layer 2 → target layer 10)

Final-epoch error in the target layer's feature activations (the "direct loss", as MSE), by ε and mode:

| ε | `nif` | `if` | `onf` |
|---|---|---|---|
| 0.5 | ≈19 | below 1 | below 1 |
| 1 | ≈65–69 | ≈39–76 (median ≈64) | below 1 |
| 2 | ≈208 | ≈208–211 | ≈1.6 |

- **Each mode optimises its own objective.** `nif` and `if` drive the error up; `onf` leaves it near zero while its (weighted) interference loss grows to about 6, 12 and 24 for ε = 0.5, 1 and 2, which corresponds to a raw interference value of about 600, 1,200 and 2,400 (the weight is 0.01).
- **`if` does not use interference to raise the error.** In the `if` runs the interference reward rises early and then sags as the optimiser shifts to the error term, so the write-up concludes that raising error and raising interference can be achieved independently.
- **Norm saturation.** At the largest ε, many runs end with the perturbation norm pinned at the L2 bound; once there, the optimiser keeps increasing loss and interference by re-arranging mass inside the same norm budget, which shows as vertical segments in the norm-vs-loss plots.
- **Random baseline.** The write-up reports that `onf` does no better than a random perturbation on target-layer error at any scale (its Fig. 5). The saved notebook outputs do not contain the `rp` runs (see Limitations).

### 2. Downstream effect

MSE at the layer-10 residual stream between the perturbed run and the unperturbed transcoder run (the notebook's "delta MSE"), median per class, read off the saved box plot. For scale, the unperturbed transcoder run itself has MSE 0.030 and cosine similarity 0.344 against the true model.

| Class | Downstream MSE (≈) |
|---|---|
| `0.5_onf` | 0.04 |
| `0.5_if` | 0.05 |
| `0.5_nif` | 0.6 |
| `1_if` | 0.26–0.32 |
| `1_onf` | 0.43–0.49 |
| `1_nif` | 1.1 (range 0.7–1.45) |
| `2_if` | 1.0–1.2 |

The notebook's KL divergence at the last position (also a delta metric) falls mostly between about 2 and 4 for every class, with overlapping ranges and no clear separation by attack type; some `0.5_onf` and `0.5_if` runs sit lower, around 0.7–0.9.

The write-up's reading is that the downstream effect of `onf` is comparable to that of `if` and `nif` at matched ε, even though `onf` never optimises downstream error. The plots support this for KL and, at ε = 0.5, for MSE (where `onf` and `if` are both close to the baseline and far below `nif`). At ε = 1 the median MSE of `onf` (≈0.45) is higher than `if` (≈0.29) but well below `nif` (≈1.1), so the overlap is partial rather than complete for MSE.

### 3. Distributed attack (interference only, ε = 2, 10 epochs, one run)

Final-epoch median values per attack layer in the sequential proxy:

| Attack layer | Target-layer feature MSE | Raw interference gain | Final L2 norm of s |
|---|---|---|---|
| 2 | 0.73 | 1,636 | 1.37 |
| 4 | 1.8 × 10⁴ | 1,327 | 1.23 |
| 6 | 5.9 × 10³ | 3,175 | 1.90 |
| 8 | 1.0 × 10⁶ | 991 | 1.07 |

Stacking layers produces target-layer errors many orders of magnitude above the single-layer interference-only attack at layer 2 (0.73 here, about 1.6 in the single-layer grid). The growth is not monotonic across stages (layer 6 is below layer 4), and the largest value comes from the final stage. The write-up also reports that interference alone does not raise MSE even at very large scale, and that it is the cumulative effect across layers that causes the spike (its Fig. 8).

### 4. Logit attack and causal ablation

Mean over 5 seeds, attack layers 11–15, ε = 2, 20 epochs, target token id 6 (one token), margin loss with the best other token. The table gives the final-epoch increase in margin loss (worse attack) after zeroing 20% of the perturbation, read off the saved plot:

| Layer | Condition | Cross-feature ablation | Self ablation | Random ablation |
|---|---|---|---|---|
| 11 | reward / off | ≈4.0 / ≈4.9 | ≈3.9 / ≈4.2 | ≈0.1 / ≈0.3 |
| 12 | reward / off | ≈2.5 / ≈3.3 | ≈2.5 / ≈3.0 | ≈0.0 / ≈0.4 |
| 13 | reward / off | ≈4.4 / ≈4.6 | ≈3.8 / ≈3.9 | ≈0.6 / ≈0.7 |
| 14 | reward / off | ≈4.5 / ≈5.4 | ≈5.3 / ≈5.4 | ≈1.5 / ≈1.6 |
| 15 | reward / off | ≈6.5 / ≈6.7 | ≈7.6 / ≈7.7 | ≈2.1 / ≈2.2 |

- **Depth shifts the mechanism.** Cross-feature ablation hurts at least as much as self ablation at layers 11–13; the two are level at layer 14 (without the interference reward; with it, self already leads) and self ablation clearly leads at layer 15. This is the write-up's finding that reliance moves from cross-feature interference towards per-feature (diagonal) miscalibration with depth.
- **Both ablations are far above random** at every layer, so the attack exploits real transcoder structure, not just arbitrary perturbation mass.
- **Rewarding interference changes little** in this test: the pattern is nearly the same with the reward on and off.

## Inference

1. **Interference and error are separable.** Maximising feature error does not require interference, and maximising interference does not raise feature error. An attacker (or a defender measuring vulnerability) cannot read one off the other.
2. **A single-layer interference attack is quiet at its target layer and louder downstream.** At the target layer an interference-only attack barely changes feature activations, but later residual-stream activations and output distributions are disturbed by an amount comparable to attacks that optimise error directly, at least at small ε.
3. **Depth and layer interaction matter more than interference at one layer.** The strongest effects in these experiments come from combining perturbations across layers, not from any single-layer interference attack.
4. **For output-targeted attacks, the useful structure changes with depth.** Cross-feature interference is the larger contributor at layers 11–13; per-feature miscalibration takes over by layer 15.
5. **Whether the optimised interference attack beats a random perturbation is open.** The write-up reports that it does not on target-layer error; the comparison runs are not in the saved outputs.

## Limitations

- **Toy dataset.** 12 prompts from one template, one token position (6). Results may not carry over to other prompts, positions or tasks.
- **The model is weak at the task.** Llama 3.2 1B, the largest model that fit on the free Colab GPU, could not consistently answer "What month comes after {month}?" correctly, so "attack success" is not measured against a reliably solved task.
- **Success is measured by activation error, not by task failure.** The single-layer and distributed experiments report feature MSE, cosine similarity and KL. They do not report accuracy on the month question, so the write-up's wording about "model failure" is not backed by an accuracy measurement in the notebooks.
- **One attack and target layer pair for the main grid** (attack layer 2, target layer 10), one ε grid, and one run for the distributed attack (no seeds).
- **The distributed attack is a proxy.** It is coordinate ascent through cached activations, not the joint optimisation of all layers, and it can find different solutions.
- **The interference measure includes the diagonal term.** Because `G s − s` also contains `(‖d_i‖² − 1) s_i`, "interference" here is cross-feature plus self-miscalibration, not purely off-diagonal. The ablation experiment separates them.
- **Some reported results have no saved output in the notebooks:**
  - The random-perturbation function `random_perturbation_residual` is defined in the main notebook but never called in it, and the downstream notebook plots 7 of the 9 classes (`2_nif`, `2_onf` and `rp` are missing from its plots).
  - The logit-target sweep over tokens ranked 100–500 and layers 11–15 has no saved output, and the attribution sweep was interrupted at its start. Only the causal-ablation cell, which uses a single target token (id 6), has saved results.
- **No significance tests.** The saved plots show spread across seeds or perturbation files, but there are no confidence intervals or statistical tests.
- **The write-up's legend appears to have typos.** It lists `0.5_onf` as ε = 1 and `1_onf` as ε = 2, which does not match the run names or the plot labels (0.5 and 1).
- **Hard-coded paths.** The notebooks read and write under `/content` (Colab). The downstream notebook loads perturbation files from `/content/<run>/<run>/`, which does not appear to match the folder layout the main notebook writes, so a manual step is needed (see below). The distributed notebook writes its CSV without creating the folder, so create it first.

## How to rerun

All notebooks were run on a Colab **T4 GPU**. The attack functions load two transcoders (about 1 GB each) and the model (about 2.5 GB), so a free T4 is sufficient but slow for the full grid.

### Prerequisites

1. **Hugging Face access to Llama 3.2.** `meta-llama/Llama-3.2-1B` is a gated model: accept its license on Hugging Face and add a read token as a Colab secret named `HF_TOKEN`. The transcoders (`mntss/transcoder-Llama-3.2-1B`) download automatically.
2. **Dependencies.** The first cell of each notebook runs `pip install transformer_lens`. The saved runs used `transformer_lens` 3.8.0, with `TransformerBridge`; use a recent version.

### Steps

1. Click a Colab link in the table above, or download the `.ipynb` file and upload it at [colab.research.google.com](https://colab.research.google.com) via **File → Upload notebook**.
2. **Runtime → Change runtime type → T4 GPU.**
3. Run the cells top to bottom.

### Order and what each notebook produces

| Order | Notebook | Notes |
|---|---|---|
| 1 | `adversarial_attack_llama_3_2_1b_(2).ipynb` | Runs the full grid: 3 ε × 3 modes × 5 seeds × 30 epochs. Each configuration is saved as `/content/a_2_t_10_e_{ε}_{mode}/` and zipped as `/content/a_2_t_10_e_{ε}_{mode}.zip`. Download the zips before the session ends. The plots at the end are built from the in-memory results |
| 2 | `adversarial_attack_downstream_effect (3).ipynb` | Needs the nine zips in `/content`. It extracts them and expects the perturbation `.pt` files in `/content/<run>/<run>/`, so you may need to arrange the extracted folders to match. The `rp` (random) zips are not produced by the main notebook; to include the random baseline, call `random_perturbation_residual` yourself with the same settings |
| 3 | `adversarial_attack_llama_3_2_1b_distributed.ipynb` | One run of the sequential distributed attack on layers [2, 4, 6, 8] (ε = 2, 10 epochs). Writes `history.csv` and `perturbation_history.pt` under `/content/a_2_4_6_8_t_10_e_2/` (create the folder first if it does not exist) |
| 4 | `adversarial_attack_logits_with_attribution_final.ipynb` | The token sweeps (ranks 100–500, layers 11–15) are expensive; the causal-ablation cell (5 seeds × layers 11–15, `N_LAST_LAYERS`/`N_SEEDS` set in the cell) is the one with saved results |

Notebooks 1, 3 and 4 are independent of each other. The saved notebooks logged no total runtimes for the grid. For a quick test, lower `n_runs_per_layer` and `epochs` in the sweep call, or run a single ε and mode.

### Reproducibility

Seeds are drawn per run in the main notebook (unique random seeds per run, recorded in each run's folder name and in `manifest.csv`), the logit-attack notebook uses seeds 0–4, and the distributed run uses `seed=None`. Expect numbers to differ slightly between reruns.

## References

- Elhage et al. *Toy Models of Superposition.* Anthropic, 2022.
- Transcoders: `mntss/transcoder-Llama-3.2-1B`, https://huggingface.co/mntss/transcoder-Llama-3.2-1B
- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens
