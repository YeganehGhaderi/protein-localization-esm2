# Protein Subcellular Localization with Protein Language Models

[![Tests](https://github.com/YeganehGhaderi/protein-localization-esm2/workflows/Tests/badge.svg)](https://github.com/YeganehGhaderi/protein-localization-esm2/actions)

Predicting protein subcellular localization across ten cellular compartments from amino-acid sequences using classical machine learning, convolutional neural networks, and pretrained protein language models.

This project benchmarks four approaches on DeepLoc 1.0, investigates parameter-efficient fine-tuning of ESM-2, and explores the biological relevance of sequence regions through terminal-masking ablation and attention analysis.

## Experimental Overview

```mermaid
flowchart TD
    A["DeepLoc 1.0 protein sequences"] --> B["Data splitting"]
    B --> C["k-mer + XGBoost"]
    B --> D["1D CNN"]
    B --> E["Frozen ESM-2 + MLP"]
    B --> F["ESM-2 + LoRA"]
    C --> G["Test evaluation"]
    D --> G
    E --> G
    F --> G
    G --> H["Accuracy and Macro-F1"]
```

## Research Report

[Read the full Independent Research Project Report (PDF)](Protein_Localization_Research_Report_Yeganeh_Ghaderi.pdf)

## Key findings

- ESM-2 + LoRA achieved **76.5% test accuracy and 0.615 macro-F1** across three training seeds.
- LoRA improved test accuracy by 2.5 percentage points and macro-F1 by 3.7 percentage points compared with frozen ESM-2 embeddings.
- Fine-tuning required only 310,986 trainable parameters, approximately 0.9% relative to the nominal 35M-parameter backbone.
- Masking the first 50 amino acids reduced validation accuracy from 78.3% to 61.9%, with particularly large recall reductions for mitochondrial and plastid proteins.
- Rare cellular compartments, particularly peroxisomes and lysosomes/vacuoles, remain challenging.

## Dataset

The project uses the [DeepLoc 1.0 dataset](https://services.healthtech.dtu.dk/services/DeepLoc-1.0/).

The 146 proteins annotated with two locations (Cytoplasm-Nucleus) are excluded, resulting in a single-label classification task covering ten compartments.

| Split | Number of proteins |
|---|---:|
| Training | 8,867 |
| Validation | 2,218 |
| Official test | 2,773 |
| Total | 13,858 |

The dataset is stored locally as `data/deeploc_data.fasta` and is not included in this repository.

### Data splitting and evaluation protocol

The official DeepLoc test partition is held out during model development. The remaining proteins are divided into training and validation sets using approximate sequence-similarity grouping based on shared 5-mers and connected components.

This approach reduces potential homology leakage between training and validation sets but does not guarantee complete homology independence.

All four models are evaluated using three training seeds (0, 1, and 2) on a fixed data split.

The official test set is evaluated after model configurations are fixed. Subsequent error analysis uses saved test predictions, while ablation and attention experiments are conducted on validation data.

## Models

| Model | Architecture |
|---|---|
| k-mer + XGBoost | Relative frequencies of 1-, 2-, and 3-mers |
| 1D CNN | Amino-acid embeddings, parallel convolutions, masked global max pooling, and a linear classifier |
| Frozen ESM-2 + MLP | Mean-pooled pretrained protein embeddings followed by an MLP |
| ESM-2 + LoRA | Parameter-efficient fine-tuning with low-rank attention adapters and an MLP classification head |

### Classical baseline

The XGBoost model uses L1-normalized k-mer frequencies. The feature vocabulary is fitted exclusively on training data.

### Convolutional neural network

The CNN is trained from scratch using amino-acid embeddings, parallel convolutional layers with kernel sizes 3, 9, and 15, and masked global max pooling.

### Frozen ESM-2 embeddings

Protein representations are extracted using `facebook/esm2_t12_35M_UR50D`. The pretrained backbone remains frozen, and only the downstream MLP classification head is trained.

### ESM-2 with LoRA

Low-rank adapters are applied to the query and value projections of the ESM-2 attention layers.

| Hyperparameter | Value |
|---|---:|
| Backbone | ESM-2 (35M) |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Adapter learning rate | 3e-4 |
| Classification head learning rate | 1e-3 |
| Batch size | 16 |
| Training epochs | 4 |
| Adapter parameters | 184,320 |
| Classification head parameters | 126,666 |
| Total trainable parameters | 310,986 |
| Mixed precision | bfloat16 |

The CNN and frozen ESM-2 models use sequences limited to 1,000 residues, retaining the first and last 500 residues for longer proteins.

LoRA fine-tuning uses a maximum of 510 residues, retaining the first and last 255 residues, to accommodate a 6 GB GPU memory budget.

## Results

### Official test set

Mean ± standard deviation over three training seeds.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| k-mer + XGBoost | 0.514 ± 0.002 | 0.335 ± 0.008 |
| 1D CNN | 0.603 ± 0.005 | 0.416 ± 0.002 |
| Frozen ESM-2 (35M) + MLP | 0.740 ± 0.001 | 0.578 ± 0.006 |
| **ESM-2 (35M) + LoRA** | **0.765 ± 0.003** | **0.615 ± 0.013** |

### Validation set

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| k-mer + XGBoost | 0.522 ± 0.001 | 0.344 ± 0.003 |
| 1D CNN | 0.614 ± 0.007 | 0.426 ± 0.012 |
| Frozen ESM-2 (35M) + MLP | 0.750 ± 0.004 | 0.655 ± 0.008 |
| **ESM-2 (35M) + LoRA** | **0.791 ± 0.004** | **0.665 ± 0.005** |

Pretrained protein representations provide the largest performance improvement over the non-pretrained baselines.

LoRA fine-tuning provides an additional improvement in accuracy. Its validation macro-F1 advantage is relatively small compared with seed-to-seed variation, whereas both metrics improve on the official test partition.

These results represent descriptive comparisons rather than formal statistical significance claims.

The larger validation-to-test macro-F1 gap observed in the ESM-2 models is consistent with a more challenging test distribution, although the cause of this gap has not been established experimentally.

## Error analysis

### Per-class test F1

Mean F1 across three training seeds.

| Compartment | Support | XGBoost | CNN | Frozen ESM-2 | LoRA |
|---|---:|---:|---:|---:|---:|
| Cell membrane | 273 | 0.521 | 0.604 | 0.749 | 0.737 |
| Cytoplasm | 508 | 0.345 | 0.432 | 0.633 | 0.657 |
| Endoplasmic reticulum | 173 | 0.336 | 0.384 | 0.549 | 0.601 |
| Extracellular | 393 | 0.599 | 0.790 | 0.877 | 0.901 |
| Golgi apparatus | 70 | 0.019 | 0.041 | 0.290 | 0.402 |
| Lysosome/Vacuole | 64 | 0.040 | 0.029 | 0.165 | 0.245 |
| Mitochondrion | 302 | 0.478 | 0.625 | 0.798 | 0.849 |
| Nucleus | 808 | 0.655 | 0.716 | 0.823 | 0.837 |
| Peroxisome | 30 | 0.000 | 0.000 | 0.138 | 0.074 |
| Plastid | 152 | 0.361 | 0.545 | 0.760 | 0.850 |

LoRA achieves the highest mean F1 in eight of the ten compartments.

The largest remaining challenges involve underrepresented classes, particularly peroxisomes and lysosomes/vacuoles. Frozen ESM-2 performs better than LoRA for peroxisomal and cell-membrane proteins.

### Confusion matrix

![LoRA test confusion matrix](outputs/confusion_matrix_lora_test.png)

*Row-normalized confusion matrix obtained by pooling predictions from three training seeds. Pooled predictions represent repeated observations of the same test proteins rather than independent samples.*

The most prominent misclassification patterns include:

| True compartment | Predicted compartment | Error rate |
|---|---|---:|
| Peroxisome | Cytoplasm | 50% |
| Lysosome/Vacuole | Cell membrane | 28% |
| Cytoplasm | Nucleus | 25% |
| Golgi apparatus | Cytoplasm | 25% |
| Peroxisome | Endoplasmic reticulum | 18% |
| Lysosome/Vacuole | Extracellular | 17% |
| Endoplasmic reticulum | Cell membrane | 16% |
| Lysosome/Vacuole | Endoplasmic reticulum | 16% |

Several errors involve compartments associated with intracellular trafficking and the secretory pathway. Overlapping targeting features may contribute to these errors, although the confusion matrix alone cannot establish their biological causes.

## Terminal-masking ablation

To investigate the importance of different protein sequence regions, a controlled masking experiment is performed using the trained LoRA models.

The experiment includes 1,822 validation proteins with sequence lengths of at least 200 residues.

Four conditions are evaluated:

- Original sequence.
- N-terminal masking: first 50 residues replaced with X.
- Internal masking: residues 101–150 replaced with X.
- C-terminal masking: final 50 residues replaced with X.

Sequence length is preserved in every condition. Internal masking serves as a control for perturbing an equally sized sequence region.

All conditions use the same validation proteins and three saved LoRA checkpoints without retraining.

### Overall ablation results

| Condition | Accuracy | Macro-F1 |
|---|---:|---:|
| Original | 0.783 ± 0.004 | 0.670 ± 0.005 |
| N-terminal masked | 0.619 ± 0.002 | 0.426 ± 0.012 |
| Internal masked | 0.768 ± 0.005 | 0.627 ± 0.002 |
| C-terminal masked | 0.746 ± 0.004 | 0.615 ± 0.006 |

| Masked region | Accuracy decrease | Macro-F1 decrease |
|---|---:|---:|
| N-terminal | 16.4 pp | 24.4 pp |
| Internal | 1.5 pp | 4.3 pp |
| C-terminal | 3.7 pp | 5.5 pp |

Differences are calculated from rounded mean values.

N-terminal masking produces the largest performance reduction, indicating substantial sensitivity to information located near the beginning of protein sequences.

### Class-specific recall

| Compartment | Original | N-terminal masked | Internal masked | C-terminal masked |
|---|---:|---:|---:|---:|
| Cell membrane | 0.812 | 0.723 | 0.776 | 0.705 |
| Cytoplasm | 0.677 | 0.692 | 0.635 | 0.629 |
| Endoplasmic reticulum | 0.720 | 0.568 | 0.678 | 0.627 |
| Extracellular | 0.896 | 0.584 | 0.905 | 0.894 |
| Golgi apparatus | 0.434 | 0.264 | 0.403 | 0.421 |
| Lysosome/Vacuole | 0.104 | 0.104 | 0.125 | 0.181 |
| Mitochondrion | 0.836 | 0.156 | 0.827 | 0.792 |
| Nucleus | 0.887 | 0.886 | 0.906 | 0.882 |
| Peroxisome | 0.273 | 0.076 | 0.015 | 0.000 |
| Plastid | 0.916 | 0.051 | 0.875 | 0.899 |

### Biological interpretation

N-terminal masking produces particularly large recall reductions for:

- **Plastid proteins:** 0.916 → 0.051.
- **Mitochondrial proteins:** 0.836 → 0.156.
- **Extracellular proteins:** 0.896 → 0.584.

These findings are consistent with the biological importance of N-terminal transit peptides and secretory signal peptides.

In contrast, nuclear protein recall remains nearly unchanged after N-terminal masking, consistent with localization signals that are not necessarily restricted to the beginning of the protein sequence.

Peroxisomal recall decreases to zero after C-terminal masking. However, the low class support and substantial reduction under internal masking prevent a specific conclusion about peroxisomal targeting motifs.

Replacing residues with X introduces an artificial perturbation. Therefore, these results demonstrate regional sensitivity rather than direct identification of specific biological targeting signals.

## Exploratory attention analysis

The final-layer attention of the pretrained, non-fine-tuned ESM-2 backbone is examined independently of the LoRA classifier.

Validation proteins with sequence lengths between 200 and 510 residues are selected, with up to 40 proteins sampled per compartment.

Attention weights are averaged across heads, special-token positions are excluded, and the attention received by each residue is normalized.

The attention mass of the first and last 50 residues is divided by the corresponding expected mass under uniform attention.

A ratio of 1.0 represents uniform attention.

| Compartment | N-terminal ratio | C-terminal ratio |
|---|---:|---:|
| Cell membrane | 0.94 | 0.95 |
| Cytoplasm | 0.96 | 0.95 |
| Endoplasmic reticulum | 0.95 | 0.96 |
| Extracellular | 0.97 | 0.99 |
| Golgi apparatus | 0.96 | 0.94 |
| Lysosome/Vacuole | 0.96 | 0.99 |
| Mitochondrion | 0.98 | 0.96 |
| Nucleus | 0.96 | 0.96 |
| Peroxisome | 0.98 | 0.94 |
| Plastid | 0.99 | 0.95 |

All class-average ratios are close to, but below, one. This aggregated metric does not provide evidence of preferential attention toward terminal regions.

This observation does not contradict the masking experiment because the two analyses examine different model states and different quantities.

Attention weights alone should not be interpreted as causal explanations of classifier predictions.

## Comparison with published DeepLoc

The original DeepLoc study by Almagro Armenteros et al. (2017) reports an accuracy of approximately 78% for ten subcellular localization categories, with 77.97% reported in Table 7.

| Method | Test accuracy |
|---|---:|
| Original DeepLoc | 77.97% |
| ESM-2 (35M) + LoRA — this project | 76.50% |

The present model achieves a test accuracy within approximately 1.5 percentage points of the original published DeepLoc result.

However, this is a contextual comparison rather than an identical-protocol reproduction. Input representations, architectures, preprocessing, and training procedures differ.

The original study's Gorodkin measure is not equivalent to macro-F1 and is not directly compared with it here.

No state-of-the-art or statistical equivalence claim is made.

## Limitations

- Three training seeds on a single data split provide a limited estimate of experimental variability.
- Approximate 5-mer-based grouping does not guarantee complete homology independence.
- Potential overlap between the downstream evaluation dataset and ESM-2 pretraining data has not been assessed.
- Rare classes have limited support and unstable performance estimates.
- Dual-location proteins are excluded from the classification task.
- Different sequence-length limits introduce a potential confounding factor when comparing models.
- LoRA training is limited to four epochs under the available computational budget, and validation macro-F1 was still increasing at the final epoch.
- Artificial residue masking may introduce out-of-distribution inputs.
- Attention analysis examines the pretrained backbone rather than the fine-tuned classifier.
- No independent external dataset or experimental protein-localization assay is used.

## Repository structure

    protein-localization-esm2/
    ├── src/
    │   ├── data.py
    │   ├── models.py
    │   ├── train.py
    │   ├── esm_embed.py
    │   ├── lora.py
    │   └── analysis.py
    ├── notebooks/
    │   ├── 01_baseline_and_cnn.ipynb
    │   ├── 02_frozen_esm2.ipynb
    │   ├── 03_lora_esm2.ipynb
    │   ├── 04_test_evaluation.ipynb
    │   ├── 05_error_analysis.ipynb
    │   ├── 06_terminal_ablation.ipynb
    │   └── 07_attention_profile.ipynb
    ├── tests/
    ├── outputs/
    │   ├── lora_esm2_results.csv
    │   ├── test_results.csv
    │   ├── test_predictions.csv
    │   ├── per_class_f1_test.csv
    │   ├── confusion_matrix_lora_test.png
    │   ├── ablation_val.csv
    │   └── attention_terminal_ratio_val.csv
    ├── requirements.txt
    └── README.md

## Reproducing the experiments

1. Clone the repository and create an isolated Python environment.

2. Install a PyTorch build compatible with the available GPU and CUDA environment.

3. Install project dependencies:

       pip install -r requirements.txt

4. Download the DeepLoc 1.0 FASTA dataset and save it as `data/deeploc_data.fasta`.

5. Run the unit tests from the repository root:

       python -m pytest -q

   The local test suite passed all 12 tests during development.

6. Start Jupyter Notebook:

       jupyter notebook

7. Run notebooks 01–03 in order to reproduce training and generate the three local LoRA checkpoints.

8. Notebook 04 evaluates the fixed configurations on the official test set. It includes a guard against accidental repeated evaluation. The published results are provided in the outputs directory. Independent reproduction should use a separate working copy without modifying the original reported results.

9. Notebook 05 analyzes the saved test predictions.

10. Notebooks 06 and 07 perform terminal-masking ablation and exploratory attention analysis using validation data.

The current GPU notebooks require a CUDA-capable GPU. Model checkpoints, generated embeddings, and dataset files are not included in the repository.

## Technologies

## Experimental environment

The experiments were conducted on a Windows laptop equipped with
an NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB of VRAM.

### Hardware and runtime

| Component | Specification |
|---|---|
| Operating system | Windows |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU |
| GPU memory | 6 GB |
| Python | 3.13.9 |
| NVIDIA driver | 610.91 |
| PyTorch CUDA build | CUDA 13.2 |
| Mixed precision for LoRA | bfloat16 |

### Software versions

| Library | Version |
|---|---|
| PyTorch | 2.15.0+cu132 |
| Transformers | 5.24.0 |
| PEFT | 0.22.0 |
| XGBoost | 3.4.1 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.4 |
| pandas | 3.1.1 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |

These versions describe the local development environment.

The repository provides two dependency files:

- `requirements.txt`: core project dependencies for general installation and CI.
- `requirements-windows-cuda.txt`: a complete package-version snapshot of the local Windows/CUDA environment, generated using `pip freeze`.

The environment snapshot is provided for reproducibility and reference.
It is platform-specific and is not intended as a universal installation
file for Linux or CPU-only environments. Installing the exact CUDA-enabled
PyTorch build may require the corresponding PyTorch package index.

### Software testing and continuous integration

The project includes 12 unit tests covering data processing,
model components, LoRA parameter-state handling, and sequence
masking utilities.

GitHub Actions provides automated CPU-based unit testing
on Ubuntu using Python 3.11.

The CI workflow runs on pushes, pull requests, and manual
workflow dispatches. GPU training and full benchmark reproduction
are not part of the CI workflow.

## References

1. Almagro Armenteros, J. J., et al. (2017). DeepLoc: prediction of protein subcellular localization using deep learning. Bioinformatics, 33(21), 3387–3395. https://doi.org/10.1093/bioinformatics/btx431

2. Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. Science, 379, 1123–1130. https://doi.org/10.1126/science.ade2574

3. Hu, E. J., et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR. https://arxiv.org/abs/2106.09685

4. Jain, S., & Wallace, B. C. (2019). Attention is not Explanation. NAACL-HLT. https://doi.org/10.18653/v1/N19-1357

## License

The project code is released under the MIT License.
See [LICENSE](LICENSE) for details.

Third-party datasets and pretrained models remain
subject to their respective licenses and terms.
