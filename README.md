
# Visual Storytelling with Prefix-Aware Temporal Attention

A multimodal deep learning system for visual story reasoning and next-element prediction using image representations, contextual features, text embeddings, GRU-based temporal modelling, and attention mechanisms.

---

## Executive Summary

Visual storytelling is a challenging multimodal learning task that requires neural networks to understand visual sequences, contextual information, and temporal relationships to predict meaningful narrative continuations.

This project investigates multimodal sequence modelling through the development of a baseline GRU-based architecture and an attention-enhanced model for next-element prediction in visual narratives.

The baseline architecture combines pretrained visual representations, contextual row-level features, and text segment embeddings through multimodal feature fusion. A recurrent neural network is subsequently used to model temporal dependencies and predict the next visual embedding and textual continuation.

The proposed architectural innovation introduces a bidirectional GRU encoder and prefix-aware additive temporal attention mechanism. The attention mechanism aggregates information from observed frames to produce contextual representations for multimodal prediction.

The project evaluates the baseline and improved architectures using text cross-entropy loss, perplexity, image embedding cosine similarity, and retrieval metrics. The saved experimental results show that both architectures learn meaningful representations; however, the attention-enhanced architecture does not outperform the baseline in the reported final comparison.

This outcome provides an opportunity to critically investigate the effectiveness of temporal attention, sequence representation, and multimodal fusion strategies in visual storytelling.

## Quick Links

- **[Experiments Notebook](experiments.ipynb)** – Complete experimental workflow.
- **[Baseline Model](src/model.py)** – Original GRU-based architecture.
- **[Training Pipeline](src/train.py)** – Baseline training and evaluation functions.
- **[Configuration](config.yaml)** – Experiment configuration.
- **[Dependencies](requirements.txt)** – Required Python packages.
- **[Baseline Results](results/baseline/)** – Baseline evaluation outputs.
- **[Improved Results](results/improved/)** – Attention-enhanced model outputs.
- **[Comparative Analysis](results/comparative_analysis/)** – Model comparison and analysis.

*The results directories are intended repository locations. Include the actual generated files before publishing the repository.*

---

## Problem Statement

Visual storytelling involves understanding a sequence of images and their contextual relationships to produce meaningful narrative continuations.

A model must identify relevant visual information, represent temporal dependencies, and generate textual and visual predictions that correspond to the progression of a story.

Traditional recurrent architectures may struggle to capture long-range temporal relationships and may produce predictions that inadequately represent relevant historical context.

This project investigates whether an attention-enhanced temporal architecture can improve multimodal sequence prediction compared with a conventional GRU-based baseline.

## Project Objectives

- Develop a multimodal sequence modelling architecture for visual story reasoning.
- Integrate visual, contextual, and textual representations.
- Establish a GRU-based baseline for next-element prediction.
- Introduce a meaningful architectural modification using temporal attention.
- Evaluate baseline and innovation performance using comparable metrics.
- Visualise temporal attention to investigate model behaviour.
- Critically analyse model performance and identify limitations.

## Dataset

The project uses the StoryReasoning dataset.

**Reference:**

Oliveira, D. A. P., & Matos, D. M. (2025). *StoryReasoning Dataset: Using Chain-of-Thought for Scene Understanding and Grounded Story Generation*. arXiv preprint arXiv:2505.10292.

https://arxiv.org/abs/2505.10292

The experimental workflow uses pre-extracted multimodal representations, including:

- SigLIP2 image features.
- CLIP-based visual embedding representations.
- Contextual row-level feature representations.
- Narrative text sequences.
- Frame-level and story-level information.

The notebook reports the following dataset split:

| Split | Number of Stories |
|---|---:|
| Training | 3,197 |
| Validation | 355 |
| Total | 3,552 |

The loaded StoryStore reports 44,199 frames and 320,913 contextual rows for the training store.

Dataset preprocessing and feature availability depend on the external StoryStore implementation and associated feature files.

## Research Hypothesis

**H1:** Incorporating prefix-aware temporal attention into a bidirectional GRU architecture will improve next-element prediction performance and contextual representation quality compared with the baseline GRU architecture.

The hypothesis is investigated through comparative evaluation of text prediction loss and visual embedding prediction performance.

The saved experimental results do not support an improvement in the reported final comparison. This finding is discussed as a limitation and motivates further architectural investigation.

## Innovation Summary

The proposed innovation introduces a **Bidirectional GRU with Prefix-Aware Temporal Attention**.

The baseline uses a GRU encoder to represent sequential multimodal inputs. The improved architecture replaces the unidirectional encoder with a bidirectional GRU and introduces additive temporal attention over the observed prefix.

The attention mechanism computes contextual weights over available historical frames and aggregates their representations into a temporally informed context vector.

The innovation aims to:

- Capture relationships across observed frames.
- Improve contextual representation of narrative sequences.
- Selectively aggregate historical information.
- Improve next-element visual embedding prediction.
- Support interpretation of temporal model behaviour through attention visualisation.

The proposed architecture is evaluated against the baseline using consistent validation data.

## Methodology

The project follows a structured experimental workflow.

### 1. Visual Feature Representation

Pre-extracted image features are used to represent visual information from individual frames.

The baseline combines SigLIP2 image representations with CLIP-based visual embedding targets.

### 2. Contextual Representation

Contextual row-level features provide additional information about scene entities, objects, actions, and narrative context.

These features are projected into a shared representation space.

### 3. Text Processing

A subword tokenizer is trained on the narrative text.

The model uses token embeddings and masked mean pooling to obtain segment-level text representations.

### 4. Multimodal Fusion

Image features, contextual features, and segment-level text embeddings are projected and concatenated.

A fusion layer transforms these representations into a shared feature space for temporal modelling.

### 5. Baseline Architecture

The baseline uses a GRU encoder to model temporal relationships across multimodal frame representations.

It includes:

- Multimodal feature fusion.
- GRU-based temporal encoding.
- Visual embedding prediction.
- Autoregressive text decoding.
- Joint image and text prediction losses.

### 6. Architectural Innovation

The improved architecture incorporates:

- Bidirectional GRU encoding.
- Additive temporal attention.
- Prefix-based contextual aggregation.
- Visual embedding prediction.
- Textual next-token prediction.

### 7. Training

Both architectures use AdamW optimisation.

The notebook configures:

- Learning rate: 0.0003
- Training epochs: 10
- Gradient clipping: 1.0

The baseline and innovation are trained using the experimental training and validation splits.

### 8. Evaluation

The models are evaluated using:

- Text cross-entropy loss.
- Perplexity.
- Image embedding cosine similarity.
- Next-frame retrieval Recall@1 and Recall@5 for the baseline.
- Temporal attention visualisation.
- Baseline versus innovation comparison.

## Model Architecture

### Baseline GRU

The baseline architecture contains:

- Visual feature projection.
- Contextual feature projection.
- Text segment embedding.
- Multimodal feature fusion.
- GRU temporal encoder.
- Visual embedding prediction head.
- GRU-based text decoder.
- Text and image prediction losses.

The baseline provides a reference implementation for evaluating the proposed architectural innovation.

### Improved Architecture

The innovation extends the baseline with a bidirectional GRU encoder and additive temporal attention.

The attention mechanism calculates relevance scores for observed frames and generates a weighted contextual representation.

The resulting representation is used for next-element prediction.

**Important:** The visual decoder predicts feature embeddings rather than synthesising image pixels. Therefore, the current implementation performs visual representation prediction, not direct image generation.

## Experimental Results

### Baseline GRU

The saved notebook reports the following baseline results at epoch 10:

| Metric | Baseline |
|---|---:|
| Validation Text Loss | 2.7929 |
| Validation Perplexity | 16.3 |
| Image Cosine Similarity | 0.7723 |
| Recall@1 | 0.028 |
| Recall@5 | 0.116 |
| Copy-Last Recall@1 | 0.108 |
| Copy-Last Recall@5 | 0.299 |

The baseline training output demonstrates decreasing text loss and improving image cosine similarity across training epochs.

### Attention-Enhanced Model

The saved notebook reports:

| Metric | Attention-Enhanced Model |
|---|---:|
| Validation Text Loss | 2.7936 |
| Image Cosine Similarity | 0.7669 |

### Baseline Versus Innovation

| Metric | Baseline | Improved | Difference |
|---|---:|---:|---:|
| Validation Text Loss | 2.7929 | 2.7936 | +0.0007 |
| Image Cosine Similarity | 0.7723 | 0.7669 | -0.0054 |

The baseline performs slightly better on both reported metrics in the saved final comparison.

The attention-enhanced model therefore does not demonstrate an improvement in the current experimental run.

This result suggests that introducing additional temporal attention and bidirectional encoding does not automatically produce better multimodal prediction performance.

Further investigation is required to determine whether the difference results from optimisation, representation alignment, architecture complexity, or training variability.

*These metrics are taken from the saved notebook outputs. They have not been independently reproduced in a fresh training run.*

## Explainability

The project includes temporal attention visualisation.

The `plot_temporal_attention()` function visualises attention weights assigned to observed frames when producing a contextual representation.

The visualisation can be used to investigate:

- Which historical frames receive greater attention.
- Whether attention is concentrated on particular frames.
- How the model distributes attention over a narrative prefix.
- Whether attention patterns appear consistent with the temporal structure of a story.

Attention weights provide an interpretability aid but should not be treated as definitive causal explanations of model decisions.

## Evaluation Metrics

### Text Cross-Entropy Loss

Measures the discrepancy between predicted token distributions and the reference next-token targets.

Lower values indicate better next-token prediction under the evaluation setup.

### Perplexity

Perplexity is derived from text cross-entropy loss:

\[
\text{Perplexity} = \exp(\text{Text Loss})
\]

Lower perplexity indicates lower predictive uncertainty under the model.

### Image Cosine Similarity

Measures similarity between predicted visual embeddings and target visual embeddings.

Higher cosine similarity indicates closer alignment between predicted and target feature representations.

### Retrieval Recall

Recall@1 and Recall@5 measure whether the target next-frame embedding appears among the top-ranked retrieval candidates.

The baseline also includes a copy-last comparison to provide a simple reference for next-frame retrieval.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook
- GRU neural networks
- Bidirectional GRU
- Additive temporal attention
- Multimodal feature fusion
- Subword tokenization
- SigLIP2 visual representations
- CLIP embedding representations

## Repository Structure

```text
project_username/
│
├── experiments.ipynb
├── README.md
├── requirements.txt
├── config.yaml
│
├── src/
│   ├── model.py
│   ├── train.py
│   └── utils.py
│
└── results/
    ├── baseline/
    ├── improved/
    └── comparative_analysis/
```

The current ZIP contains the baseline modular source files and experimental notebook. The attention-enhanced architecture and several evaluation functions are currently implemented inside the notebook.

Moving these components into dedicated source modules would improve modularity and reproducibility.

## Installation

### 1. Download the Repository

Clone the repository or download and extract the project ZIP.

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Install Jupyter if it is not included:

```bash
pip install jupyter
```

## How to Run

Open the notebook:

```bash
jupyter notebook experiments.ipynb
```

Alternatively, open the notebook in Visual Studio Code.

Run the notebook cells sequentially.

The experimental workflow includes:

1. Importing libraries and configuring the environment.
2. Loading StoryStore and pre-extracted features.
3. Preparing train and validation splits.
4. Training the subword tokenizer.
5. Constructing story sequences and DataLoaders.
6. Defining the baseline GRU architecture.
7. Training and evaluating the baseline.
8. Implementing the attention-enhanced architecture.
9. Training and evaluating the innovation.
10. Visualising temporal attention.
11. Comparing baseline and innovation metrics.
12. Exporting model checkpoints and experimental results.

## Reproducibility

The notebook uses fixed random seeds where configured.

For consistent experimental comparisons:

- Maintain identical dataset splits.
- Use equivalent validation procedures.
- Keep the feature representations consistent.
- Record hyperparameters.
- Save model checkpoints and metric outputs.
- Report the computational environment.
- Conduct repeated experiments to investigate variability.

The current notebook uses external dataset and feature resources. These must be available for the complete workflow to execute.

GPU execution is recommended because the notebook performs multimodal neural network training.

## Limitations

- Visual prediction operates in embedding space rather than generating image pixels.
- The reported innovation does not outperform the baseline on the available comparison metrics.
- Attention weights are not definitive explanations of model decisions.
- The architecture depends on pre-extracted visual and contextual representations.
- The saved results have not been freshly reproduced.
- The current modular source code does not contain every notebook component.
- Evaluation does not yet provide a complete quantitative analysis of narrative coherence, repetition, or human-rated storytelling quality.
- Retrieval metrics for the innovation should be added for a more complete comparison.

## Future Work

- Investigate alternative temporal attention mechanisms.
- Explore cross-modal attention for image-text interaction.
- Add retrieval evaluation to the innovation architecture.
- Conduct multiple random-seed experiments.
- Perform ablation studies on bidirectional encoding and attention.
- Implement quantitative narrative coherence and repetition analysis.
- Add qualitative examples of generated story continuations.
- Improve feature-level visual prediction or integrate a visual decoder.
- Modularise the complete notebook into reusable Python components.
- Strengthen interpretability using frame-level attention heatmaps and qualitative analysis.

## Conclusion

This project investigates multimodal sequence modelling for visual storytelling through a GRU-based baseline and a bidirectional GRU architecture incorporating prefix-aware temporal attention.

The experimental workflow combines visual representations, contextual information, and narrative text to model temporal relationships and predict multimodal continuations.

Although the attention-enhanced architecture does not outperform the baseline in the saved evaluation, the comparative analysis provides useful insight into the challenges of temporal modelling and multimodal representation learning.

The project demonstrates an applied architectural modification, experimental evaluation, and interpretability analysis while identifying further opportunities to improve visual story reasoning.

## Academic Integrity and AI Transparency

This project should include an AI Transparency Statement consistent with the permitted AITS 2 level.

Suggested statement, to adapt to your actual use:

> **AITS 2 – AI for Shaping:** AI tools were used to support the organisation and refinement of project documentation and to discuss potential implementation and evaluation approaches. The architecture, code execution, experimental interpretation, and final academic conclusions were reviewed and critically assessed by the author. Responsibility for the submitted work and its accuracy remains with the author.

Only retain this statement if it accurately reflects how you used AI tools.

## Author

**Project:** Visual Storytelling with Prefix-Aware Temporal Attention  
**Module:** Deep Neural Networks and Learning Systems  
**Module Code:** 55-710365  
**Level:** 7  
**Framework:** PyTorch  
**Language:** Python


## GitHub Repository

Repository: https://github.com/Kanika-217/Multimodal-Sequence-Modelling
