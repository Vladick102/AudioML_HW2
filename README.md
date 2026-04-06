# Audio ML Lab 2 - Variant 1

## Metric Analysis

Intelligent metric selection is driven by a few challenges in the competiion dataset:
* Class Imbalance - certain species have thousands of samples while others barely hit the 50 sample threshold. 
* Missing labels and noise - some samples have untagged background vocalizations, leading to false positives.

### Competition ROC-AUC
The primary metric for the official leaderboard is ROC-AUC. It measures the likelihood that a randomly chosen positive example is ranked higher than a randomly chosen negative one.

$$ \text{ROC-AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}) \,d(\text{FPR}) $$
$$ \text{Macro ROC-AUC} = \frac{1}{|C|} \sum_{c \in C} \text{AUC}_c $$

Where:
- $C$: The set of all unique species (classes) in the dataset.
- $\text{TPR}$: True Positive Rate (Recall).
- $\text{FPR}$: False Positive Rate.
- $\text{AUC}_c$: Area Under the ROC Curve for a specific class $c$.

**Pros**: It behaves consistently despite class imbalance since True Negatives dominating the dataset do not inflate the metric.

**Cons**: Because it averages out classes at the end (macro), one badly performing class lower the score a lot.

### Supplemental Metrics
To get a more robust view of model competency, we implemented supplementary metrics:

#### 1. Macro F1-Score
Measures precision and recall. Computing F1 requires selecting a threshold (e.g. 0.5), pushing us to understand how probabilities are actually clustered and ensuring both precision (low false positive rate on unlabelled background sounds) and recall (catching brief bird calls) are maintained.

$$ F1_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c} $$
$$ \text{Macro-F1} = \frac{1}{|C|} \sum_{c \in C} F1_c $$

#### 2. cmAP (Mean Average Precision)
Evaluates the quality of the sorting/ranking, which maps to scenarios where we're retrieving top-N likely species in a soundscape. It penalizes top-ranked false positives heavily.

$$ AP_c = \sum_{k=1}^{n} (R_c(k) - R_c(k-1)) P_c(k) $$
$$ cmAP = \frac{1}{|C|} \sum_{c \in C} AP_c $$

Where:
- $n$: The total number of retrieved items.
- $k$: The ordinal rank in the sequence of retrieved results.
- $P_c(k)$: The precision computed at cut-off rank $k$ for class $c$.
- $R_c(k)$: The recall computed at cut-off rank $k$ for class $c$.
- $AP_c$: The evaluated average precision over all ranks for class $c$.

---

## Existing Solutions of This and Previous Years

The 90-minute CPU-only inference limit is dictating the core architecture choices. Participants are attempting to adapt heavy, SOTA foundation models, such as Google's Perch, but are struggling with the compute bottleneck, as processing the 600-file test set with Perch natively exceeds the allowable runtime. As a result, the current solutions are focused on inference optimization techniques like model quantization, ONNX/OpenVINO runtimes, and aggressive knowledge distillation to compress large embeddings into lighter frameworks. 

Analyzing the winning solutions from the 2025 competition shows that pure CNNs with custom heads remain highly dominant over heavier transformer models due to these strict hardware constraints. The 2025 first-place solution utilized lightweight backbones like EfficientNet-B0 and RegNetY paired with a Sound Event Detection head, optimizing inference speeds using the OpenVINO engine without quantization. Another component of top 2025 solutions was the use of multi-iterative pseudo-labeling and the Noisy Student training paradigm, which allowed models to leverage unlabeled data.

---

## Comparison to Previous BirdCLEF Competitions

The most fundamental shift over the last six years is the expanding biological scope. From 2021 to 2024, the task was strictly focused on avian bioacoustics, requiring models to identify bird calls within continuous soundscapes. In 2025, the competition rebranded to BirdCLEF+ to reflect a broader ecosystem monitoring approach by including amphibians, mammals, and insects. The 2026 edition continues this expanded format but introduces reptiles and insect sonotypes which creates an extreme class imbalance where continuous insect noises heavily dominate the recordings.

The geographic focus and target species also change annually to address different localized conservation challenges. The 2021 competition featured a broad global focus, which shifted in 2022 to Hawaii. Subsequent years moved to Northern Mount Kenya in 2023, the Western Ghats of India in 2024, and the Middle Magdalena Valley in Colombia in 2025. Currently, the 2026 competition is centered entirely on the dense biodiversity of the Pantanal wetlands in Brazil.

The organizers have progressively scaled down the allowed computational power. While the 2021 and 2022 editions were highly permissive, allowing up to nine hours of run-time and GPU utilization, in 2023 they completely disabled GPUs for inference and capping CPU run-time at 120 minutes. The 2026 competition enforces the strictest constraint: run entirely on a CPU in 90 minutes or less. GPU notebook submissions are effectively disabled for inference.

The evaluation metrics have continually adapted to handle the extreme long-tail class distributions inherent in conservation data. The 2021 competition relied on window-based classification that required an explicit "nocall" prediction if no target bird was present. In 2023, the metric shifted to a padded cmAP, preventing models from being harshly penalized on rare species missing from the test set by padding the ground truth with fake true positives. Following a transition to standard ROC-AUC in 2024, the 2026 competition now utilizes a modified macro-averaged ROC-AUC.