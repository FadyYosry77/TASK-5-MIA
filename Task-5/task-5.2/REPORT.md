# Adversarial Vulnerability, Explainability, and Hardening of CNNs on Caltech-101

## Executive summary

This investigation constructs a single reproducible PyTorch pipeline around two materially different convolutional architectures: ResNet-34, whose residual blocks preserve and refine representations, and MobileNetV2, whose inverted residuals and depthwise separable convolutions trade capacity for efficiency. Both start from ImageNet weights, have their original classifier replaced by a dataset-sized linear layer, and fine-tune only the last convolutional block and classifier.

The attack suite contains the Fast Gradient Sign Method (FGSM), multi-step projected gradient descent (PGD), and an efficient non-targeted maximal saliency-map attack. The diagnostic suite contains vanilla input-gradient saliency and Grad-CAM. The selected defense is mixed clean/FGSM adversarial training. Evaluation measures both ordinary generalization and robustness, and the forensic figures put the prediction, perturbation, saliency, and class activation evidence together for individual failures.

No full Caltech-101 accuracy is written into this source report before it is measured. Running `python run_experiment.py all` produces [artifacts/RESULTS.md](artifacts/RESULTS.md) exclusively from saved JSON metrics. This separation is deliberate: synthetic smoke-test numbers and unexecuted expectations must never be presented as experimental evidence.

## 1. Research questions

The experiment addresses four questions:

1. How do ResNet-34 and MobileNetV2 differ in clean accuracy and susceptibility to gradient-based attacks?
2. What is the minimum tested perturbation budget that causes consistent misclassification, and does a one-step attack agree with a stronger iterative attack?
3. When a prediction changes, do input saliency and Grad-CAM reveal a corresponding shift away from semantically meaningful object evidence?
4. Does adversarial training improve attacked accuracy and lower attack success rate without an unacceptable loss in clean accuracy?

The expected—but not assumed—pattern is that PGD weakly dominates FGSM at the same L-infinity budget, that vulnerability grows monotonically with epsilon in aggregate, and that adversarial training trades a small amount of clean accuracy for a larger gain in robust accuracy. Results that violate these expectations are diagnostically useful: for example, non-monotonic PGD results can indicate too few steps, an overly large step size, or stochastic variation from random starts.

## 2. Dataset and experimental controls

The data source is `torchvision.datasets.Caltech101`. The installed torchvision loader explicitly excludes the non-object `BACKGROUND_Google` directory and therefore exposes 101 categories. The implementation nevertheless obtains `len(dataset.categories)` at runtime rather than hard-coding the classifier size. A deterministic class-stratified split assigns approximately 70% of every category to training, 15% to validation, and the remainder to testing. Each category retains at least one validation and one test example. Exact indices, seed, category names, and split sizes are saved under `artifacts/`.

Training augmentation consists of random resized cropping, horizontal flipping, and mild color jitter. Validation and testing use deterministic resize and center crop. All transformed images remain in `[0,1]`. ImageNet mean and standard deviation normalization are registered as buffers inside `NormalizedModel`, which gives three benefits:

- epsilon is defined in physical pixel space;
- clipping to the valid image range is correct;
- XAI overlays can be drawn directly over the tensors passed to the attack.

The default seed is 42. Python, NumPy, CPU PyTorch, and CUDA PyTorch (when present) are seeded. The saved configuration records all hyperparameters. Validation data controls early stopping; test data is never used to choose a checkpoint.

## 3. Phase 1 — transfer learning

### 3.1 Architectures

For ResNet-34, only the final residual block (`layer4[-1]`) and replacement fully connected layer are trainable; all earlier blocks are frozen. For MobileNetV2, only the final feature block and replacement classifier are trainable. This block-level interpretation of “freeze all pretrained convolutional layers except the last one” lets the convolution and batch-normalization parameters within the last semantic block adapt together.

Both models use AdamW, cross-entropy, validation-accuracy scheduling, and early stopping. The default maximum is 12 baseline epochs with patience 4. The checkpoint with the highest validation accuracy, not simply the last epoch, is restored and evaluated.

### 3.2 Baseline measures

The baseline table reports top-1 accuracy, top-5 accuracy, and macro category accuracy. Macro accuracy is important because Caltech-101 category sizes differ; ordinary accuracy weights larger categories more heavily. Training and validation curves are saved separately for each model, allowing overfitting or under-training to be identified.

## 4. Phase 2 — adversarial attacks

### 4.1 FGSM

For model parameters \(\theta\), input \(x\), true label \(y\), loss \(J\), and L-infinity budget \(\epsilon\), FGSM constructs

\[
x_{adv} = \operatorname{clip}_{[0,1]}\left(x + \epsilon\,\operatorname{sign}(\nabla_x J(\theta,x,y))\right).
\]

It costs one backward pass and tests the local linearity argument in Goodfellow, Shlens, and Szegedy. Because it makes the maximum permitted coordinate-wise step immediately, it is fast but can understate vulnerability when a curved decision boundary requires several smaller steps.

The implementation differentiates only with respect to the input, avoiding accidental parameter-gradient accumulation:

```python
inputs = images.detach().clone().requires_grad_(True)
loss = F.cross_entropy(model(inputs), labels)
gradient = torch.autograd.grad(loss, inputs, only_inputs=True)[0]
adversarial = (inputs + epsilon * gradient.sign()).clamp(0.0, 1.0).detach()
```

### 4.2 PGD

PGD starts at a random point inside the epsilon ball, repeatedly takes a signed loss-gradient step, projects back into the L-infinity ball around the clean input, and clips to `[0,1]`:

\[
x^{t+1} = \Pi_{B_\infty(x,\epsilon)}\left(x^t + \alpha\,\operatorname{sign}(\nabla_{x^t}J(\theta,x^t,y))\right).
\]

The default uses 10 steps and \(\alpha=2/255\). At equal epsilon it is the stronger dense attack candidate and is also suitable for checking whether a model was hardened only against the peculiarities of one-step FGSM.

### 4.3 Efficient maximal untargeted JSMA

The included sparse attack follows the non-targeted maximal-direction idea in Wiyatno and Xu: it reduces the true-class probability and chooses whether to increase or decrease each feature. The original all-pairs search is quadratic in the number of input features and is prohibitive for a 224×224 RGB tensor. This implementation therefore ranks unmodified scalar features by the absolute derivative of the true-class probability and changes the top-k features in the direction that lowers it. It enforces an L0 budget and an optional L-infinity bound and returns its success flag and modified-feature count.

This is an explicitly documented efficiency approximation, not a claim of bit-for-bit reproduction of the original pairwise algorithm. JSMA is opt-in during full sweeps because repeated backward passes remain expensive.

### 4.4 Attack evaluation

FGSM and PGD are swept over \(\{1,2,4,8,12\}/255\). Each row includes:

- attacked accuracy over the complete evaluated test set;
- attack success rate (ASR) only among samples correctly classified before attack;
- mean L0, L2, and L-infinity perturbation norms;
- numerator and denominator for the conditional ASR.

Conditioning ASR matters. Counting an already incorrect clean prediction as an attack success would exaggerate the attack. “Minimum consistent epsilon” should be read from the generated curves using a declared threshold, such as the smallest epsilon where ASR reaches at least 80% or attacked accuracy falls below half the clean baseline. The raw sweep is preserved so a different threshold can be applied without rerunning inference.

## 5. Phase 3 — explainability

Vanilla saliency computes the absolute gradient of the selected class logit with respect to each input channel, takes the channel-wise maximum, and min-max normalizes each image. It reveals individual pixels to which the score is locally sensitive but is often noisy.

Grad-CAM differentiates the selected class score with respect to activations in the final spatial block. Spatially averaged gradients weight the activation channels; ReLU retains positive class evidence, and bilinear interpolation returns the map to input resolution. ResNet-34 uses its final `layer4` residual block and MobileNetV2 its final feature block.

The methods answer related but different questions. Saliency exposes fine-grained local sensitivity. Grad-CAM exposes coarse semantic localization. Agreement between them strengthens an interpretation, while disagreement is not automatically an error: the methods operate at different levels of the network.

## 6. Phase 4 — forensic protocol

For each architecture, the code searches the test loader for an example that is correct when clean and flipped by the empirically strongest supported dense attack at the defense budget. A full forensic figure then contains:

1. the clean image, correct label, prediction, and confidence;
2. the attacked image, changed prediction, and confidence;
3. the absolute perturbation with its measured L-infinity norm;
4. clean and attacked vanilla-saliency overlays;
5. clean and attacked Grad-CAM overlays.

Diagnosis should be grounded in visible evidence rather than the mere fact that a class changed. Useful observations include whether the clean Grad-CAM overlaps the object, whether the attacked map moves to background or edges, whether saliency becomes spatially diffuse, and whether the adversarial prediction relies on a small region unrelated to either category. Cross-architecture comparison asks whether the same kind of attention failure appears in a residual network and an efficient depthwise network.

## 7. Phase 5 — countermeasure and showdown

The defense is adversarial training initialized from the best clean checkpoint. For each training batch, FGSM examples at \(8/255\) are generated from half of the clean images. Clean and adversarial examples are concatenated and optimized in the same step. The clean component helps retain ordinary accuracy; the attacked component penalizes the locally exploitable loss direction.

The core mixed-batch update is:

```python
attacked = fgsm(model, images[:n_adversarial], labels[:n_adversarial], epsilon)
mixed_images = torch.cat((images, attacked), dim=0)
mixed_labels = torch.cat((labels, labels[:n_adversarial]), dim=0)
loss = F.cross_entropy(model(mixed_images), mixed_labels)
loss.backward()
optimizer.step()
```

The showdown first identifies the attack that achieved the lowest baseline attacked accuracy at the evaluated epsilon nearest \(8/255\). It then measures original and hardened models on:

- the untouched clean test set;
- a fresh white-box attacked test set, generated separately against each evaluated model.

Fresh white-box generation is essential for the quantitative robustness claim. Merely reusing adversarial examples crafted on the baseline would measure transfer robustness and might make the hardened model look safer through gradient mismatch. Separately, the XAI comparison deliberately passes the exact same baseline-crafted adversarial tensor through both models; this controls the input so attention changes can be compared fairly.

Defense effectiveness is supported when hardened attacked accuracy rises and conditional ASR falls. Clean accuracy should be reported alongside both. An apparent robust gain with a severe clean collapse is not a successful general-purpose classifier. A large FGSM gain without a PGD gain suggests attack-specific overfitting or gradient masking and must be reported as a limitation.

## 8. Reproducible execution and result locations

Run the complete experiment:

```bash
python run_experiment.py all --data-dir data --output-dir artifacts
```

The generated evidence is organized as follows:

| Evidence | Path |
|---|---|
| resolved settings | `artifacts/config.json` |
| exact split and dataset summary | `artifacts/splits_caltech101.json`, `dataset_summary.json` |
| baseline and hardened weights | `artifacts/checkpoints/` |
| clean metrics | `artifacts/baseline_metrics.json` |
| epsilon-sweep metrics | `artifacts/attack_sweep_*.json` |
| defense metrics | `artifacts/showdown_metrics.json` |
| training, attack, and forensic figures | `artifacts/figures/` |
| generated numerical tables | `artifacts/RESULTS.md` |

The quick `smoke` command uses synthetic data and is only a software integration check. Its outputs are isolated under `artifacts_smoke/` and must not be cited as Caltech-101 findings.

## 9. Threats to validity and extensions

- The default defense trains against FGSM. Multi-step adversarial training would usually be a stronger but more expensive extension.
- A single PGD random start may miss a stronger adversarial example. Robustness studies should repeat PGD with several starts and retain the worst result.
- Epsilon is mathematically bounded in RGB pixel space, but perceptual equivalence is not guaranteed. L2/L-infinity norms should be interpreted alongside the images.
- Vanilla saliency can be noisy and Grad-CAM is spatially coarse. Integrated Gradients or SmoothGrad could test whether conclusions persist across attribution methods.
- JSMA’s top-k approximation makes the sparse attack tractable but changes the search from the original pairwise algorithm.
- Caltech-101 has object-centric images and uneven class sizes. Conclusions may not transfer to cluttered scenes or safety-critical domains.
- Fine-tuning only the final block constrains adaptation. Unfreezing more layers after head convergence could improve clean accuracy, but it changes both compute and robustness and should be treated as a separate ablation.

## References

1. I. Goodfellow, J. Shlens, and C. Szegedy, “Explaining and Harnessing Adversarial Examples,” ICLR 2015. Provided paper: [1412.6572v3.pdf](1412.6572v3.pdf).
2. R. Wiyatno and A. Xu, “Maximal Jacobian-based Saliency Map Attack,” 2018. Provided paper: [1808.07945v1.pdf](1808.07945v1.pdf).
3. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization,” ICCV 2017.
4. A. Krizhevsky, I. Sutskever, and G. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks,” NeurIPS 2012 (normalization/pretraining context).
