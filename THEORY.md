# Theory notes: why rare subtypes fail under DP-SGD, and when the prior correction breaks

These notes explain the results in README.md. The arguments in sections 1 and 2 are heuristic, and sections 3 and 4 are exact. Every prediction is marked as tested or untested. At the time of writing, none of the predictions has been tested.

## Setup

Training uses DP-SGD (Abadi et al., 2016). Each step clips every per-sample gradient to norm at most C, sums them, adds Gaussian noise N(0, sigma^2 C^2 I) and divides by the batch size B:

    g_tilde = (1/B) * ( sum_i clip(g_i, C) + N(0, sigma^2 C^2 I) )

Opacus chooses sigma so that the whole run meets the target (epsilon, delta). A smaller epsilon means a larger sigma. Let pi_k be the share of class k in the training set. Here pi is about (LumA 0.51, LumB 0.23, Basal 0.17, HER2 0.08).

## 1. Signal-to-noise per class (heuristic)

In a batch of size B, class k contributes about B * pi_k clipped gradients. Their sum has norm at most B * pi_k * C. The noise on each coordinate has standard deviation sigma * C, whatever the class. So the signal-to-noise ratio for class k scales like

    SNR_k  ~  (B * pi_k * C) / (sigma * C)  =  B * pi_k / sigma.

The factor C cancels. HER2 has about one sixth of LumA's share (0.08 against 0.51), so its signal is about six times smaller under the same noise. When epsilon falls, sigma rises and the smallest class drops below the noise floor first. This is consistent with HER2 recall collapsing before LumA recall does.

Prediction (untested): the epsilon at which a class's recall collapses should rise as its share falls. Resampling so that HER2 is as common as LumA should move the HER2 collapse to a similar epsilon as LumA's.

Clipping adds a second effect (Bagdasaryan et al., 2019): examples the model finds hard tend to have large gradients, so clipping shrinks them the most.

## 2. Why recall can collapse while AUROC stays high

AUROC depends only on how the model ranks samples. The decision rule argmax_k p_k(x) also depends on where the scores sit. Noise that shifts the output scores toward the larger classes can leave the HER2 ranking intact while moving every HER2 sample below the decision threshold. That matches the README: HER2 AUROC of about 0.96 at epsilon = 1 with HER2 recall of 0.

## 3. The prior correction is a change of decision rule (exact)

Dividing probabilities by the class prior gives the rule

    predict  argmax_k  p_k(x) / pi_k.

If p_k(x) is the true posterior, this rule is the Bayes classifier for balanced accuracy, because dividing by pi_k turns the posterior into a likelihood ratio that ignores class frequency. It is the post-hoc form of logit adjustment (Menon et al., 2021).

Privacy cost: the correction only uses the model's outputs and the noisy prior. By the post-processing property of differential privacy (Dwork and Roth, 2014, Prop. 2.1) it costs nothing beyond the release of the prior. The prior is released with the Laplace mechanism at epsilon_prior = 0.1. Under add/remove-one neighbouring datasets the count vector has L1 sensitivity 1, since adding one record changes one count by 1. The Laplace scale is therefore 1 / epsilon_prior = 10. By sequential composition, the adjusted model is (epsilon + 0.1, delta)-DP.

Noise in the prior: each noisy count has standard deviation 10 * sqrt(2), about 14. A training split holds about 50 HER2 samples, so the HER2 prior carries about 28% relative error. LumA, with about 316 training samples, carries about 4.5%.

## 4. Why the correction fails at epsilon <= 1 (exact, plus one untested premise)

Suppose the model's outputs are close to uniform: p_k(x) = 1/K + d_k(x) with K = 4 and small d_k. Class m = HER2 has the smallest prior. It beats class j for input x when

    (1/K + d_m) / pi_m  >  (1/K + d_j) / pi_j.

Take Basal as j, the closest competitor (pi_j about 0.17, pi_m about 0.08). The left side exceeds the right by (1/K)(1/pi_m - 1/pi_j) = 0.25 * (12.2 - 5.8) = 1.6, before the d terms. The d terms can reverse that only if 5.8 * d_j - 12.2 * d_m exceeds 1.6. So if every output is within about 0.09 of uniform, the corrected rule predicts HER2 for every sample, whatever the input. Then accuracy is about the HER2 share (0.08), not 0.66.

The observed accuracy of 0.13 at epsilon = 0.5 is consistent with this. The premise that the outputs are near uniform at that epsilon is untested.

Test (untested): at epsilon <= 1, record each model's mean maximum softmax probability and mean output entropy. Near-uniform outputs would have a mean maximum probability close to 0.25 and an entropy close to ln 4 = 1.39. Check how many test samples the adjusted rule sends to HER2.

    # add to evaluate(): proba has shape (n_test, 4)
    max_p = proba.max(axis=1).mean()
    entropy = float(-(proba * np.log(proba + 1e-12)).sum(axis=1).mean())

## References

- Abadi, M. et al. (2016). Deep Learning with Differential Privacy. CCS.
- Bagdasaryan, E., Poursaeed, O., Shmatikov, V. (2019). Differential Privacy Has Disparate Impact on Model Accuracy. NeurIPS.
- Dwork, C., Roth, A. (2014). The Algorithmic Foundations of Differential Privacy. Foundations and Trends in Theoretical Computer Science.
- Menon, A. K. et al. (2021). Long-Tail Learning via Logit Adjustment. ICLR.
