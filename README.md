# Federated Learning with Fisher-Guided Sparse Fine-tuning

DINO ViT-S/16 on CIFAR-100: **what happens when each federated client fine-tunes only the weights that matter least
for the pre-trained model?**

Fine-tuning every weight of a pre-trained network can erase what self-supervised pre-training taught it, and in
federated learning it also makes the clients' local models drift apart when their data is heterogeneous. This project
estimates how sensitive each weight is (diagonal Fisher information), freezes the most sensitive ones, and trains only
the rest, first in a centralized setting and then with FedAvg under increasingly skewed data partitions.

![Federated results](results/federated_results.png)

## Notebooks

| Notebook | What it does |
|---|---|
| [`notebooks/CL_Baseline.ipynb`](notebooks/CL_Baseline.ipynb) | Centralized **dense** fine-tuning: all weights are trained (SGD + momentum, cosine LR). Reference for the sparse runs. |
| [`notebooks/CL_ModelEdited.ipynb`](notebooks/CL_ModelEdited.ipynb) | Centralized **sparse** fine-tuning: the 15 % least-sensitive weights are trained, the rest is frozen by a Fisher-based gradient mask. |
| [`notebooks/Federated_Learning_LongRun.ipynb`](notebooks/Federated_Learning_LongRun.ipynb) | **FedAvg** with the same sparse optimizer. Set `CLASSES_PER_CLIENT` (1, 5, 10, 50, 100) and the notebook runs the three local-step budgets `J = 4, 8, 16`, each with the sensitivity selected for that `(classes per client, J)` pair. |

All three are written for a GPU runtime (Google Colab T4 was used). CIFAR-100 and the DINO weights are downloaded
automatically. Hyperparameters are in the first cell of each notebook.

## Method

1. **Model.** Self-supervised [DINO](https://github.com/facebookresearch/dino) ViT-S/16 backbone (22 M parameters) +
   a linear head 384 → 100, initialised from the pre-trained weights. Inputs are resized to 224×224.
2. **Sensitivity.** The diagonal of the empirical Fisher information is the mean squared mini-batch gradient of every
   weight, estimated over 3 passes of a calibration set. It depends only on the pre-trained model and the data, so it is
   computed once and cached.
3. **Mask.** With a global threshold across all layers, the `1 − sparsity` fraction of weights with the **lowest** Fisher
   value stays trainable; the others have their gradient multiplied by 0 (`SparseSGDM`: SGD with momentum and weight decay
   plus an element-wise gradient mask).
4. **Federated training.** 100 clients, 10 sampled per round, 40 rounds. Each selected client starts from the global model,
   runs `J` masked SGD steps and the server averages the resulting weights (FedAvg). Momentum is restarted at every round.
5. **Data heterogeneity.** Label-skew partition: each client holds `n_c` classes (`n_c = 100` is IID, `n_c = 1` is one class
   per client). Every class is shared by exactly `n_c` clients and all clients hold 400 images, so the unweighted average is
   exact.

## Results

### Federated runs

40 rounds, 10 of 100 clients per round. Test accuracy of the best-validation checkpoint, one run per configuration.
`Trainable` is the share of weights left unfrozen, chosen per `(n_c, J)` pair with a grid search.

| Classes per client (`n_c`) | Local steps `J` | Trainable | Best val acc. | **Test acc.** | Note |
|---|---|---|---|---|---|
| 100 (IID) | 4 | 50 % | 72.07 % | **71.22 %** |  |
| 100 (IID) | 8 | 30 % | 79.21 % | **79.25 %** |  |
| 100 (IID) | 16 | 30 % | 82.95 % | **83.03 %** |  |
| 50 | 4 | 50 % | 72.28 % | **70.75 %** |  |
| 50 | 8 | 30 % | 77.02 % | **75.65 %** |  |
| 50 | 16 | 30 % | 82.10 % | **82.30 %** |  |
| 10 | 4 | 50 % | 57.58 % | **55.63 %** |  |
| 10 | 8 | 30 % | 65.10 % | **63.18 %** |  |
| 10 | 16 | 20 % | 63.09 % | **61.34 %** |  |
| 5 | 4 | 50 % | 52.07 % | **50.53 %** |  |
| 5 | 8 | 25 % | 56.47 % | **55.02 %** |  |
| 5 | 16 | 10 % | 10.63 % | – | Training did not take off; no test run |
| 1 | 4 | 10 % | 2.04 % | **1.37 %** | Chance level (1 %) |
| 1 | 8 | 5 % | 1.67 % | **1.91 %** | Chance level (1 %) |
| 1 | 16 | 5 % | 1.71 % | **1.66 %** | Chance level (1 %) |

* **More local computation helps when the data is (near-)IID.** For `n_c ≥ 50`, going from `J = 4` to `J = 16` improves
  test accuracy by about 11–12 points (71 % → 83 %).
* **Heterogeneity is the dominant factor.** Accuracy falls from about 83 % (IID) to about 55 % at `n_c = 5`, and collapses to
  chance level (1 %) when every client holds a single class, regardless of `J` and sparsity.
* **Many local steps hurt under strong drift.** At `n_c = 10` the best budget is `J = 8`, and at `n_c = 5` the `J = 16` run
  (90 % of the weights frozen) never took off: its best validation accuracy was 10.6 %.

The per-run numbers are in [`results/fl_runs.csv`](results/fl_runs.csv) and the validation accuracy of every round in
[`results/val_acc_curves.json`](results/val_acc_curves.json).

### Centralized runs

| Notebook | Trainable weights | Training | Test acc. |
|---|---|---|---|
| `CL_ModelEdited` (Fisher mask) | 15 % | resumed from epoch 10; the log ends at epoch 16 of the 30 planned | **82.85 %** (val 81.99 %) |
| `CL_Baseline` (dense) | 100 % | interrupted after about 9 epochs | 22.44 % (val 23.48 %) |

The sparse centralized run reaches 82.85 %, in line with the IID federated runs with `J = 16` (about 83 %). The dense run
was interrupted very early and is **not a converged baseline**, so it does not yet support a dense-vs-sparse conclusion;
re-running `CL_Baseline` for the full 30 epochs is the first thing to do before drawing one.

## Running the notebooks

1. Open a notebook in Colab (or locally with a CUDA GPU: `pip install -r requirements.txt`).
2. Set the parameters in the first code cell (`CLASSES_PER_CLIENT`, `SPARSITY`, `TOTAL_EPOCHS`, ...) and run all cells.
3. Checkpoints, the cached Fisher and the per-run `results_*.json` are written to
   `MyDrive/federated-sparse-finetuning/` on Colab, or to `checkpoints/` when running locally. Set `RESUME = True` to continue
   an interrupted run.

Weights & Biases logging is optional and lives in the last cell of the centralized notebooks.

## Notes and limitations

* **Single seed.** Every configuration was run once, so differences of a few points (for example `J = 8` vs `J = 16` at
  `n_c = 10`) may be within run-to-run variance.
* **Sparsity per configuration.** The sensitivity of each `(n_c, J)` pair was selected during exploration; it is not a
  controlled ablation, and the search itself is not included in this repository.
* **Validation uses augmentation.** Validation images go through the same random augmentation as training images, which can
  lower the validation accuracy and influence which checkpoint is selected. Test images are never augmented.
* **Frozen weights still decay.** Weight decay is applied to all weights, including the masked ones, which therefore shrink
  slowly during training.
* **Fisher data differs.** The centralized notebook estimates the Fisher on the training set, the federated one on the
  validation set.
* **Results come from the original Colab runs.** The notebooks in this repository are cleaned-up versions of the code that
  produced them (same algorithm, same hyperparameters and client partitions, renamed variables, outputs removed).

## Repository structure

```
├── notebooks/
│   ├── CL_Baseline.ipynb                  # centralized, all weights
│   ├── CL_ModelEdited.ipynb               # centralized, Fisher mask
│   └── Federated_Learning_LongRun.ipynb   # FedAvg + Fisher mask, loop over J
├── results/
│   ├── fl_runs.csv                        # one row per federated run
│   ├── val_acc_curves.json                # validation accuracy per round
│   └── federated_results.png              # summary figure
├── requirements.txt
└── .gitignore
```

## References

* M. Caron et al., *Emerging Properties in Self-Supervised Vision Transformers* (DINO), ICCV 2021.
* B. McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
* A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (CIFAR-100), 2009.

## License

TODO: add a license (for example MIT) before publishing.
