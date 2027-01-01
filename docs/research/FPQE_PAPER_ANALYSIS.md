# Summary: Fidelity-Preserving Quantum Encoding

This page summarizes a paper that influenced the design of the server, and states the differences. The server contains no function from this paper.

Yuhu Lu and Jinjing Shi, *Fidelity-Preserving Quantum Encoding for Quantum Neural Networks*, [arXiv:2511.15363](https://arxiv.org/abs/2511.15363), 2025.

## Content of the paper

Quantum neural networks process only a few input values. Images must therefore be reduced before they are encoded as quantum states. The authors argue that the main problem is not the reduction itself but the loss of structure during the reduction. Their method trains a convolutional encoder and decoder that reconstruct the image, keeps the encoder, and encodes its output as quantum states.

## Results reported by the authors

The following values are from the paper. They describe image classification with quantum neural networks.

Accuracy in binary classification, in percent (Table 2 of the paper):

| Method | MNIST, classes 0 and 1 | CIFAR-10, classes 0 and 1 |
| --- | ---: | ---: |
| PCA | 99.0 | 68.0 |
| ATP | 99.0 | 74.2 |
| FPQE | 99.8 | 84.4 |

Quality of the reconstruction on CIFAR-10 with six qubits (Table 3 of the paper):

| Method | MSE | PSNR | SSIM |
| --- | ---: | ---: | ---: |
| Amplitude encoding | 0.021 | 16.6 | 0.37 |
| PCA | 0.026 | 15.76 | 0.27 |
| FPQE | 0.002 | 25.27 | 0.85 |

The authors conclude that the structural similarity (SSIM) shows losses that the error for each pixel does not show, and that the advantage of their method grows with the complexity of the data.

## Relation to the server

| Paper | Server |
| --- | --- |
| Images | Text |
| A trained encoder preserves structure | Connections between similar sections are kept in a graph, and PageRank selects the important sections. Nothing is trained |
| SSIM measures the preserved structure | No corresponding measure is implemented |

The similarity between the two approaches is an analogy. The results of the paper are not evidence for the quality of text compression.
