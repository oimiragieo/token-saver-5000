# Summary: Semantic Context Matters (SCAR)

This page summarizes a paper that influenced the experimental tools `scar_compress` and `scar_get_stats`, and states the differences.

Dongyang Jin, Ryan Xu, Jianhao Zeng, Rui Lan, Yancheng Bai, Lei Sun and Xiangxiang Chu, *Semantic Context Matters: Improving Conditioning for Autoregressive Models*, [arXiv:2511.14063](https://arxiv.org/abs/2511.14063), 2025.

## Content of the paper

The paper improves the generation and editing of images with autoregressive models. It has two parts:

- **Compressed semantic prefilling.** A vision model extracts features from the control image. A trained module reduces 1,024 tokens to 256 and is trained to keep the information of the features.
- **Semantic alignment guidance.** During training, the internal states of the model are compared with the features of the target image.

## Results reported by the authors

The following values are from the paper. They describe image generation.

Effect of the compression ratio (Table 5 of the paper, MultiGen-20M, lower FID and higher SSIM are better):

| Compression | HED FID | HED SSIM | Depth FID |
| --- | ---: | ---: | ---: |
| 1× | 9.29 | 81.95 | 14.61 |
| 4× | 9.43 | 81.76 | 14.70 |
| 16× | 10.74 | 79.66 | 16.10 |

Image editing (selected columns of Table 3 of the paper, PIE-Bench):

| Method | Structure distance, lower is better | PSNR, higher is better | CLIP similarity, higher is better |
| --- | ---: | ---: | ---: |
| EditAR | 39.43 | 21.32 | 24.87 |
| SCAR | 30.98 | 22.59 | 26.07 |

The authors also report that a compression of 4× reduces the memory for training from 56.6 GB to 43.1 GB and makes the training 1.42 times faster.

## Relation to the server

[`scar_compressor.py`](../../src/scar_compressor.py) applies the idea to the embeddings of text:

| Class | Function |
| --- | --- |
| `LearnableSemanticCompressor` | Projects embeddings to fewer dimensions, with two parallel branches, and can reconstruct them |
| `SemanticAlignmentModule` | Projects queries and documents to compare them |
| `SCAREnhancedCompressor` | Connects both classes with the compression engine |

[`training_utils.py`](../../src/training_utils.py) contains a training loop. The class `SCARTrainer` trains the modules with data that you supply. [`scar_demo.py`](../../examples/scar_demo.py) shows the use of the classes.

## Limits

- The repository contains no trained weights. Without training, the output of `scar_compress` has no meaning. The tool reports this state.
- The module reduces the size of embeddings. It does not reduce the text that is sent to a language model.
- The results of the paper were not reproduced in this repository and do not apply to text.
- PyTorch is required.
