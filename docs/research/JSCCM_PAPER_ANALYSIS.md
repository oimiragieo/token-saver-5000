# Summary: Joint Semantic-Channel Coding and Modulation

This page summarizes a paper that influenced two functions of the server, and states the differences.

Jingkai Ying, Zhijin Qin, Yulong Feng, Liejun Wang and Xiaoming Tao, *Joint Semantic-Channel Coding and Modulation for Token Communications*, [arXiv:2511.15699](https://arxiv.org/abs/2511.15699), 2025.

## Content of the paper

The authors transmit three-dimensional point clouds as tokens over a wireless channel. Two encoders work in parallel, and a modulator converts their output to the symbols of a digital transmission. A rate allocator chooses the number of symbols from the content and the quality of the channel. A channel adapter allows one trained model to work with different channel qualities.

The authors report a gain of more than 1 dB in the reconstruction and a compression ratio of more than 6 in the transmitted symbols, in comparison with other transmission methods. These values come from simulations with point clouds. They do not apply to text.

## Relation to the server

The server uses the idea that the amount of transmitted content can depend on the content and on the available space. The context window takes the place of the channel.

| Paper | Server | Difference |
| --- | --- | --- |
| Rate allocator | [`adapt_to_context_window`](../guides/MCP_TOOLS_GUIDE.md#adapt_to_context_window) chooses a ratio of 10% to 30% | The network of the server is not trained |
| Two encoders | [`multilevel_encode`](../guides/MCP_TOOLS_GUIDE.md#multilevel_encode) divides the sections into three levels: the most important 15%, the next 25% and the others | The division uses the importance in the graph, without a trained encoder |
| Modulation with several orders | Fidelity levels from `ABSTRACT` to `RAW` | The caller chooses the level |

The code is in [`adaptive_rate_allocator.py`](../../src/adaptive_rate_allocator.py). The normal ingestion uses a different rule, which chooses the ratio from the length of the document. See [How it works](../guides/HOW_IT_WORKS.md).

## Limits

`adapt_to_context_window` has no effect on the size of a skeleton in the standard configuration. See [context window adaptation](../guides/MCP_TOOLS_GUIDE.md#context-window-adaptation). The repository does not contain measurements that show an advantage of the two functions over a fixed ratio.
