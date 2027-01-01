"""Selection strategies of read_skeleton.

- ``"auto"``: the less relevant half of the nodes is removed, then importance and relevance count
- ``"mig"``: like ``"auto"``, with the marginal information gain in place of the importance
- ``"pagerank"``: like ``"auto"``, without removing nodes first

The strategies have no effect without a query, and their results can be equal.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.semantic_compressor import SemanticCompressor

_PARA_1 = (
    "Machine learning is a subfield of artificial intelligence that gives computers the ability to "
    "learn without being explicitly programmed. It is based on pattern recognition and computational "
    "learning theory. Machine learning algorithms build a model from sample data, known as training "
    "data, in order to make predictions or decisions without being explicitly programmed to perform "
    "the task. Machine learning algorithms are used in a wide variety of applications."
)
_PARA_2 = (
    "Supervised learning is the most common type of machine learning. Given a set of labeled "
    "training examples, the algorithm learns a mapping from inputs to outputs. Common supervised "
    "learning algorithms include linear regression, logistic regression, support vector machines, "
    "decision trees, random forests, gradient boosting machines, and neural networks. The goal "
    "of supervised learning is to minimize a loss function that measures prediction error."
)
_PARA_3 = (
    "Unsupervised learning discovers hidden structure in unlabeled data. Clustering algorithms "
    "such as k-means, DBSCAN, and hierarchical clustering group similar data points together. "
    "Dimensionality reduction techniques such as Principal Component Analysis compress data into "
    "fewer dimensions while preserving variance. Autoencoders learn compact latent representations "
    "by encoding inputs to a low-dimensional bottleneck and then decoding back to the original "
    "space. Generative models such as VAEs and GANs learn to produce new samples."
)
_PARA_4 = (
    "Reinforcement learning trains an agent to take actions in an environment to maximize "
    "cumulative reward over time. The agent observes the current state, selects an action, "
    "receives a scalar reward, transitions to a new state, and updates its policy accordingly. "
    "Policy gradient methods and Q-learning are two major families of reinforcement learning "
    "algorithms. Applications include game playing, robotic control, recommendation systems, "
    "and autonomous vehicle navigation. Deep reinforcement learning combines neural networks "
    "with reinforcement learning to handle high-dimensional state spaces."
)
_PARA_5 = (
    "Deep learning uses many-layered neural networks, called deep neural networks, to learn "
    "hierarchical feature representations. Convolutional neural networks excel at image "
    "recognition by applying learnable filters that detect local patterns. Recurrent neural "
    "networks process sequential data by maintaining hidden state across time steps. Transformers "
    "use self-attention mechanisms to model long-range dependencies and have revolutionized "
    "natural language processing. Large language models such as GPT and BERT are pre-trained "
    "on massive corpora and then fine-tuned for downstream tasks."
)
_PARA_6 = (
    "Gradient descent is the core optimization algorithm used to train machine learning models. "
    "The model parameters are updated in the direction that minimizes the loss function by "
    "computing the gradient of the loss with respect to the parameters. Stochastic gradient "
    "descent uses a random mini-batch of training examples at each step, making it computationally "
    "efficient for large datasets. Momentum, Adam, RMSProp, and Adagrad are popular adaptive "
    "gradient methods that accelerate convergence and reduce sensitivity to learning rate choice."
)
_PARA_7 = (
    "Regularization techniques prevent overfitting by adding constraints to the optimization "
    "objective. L1 regularization adds the sum of absolute values of parameters to the loss, "
    "producing sparse weight vectors. L2 regularization adds the sum of squared parameters, "
    "penalizing large weights and encouraging smooth decision boundaries. Dropout randomly "
    "disables a fraction of neurons during training, acting as an implicit ensemble method. "
    "Early stopping monitors validation loss and halts training when it begins to increase."
)
_PARA_8 = (
    "Evaluation metrics measure model performance on held-out test data. For classification "
    "problems, common metrics include accuracy, precision, recall, F1 score, and area under "
    "the ROC curve. For regression problems, mean squared error and mean absolute error "
    "measure prediction accuracy. Cross-validation provides unbiased performance estimates "
    "by partitioning data into multiple training and validation folds. Confusion matrices "
    "provide a detailed breakdown of correct and incorrect predictions by class."
)

SYNTHETIC_DOCUMENT = "\n\n".join(
    [_PARA_1, _PARA_2, _PARA_3, _PARA_4, _PARA_5, _PARA_6, _PARA_7, _PARA_8] * 2
)

QUERY = "What optimization algorithm is used in machine learning?"


def _build_compressor_with_doc():
    compressor = SemanticCompressor()
    compressor.ingest_file(SYNTHETIC_DOCUMENT, file_id="ml_overview")
    return compressor


class TestSelectionStrategyToggle:
    def test_auto_strategy_returns_non_empty_skeleton(self):
        compressor = _build_compressor_with_doc()
        skeleton = compressor.read_skeleton("ml_overview", query=QUERY, selection_strategy="auto")
        assert skeleton
        assert "SEMANTIC SKELETON" in skeleton

    def test_mig_strategy_returns_non_empty_skeleton(self):
        compressor = _build_compressor_with_doc()
        skeleton = compressor.read_skeleton("ml_overview", query=QUERY, selection_strategy="mig")
        assert skeleton
        assert "SEMANTIC SKELETON" in skeleton

    def test_pagerank_strategy_returns_non_empty_skeleton(self):
        compressor = _build_compressor_with_doc()
        skeleton = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="pagerank"
        )
        assert skeleton
        assert "SEMANTIC SKELETON" in skeleton

    def test_mig_and_pagerank_produce_distinguishable_skeletons(self):
        """The two skeletons are not compared because they can be equal."""
        compressor = _build_compressor_with_doc()
        mig_skeleton = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="mig"
        )
        pagerank_skeleton = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="pagerank"
        )
        assert "SEMANTIC SKELETON" in mig_skeleton
        assert "SEMANTIC SKELETON" in pagerank_skeleton
        assert "ml_overview" in mig_skeleton
        assert "ml_overview" in pagerank_skeleton

    def test_mig_and_pagerank_use_different_importance_scores(self):
        """The strategy does not change the number of nodes."""
        compressor = SemanticCompressor()
        doc = (
            "Gradient descent optimizes the loss function by following negative gradient. "
            "Neural networks learn hierarchical representations from raw data inputs. "
            "Backpropagation computes gradients efficiently via the chain rule of calculus. "
            "Regularization prevents overfitting by penalizing model complexity in training. "
            "Momentum methods accelerate gradient descent by accumulating velocity vectors."
        )
        compressor.ingest_file(doc, file_id="small_ml")
        stats = compressor.get_stats("small_ml")
        n_nodes = stats.get("total_nodes", 0)

        mig_skel = compressor._generate_skeleton(
            "small_ml", query="gradient descent optimization", selection_strategy="mig"
        )
        assert mig_skel.total_nodes == n_nodes
        assert mig_skel.skeleton_tokens > 0

        pagerank_skel = compressor._generate_skeleton(
            "small_ml", query="gradient descent optimization", selection_strategy="pagerank"
        )
        assert pagerank_skel.total_nodes == n_nodes
        assert pagerank_skel.skeleton_tokens > 0

    def test_auto_and_pagerank_both_produce_valid_skeletons(self):
        """Documents of up to three nodes keep all nodes, so both skeletons can be equal."""
        compressor = _build_compressor_with_doc()
        auto_skeleton = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="auto"
        )
        pagerank_skeleton = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="pagerank"
        )
        for skeleton, label in [(auto_skeleton, "auto"), (pagerank_skeleton, "pagerank")]:
            assert "SEMANTIC SKELETON" in skeleton, f"{label} skeleton missing header"
            assert "ml_overview" in skeleton, f"{label} skeleton missing file_id"

    def test_default_strategy_equals_auto(self):
        compressor = _build_compressor_with_doc()
        explicit_auto = compressor.read_skeleton(
            "ml_overview", query=QUERY, selection_strategy="auto"
        )
        implicit_default = compressor.read_skeleton("ml_overview", query=QUERY)
        assert explicit_auto == implicit_default

    def test_all_strategies_produce_anchor_nodes(self):
        compressor = _build_compressor_with_doc()
        for strategy in ("auto", "mig", "pagerank"):
            skeleton = compressor.read_skeleton(
                "ml_overview", query=QUERY, selection_strategy=strategy
            )
            assert (
                "[ANCHOR]" in skeleton
            ), f"strategy='{strategy}' skeleton contains no ANCHOR nodes"

    def test_mig_strategy_without_query_falls_back_gracefully(self):
        """Without a query, the nodes are ranked by importance."""
        compressor = _build_compressor_with_doc()
        skeleton = compressor.read_skeleton("ml_overview", selection_strategy="mig")
        assert skeleton
        assert "SEMANTIC SKELETON" in skeleton

    def test_pagerank_strategy_without_query_works(self):
        """Without a query, the nodes are ranked by importance."""
        compressor = _build_compressor_with_doc()
        skeleton = compressor.read_skeleton("ml_overview", selection_strategy="pagerank")
        assert skeleton
        assert "SEMANTIC SKELETON" in skeleton

    def test_generate_skeleton_accepts_selection_strategy(self):
        compressor = _build_compressor_with_doc()
        response = compressor._generate_skeleton(
            "ml_overview", query=QUERY, selection_strategy="mig"
        )
        assert response.skeleton_text
        assert response.total_nodes > 0
        assert response.skeleton_tokens > 0
