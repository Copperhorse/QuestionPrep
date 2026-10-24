"""
Labelled answers for calibrating the interview scorer (LogicEngine) on the references the pipeline really generates.

scoring_cases.py holds 34 cases built on ~65-word reference paragraphs. The default prompt set produces 16-19 word
reference answers, so this file pairs 16 real (question, reference) pairs from evals/corpus/gold_qa.json (good pairs, chunks
6, 9, 12, 15 and 21 of attention_is_all_you_need.pdf, all three difficulty tiers) with answers of known quality.

Grade of an answer (what a careful human grader would give):
    3 correct          2 mostly correct (a small detail missing)
    1 weak or partial  (vague, cut off, only half the idea, or true but does not answer the question)
    0 wrong or unrelated

`kind` says how the answer was made: concise | full | paraphrase | mostly | partial | wrong | related | vague | cutoff |
unrelated. Answers are written at different lengths on purpose (concise ~3-15 words, paraphrase ~12-30, full ~35-60).

HONEST LIMIT: every answer and grade here was written by one reviewer (Claude), not collected from real users, and the
questions are all from one paper. To add real answers, append (kind, grade, text) tuples to HUMAN_ANSWERS[question_id]
(same shape) and mark nothing else; cases() tags them source="human". Thirty real answers are worth more than these.

Split: 5 of the 16 questions are HELD_OUT. Calibrate on the other 11; look at the held-out ones only at the end.
"""

from typing import Dict, List, Tuple

QUESTIONS: List[Dict] = [
    {
        "id": "q01",
        "chunk": 6,
        "difficulty": "Medium",
        "question": "What is the purpose of the masking in the decoder's self-attention sub-layer?",
        "reference": "The masking ensures that predictions for position i can depend only on the known outputs at positions less than i.",
    },
    {
        "id": "q02",
        "chunk": 6,
        "difficulty": "Easy",
        "question": "What additional sub-layer does the decoder have compared to the encoder?",
        "reference": "The decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack.",
    },
    {
        "id": "q03",
        "chunk": 6,
        "difficulty": "Easy",
        "question": "What is the number of layers in the encoder?",
        "reference": "The encoder is composed of a stack of N = 6 identical layers.",
    },
    {
        "id": "q04",
        "chunk": 6,
        "difficulty": "Hard",
        "question": "Compare the sub-layers of the encoder and decoder.",
        "reference": "The encoder has two sub-layers per layer, while the decoder has three sub-layers per layer, including multi-head attention over the encoder output.",
    },
    {
        "id": "q05",
        "chunk": 9,
        "difficulty": "Easy",
        "question": "What is applied to each dot product before softmax?",
        "reference": "Each dot product is divided by √d_k before applying softmax.",
    },
    {
        "id": "q06",
        "chunk": 9,
        "difficulty": "Easy",
        "question": "What are the dimensions of queries, keys, and values?",
        "reference": "Queries and keys have dimension d_k, and values have dimension d_v.",
    },
    {
        "id": "q07",
        "chunk": 9,
        "difficulty": "Easy",
        "question": "What is the name of the attention mechanism described?",
        "reference": "The attention mechanism is called Scaled Dot-Product Attention.",
    },
    {
        "id": "q08",
        "chunk": 12,
        "difficulty": "Medium",
        "question": "Why is multi-head attention useful for joint attention to different representation subspaces?",
        "reference": "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions, whereas a single attention head would inhibit this through averaging.",
    },
    {
        "id": "q09",
        "chunk": 12,
        "difficulty": "Easy",
        "question": "What happens to the output values after the multi-head attention process?",
        "reference": "The concatenated outputs are projected again to produce the final values.",
    },
    {
        "id": "q10",
        "chunk": 12,
        "difficulty": "Easy",
        "question": "What is the variance of the dot product q·k when the components of q and k are independent random variables with mean 0 and variance 1?",
        "reference": "The variance of the dot product q·k is d_k.",
    },
    {
        "id": "q11",
        "chunk": 15,
        "difficulty": "Easy",
        "question": "In encoder-decoder attention layers, what do the queries and memory keys and values come from?",
        "reference": "The queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder.",
    },
    {
        "id": "q12",
        "chunk": 15,
        "difficulty": "Medium",
        "question": "How does the encoder allow each position to attend to all positions in the previous layer of the encoder?",
        "reference": "All keys, values, and queries come from the output of the previous layer. This allows each position to attend to all positions in the previous layer.",
    },
    {
        "id": "q13",
        "chunk": 15,
        "difficulty": "Easy",
        "question": "What does masking do in decoder self-attention layers?",
        "reference": "Masking sets values to -∞ in the input of the softmax for illegal connections.",
    },
    {
        "id": "q14",
        "chunk": 21,
        "difficulty": "Easy",
        "question": "What is the purpose of adding positional encodings to input embeddings?",
        "reference": "To inject information about the relative or absolute position of tokens so the model can make use of the order of the sequence.",
    },
    {
        "id": "q15",
        "chunk": 21,
        "difficulty": "Medium",
        "question": "What functions are used to create positional encodings in this work?",
        "reference": "Sine and cosine functions of different frequencies are used.",
    },
    {
        "id": "q16",
        "chunk": 21,
        "difficulty": "Hard",
        "question": "What are the different options for positional encodings mentioned in the text?",
        "reference": "The text indicates that there are many choices of positional encodings, which can be either learned or fixed.",
    },
]

HELD_OUT = {"q04", "q08", "q11", "q14", "q16"}

ANSWERS: Dict[str, List[Tuple[str, int, str]]] = {
    "q01": [
        ("concise", 3, "It stops each position from seeing later positions, so predictions only use earlier outputs."),
        (
            "full",
            3,
            "In the decoder, self-attention is masked so that a position cannot attend to subsequent positions. Combined with the output embeddings being offset by one position, this guarantees that the prediction for position i depends only on the outputs already known at positions before i, which keeps generation strictly left to right.",
        ),
        (
            "paraphrase",
            3,
            "Masking makes sure the model only relies on earlier tokens when predicting position i, never on later ones.",
        ),
        ("mostly", 2, "It blocks attention to the following positions in the decoder."),
        (
            "wrong",
            0,
            "The masking lets every position attend to all later positions so that predictions can use future outputs.",
        ),
        (
            "related",
            1,
            "In the decoder's self-attention layers the keys, values and queries come from the previous decoder layer.",
        ),
        ("vague", 1, "It helps the decoder work properly while generating."),
    ],
    "q02": [
        ("concise", 3, "A third sub-layer that does multi-head attention over the encoder's output."),
        (
            "full",
            3,
            "Each decoder layer has the same two sub-layers as an encoder layer, and in addition it inserts a third sub-layer. That extra sub-layer performs multi-head attention over the output of the encoder stack, which lets the decoder use what the encoder has produced.",
        ),
        (
            "paraphrase",
            3,
            "On top of the two encoder sub-layers, the decoder adds one more that attends, with multiple heads, to whatever the encoder stack outputs.",
        ),
        ("partial", 1, "It has an extra attention sub-layer."),
        (
            "wrong",
            0,
            "The decoder drops the feed-forward sub-layer that the encoder has and keeps only self-attention.",
        ),
        (
            "related",
            1,
            "Both the encoder and the decoder are stacks of N = 6 identical layers, with residual connections and layer normalization.",
        ),
        (
            "unrelated",
            0,
            "The capital of Australia is Canberra, which was chosen as a compromise between Sydney and Melbourne.",
        ),
    ],
    "q03": [
        ("concise", 3, "Six."),
        (
            "full",
            3,
            "The encoder is a stack of N = 6 identical layers. Each of those layers has two sub-layers, a multi-head self-attention mechanism and a position-wise feed-forward network, and the decoder is built from the same number of layers.",
        ),
        ("paraphrase", 3, "It is made up of six layers stacked on top of each other, all with the same structure."),
        ("partial", 1, "It is a stack of several identical layers."),
        ("wrong", 0, "The encoder has twelve layers."),
        ("related", 1, "Each encoder layer has two sub-layers: self-attention and a feed-forward network."),
        ("cutoff", 1, "The encoder is composed of a stack of N identical layers, and the number of"),
    ],
    "q04": [
        (
            "concise",
            3,
            "Encoder layers have two sub-layers; decoder layers have three, the extra one attending over the encoder output.",
        ),
        (
            "full",
            3,
            "An encoder layer consists of a multi-head self-attention sub-layer and a position-wise feed-forward sub-layer. A decoder layer has those two as well, but inserts a third sub-layer that performs multi-head attention over the output of the encoder stack, and its self-attention is masked so that it cannot look at later positions.",
        ),
        (
            "paraphrase",
            3,
            "The decoder layer is the encoder layer plus one more attention block that looks at the encoder's output, so two sub-layers against three.",
        ),
        ("partial", 1, "The decoder has more sub-layers than the encoder."),
        (
            "wrong",
            0,
            "The encoder has three sub-layers and the decoder has two, because the decoder drops the feed-forward network.",
        ),
        (
            "related",
            1,
            "Both use a residual connection around each sub-layer followed by layer normalization, and all outputs have dimension 512.",
        ),
        ("vague", 1, "They are different in how many parts they have."),
    ],
    "q05": [
        ("concise", 3, "They are divided by the square root of d_k."),
        (
            "full",
            3,
            "In scaled dot-product attention, each dot product between a query and a key is divided by the square root of d_k, the key dimension, and only then is the softmax applied to obtain the weights on the values.",
        ),
        ("paraphrase", 3, "Scaling: every query-key score gets divided by √d_k before the softmax."),
        ("mostly", 2, "It is scaled before the softmax."),
        ("wrong", 0, "Each dot product is multiplied by d_k before the softmax."),
        ("related", 1, "Afterwards the softmax weights are multiplied by the Value matrix to give the output."),
        ("cutoff", 1, "Each dot product of the query with all keys is divided by the"),
    ],
    "q06": [
        ("concise", 3, "Queries and keys are d_k-dimensional, values are d_v-dimensional."),
        (
            "full",
            3,
            "The input to scaled dot-product attention consists of queries and keys of dimension d_k and values of dimension d_v. The query-key dot products are therefore computed over d_k dimensions, and the resulting weights are applied to the d_v-dimensional values.",
        ),
        ("paraphrase", 3, "Both the queries and the keys live in a d_k-sized space, whereas the values have size d_v."),
        ("mostly", 2, "The queries and keys have dimension d_k."),
        ("wrong", 0, "Queries have dimension d_v, and keys and values have dimension d_k."),
        (
            "related",
            1,
            "The queries are packed together into a matrix Q, and the keys and values into matrices K and V.",
        ),
        ("unrelated", 0, "Photosynthesis converts light energy into chemical energy stored in glucose."),
    ],
    "q07": [
        ("concise", 3, "Scaled Dot-Product Attention."),
        (
            "full",
            3,
            "The particular attention mechanism described here is called Scaled Dot-Product Attention. It computes the dot products of a query with all keys, divides each by √d_k, and applies a softmax to obtain the weights on the values.",
        ),
        ("paraphrase", 3, "It goes by the name scaled dot-product attention."),
        ("mostly", 2, "It is a kind of dot-product attention."),
        ("wrong", 0, "It is called additive attention."),
        ("related", 1, "It works on queries, keys and values derived from the input embeddings."),
        ("vague", 1, "It is the attention mechanism that the Transformer uses."),
    ],
    "q08": [
        (
            "concise",
            3,
            "Several heads can each attend to different subspaces at different positions, while one head's averaging blurs that.",
        ),
        (
            "full",
            3,
            "With several attention heads, each head works on its own learned projection of the queries, keys and values, so the model can look at information from different representation subspaces at different positions at the same time. A single attention head would average these together, and that averaging inhibits this joint attention.",
        ),
        (
            "paraphrase",
            3,
            "Using multiple heads lets the model combine evidence from different subspaces and positions together, which one averaged head cannot do.",
        ),
        ("mostly", 2, "It lets the model attend to information at different positions at the same time."),
        (
            "wrong",
            0,
            "Multi-head attention is useful because averaging over many heads makes the representation smoother and removes the differences between subspaces.",
        ),
        (
            "related",
            1,
            "In multi-head attention the queries, keys and values are linearly projected h times with different learned projections.",
        ),
        (
            "cutoff",
            1,
            "Multi-head attention allows the model to jointly attend to information from different representation",
        ),
    ],
    "q09": [
        ("concise", 3, "They are concatenated and projected once more."),
        (
            "full",
            3,
            "Each head produces d_v-dimensional output values by running attention in parallel. The outputs from all the heads are concatenated and then passed through another linear projection, which gives the final values.",
        ),
        (
            "paraphrase",
            3,
            "The heads' results get joined together and run through one more projection to give the final output.",
        ),
        ("mostly", 2, "They are concatenated."),
        ("wrong", 0, "They are averaged across heads and passed through a softmax."),
        ("related", 1, "Attention is performed in parallel on each projected version of the queries, keys and values."),
        ("unrelated", 0, "The Treaty of Westphalia was signed in 1648 and ended the Thirty Years' War."),
    ],
    "q10": [
        ("concise", 3, "d_k."),
        (
            "full",
            3,
            "If the components of q and k are independent random variables with mean 0 and variance 1, their dot product, the sum over d_k terms q_i k_i, has mean 0 and variance d_k. That growth with d_k is why the dot products get large.",
        ),
        ("paraphrase", 3, "It equals the key dimension d_k, while its mean stays at zero."),
        ("mostly", 2, "It grows with the dimension of the keys."),
        ("wrong", 0, "The variance is 1, because the components each have variance 1."),
        ("related", 1, "The dot products are then divided by √d_k to scale them before the softmax."),
        ("vague", 1, "It depends on the size of the vectors in some way."),
    ],
    "q11": [
        ("concise", 3, "Queries from the previous decoder layer; keys and values from the encoder's output."),
        (
            "full",
            3,
            "In encoder-decoder attention layers the queries come from the previous decoder layer, while the memory keys and values come from the output of the encoder stack. This lets every position in the decoder attend over all positions in the input sequence.",
        ),
        (
            "paraphrase",
            3,
            "The decoder's previous layer supplies the queries, and the encoder output supplies the memory keys and values.",
        ),
        ("partial", 1, "The queries come from the previous decoder layer."),
        (
            "wrong",
            0,
            "The queries come from the encoder output, and the keys and values come from the previous decoder layer.",
        ),
        (
            "related",
            1,
            "In the encoder's self-attention layers, all keys, values and queries come from the output of the previous encoder layer.",
        ),
        ("cutoff", 1, "The queries come from the previous decoder layer, and the memory keys and values come from"),
    ],
    "q12": [
        (
            "concise",
            3,
            "Its keys, values and queries all come from the previous layer's output, so every position can see every position there.",
        ),
        (
            "full",
            3,
            "In the encoder's self-attention layers, the keys, values and queries all come from the same place, the output of the previous encoder layer. Because every position forms a query and is matched against keys from every position in that layer, each position can attend to all positions in the previous layer of the encoder.",
        ),
        (
            "paraphrase",
            3,
            "Through self-attention: queries, keys and values are all taken from the layer below, so any position can look at any other position there.",
        ),
        ("mostly", 2, "Self-attention lets each position attend to the other positions in the layer."),
        (
            "wrong",
            0,
            "A mask blocks positions from attending to later ones, so each position only sees the positions before it.",
        ),
        (
            "related",
            1,
            "In the decoder, self-attention lets each position attend to all positions in the decoder up to and including that position.",
        ),
        ("unrelated", 0, "Mitochondria are the organelles that produce most of the cell's ATP."),
    ],
    "q13": [
        ("concise", 3, "It sets illegal connections to -∞ before the softmax."),
        (
            "full",
            3,
            "Inside scaled dot-product attention, masking sets to -∞ all values in the input of the softmax that correspond to illegal connections, meaning attention to later positions, so those positions receive zero weight and leftward information flow in the decoder is prevented.",
        ),
        (
            "paraphrase",
            3,
            "For connections that are not allowed, the score is replaced by minus infinity prior to the softmax, which removes them.",
        ),
        ("mostly", 2, "It blocks the connections the decoder should not have."),
        ("wrong", 0, "It sets the allowed connections to zero so that the softmax ignores them."),
        (
            "related",
            1,
            "Decoder self-attention lets each position attend to all positions in the decoder up to and including that position.",
        ),
        ("vague", 1, "It changes the attention scores somehow."),
    ],
    "q14": [
        (
            "concise",
            3,
            "To give the model information about token positions, since it has no recurrence or convolution.",
        ),
        (
            "full",
            3,
            "The model contains no recurrence and no convolution, so on its own it has no way of knowing the order of the tokens. Positional encodings are added to the input embeddings at the bottoms of the encoder and decoder stacks to inject information about the relative or absolute position of the tokens, so that the model can make use of the sequence order.",
        ),
        (
            "paraphrase",
            3,
            "They tell the network where each token sits in the sequence, so that word order is not lost.",
        ),
        ("mostly", 2, "They add position information."),
        ("wrong", 0, "They make the embeddings larger so that the model has more dimensions to work with."),
        ("related", 1, "They have the same dimension d_model as the embeddings so that the two can be summed."),
        ("cutoff", 1, "Positional encodings are added so that the model can make use of the order of the"),
    ],
    "q15": [
        ("concise", 3, "Sine and cosine functions."),
        (
            "full",
            3,
            "In this work the positional encodings are built from sine and cosine functions of different frequencies, and they have the same dimension d_model as the embeddings so that the two can simply be summed.",
        ),
        ("paraphrase", 3, "Sinusoids: sines and cosines, each at a different frequency."),
        ("mostly", 2, "Sine functions of different frequencies."),
        ("wrong", 0, "Learned embeddings that are trained along with the rest of the model."),
        ("related", 1, "There are many choices of positional encodings, learned and fixed."),
        ("unrelated", 0, "Gradient descent updates the weights in the direction opposite to the gradient."),
    ],
    "q16": [
        ("concise", 3, "Learned ones and fixed ones."),
        (
            "full",
            3,
            "The text says there are many choices of positional encodings and that they can be either learned or fixed. The work itself then uses a fixed scheme built from sine and cosine functions of different frequencies.",
        ),
        (
            "paraphrase",
            3,
            "You can either train the positional encodings or use predetermined ones; there are many of each kind.",
        ),
        ("mostly", 2, "They can be learned."),
        ("wrong", 0, "The only option mentioned is sine and cosine encodings; learned encodings are ruled out."),
        ("related", 1, "They are added to the input embeddings at the bottoms of the encoder and decoder stacks."),
        ("vague", 1, "There are several different options."),
    ],
}

HUMAN_ANSWERS: Dict[str, List[Tuple[str, int, str]]] = {}  # same shape as ANSWERS; real answers go here


def cases() -> List[Dict]:
    """One dict per labelled answer: question fields plus kind, grade, answer, words, source, split."""
    out = []
    for q in QUESTIONS:
        for source, table in (("claude", ANSWERS), ("human", HUMAN_ANSWERS)):
            for kind, grade, text in table.get(q["id"], []):
                out.append(
                    {
                        **q,
                        "kind": kind,
                        "grade": grade,
                        "answer": text,
                        "words": len(text.split()),
                        "source": source,
                        "split": "held_out" if q["id"] in HELD_OUT else "calibration",
                    }
                )
    return out


if __name__ == "__main__":
    import collections

    cs = cases()
    print(len(cs), "answers;", collections.Counter(c["grade"] for c in cs), collections.Counter(c["split"] for c in cs))
