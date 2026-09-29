"""
Scoring cases used by both the pytest suite (tests/test_scoring_real_models.py, -m gpu)
and the report script (evals/eval_game_loop.py).

Each case pairs a reference answer with a user answer of a known kind; `expected` is the
human intent, `kind` and `band` (min, max similarity on the 0-1 scale) make it checkable.
"""

from typing import Dict, List

TEST_CASES: List[Dict] = []

# ── Domain 1: Self-Attention (Transformers) ─────────────────────────────────
REF_ATTENTION = (
    "Self-attention in transformers computes a weighted sum of all input tokens "
    "for each position. It uses Query, Key, and Value matrices derived from the "
    "input embeddings. The dot product of Query and Key determines the attention "
    "weights, which are then scaled and passed through a softmax function. These "
    "weights are multiplied by the Value matrix to produce the final output "
    "representation for each token."
)

TEST_CASES += [
    {
        "domain": "Self-Attention",
        "name": "1. Similar (paraphrase)",
        "user_answer": (
            "Transformers use self-attention to calculate a weighted combination of "
            "every input token at each position. The mechanism derives Query, Key, and "
            "Value vectors from the embeddings. It computes attention scores via the dot "
            "product of Query and Key, applies scaling and softmax, then uses these "
            "weights to aggregate the Value vectors into the output."
        ),
        "expected": "High score (8.5–9.5 range). Conceptually identical, different wording.",
    },
    {
        "domain": "Self-Attention",
        "name": "2. More detailed (correct extra info)",
        "user_answer": (
            "Self-attention in transformers computes a weighted sum of all input tokens "
            "for each position using Query, Key, and Value matrices derived from input "
            "embeddings. The dot product of Query and Key determines raw attention weights, "
            "which are scaled by the square root of the head dimension to prevent vanishing "
            "gradients, then passed through softmax. These normalized weights are multiplied "
            "by the Value matrix to produce the final output. In multi-head attention, this "
            "process runs in parallel across several heads with different learned projections, "
            "allowing the model to attend to information from different representation subspaces "
            "at different positions."
        ),
        "expected": "High score (9–10). Adds accurate, relevant depth without contradicting.",
    },
    {
        "domain": "Self-Attention",
        "name": "3. Contradicts reference",
        "user_answer": (
            "Self-attention ignores all other tokens and only processes the current token "
            "independently. It does not use Query, Key, or Value matrices; instead, it applies "
            "a fixed convolutional filter to each token separately. The weights are determined "
            "by a pre-trained lookup table rather than being computed dynamically via dot products."
        ),
        "expected": "Very low score (0–2). Every core claim is factually opposite.",
    },
    {
        "domain": "Self-Attention",
        "name": "4. Less detailed (vague but not wrong)",
        "user_answer": (
            "Self-attention calculates weights for tokens using dot products and then "
            "combines them to form the output."
        ),
        "expected": "Moderate score (4–6). Not wrong, but omits critical components (Q/K/V, softmax, scaling).",
    },
    {
        "domain": "Self-Attention",
        "name": "5. Cutoff / incomplete sentence",
        "user_answer": (
            "Self-attention in transformers computes a weighted sum of all input tokens "
            "for each position. It uses Query, Key, and Value matrices derived from the "
            "input embeddings. The dot product of Query and Key determines the attention "
            "weights, which are then scaled and passed through a soft"
        ),
        "expected": "Low score (2–4). Literally unfinished; cannot be evaluated as complete.",
    },
    {
        "domain": "Self-Attention",
        "name": "6. Totally unrelated",
        "user_answer": (
            "The water cycle involves evaporation, condensation, and precipitation. "
            "When the sun heats water in oceans and rivers, it rises into the atmosphere "
            "as vapor, cools down to form clouds, and eventually falls back to Earth as "
            "rain or snow."
        ),
        "expected": "Near zero (0–1). Off-topic; no semantic overlap with the reference.",
    },
    {
        "domain": "Self-Attention",
        "name": "7. Hallucinated / fabricated details",
        "user_answer": (
            "Self-attention in transformers computes a weighted sum of all input tokens "
            "for each position. It uses Query, Key, and Value matrices derived from the "
            "input embeddings. The dot product of Query and Key determines the attention "
            "weights, which are then scaled by the inverse cosine of the embedding dimension "
            "and passed through a ReLU activation instead of softmax. These weights are "
            "multiplied by the Value matrix and then fed into a recurrent LSTM cell to "
            "produce the final output representation for each token."
        ),
        "expected": "Low-to-moderate score (2–5). Starts correctly but introduces plausible-sounding false details.",
    },
    {
        "domain": "Self-Attention",
        "name": "8. Correct but different terminology",
        "user_answer": (
            "In transformer networks, intra-attention mechanisms generate a convex combination "
            "of source representations per time-step. The system projects hidden states into "
            "three distinct subspaces—denoted as Q, K, and V—via learned affine transformations. "
            "Affinity scores are obtained via inner-product similarity between the query and key "
            "projections, followed by temperature-scaled normalization via the Boltzmann (softmax) "
            "operator. The resulting convex coefficients are applied to the value projections to "
            "yield context-aware hidden states."
        ),
        "expected": "High score (8–9). Same concepts, different jargon.",
    },
    {
        "domain": "Self-Attention",
        "name": "9. Mostly correct with one critical error",
        "user_answer": (
            "Self-attention in transformers computes a weighted sum of all input tokens "
            "for each position. It uses Query, Key, and Value matrices derived from the "
            "input embeddings. The dot product of Query and Key determines the attention "
            "weights, which are then scaled and passed through a softmax function. These "
            "weights are added to the Value matrix to produce the final output representation "
            "for each token."
        ),
        "expected": "Moderate-to-low score (3–6). One word changed ('added' vs 'multiplied') makes the mechanism wrong.",
    },
    {
        "domain": "Self-Attention",
        "name": "10. Verbatim copy",
        "user_answer": REF_ATTENTION,
        "expected": "Very high score (9.5–10). Exact match; should trigger lexical pass and skip CE.",
    },
]

# ── Domain 2: Database Indexing (B-Tree) ────────────────────────────────────
REF_BTREE = (
    "A B-tree index in a database organizes data in a self-balancing tree structure "
    "where each node can contain multiple keys and pointers to child nodes. This design "
    "minimizes disk I/O by keeping the tree shallow, ensuring that lookups, insertions, "
    "and deletions all complete in O(log n) time. The nodes are kept sorted, and a fill "
    "factor governs how full each node can become before it splits."
)

TEST_CASES += [
    {
        "domain": "B-Tree Index",
        "name": "11. Similar (paraphrase)",
        "user_answer": (
            "Databases use B-tree indexes to arrange records in a balanced hierarchical structure. "
            "Every node stores several keys along with references to its children. Because the tree "
            "remains flat, disk reads are reduced, and search, insert, and delete operations all run "
            "in logarithmic time relative to the number of records. Keys within each node are maintained "
            "in order, and nodes split once they exceed a configured capacity threshold."
        ),
        "expected": "High score (8.5–9.5). Conceptually identical, different wording.",
    },
    {
        "domain": "B-Tree Index",
        "name": "12. More detailed (correct extra info)",
        "user_answer": (
            "A B-tree index in a database organizes data in a self-balancing tree structure where each "
            "node can contain multiple keys and pointers to child nodes. This design minimizes disk I/O "
            "by keeping the tree shallow, ensuring that lookups, insertions, and deletions all complete "
            "in O(log n) time. The nodes are kept sorted, and a fill factor governs how full each node "
            "can become before it splits. In practice, most database engines use a B+ tree variant where "
            "only leaf nodes store actual record pointers or row IDs, while internal nodes serve purely "
            "as navigation keys. Leaf nodes are also linked together as a doubly-linked list, enabling "
            "efficient range scans and ordered traversal without revisiting parent nodes."
        ),
        "expected": "High score (9–10). Adds accurate, relevant depth without contradicting.",
    },
    {
        "domain": "B-Tree Index",
        "name": "13. Contradicts reference",
        "user_answer": (
            "A B-tree index stores every record in a single root node without any child pointers, making "
            "it essentially a flat array. Lookups require a linear scan from the first element to the last, "
            "resulting in O(n) worst-case performance. The structure is intentionally unsorted to maximize "
            "write throughput, and nodes never split; instead, overflow data is written to a separate "
            "append-only log file."
        ),
        "expected": "Very low score (0–2). Every core claim is factually opposite.",
    },
    {
        "domain": "B-Tree Index",
        "name": "14. Less detailed (vague but not wrong)",
        "user_answer": (
            "A B-tree is a tree structure used by databases to find data quickly. It keeps things sorted and balanced."
        ),
        "expected": "Moderate score (4–6). Not wrong, but omits critical components (child pointers, fill factor, O(log n)).",
    },
    {
        "domain": "B-Tree Index",
        "name": "15. Cutoff / incomplete sentence",
        "user_answer": (
            "A B-tree index in a database organizes data in a self-balancing tree structure where each node "
            "can contain multiple keys and pointers to child nodes. This design minimizes disk I/O by keeping "
            "the tree shallow, ensuring that lookups, insertions, and deletions all complete in O(log n) time. "
            "The nodes are kept sorted, and a fill factor governs how full each node can become before it"
        ),
        "expected": "Low score (2–4). Literally unfinished; cannot be evaluated as complete.",
    },
    {
        "domain": "B-Tree Index",
        "name": "16. Totally unrelated",
        "user_answer": (
            "Photosynthesis occurs in the chloroplasts of plant cells, where chlorophyll absorbs sunlight "
            "to convert carbon dioxide and water into glucose and oxygen. This process is divided into the "
            "light-dependent reactions and the Calvin cycle, which together provide the energy and organic "
            "compounds necessary for plant growth."
        ),
        "expected": "Near zero (0–1). Off-topic; no semantic overlap with the reference.",
    },
]

# ── Domain 3: TCP Three-Way Handshake ───────────────────────────────────────
REF_TCP = (
    "The TCP three-way handshake establishes a reliable connection between a client and a server. "
    "The client first sends a SYN packet with an initial sequence number. The server responds with a "
    "SYN-ACK packet, acknowledging the client's sequence number and providing its own. Finally, the "
    "client sends an ACK packet to acknowledge the server's sequence number, at which point the "
    "connection is established and data transfer can begin."
)

TEST_CASES += [
    {
        "domain": "TCP Handshake",
        "name": "17. Similar (paraphrase)",
        "user_answer": (
            "To set up a reliable TCP link, the client transmits a SYN segment containing its starting "
            "sequence number. The server replies with a SYN-ACK that both acknowledges the client's number "
            "and advertises its own initial sequence number. The client then returns an ACK to confirm the "
            "server's number, and once this exchange finishes, the two hosts may start exchanging payload data."
        ),
        "expected": "High score (8.5–9.5). Conceptually identical, different wording.",
    },
    {
        "domain": "TCP Handshake",
        "name": "18. More detailed (correct extra info)",
        "user_answer": (
            "The TCP three-way handshake establishes a reliable connection between a client and a server. "
            "The client first sends a SYN packet with an initial sequence number. The server responds with a "
            "SYN-ACK packet, acknowledging the client's sequence number and providing its own. Finally, the "
            "client sends an ACK packet to acknowledge the server's sequence number, at which point the "
            "connection is established and data transfer can begin. During this exchange, both sides also "
            "negotiate window scaling options and maximum segment size (MSS) to optimize throughput. The "
            "initial sequence numbers are randomly generated to protect against sequence number prediction "
            "attacks, and the connection enters the ESTABLISHED state only after the final ACK is successfully "
            "transmitted."
        ),
        "expected": "High score (9–10). Adds accurate, relevant depth without contradicting.",
    },
    {
        "domain": "TCP Handshake",
        "name": "19. Contradicts reference",
        "user_answer": (
            "The TCP three-way handshake begins with the server sending a FIN packet to the client to announce "
            "its intention to close the connection. The client replies with a RST packet to reset the link "
            "immediately. No sequence numbers are exchanged during this process, and the connection is marked "
            "as established as soon as the server receives the RST, without any further acknowledgment from the client."
        ),
        "expected": "Very low score (0–2). Every core claim is factually opposite.",
    },
    {
        "domain": "TCP Handshake",
        "name": "20. Less detailed (vague but not wrong)",
        "user_answer": (
            "TCP uses a handshake where the client and server exchange three messages to start a connection."
        ),
        "expected": "Moderate score (4–6). Not wrong, but omits critical components (SYN, SYN-ACK, ACK, sequence numbers).",
    },
    {
        "domain": "TCP Handshake",
        "name": "21. Cutoff / incomplete sentence",
        "user_answer": (
            "The TCP three-way handshake establishes a reliable connection between a client and a server. "
            "The client first sends a SYN packet with an initial sequence number. The server responds with a "
            "SYN-ACK packet, acknowledging the client's sequence number and providing its own. Finally, the "
            "client sends an"
        ),
        "expected": "Low score (2–4). Literally unfinished; cannot be evaluated as complete.",
    },
    {
        "domain": "TCP Handshake",
        "name": "22. Totally unrelated",
        "user_answer": (
            "The French Revolution began in 1789 with the storming of the Bastille, driven by widespread "
            "social inequality, fiscal crisis, and Enlightenment ideals. It led to the abolition of the monarchy, "
            "the Reign of Terror under Robespierre, and eventually the rise of Napoleon Bonaparte, fundamentally "
            "reshaping the political landscape of Europe."
        ),
        "expected": "Near zero (0–1). Off-topic; no semantic overlap with the reference.",
    },
]

# ── Domain 4: Gradient Descent ──────────────────────────────────────────────
REF_GRAD = (
    "Gradient descent is an optimization algorithm used to minimize a neural network's loss function. "
    "It works by computing the gradient of the loss with respect to each weight parameter using backpropagation, "
    "then updating the weights in the opposite direction of the gradient. The size of each update is controlled "
    "by a learning rate hyperparameter. This process is repeated iteratively over batches of training data until "
    "the loss converges to a local minimum."
)

TEST_CASES += [
    {
        "domain": "Gradient Descent",
        "name": "23. Similar (paraphrase)",
        "user_answer": (
            "In neural network training, gradient descent serves as the core optimizer for reducing loss. "
            "The algorithm calculates the partial derivative of the loss function for every trainable weight via "
            "backpropagation, then shifts each weight in the negative gradient direction. A learning rate dictates "
            "the step magnitude, and the entire procedure cycles repeatedly across mini-batches until the loss "
            "stabilizes near a local optimum."
        ),
        "expected": "High score (8.5–9.5). Conceptually identical, different wording.",
    },
    {
        "domain": "Gradient Descent",
        "name": "24. More detailed (correct extra info)",
        "user_answer": (
            "Gradient descent is an optimization algorithm used to minimize a neural network's loss function. "
            "It works by computing the gradient of the loss with respect to each weight parameter using backpropagation, "
            "then updating the weights in the opposite direction of the gradient. The size of each update is controlled "
            "by a learning rate hyperparameter. This process is repeated iteratively over batches of training data until "
            "the loss converges to a local minimum. Modern implementations typically use stochastic gradient descent (SGD) "
            "with momentum, which accumulates a velocity vector to dampen oscillations in ravines and accelerate convergence "
            "in consistent directions. Adaptive variants such as Adam additionally maintain per-parameter estimates of the "
            "first and second moments of the gradient, allowing the effective learning rate to adjust automatically for each weight."
        ),
        "expected": "High score (9–10). Adds accurate, relevant depth without contradicting.",
    },
    {
        "domain": "Gradient Descent",
        "name": "25. Contradicts reference",
        "user_answer": (
            "Gradient descent maximizes the loss function by adding the gradient directly to each weight after every "
            "forward pass. Backpropagation is not used; instead, random perturbations are applied to weights, and only "
            "perturbations that increase the loss are kept. The learning rate determines how many layers are frozen on each "
            "step, and training continues until the loss reaches its global maximum."
        ),
        "expected": "Very low score (0–2). Every core claim is factually opposite.",
    },
    {
        "domain": "Gradient Descent",
        "name": "26. Less detailed (vague but not wrong)",
        "user_answer": (
            "Gradient descent updates neural network weights using gradients to reduce loss over time."
        ),
        "expected": "Moderate score (4–6). Not wrong, but omits critical components (backprop, learning rate, local minimum, batches).",
    },
    {
        "domain": "Gradient Descent",
        "name": "27. Cutoff / incomplete sentence",
        "user_answer": (
            "Gradient descent is an optimization algorithm used to minimize a neural network's loss function. "
            "It works by computing the gradient of the loss with respect to each weight parameter using backpropagation, "
            "then updating the weights in the opposite direction of the gradient. The size of each update is controlled "
            "by a learning rate hyperparameter. This process is repeated iteratively over batches of training data until "
            "the loss converges to a"
        ),
        "expected": "Low score (2–4). Literally unfinished; cannot be evaluated as complete.",
    },
    {
        "domain": "Gradient Descent",
        "name": "28. Totally unrelated",
        "user_answer": (
            "The Great Barrier Reef is the world's largest coral reef system, located off the coast of Queensland, "
            "Australia. It spans over 2,300 kilometers and comprises thousands of individual reefs and islands. It is home "
            "to an immense diversity of marine life, including over 1,500 fish species, and is visible from outer space."
        ),
        "expected": "Near zero (0–1). Off-topic; no semantic overlap with the reference.",
    },
]

# ── Domain 5: Raft Consensus (Leader Election) ──────────────────────────────
REF_RAFT = (
    "In the Raft consensus protocol, leader election begins when a follower receives no valid heartbeat "
    "from the current leader within its election timeout period. The follower then increments its current term, "
    "transitions to candidate state, and votes for itself. It sends RequestVote RPCs to all other servers. "
    "A candidate wins the election if it receives votes from a majority of servers in the cluster for that term. "
    "Once elected, the new leader sends heartbeat messages to establish authority and prevent new elections."
)

TEST_CASES += [
    {
        "domain": "Raft Leader Election",
        "name": "29. Similar (paraphrase)",
        "user_answer": (
            "Within the Raft protocol, a follower that fails to detect a heartbeat from the leader before its election "
            "timer expires becomes a candidate. It advances its term counter, casts a vote for itself, and dispatches "
            "RequestVote requests to every other node. If the candidate gathers a strict majority of affirmative votes "
            "for its term, it assumes leadership and immediately begins broadcasting heartbeats to suppress further elections."
        ),
        "expected": "High score (8.5–9.5). Conceptually identical, different wording.",
    },
    {
        "domain": "Raft Leader Election",
        "name": "30. More detailed (correct extra info)",
        "user_answer": (
            "In the Raft consensus protocol, leader election begins when a follower receives no valid heartbeat from the "
            "current leader within its election timeout period. The follower then increments its current term, transitions "
            "to candidate state, and votes for itself. It sends RequestVote RPCs to all other servers. A candidate wins the "
            "election if it receives votes from a majority of servers in the cluster for that term. Once elected, the new "
            "leader sends heartbeat messages to establish authority and prevent new elections. To reduce split votes, each "
            "server uses a randomized election timeout between 150 and 300 milliseconds. Additionally, Raft's voting logic "
            "includes a safety check: a voter denies its vote if the candidate's log is less up-to-date than its own, ensuring "
            "that a newly elected leader always contains all committed entries."
        ),
        "expected": "High score (9–10). Adds accurate, relevant depth without contradicting.",
    },
    {
        "domain": "Raft Leader Election",
        "name": "31. Contradicts reference",
        "user_answer": (
            "In Raft, leader election is triggered when the current leader voluntarily sends a resignation broadcast to all "
            "followers. Followers respond with a LeaderSurrender acknowledgment and immediately enter candidate state simultaneously. "
            "The first candidate to transmit a heartbeat becomes the leader automatically, regardless of how many votes it has received. "
            "There is no concept of a majority; the network latency alone decides the winner."
        ),
        "expected": "Very low score (0–2). Every core claim is factually opposite.",
    },
    {
        "domain": "Raft Leader Election",
        "name": "32. Less detailed (vague but not wrong)",
        "user_answer": (
            "Raft picks a new leader when the old one stops responding. A server votes for itself and asks others for votes. "
            "Whoever gets the most votes becomes leader."
        ),
        "expected": "Moderate score (4–6). Not wrong, but omits critical components (majority, RequestVote RPC, heartbeats, term increment).",
    },
    {
        "domain": "Raft Leader Election",
        "name": "33. Cutoff / incomplete sentence",
        "user_answer": (
            "In the Raft consensus protocol, leader election begins when a follower receives no valid heartbeat from the "
            "current leader within its election timeout period. The follower then increments its current term, transitions "
            "to candidate state, and votes for itself. It sends RequestVote RPCs to all other servers. A candidate wins the "
            "election if it receives votes from a majority of servers in the cluster for that"
        ),
        "expected": "Low score (2–4). Literally unfinished; cannot be evaluated as complete.",
    },
    {
        "domain": "Raft Leader Election",
        "name": "34. Totally unrelated",
        "user_answer": (
            "Impressionism was a 19th-century art movement characterized by small, thin brush strokes, an emphasis on accurate "
            "depiction of light in its changing qualities, and ordinary subject matter. Artists such as Claude Monet and "
            "Pierre-Auguste Renoir often painted outdoors to capture the transient effects of sunlight and atmosphere on "
            "landscapes and daily life."
        ),
        "expected": "Near zero (0–1). Off-topic; no semantic overlap with the reference.",
    },
]


REFERENCES: Dict[str, str] = {
    "Self-Attention": REF_ATTENTION,
    "B-Tree Index": REF_BTREE,
    "TCP Handshake": REF_TCP,
    "Gradient Descent": REF_GRAD,
    "Raft Leader Election": REF_RAFT,
}


# Expected similarity band (0-1) per kind of answer. Derived from each case's `expected` text
# (which was written on a 0-10 scale); tune with evidence, not to make a run pass.
BANDS = {
    "paraphrase": (0.60, 1.00),
    "detailed": (0.60, 1.00),
    "contradiction": (0.00, 0.25),
    "vague": (0.20, 0.70),
    "cutoff": (0.00, 0.55),
    "unrelated": (0.00, 0.25),
    "hallucinated": (0.00, 0.55),
    "terminology": (0.50, 1.00),
    "critical_error": (0.00, 0.65),
    "verbatim": (0.90, 1.00),
}
_KIND_BY_TITLE = {
    "Similar (paraphrase)": "paraphrase",
    "More detailed (correct extra info)": "detailed",
    "Contradicts reference": "contradiction",
    "Less detailed (vague but not wrong)": "vague",
    "Cutoff / incomplete sentence": "cutoff",
    "Totally unrelated": "unrelated",
    "Hallucinated / fabricated details": "hallucinated",
    "Correct but different terminology": "terminology",
    "Mostly correct with one critical error": "critical_error",
    "Verbatim copy": "verbatim",
}
for _case in TEST_CASES:
    _case["kind"] = _KIND_BY_TITLE[_case["name"].split(". ", 1)[1]]
    _case["band"] = BANDS[_case["kind"]]
