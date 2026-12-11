Intro text before any heading that describes the scope of this short note in a couple of sentences.

# Optimisation

## Gradient descent

Gradient descent minimises a loss function by repeatedly stepping against its gradient, scaled by a learning rate.

$$
w_{t+1} = w_t - \eta \nabla L(w_t)
$$

### Learning rate

A rate that is too large makes the loss diverge, while one that is too small makes training needlessly slow.
