# DSRL and checkpoint selection on Walker2d

**Contributor** H

We kept the pretrained diffusion network frozen and learned to choose input noise. We evaluated training runs separately and checked early termination rates and returns in the lowest-scoring 20% of episodes before selecting a checkpoint.

This experiment used its own candidate policies. The [DPPO experiment](../dp-dppo/walker2d/) fine-tuned a separate policy.
