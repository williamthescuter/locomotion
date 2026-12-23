# Learning to walk on Humanoid-v5

**Contributor** K

We trained a DDPG controller from scratch and tracked when each foot took over the robot's weight. We compared uniform experience replay with two sampling strategies that gave more weight to later stages of walking.

The [fall prediction study](../fall-prediction/) used 200 recordings from the residual controller at checkpoint E. The replay comparison used a separate evaluation set.
