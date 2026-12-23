# Early fall warnings

**Contributor** D

We trained separate warning models using 200 [Humanoid recordings](../ddpg/) and 200 additional pairs of [Walker2d recordings](../dp-dppo/walker2d/). We evaluated detection, warning time and false alarms.

We counted an alert as timely if it came 100–500 milliseconds before a recorded fall. We evaluated alerts offline. They did not trigger recovery actions.
