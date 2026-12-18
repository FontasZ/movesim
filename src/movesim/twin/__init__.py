"""A personal movement twin: the movesim body fitted to one person from video.

The steps, each in its own module:

    landmarks    the points a camera can see, and where they sit on the model
    multiview    cameras, triangulation and smoothing of 2D detections into 3D points
    personalize  scale the reference body to the person's segment lengths, height and weight
    track        follow the 3D points with the twin (passive tissue decides the rest)
    dynamics     joint moments and mechanical work the movement asks for (an estimate)
    metrics      joint angles, ranges of motion, and the before/after comparison
    report       a plain-language before/after report

See docs/twin-protocol.md for the recording protocol and docs/twin-evaluation.md for how well
each step works on data with a known answer.
"""
