"""Chart confidence: how close a finished chart is expected to be to a hand-made one.

Without any reference chart, a small learned estimator rates the chart the
conversion just wrote: the song as a whole (the agreement with a hand-made
chart it expects) and each chart line (how likely the line is a bad one).
It looks at the notes, at the pitch track of the vocal, at what the
segmentation model saw (its class and onset probabilities) and at numbers
the conversion knows about its own work. The estimator is trained with
``tools/train_chart_confidence.py``; no model is shipped with UltraSinger.
"""
