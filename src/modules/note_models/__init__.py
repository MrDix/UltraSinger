"""The downloadable note model: SheetSage2 with its music encoder MERT-v2.

A third-party model that writes down the melody of a whole song. It is not a
part of UltraSinger: the user downloads it from its authors' pages after
agreeing to its licence (``entry``, ``store``). It then has two uses:

* a second opinion on the pitch of the notes that the user's own segmentation
  model makes (``second_pitch``), and
* the notes themselves, for users without a segmentation model (``choice``).

``melody`` gives the melody of a song; it runs the model in a process of its
own, the program ``sheetsage2``.

``entry``, ``store`` and ``choice`` need nothing but the standard library: the
GUI uses them without loading PyTorch.
"""
