# Experiment Overview

Both experiments score the same 512 held-out two-frame scenes. The scenes contain layered moving objects with occlusions, motion boundaries, textureless regions and motion up to about 17 px.

## clean_pass

Tests dense correspondence when appearance is preserved between the frames. It establishes how precisely a method recovers motion at boundaries, under occlusion and for large displacements when photometric matching is reliable.

## final_pass

The same scenes, but each frame gets independent photometric changes: gain, gamma, uneven illumination, blur, fog and noise. This tests whether a method's correspondence survives when brightness constancy fails, which is the realistic case. Simple appearance matching degrades sharply here.

In both experiments the comparison rows are:
- a zero-motion predictor;
- a same-budget controlled variant of the reference system;
- an exhaustive matching search without learning.

Methods must stay within the fixed training-pair and parameter budget; a run over budget counts as failed.
