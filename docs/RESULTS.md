# Results and limits

This page lists what we have measured on our own generated clips and what we have not yet confirmed. We keep our characters private, so the numbers come without pictures. Treat them as a reference. Camera solutions, accepted views and GPU training vary from run to run.

## The most complete build

It used the eleven core clips, a neutral guide mesh from earlier work and 21 additional clips.

| | |
| --- | ---: |
| Views of the resting head | 361 |
| Performance frames | 1,152 |
| Views of held poses | 266 |
| Extra views used for training | 815 |
| Extra views reserved for checking, never used in training | 277 |
| Splats in the live head | 728,366 |

[A guided run, measured](FULL_HEAD.md#a-guided-run-measured) describes the inputs and how the stages were run.

**Blinks stay in the lids.** After the optional motion and material passes, we replayed all 2,592 full-head frames at their original scale. With a fixed camera, the hairline moved less than 0.01 pixel during a blink. A deliberate brow lift moved the same area by 2.09 pixels, which shows that the check can see real motion.

**Added controls leave the rest alone.** A separate 12-second clip calibrated brow lift, frown, lid opening, cheek motion and expression creases. In 2,760 test frames that did not use the new controls, the pictures matched the earlier ones byte for byte. [How to record and fit that clip](FULL_HEAD.md#measure-brow-lid-and-cheek-motion).

## Eleven clips alone

Earlier builds used only the eleven clips, with different footage. One reached 730,719 splats before its final stages. Another recovered 361 neutral views, 1,152 performance frames and 239 held views and finished with 769,456 splats and live controls. We have not yet rebuilt the newest footage from its eleven core clips alone, so the results above do not tell you how much the guide and extra clips contributed.

## Repeatability

Following the walkthrough in a fresh setup gave decoded training, neutral and held images identical to an earlier run. The gsplat extension built with the [Windows guide](WINDOWS_GSPLAT.md) opened an existing head, passed the blink check and replayed all 1,752 registered views.

We have not yet run all stages in one uninterrupted build from a clean install. Our builds ran in stages and sometimes reused verified files from earlier ones.

## Known weaknesses

- Eyelids are softer than in the photographs.
- Reflections in the eyes grow too large at high gaze.
- Tooth edges can look uneven.
- Some matched views show a strip below the neck.
- Crease brightness, extreme gaze and side views need a look by eye every time.

A passed blink check or a low average image error does not prove that a head looks right. Compare it with the footage, whole and in motion.
