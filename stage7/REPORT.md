# Do four steps need a new model?

**Use the original model for four steps.** On this task that took about a tenth of the time of the 50-step sampler. Teaching a second model to take longer steps bought little extra speed. The key comparison was easy to miss. What if we just gave the original model four steps too?

## What counts as correct?

Ask for two coloured shapes in a specified order. A template reader must recover both colours and shapes on the correct sides. We kept all wordings of an object pair together. Of 78 pairs, 57 supplied 2,472 training scenes, 10 were for development and 11 were for testing. The reader recovered all 264 real test scenes.

[First eight test requests and their outputs](08_text_to_image.ipynb) · Each column shares starting noise across samplers. The first four requests pair a yellow triangle with a green circle. The next four pair a blue circle with a green square. The captions leave height and size open.

## The comparison

The teacher uses joint attention and adaptive normalisation. Starting from that checkpoint, a student trained for 1,200 updates to follow straighter paths to the teacher's 50-step endpoints. We fixed guidance at 1 and used the same six starts per caption for 44 held-out captions.

| Model | Steps | Seconds | Exact matches | FID ↓ | Cosine ↑ |
|---|---:|---:|---:|---:|---:|
| Teacher | 50 | 4.704 | 255 / 264 | 12.71 | 0.313 |
| Teacher | 4 | 0.420 | 262 / 264 | 10.35 | 0.318 |
| Student | 4 | 0.390 | 258 / 264 | 13.97 | 0.309 |

Seconds cover sampling the full batch on CPU, median of three timed trials. FID compares Inception features with decoded reference images. Cosine measures image–caption similarity with OpenCLIP.

## How much should we trust the ranking?

**Only eleven pairs.** Resampling whole pairs, the student's exact-match gain over 50 steps was 1.1 percentage points (95% bootstrap interval −0.4 to 3.0). Against four teacher steps it was −1.5 points (−3.4 to 0.0). We collected no human ratings.

**The metric matters.** Replacing Inception with pooled colours reversed the four-step ranking. On real development pictures, OpenCLIP preferred the correct direction over its opposite only 72 times in 144 trials.

**Next experiment.** In development the adaptive clock's lead over a rotary clock shrank from 14 to 2.6 points with longer training. The two rotary seeds differed by 6.6 points. Match parameter counts and repeat with more seeds before attributing the gap to the clock.

[Training runs](../labs/results/captions.csv) · [Sampling](../labs/results/picture.csv) · [Image metrics](../labs/results/vision.csv) · [Pair scores](../labs/results/scene_groups.csv) · [Protocol and reproduction](../labs/results/README.md#captions)
