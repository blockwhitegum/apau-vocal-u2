# License and credits

The 23 audio excerpts are adapted from **VocalSet 1.1 (`VocalSet11`)** by Julia Wilkins,
Prem Seetharaman, Alison Wahl, and Bryan Pardo, published with *VocalSet: A Singing
Voice Dataset*, ISMIR 2018. The dataset is licensed under the Creative Commons
Attribution 4.0 International license (CC BY 4.0). [VocalSet 1.1 archive](https://doi.org/10.5281/zenodo.1442513) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

Each published audition uses the following four processing steps.

1. Lossless sample-index trim of one continuous three-second passage from its source recording.
2. One 44.1 kHz to 48 kHz polyphase resample at the original playback speed. This conversion adds no native resolution.
3. A 25 ms cosine fade at each edge.
4. One constant scalar gain to −30.0 dBFS active RMS, followed by encoding in a mono 24-bit PCM WAV container.
