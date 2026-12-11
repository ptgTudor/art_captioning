# Conclusions

This project successfully implemented and analyzed a multitask vision–language learning framework for artwork understanding, combining image-conditioned text generation with auxiliary classification tasks for
genre, style, and artist. The resulting system demonstrates strong genre performance, reasonable and interpretable style understanding, and a transparent treatment of artist prediction, which remains challenging
due to severe class imbalance and inherent visual ambiguity.

A central contribution of this work lies not only in the model architecture, but in the evaluation philosophy adopted. Rather than optimizing for a single favorable metric, the evaluation deliberately contrasts accuracy
with macro and weighted F1 scores, revealing the effects of long-tailed label distributions and avoiding misleading conclusions. This choice provides a more faithful picture of the model’s capabilities and limitations,
particularly for artist classification, where performance on frequent classes masks significant degradation on the tail. 

The multitask setup proved effective in learning shared visual representations that support both classification and generation. However, detailed error analysis showed that task interference can occur when noisy or
data-scarce objectives, such as artist prediction, are over-emphasized. Down-weighting the artist loss improved genre, style, and generation quality, highlighting a key trade-off in multitask learning: not all tasks
should contribute equally to a shared representation. Importantly, diagnostic analyses such as top confusions, best-versus-worst examples, and head-versus-generation agreement demonstrated that many
generation errors arise not from a lack of visual understanding, but from the difficulty of expressing fine-grained stylistic distinctions in exact canonical label form.

Future work could explore softer evaluation schemes that account for stylistic proximity, class-balanced strategies, and artist-specific fine-tuning stages that do not interfere with shared semantic learning.
More broadly, this project illustrates that meaningful progress in multimodal learning requires not only architectural sophistication, but also careful experimental design, honest reporting,
and interpretability-driven analysis.
