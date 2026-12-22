# Track D model for the demo: fine-tuned DINOv2

Track D trained all four kinds of model on the list (prototypes, k-NN, linear layer, fine-tuned DINOv2). The one to use in the demo is the **fine-tuned DINOv2**: it is the best classifier of the project (test top-1 0.863 on the standard split, three seeds).

| File | What it is |
|---|---|
| `d_dinov2-small-ft_p1_seed0.pt` | The final fine-tuned checkpoint (89 MB): all weights of the network and of the linear layer, the class names and the settings. Protocol P1, seed 0, epoch 15 of 16 (the epoch with the best validation macro-F1). |
| `class_mapping.json` | Output number of the model to Gardiner code, 751 classes. **Use this one for the model's outputs.** The same list is stored inside the checkpoint. |
| `labels.json` | The project's label list of 817 codes (`data/splits/labels.json`). It is not the order of the model's outputs: the model only has the 751 codes that occur in the training split. |
| `preprocessing.json` | How an image is prepared before it goes into the network. |
| `check.json` | Size and SHA-256 of the checkpoint, and the result of the test below. |

## How to use it

Put the `.pt` file in `models/transformer/` of the repository (that folder is not in Git), then:

```python
from PIL import Image
from hieroglyph.classification.transformer.finetune import FineTunedDinoClassifier

classifier = FineTunedDinoClassifier().load("models/transformer/d_dinov2-small-ft_p1_seed0.pt")
pairs = classifier.predict([Image.open("one_sign_crop.png")])   # [(Gardiner code, probability), ...]
```

`load` reads the class names and the preprocessing settings from the checkpoint, so the two JSON files are for reading, not for loading. The first `load` downloads the DINOv2 network definition and starting weights from Hugging Face (`facebook/dinov2-small`, about 88 MB); the saved weights then replace them. It runs on a GPU if there is one, else on a CPU.

The input is one cut-out sign per image, not a whole page. A sign finder has to cut the page into crops first.

## Preprocessing, in words

1. Convert to RGB.
2. Pad the crop to a square. The added area gets the median colour of the outermost ring of pixels of the crop.
3. Resize to 224 x 224 with bicubic resampling.
4. Divide by 255, subtract the mean (0.485, 0.456, 0.406) and divide by the standard deviation (0.229, 0.224, 0.225) per colour channel.
5. The network's summary token is scaled to length 1 and goes through one linear layer; a softmax gives one probability per class.

## Checked

The packaged file was loaded with the class above and run on 200 test crops drawn at random: it gives the label of the committed prediction file `results/predictions/d_dinov2-small-ft_p1_seed0.csv` on 199 of them. The one difference is a near-tie between two classes.

## Limits

- It answers with one of its 751 codes for anything, also for a crop that is not a sign. Use the probability as a threshold.
- On a writing style that is not in its training data it is much weaker. As an indication: the same model trained on drawn signs only names 0.588 of carved-stone test signs, against 0.863 on the standard split.
- A class with a single training example is almost never recognised.
