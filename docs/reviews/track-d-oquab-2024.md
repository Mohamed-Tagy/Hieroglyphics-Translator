# Review: DINOv2: Learning Robust Visual Features without Supervision

- **Reviewer:** Mohamed Tagy, Track D
- **Paper:** M. Oquab, T. Darcet, T. Moutakanni and 23 others (Meta AI Research, Inria). Transactions on Machine Learning Research, 2024. arXiv:2304.07193, version 2. https://arxiv.org/abs/2304.07193
- **Date:** 21 December 2026

## 1. Summary

The paper asks whether an image model trained on images alone, with no labels and no captions, can give features that work for many tasks without any fine-tuning (Sec. 1). The authors answer with two contributions. The first is a dataset of 142 million images, LVD-142M, selected automatically from 1.2 billion web images by keeping the ones that look like images in existing curated datasets (Sec. 3). The second is a training recipe that combines two earlier self-supervised methods, DINO and iBOT, adds a regulariser and a short high-resolution phase, and is engineered to run about twice as fast with a third of the memory (Sec. 4, 5). With these they train a Vision Transformer with 1.1 billion weights (ViT-g/14) and distil it into three smaller networks (Sec. 5). The networks are then frozen and tested with very simple classifiers on more than thirty datasets (Table 18). On ImageNet-1k a linear layer on the frozen ViT-g reaches 86.5% top-1 on the validation set, 4.2 points above the best earlier self-supervised model and 0.3 above OpenCLIP, which was trained with text (Table 4). The paper concludes that self-supervised training alone can match text-guided training for frozen features (Sec. 10).

## 2. Problem and motivation

In language processing, one model trained on raw text is reused for many tasks. The authors want the same for images (Sec. 1). According to them, earlier work fell short in three ways:

- The strongest general image models (CLIP, OpenCLIP) learn from image and caption pairs. A caption describes only part of an image, so information at the level of pixels can be lost, and paired data is needed (Sec. 1).
- Self-supervised methods need no text, but almost all were developed on ImageNet-1k, a small dataset. When they were scaled to large uncurated web data, feature quality dropped (Sec. 1, 2).
- Masked auto-encoders give features that are good after fine-tuning but weak when frozen (Sec. 2).

The paper's position is that the methods were not the problem. What was missing was large data that is curated, and a recipe that stays stable for a large model.

## 3. Method

**Data (Sec. 3, Appendix A).** Near-copies in the web pool are removed with a copy-detection network. Images that are near-copies of any benchmark test or validation image are also removed. Every image gets a feature from a self-supervised ViT-H/16 pretrained on ImageNet-22k, and images are compared by cosine similarity. For large curated datasets, the nearest pool images of each curated image are kept (4 neighbours for ImageNet-22k, 32 for ImageNet-1k). For small ones, the pool is clustered into 100,000 groups with k-means and up to one million images are taken from the clusters that the curated images fall in (Appendix A.4, Table 15).

**Training (Sec. 4).** There are two copies of the network. The student is trained by gradient descent. The teacher is an exponential moving average of the student.

```mermaid
flowchart LR
  I["One image"] --> A["Crop A, some patches hidden"] --> S["Student"]
  I --> B["Crop B, nothing hidden"] --> T["Teacher: moving average of student"]
  S --> L1["Image loss: student CLS matches teacher CLS"]
  T --> L1
  S --> L2["Patch loss: student predicts the teacher output for hidden patches"]
  T --> L2
```

- **Image-level loss (DINO).** Student and teacher see different crops of one image. The class token of each goes through a small head and a softmax. The loss is the cross-entropy between the teacher's output and the student's.
- **Patch-level loss (iBOT).** Some input patches are hidden from the student. For each hidden patch the student must predict the teacher's output for that patch.
- **Separate heads** for the two losses, and **Sinkhorn-Knopp normalisation** of the teacher's output (3 iterations) in place of DINO's centring.
- **KoLeo regulariser.** It penalises a small distance between an image's feature and its nearest neighbour in the batch, so features spread out. Weight 0.1 (Appendix B.1).
- **High resolution** of 518 x 518 for the last 10,000 iterations only (Appendix B.2).

**Main settings (Table 16).** 625,000 iterations, AdamW, batch size 3,072 for ViT-g, teacher momentum from 0.994 to 1, stochastic depth 0.4.

**Smaller models (Sec. 5).** ViT-S, ViT-B and ViT-L are trained with the same losses, but the teacher is the finished, frozen ViT-g.

## 4. Experiments

**Datasets.** Pretraining uses LVD-142M only. Evaluation covers ImageNet-1k and its variants (ReaL, V2, A, R, C, Sketch), iNaturalist 2018 and 2021, Places205, 12 small classification sets, three video sets, four retrieval sets, three segmentation sets and three depth sets (Table 18). The backbone stays frozen during evaluation.

**Metrics.** Top-1 accuracy for classification, mAP for retrieval, mIoU for segmentation, RMSE for depth. Classification uses a linear layer or k-NN on frozen features.

**Baselines.** Public self-supervised models (MAE, DINO, SEERv2, MSN, EsViT, Mugs, iBOT) and text-guided models (CLIP, SWAG, OpenCLIP, EVA-CLIP). The authors run all of them with their own evaluation code (Sec. 7.1).

**Main results.**

| Benchmark (table) | OpenCLIP ViT-G/14 | iBOT ViT-L/16 | DINOv2 ViT-S/14 | DINOv2 ViT-g/14 |
|---|---:|---:|---:|---:|
| ImageNet-1k val, linear (Table 4) | 86.2 | 82.3 | 81.1 | 86.5 |
| ImageNet-1k val, k-NN (Table 4) | 83.2 | 72.9 | 79.0 | 83.5 |
| ImageNet-V2, linear (Table 4) | 77.2 | 72.4 | 70.9 | 78.4 |
| ImageNet-Sketch (Table 6) | 66.4 | 38.5 | 41.2 | 62.5 |
| iNaturalist 2021 (Table 7) | 76.0 | 74.6 | 74.2 | 85.7 |
| Oxford-Hard retrieval, mAP (Table 9) | 19.7 | 12.7 | 43.2 | 52.3 |
| ADE20k segmentation, linear, mIoU (Table 10) | 39.3 | 44.6 | 44.3 | 49.0 |
| NYUd depth, linear, RMSE, lower is better (Table 11) | 0.541 | 0.417 | 0.449 | 0.344 |

**Ablations.** Table 1 adds the recipe changes to iBOT one at a time (ViT-L on ImageNet-22k): k-NN accuracy rises from 72.9 to 82.0 and linear from 82.3 to 84.5. Table 2 compares data sources for ViT-g: uncurated data gives 83.3 on ImageNet-1k and 68.0 on iNaturalist 2018, LVD-142M gives 85.8 and 82.3. Table 3 shows that KoLeo raises Oxford-M retrieval from 55.6 to 63.9 and the patch loss raises ADE-20k from 44.2 to 47.1.

## 5. Strengths

- **The evaluation is broad and uses one protocol.** Frozen features and a linear layer are used for image-level and pixel-level tasks alike, and the baselines are re-run with the same code (Sec. 7.1). This makes the comparison between models fair.
- **Each part of the method is measured.** Tables 1 to 3 and Fig. 5 and 6 test the recipe, the data, the two extra loss terms, distillation and resolution separately. I can see which part helps which task: KoLeo helps retrieval, the patch loss helps segmentation (Table 3).
- **The patch-level results are the most convincing.** With only a linear layer, ViT-g is far ahead of OpenCLIP in segmentation and depth (Tables 10, 11). This supports the paper's argument that captions do not teach pixel-level detail.
- **Test images are protected.** Near-copies of benchmark test and validation images are removed from the pretraining pool (Sec. 3).
- **The authors report results against themselves.** They state that LayerScale and stochastic depth lower linear accuracy (Table 1), that the model is behind OpenCLIP on ImageNet-R and Sketch (Sec. 7.1), and that it is biased toward wealthy Western households (Sec. 8.1).
- **It is usable.** Code and four models are released under Apache 2.0 (Sec. 5). The smallest model reaches 81.1% linear on ImageNet-1k (Table 4), close to the 82.3% of the much larger iBOT ViT-L, and it runs on a laptop. Our project depends on this.

## 6. Weaknesses and open questions

- **"Without supervision" is narrower than the title suggests.** No label enters the loss. But the data is selected to resemble human-curated, labelled datasets (Table 15), ImageNet-22k is included whole, and the features used for selection come from a network pretrained on ImageNet-22k (Sec. 3). Section 2 nevertheless says that no pretrained encoder or supervision is used to filter images. Table 2 shows how much this selection matters: with uncurated data, iNaturalist 2018 falls from 82.3 to 68.0. The method needs curated datasets to exist first.
- **The pretraining data is built around the benchmarks.** For most evaluation datasets, the training split was used to pull similar images into LVD-142M (Tables 15, 18). Test copies are removed, so this is not leakage in the strict sense, but it makes "general-purpose" harder to judge. Only iNaturalist, Places205, the video sets and the ImageNet variants are fully outside. On those the picture is mixed: ahead of OpenCLIP on iNaturalist, behind on Places205 (67.5 against 69.8, Table 7).
- **Settings are chosen on the data that is reported.** The linear probe is selected by a grid search over learning rate, number of layers and pooling, and the best validation accuracy is reported (Appendix B.3). The ReaL and V2 columns in Table 4 reduce this concern for ImageNet but not for the other benchmarks.
- **No repeated runs.** I found no standard deviations or repeated runs. Several conclusions rest on small differences: Sinkhorn-Knopp changes neither number in Table 1, separate heads give +0.3 k-NN and -0.2 linear, and the lead over OpenCLIP and EVA-CLIP on ImageNet-1k is 0.3 and 0.1 points (Table 4).
- **Weakest where images are not photographs.** On ImageNet-R and Sketch the largest model is behind OpenCLIP (78.8 against 87.8, 62.5 against 66.4, Table 6), and the small ViT-S reaches only 41.2 on Sketch. No document, script or inscription data is tested. The claim of features that work "across image distributions" (abstract) is supported for photographs more than for drawings.
- **The training cannot be repeated by others.** I found no statement that LVD-142M is released, and it comes from a web crawl the authors collected. One training of ViT-g costs 22,016 GPU-hours (Table 14). So Tables 1 to 3 have to be taken on trust.
- **Small inconsistencies.** The raw pool is 1.2 billion images in Sec. 3 and 1.3 billion in Appendix A.3. Section 8.1 gives fairness gaps of 25.7% and 31.7%, but Table 12 shows 74.0 against 89.7 and 67.4 against 90.5. Table 17 lists 18 blocks for ViT-B/14.

## 7. How it relates to our project

**What we took.** The released ViT-S/14 model, frozen, and its class-token feature of 384 numbers, and the paper's two evaluation ideas: k-NN and a linear layer on frozen features. We added class prototypes for signs with very few examples. At the end of the project we also fine-tuned the same ViT-S/14 on our crops. The paper fine-tunes only as a check, for ViT-g on ImageNet-1k (Table 5).

**What we changed and why.** We classify cut-out hieroglyph signs, not photographs. Crops are padded to a square with their border colour and resized to 224 pixels, because signs are far from square. We use only the class token of the last layer and train the linear layer with AdamW without augmentation; the paper also tries four layers, pooled patch tokens and random crops (Appendix B.3). We kept ours simple so that every member can explain it.

**What we found.** On our standard test split (7,224 signs, 512 classes) the linear layer reaches top-1 0.743 and k-NN 0.632. HOG with an SVM, a classical method, reaches 0.747. When training and test signs come from different writing styles, the linear layer falls to 0.303. So for the smallest model and our kind of image, the features did not work "out of the box" better than a classical baseline. This agrees with the paper's own weaker numbers on Sketch and ImageNet-R. It is not a fair test of the paper's main claim, which is about ViT-g.

Fine-tuning changes the picture. With all weights of the same ViT-S/14 trained on our signs, top-1 rises to 0.863 on the standard split and to 0.588 on the unseen writing style (mean of three seeds), ahead of a fine-tuned ResNet-50 (0.815 and 0.368). In the paper, fine-tuning ViT-g adds 2.0 points on ImageNet-1k (86.5 to 88.5 at 224 pixels, Table 5), and the authors conclude that fine-tuning is optional. For the smallest model on our images it adds 12 points, so for us it was not optional. The released weights are a very good starting point for hieroglyphs, but they had to be adapted.

**What we could not reproduce.** Anything about pretraining: the data is not available to us and the compute is far beyond a laptop. The larger released models are not part of our results.

## 8. Verdict

I trust the main claim in this form: on photographs, frozen DINOv2 features from the large models match the best text-guided features for classification and are clearly better for pixel-level tasks. I trust it less in the general form of the title and abstract, because the data pipeline depends on curated, labelled datasets that overlap with the benchmarks, the margins on ImageNet are small and reported without repeated runs, and the results are weaker on drawings. For a domain like ours, the paper is a strong starting point, not a finished answer.

## References

- M. Caron et al. Emerging Properties in Self-Supervised Vision Transformers (DINO). ICCV 2021. Cited by the paper as the source of the image-level loss.
- J. Zhou et al. iBOT: Image BERT Pre-Training with Online Tokenizer. ICLR 2022. Cited by the paper as the source of the patch-level loss.
- Our own results: `results/metrics/classification_summary.csv` in the project repository.
