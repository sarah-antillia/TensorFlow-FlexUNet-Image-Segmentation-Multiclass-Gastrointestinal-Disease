<h2>TensorFlow-FlexUNet-Image-Segmentation-Multiclass-Gastrointestinal-Disease (2026/05/10)</h2>
Toshiyuki Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Multiclass-Gastrointestinal Disease 
(Kvasir-SEG and  Kvasir-Sessile) </b> based on 
our <a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>), and a 512x512 pixels PNG
 <a href="https://drive.google.com/file/d/1-KnnBWuZkCGUZq1eegG2KrXycvJFsIPf/view?usp=sharing">
Gastrointestinal-Disease-Regenerated-ImageMask-Dataset.zip</a> with colorized masks (<a href="https://www.mit.edu/~amini/LICENSE.md">
MIT</a>), which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/ujjwalsinha01/gastrointestinal-disease-detection">
<b>Gastrointestinal-Disease-Detection</b>
</a> by Ujjwal Sinha and Dr. Kaliprasanna.
<br><br>
<hr>
<b>Actual Image Segmentation for Gastrointestinal-Disease-Regenerated Images of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks,
 but they lack precision in certain areas.
<br><br>
<b>class color map = {Polyp: yellow, Sessile-polyp:mazenta}</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/1738.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/1738.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/1738.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/1791.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/1791.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/1791.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/5160.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/5160.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/5160.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was taken from <br><br>
<a href="https://www.kaggle.com/datasets/ujjwalsinha01/gastrointestinal-disease-detection">b
<b>Gastrointestinal-Disease-Detection</b>
</a><b>Endoscopic Gastrointestinal Polyp Image Dataset Catalog </b>by Ujjwal Sinha and Dr. Kaliprasanna.
<br><br>
For more information, please refer to <a href="https://datasets.simula.no/kvasir-seg/">Kvasir SEG</a>
 and <a href="https://www.kaggle.com/datasets/debeshjha1/kvasirsessile">Kvasir-Sessile dataset</a>. 
<br><br>
The following explanation, slightly modified by us, was taken from the above kaggle web site
<a href="https://www.kaggle.com/datasets/ujjwalsinha01/gastrointestinal-disease-detection">
<b>Gastrointestinal-Disease-Detection</b></a>
<br><br>
<b>About Dataset</b><br>
<b>Total Images:</b> 1,196 endoscopic images<br>
Datasets: 2 combined sources<br>
Format: JPEG images with corresponding segmentation masks<br>
<br>
<b>1. Kvasir-SEG Dataset</b>
Images: 1,000 endoscopic images<br>
<b>Structure:</b><br>
images/ - Original endoscopic images<br>
masks/ - Pixel-level segmentation masks (1,000 masks)<br>
kavsir_bboxes.json - Bounding box annotations in JSON format<br>
<b>Features:</b><br>
Variable resolutions (typically 500-1400px width, 400-1100px height)<br>
Multiple polyps per image possible<br>
Bounding box coordinates: [xmin, ymin, xmax, ymax] <br>
Labels: "polyp" annotations <br>
<br>
<b>2. Kvasir-Sessile Dataset</b><br>
Images: 196 endoscopic images<br>
<b>Structure:</b><br>
images/ - Original endoscopic images<br>
masks/ - Segmentation masks (196 masks)<br>
Focus: Sessile (flat) polyp detection<br>
Purpose: Complementary training data for enhanced polyp detection
Dataset Details CSV File
The dataset_details.csv contains metadata for all 1,196 images:
<b>Columns:</b><br>
dataset - Source dataset (kvasir-seg or kvasir-sessile)<br>
image_filename - Image file name<br>
image_path - Full path to image<br>
mask_path - Full path to corresponding mask<br>
image_width - Image width in pixels<br>
image_height - Image height in pixels<br>
image_size_bytes - Image file size<br>
mask_size_bytes - Mask file size<br>
has_mask - Whether mask exists (Yes/No)<br>
num_bounding_boxes - Number of bounding boxes per image<br>
bounding_boxes - Bounding box coordinates (for kvasir-seg)<br>
label - Polyp label<br>
bbox_width / bbox_height - Bounding box dimensions<br>
<b>Dataset Characteristics</b><br>
Image Resolutions:<br>
Common sizes: 528×622, 530×622, 546×626, 531×570 pixels<br>
High-resolution examples: 1070×1348, 1011×1220 pixels<br>
Standardized to 512×512 for training (as per project documentation)<br>
<b>Polyp Distribution:</b><br>
Most images contain 1 polyp<br>
Some images contain multiple polyps (2-11 bounding boxes)<br>
All images are labeled as "polyp" (positive cases)<br>
<b>Annotation Types:</b>
Segmentation Masks - Pixel-level polyp regions (binary masks)<br>
Bounding Boxes - Rectangular coordinates (kvasir-seg only)<br>
Labels - Polyp classification<br>
<br>
<b>
Dataset Purpose Designed for automated gastrointestinal polyp detection in endoscopic images, supporting: 
Computer vision research Medical AI development Clinical decision support systems Polyp 
detection and segmentation model training The dataset provides both pixel-level segmentation 
masks and bounding box annotations, suitable for both segmentation and detection tasks
</b>
<br><br>
<b>License</b><br>
<a href="https://www.mit.edu/~amini/LICENSE.md">
MIT
</a>
<br>
<br>
<h3>
2 Gastrointestinal-Disease-Regenerated ImageMask Dataset
</h3>
<h3>2.1 Download ImageMask Dataset</h3>
 If you would like to train this Gastrointestinal-Disease-Regenerated Segmentation model by yourself,
 please download the dataset from the google drive  
 <a href="https://drive.google.com/file/d/1-KnnBWuZkCGUZq1eegG2KrXycvJFsIPf/view?usp=sharing">
Gastrointestinal-Disease-Regenerated-ImageMask-Dataset.zip</a> (<a href="https://www.mit.edu/~amini/LICENSE.md">
MIT
</a>)
, expand the downloaded ImageMaskDataset and put it under <b>./dataset</b> folder to be
<br>
<pre>
./dataset
└─Gastrointestinal-Disease-Regenerated
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Gastrointestinal-Disease-Regenerated Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/Gastrointestinal-Disease-Regenerated_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is not so large to use for the
 training set of our segmentation model.
<br>
<br>
<h3>2.2 Derivation of Gastrointestinal-Disease-Regenerated with colorized masks</h3>
<b>Step 1</b><br>

The original dataset consists of 1,000 polyp images and 196 sessile polyp images, along with their corresponding binary (black-and-white) masks. To address this class imbalance, we applied <a href="https://github.com/sarah-antillia/Image-Deformation-Tool">Image-Deformation-Tool</a> 
and <a href="https://github.com/sarah-antillia/Image-Distortion-Tool">Image-Distortion-Tool</a> 
to augment the sessile polyp data.
<br>
The number of pairs of images and masks of our augmented dataset is the following:
<pre>
Polyp:        1,000
Sessile Polyp:  960 
</pre>
<b>Step 2</b><br>
We converted the original binay mask colors 
to two colorized masks (<b>Polyp:yellow, Sessile Polyp: mazenta</b>) 
to generate a mixed two classes segmentation dataset, 
<br><br>
<b>Step 3</b><br>
We resized all images and masks to be 512x512 pixels from the original various sizes,
and converted them PNG format. 
<br><br>
<b>Step 4</b><br>
We regenerated a multiclass annotation (mask) files by applying a segmentation (inference) method of
 a TensorFlow-FlexUNet-Image-Segmentaion-Model trained by the 
augmented PNG Gastrointestinal-Disease dataset with colorized masks, without human annotation experts.
<br><br>
<h3>
2.3 Train sample images and masks
</h3>
<b>Train sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/train_masks_sample.png" width="1024" height="auto">
<br>

<h3>
3 Train TensorFlowFlexUNet Model
</h3>
 We trained Gastrointestinal-Disease-Regenerated TensorFlowFlexUNet Model by using the 
<a href="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters = 16 </b> and large <b>base_kernels = (11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
;You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 4
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.04
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specifed rgb color map dict for Gastrointestinal-Disease-Regenerated 1+3 classes.<br>
<pre>
[mask]
mask_datatyoe    = "categorized"
mask_file_format = ".png"
;Gastrointestinal-Disease-Regeneratedrgb color map dict for 1+2 classes.
                      polyp: yellow,    sessile-polyp:mazenta
rgb_map = {(0,0,0):0, (255, 255, 0):1, (255,0,255):2,  }
</pre>
<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>
By using this callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
As shown below, early in the model training, the predicted masks from our UNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
<b>Epoch_change_inference output at starting (epoch 1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 21,22,23)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (epoch 43,44,45)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>
In this experiment, the training process was stopped at epoch 45 by EarlyStopping callback.<br><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/train_console_output_at_epoch45.png" width="1024" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/eval/train_metrics.png" width="520" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated</b> folder,<br>
and run the following bat file to evaluate TensorFlowUNet model for Gastrointestinal-Disease-Regenerated.<br>
<pre>
./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer_aug.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/evaluate_console_output_at_epoch45.png" width="1024" height="auto">
<br><br>Image-Segmentation-Gastrointestinal-Disease-Regenerated
<a href="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this <b>Gastrointestinal-Disease-Regenerated/test</b> was not low and dice_coef_multiclass not high as shown below.
<br>
<pre>
categorical_crossentropy,0.0607
dice_coef_multiclass,0.9789
</pre>
<br>
<h3>
5 Inference
</h3>
Please move to a <b>./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorFlowUNet model for Gastrointestinal-Disease-Regenerated.<br>
<pre>
./3.infer.bat
</pre>
This simply runs the following command.
<pre>
python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer_aug.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks of Gastrointestinal-Disease-Regenerated Images</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks,
 but they lack precision in certain areas.
<br><br>
<b>class color map = {Polyp: yellow, Sessile-polyp:mazenta}</b>
<br><br>
<table>
<tr>
<th>Image</th>
<th>Mask (ground_truth)</th>
<th>Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/1791.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/1791.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/1791.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/1875.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/1875.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/1875.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/1990.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/1990.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/1990.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/5001.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/5001.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/5001.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/5156.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/5156.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/5156.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/images/deformed_alpha_1300_sigmoid_7_5177.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test/masks/deformed_alpha_1300_sigmoid_7_5177.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Gastrointestinal-Disease-Regenerated/mini_test_output/deformed_alpha_1300_sigmoid_7_5177.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. TensorFlow-FlexUNet-Image-Segmentation-Gastrointestinal-Polyp </b><br>
Toshiyuki Arai antillia.com<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Gastrointestinal-Polyp">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Gastrointestinal-Polyp</a>
<br><br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-Merged-Polyp</b><br>
Toshiyuki Arai antillia.com<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Merged-Polyp">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Merged-Polyp</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Sessile-Polyp </b><br>
Toshiyuki Arai antillia.com<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Sessile-Polyp">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Sessile-Polyp</a>
<br><br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai antillia.com<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model</a>
<br><br>

