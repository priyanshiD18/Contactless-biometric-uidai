import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from segment_anything import sam_model_registry, SamPredictor
import os
import tensorflow as tf
import keras
from keras import layers
from PIL import Image, ImageOps
import urllib.request

def build_dce_net():
    """Build the DCE-Net architecture as per original training code."""
    input_img = keras.Input(shape=[None, None, 3])
    conv1 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(input_img)
    conv2 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(conv1)
    conv3 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(conv2)
    conv4 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(conv3)
    int_con1 = layers.Concatenate(axis=-1)([conv4, conv3])
    conv5 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(int_con1)
    int_con2 = layers.Concatenate(axis=-1)([conv5, conv2])
    conv6 = layers.Conv2D(
        32, (3, 3), strides=(1, 1), activation="relu", padding="same"
    )(int_con2)
    int_con3 = layers.Concatenate(axis=-1)([conv6, conv1])
    x_r = layers.Conv2D(24, (3, 3), strides=(1, 1), activation="tanh", padding="same")(
        int_con3
    )
    return keras.Model(inputs=input_img, outputs=x_r)

# Define custom Zero-DCE model class
class ZeroDCE(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dce_model = build_dce_net()

    def get_enhanced_image(self, data, output):
        r1 = output[:, :, :, :3]
        r2 = output[:, :, :, 3:6]
        r3 = output[:, :, :, 6:9]
        r4 = output[:, :, :, 9:12]
        r5 = output[:, :, :, 12:15]
        r6 = output[:, :, :, 15:18]
        r7 = output[:, :, :, 18:21]
        r8 = output[:, :, :, 21:24]
        x = data + r1 * (tf.square(data) - data)
        x = x + r2 * (tf.square(x) - x)
        x = x + r3 * (tf.square(x) - x)
        enhanced_image = x + r4 * (tf.square(x) - x)
        x = enhanced_image + r5 * (tf.square(enhanced_image) - enhanced_image)
        x = x + r6 * (tf.square(x) - x)
        x = x + r7 * (tf.square(x) - x)
        enhanced_image = x + r8 * (tf.square(x) - x)
        return enhanced_image

    def call(self, data):
        dce_net_output = self.dce_model(data)
        return self.get_enhanced_image(data, dce_net_output)

    def save_weights(self, filepath, overwrite=True, save_format=None, options=None):
        """While saving the weights, we simply save the weights of the DCE-Net"""
        self.dce_model.save_weights(
            filepath,
            overwrite=overwrite,
            save_format=save_format,
            options=options,
        )

    def load_weights(self, filepath, by_name=False, skip_mismatch=False, options=None):
        """While loading the weights, we simply load the weights of the DCE-Net"""
        self.dce_model.load_weights(
            filepath=filepath,
            by_name=by_name,
            skip_mismatch=skip_mismatch,
            options=options,
        )

def setup_sam(sam_checkpoint):
    """Setup SAM model for segmentation."""
    try:
        sam = sam_model_registry["vit_h"](checkpoint=sam_checkpoint)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam.to(device)
        predictor = SamPredictor(sam)
        return predictor
    except Exception as e:
        print(f"Warning: Could not load SAM model: {e}")
        return None

def return_masked_image(image, predictor):
    """
    Function to perform SAM-based fingerprint image background removal.
    :param image: RGB image numpy array of shape (H,W,3)
    :param predictor: SAM predictor object
    """
    if predictor is None:
        # Return original image if SAM not available
        mask = np.ones(image.shape[:2], dtype=np.uint8)
        return mask, image
    
    dim1, dim2 = image.shape[:2]
    
    # Set image for SAM
    predictor.set_image(image)
    
    # Fingerprint is always centered in cropped image, use center point
    center_point = np.array([[dim2//2, dim1//2]])
    input_label = np.array([1])  # 1 for foreground (fingerprint)
    
    # Get segmentation mask with single mask output 
    masks, scores, logits = predictor.predict(
        point_coords=center_point,
        point_labels=input_label,
        multimask_output=False  
    )
    
    mask = masks[0].astype(np.uint8)
    
    # Ensure mask has correct shape for multiplication
    mask_3d = mask[:, :, np.newaxis]
    
    # Apply mask to create masked image
    masked_image = np.multiply(image, mask_3d).astype(np.uint8)
    
    # Return mask and masked image 
    return mask, masked_image

def get_blur_map(image_file, predictor, win_size=15, sv_num=5, use_sam=True, subtract_mean=True):
    """
    Enhanced blur detection function following academic standard (red=blur, blue=focus).
    """
    # 1) Read image
    img_color = cv2.imread(image_file, cv2.IMREAD_COLOR)
    if img_color is None:
        raise FileNotFoundError(f"Could not load image '{image_file}'")
    
    img_rgb = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)
    
    # 2) Apply SAM segmentation if enabled
    mask = None
    if use_sam and predictor is not None:
        mask, masked_img = return_masked_image(img_rgb, predictor)
        img_gray = cv2.cvtColor(masked_img, cv2.COLOR_RGB2GRAY)
    else:
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # 3) SVD-based focus analysis
    H, W = img_gray.shape
    
    # Build mirrored version
    pad = win_size
    new_H = H + 2 * pad
    new_W = W + 2 * pad
    new_img = np.zeros((new_H, new_W), dtype=np.uint8)
    
    # Copy the interior
    new_img[pad:pad+H, pad:pad+W] = img_gray
    
    # Mirror borders
    new_img[0:pad, pad:pad+W] = img_gray[pad:0:-1, :]
    new_img[pad+H:new_H, pad:pad+W] = img_gray[H-1:H-pad-1:-1, :]
    new_img[:, 0:pad] = new_img[:, pad*2:pad:-1]
    new_img[:, pad+W:new_W] = new_img[:, W+pad-1:W-1:-1]
    
    # Allocate focus quality map (high values = good focus)
    focus_map = np.zeros((H, W), dtype=np.float32)
    min_sv = 1.0
    max_sv = 0.0
    
    # Slide over each pixel
    for i in range(H):
        for j in range(W):
            # Extract patch
            patch = new_img[i:i + 2*pad, j:j + 2*pad].astype(np.float32)
            
            # Zero-center the patch for better SVD analysis
            if subtract_mean:
                patch = patch - patch.mean()
            
            try:
                U, s, VT = np.linalg.svd(patch, full_matrices=False)
            except np.linalg.LinAlgError:
                s = np.zeros(min(patch.shape), dtype=np.float32)
            
            # Sum top-sv_num singular values
            top_sv_sum = np.sum(s[:sv_num])
            total_sv_sum = np.sum(s)
            
            if total_sv_sum == 0:
                beta1 = 0.0
            else:
                beta1 = top_sv_sum / total_sv_sum
            
            focus_map[i, j] = beta1
            
            if beta1 < min_sv:
                min_sv = beta1
            if beta1 > max_sv:
                max_sv = beta1
    
    # Apply mask if using SAM
    if mask is not None:
        focus_map = focus_map * mask
        # Recalculate min/max only for masked region
        masked_values = focus_map[mask > 0]
        if len(masked_values) > 0:
            min_sv = masked_values.min()
            max_sv = masked_values.max()
    
    # Normalize to [0,1]
    if max_sv > min_sv:
        focus_map = (focus_map - min_sv) / (max_sv - min_sv)
    else:
        focus_map[:] = 0.0
    
    # Convert to academic standard visualization (red=blur, blue=focus)
    blur_map = 1.0 - focus_map  # Invert so high values = blur
    return blur_map, mask

def create_foreground_only_image(image, mask):
    """
    Create an image with only the foreground (fingerprint) visible on white background.
    This prepares the image for Zero-DCE enhancement.
    """
    # Create white background
    white_bg_image = np.ones_like(image) * 255
    
    # Copy foreground pixels
    mask_3d = mask[:, :, np.newaxis]
    foreground_only = np.where(mask_3d, image, white_bg_image)
    
    return foreground_only.astype(np.uint8)

def zero_dce_enhancement(foreground_image, zero_dce_model):
    """
    Function to apply Zero-DCE enhancement to foreground-only image.
    :param foreground_image: RGB image with white background, fingerprint on foreground
    :param zero_dce_model: Trained Zero-DCE model
    """
    # Convert numpy array to proper format for the model
    if foreground_image.dtype != np.float32:
        image = foreground_image.astype("float32") / 255.0
    else:
        image = foreground_image
    
    # Add batch dimension
    image = np.expand_dims(image, axis=0)
    
    # Apply Zero-DCE enhancement
    enhanced_image = zero_dce_model(image)
    
    # Convert back to uint8 and remove batch dimension
    enhanced_image = tf.cast((enhanced_image[0, :, :, :] * 255), dtype=tf.uint8)
    enhanced_image = enhanced_image.numpy()
    
    return enhanced_image

def apply_adaptive_mean_thresholding(image, method="GAUSSIAN", block_size=7, subtraction_const=20):
    """
    Function to apply adaptive mean thresholding to extract fingerprint edges.
    """
    if len(image.shape) == 3:
        image_gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        image_gray = image.astype(np.uint8)
        
    if method == "GAUSSIAN":
        thresholded_image = cv2.adaptiveThreshold(image_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                  cv2.THRESH_BINARY, block_size, subtraction_const)
    elif method == "MEAN":
        thresholded_image = cv2.adaptiveThreshold(image_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                  cv2.THRESH_BINARY, block_size, subtraction_const)
    else: 
        print("Wrong method name used!")
        return None

    return thresholded_image

# def plot_results(images, titles, figure_size=(12, 12)):
#     """Helper function to plot results."""
#     fig = plt.figure(figsize=figure_size)
#     for i in range(len(images)):
#         fig.add_subplot(1, len(images), i + 1).set_title(titles[i])
#         if len(images[i].shape) == 3:
#             _ = plt.imshow(images[i])
#         else:
#             _ = plt.imshow(images[i], cmap='gray')
#         plt.axis("off")
#     plt.show()

def calculate_luminescence(image):
    """
    Calculate the average luminescence (brightness) of an image.
    :param image: RGB image as a numpy array
    :return: Luminescence value
    """
    # Convert to grayscale
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Calculate luminescence as the mean pixel value
    luminescence = gray_image.mean()
    return luminescence

def adaptive_hist_equalize(masked_image):
    """
    Apply Adaptive Histogram Equalization (AHE) to the image.
    """
    hist, bins = np.histogram(masked_image.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_normalized = cdf * hist.max() / cdf.max()
    cdf_m = np.ma.masked_equal(cdf, 0)
    cdf_m = (cdf_m - cdf_m.min()) * 255 / (cdf_m.max() - cdf_m.min())
    cdf = np.ma.filled(cdf_m, 0).astype('uint8')
    img2 = cdf[masked_image]
    return img2

def process_fingerprint_pipeline_with_luminescence(image_path, sam_checkpoint, zero_dce_model_path, luminescence_threshold=100, blur_threshold=0.3):
    """
    Complete fingerprint processing pipeline with luminescence-based decision for enhancement.
    """
    

    predictor = setup_sam(sam_checkpoint)

    print("Step 1: Loading and segmenting image...")
    im = cv2.imread(image_path)
    im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    mask, masked_image = return_masked_image(im_rgb, predictor)

    print("Step 2: Creating foreground-only image...")
    foreground_only = create_foreground_only_image(im_rgb, mask)

    print("Step 3: Checking luminescence...")
    luminescence = calculate_luminescence(foreground_only)
    print(f"Luminescence value: {luminescence}")

    if luminescence < luminescence_threshold:
        print("Luminescence below threshold. Applying Zero-DCE enhancement...")
        print("Loading Zero-DCE model...")
        with keras.utils.custom_object_scope({'ZeroDCE': ZeroDCE}):
            try:
                zero_dce_model = keras.models.load_model(zero_dce_model_path)
            except:
                print("Full model loading failed, trying to load weights only...")
                zero_dce_model = ZeroDCE()
                dummy_input = tf.zeros((1, 256, 256, 3))
                _ = zero_dce_model(dummy_input)
                zero_dce_model.load_weights(zero_dce_model_path)
        enhanced_image = zero_dce_enhancement(foreground_only, zero_dce_model)
    else:
        print("Luminescence above threshold. Applying Adaptive Histogram Equalization...")
        enhanced_image = adaptive_hist_equalize(cv2.cvtColor(foreground_only, cv2.COLOR_RGB2GRAY))
        enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2RGB)  # Convert back to RGB

    print("Step 4: Computing blur map...")
    blur_map, blur_mask = get_blur_map(image_path, predictor, win_size=10, sv_num=3, use_sam=True)

    print("Step 5: Applying adaptive thresholding...")
    th_image = apply_adaptive_mean_thresholding(enhanced_image, "MEAN", 15, 1)
    inv_img = 255 - th_image
    inv_img[mask == 0] = 255

    print("Step 6: Applying blur removal...")
    target_shape = inv_img.shape
    if blur_map.shape != target_shape:
        blur_map_resized = cv2.resize(blur_map, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask.astype(np.uint8), (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        blur_map_resized = blur_map
        mask_resized = mask

    blur_pixels = blur_map_resized >= blur_threshold
    final_result = inv_img.copy()
    final_result[blur_pixels] = 255
    final_result[mask_resized == 0] = 255

    print("Step 7: Generating visualizations...")
    # Step 7: Visualization
    print("Step 7: Generating visualizations...")
    
    # Processing steps visualization
    plt.figure(figsize=(20, 12))
    
    plt.subplot(2, 6, 1)
    plt.imshow(im_rgb)
    plt.title("Original Image")
    plt.axis('off')
    
    plt.subplot(2, 6, 2)
    plt.imshow(mask, cmap='gray')
    plt.title("Segmentation Mask")
    plt.axis('off')
    
    plt.subplot(2, 6, 3)
    plt.imshow(foreground_only)
    plt.title("Foreground Only\n(White Background)")
    plt.axis('off')
    
    plt.subplot(2, 6, 4)
    plt.imshow(enhanced_image)
    plt.title("Zero-DCE Enhanced\n(Foreground Only)")
    plt.axis('off')
    
    plt.subplot(2, 6, 5)
    plt.imshow(blur_map, cmap='jet', vmin=0, vmax=1)
    plt.title("Blur Map")
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.02)
    
    plt.subplot(2, 6, 6)
    plt.imshow(th_image, cmap='gray')
    plt.title("Thresholded Enhanced")
    plt.axis('off')
    
    plt.subplot(2, 6, 7)
    plt.imshow(inv_img, cmap='gray')
    plt.title("Inverted & Masked\n(Before Blur Removal)")
    plt.axis('off')
    
    plt.subplot(2, 6, 8)
    plt.imshow(blur_pixels.astype(np.uint8), cmap='gray')
    plt.title("Blur Pixels to Remove")
    plt.axis('off')
    
    plt.subplot(2, 6, 9)
    plt.imshow(final_result, cmap='gray')
    plt.title("Final Result")
    plt.axis('off')
    
    # Show comparison of key steps
    plt.subplot(2, 6, 10)
    plt.imshow(masked_image)
    plt.title("Original Masked")
    plt.axis('off')
    
    plt.subplot(2, 6, 11)
    plt.imshow(enhanced_image)
    plt.title("Enhanced (Zero-DCE)")
    plt.axis('off')
    
    plt.subplot(2, 6, 12)
    plt.imshow(final_result, cmap='gray')
    plt.title("Final Processed")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Create a focused comparison showing the Zero-DCE effect
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.imshow(foreground_only)
    plt.title("Before Zero-DCE Enhancement")
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(enhanced_image)
    plt.title("After Zero-DCE Enhancement")
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(final_result, cmap='gray')
    plt.title("Final Processed Result")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Print statistics
    total_blur_pixels = np.sum(blur_pixels)
    foreground_pixels = np.sum(mask_resized > 0)
    
    print(f"\nProcessing Statistics:")
    print(f"Total foreground pixels: {foreground_pixels}")
    print(f"Total blur pixels detected: {total_blur_pixels}")
    print(f"Blur pixels removed: {total_blur_pixels}")
    print(f"Blur threshold: {blur_threshold}")
    print(f"Percentage of foreground affected by blur: {100 * total_blur_pixels / foreground_pixels:.2f}%")
    
    return final_result, blur_map, mask, enhanced_image, foreground_only

# Usage
if __name__ == "__main__":
    image_path = "../dataset_org/cropped/p54/p54_RightIndex.jpg"  # Your image path
    # image_path = "p54_LeftIndex_dark_test.jpg"
    sam_checkpoint = "../sam_vit_h_4b8939.pth"  # Your SAM checkpoint path
    
    # Check if the SAM checkpoint exists, and download if not
    if not os.path.exists(sam_checkpoint):
        sam_checkpoint_url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"  # Replace with the actual URL
        print(f"SAM checkpoint not found. Downloading from {sam_checkpoint_url}...")
        os.makedirs(os.path.dirname(sam_checkpoint), exist_ok=True)
        urllib.request.urlretrieve(sam_checkpoint_url, sam_checkpoint)
        print(f"SAM checkpoint downloaded to {sam_checkpoint}")
    
    # Update this path based on how you saved your model
    zero_dce_model_path = 'zero_dce_model.h5'  # or '/content/zero_dce_weights.h5'
    
    print("=== Improved Fingerprint Processing Pipeline with Zero-DCE Enhancement ===")
    
    final_image, blur_map, seg_mask, enhanced_img, foreground_img = process_fingerprint_pipeline_with_luminescence(
    image_path= image_path, 
    sam_checkpoint= sam_checkpoint,
    zero_dce_model_path= zero_dce_model_path,
    luminescence_threshold=150,  # Adjust based on your data
    blur_threshold=0.3
)
    
    # Save results
    cv2.imwrite('p54_final_processed_fingerprint.png', final_image)
    cv2.imwrite('p54_zero_dce_enhanced.png', cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite('p54_foreground_only.png', cv2.cvtColor(foreground_img, cv2.COLOR_RGB2BGR))
    print("Final image saved as 'p54_final_processed_fingerprint.png'")
    print("Zero-DCE enhanced image saved as 'p54_zero_dce_enhanced.png'")
    print("Foreground-only image saved as 'p54_foreground_only.png'")