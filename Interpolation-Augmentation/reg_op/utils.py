import re
import tifffile as tf
import SimpleITK as sitk
import numpy as np
import os
import cv2


def auto_scale(path, x_spacing, y_spacing, z_spacing):
    with tf.TiffFile(path) as tif:

        if not z_spacing:
            description = tif.pages[0].tags.get("ImageDescription", None)
            z_spacing = 1.0 

            if description:
                description_text = description.value
                match = re.search(r"spacing=([\d.]+)", description_text)
                if match:
                    z_spacing = float(match.group(1))

        if not x_spacing:
            x_resolution = tif.pages[0].tags["XResolution"].value
            x_spacing = 1 / (x_resolution[0] / x_resolution[1]) 

        if not y_spacing:
            y_resolution = tif.pages[0].tags["YResolution"].value  
            y_spacing = 1 / (y_resolution[0] / y_resolution[1])

    return (x_spacing, y_spacing, z_spacing)

# Maske erstellen
def create_mask(image, masking):
    if not masking:
        return None
    
    # Array holen
    image_array = sitk.GetArrayFromImage(image)

    # Wertmaske
    value_mask = (image_array > masking[0]).astype(np.uint8)

    # ROI-Maske
    y_mask = np.zeros_like(image_array, dtype=np.uint8)
    slices = [slice(None)] * (y_mask.ndim - 2) + [
        slice(masking[3], masking[4]),
        slice(masking[1], masking[2])
    ]
    y_mask[tuple(slices)] = 1

    # kombinieren
    combined_mask_array = value_mask * y_mask

    # Maske mit Original-Metadaten erzeugen
    mask = sitk.GetImageFromArray(combined_mask_array, isVector=False)
    mask = sitk.Cast(mask, sitk.sitkFloat32)
    mask.SetSpacing(image.GetSpacing())
    mask.SetOrigin(image.GetOrigin())
    mask.SetDirection(image.GetDirection())

    return mask


# Metrik anpassen
def metric_setting(registration_method, bins, matmul):
    if matmul==False:
        return registration_method.SetMetricAsCorrelation()
    else:
        return registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=bins)
    
# 2D Transform anpassen
def transform_2D(pre_image, moving_image, MOMENTS, AFFINE):
 if MOMENTS == True:
     ctf = sitk.CenteredTransformInitializerFilter.MOMENTS
 else:
     ctf = sitk.CenteredTransformInitializerFilter.GEOMETRY

 if AFFINE == True:
     translation_transform = sitk.CenteredTransformInitializer(
     pre_image,  
     moving_image,  
     sitk.AffineTransform(2),
     ctf)
     checker = "affine"
 else:
     translation_transform = sitk.CenteredTransformInitializer(
     pre_image,  
     moving_image,  
     sitk.Euler2DTransform(),
     ctf)
     checker = "euler"

 return (translation_transform, checker)

# 3D Transform anpassen
def transform_3D(pre_image, moving_image, MOMENTS, AFFINE):
    if MOMENTS == True:
        ctf = sitk.CenteredTransformInitializerFilter.MOMENTS
    else:
        ctf = sitk.CenteredTransformInitializerFilter.GEOMETRY
        
    if AFFINE == True:
        translation_transform = sitk.CenteredTransformInitializer(
        pre_image,  
        moving_image,  
        sitk.AffineTransform(3),
        ctf)

    else:
        translation_transform = sitk.CenteredTransformInitializer(
        pre_image,  
        moving_image,  
        sitk.Euler3DTransform(),
        ctf)

    return (translation_transform)

#transform_parameter stellen
def setting_transform_param(checker, optimized_transform):
    new_center = (0, 0, 0)  # Fallback
    new_parameters = ()
    new_matrix = [0.0] * 9  # Default Identity-Matrix

    for l in range(optimized_transform.GetNumberOfTransforms()):
        t = optimized_transform.GetNthTransform(l)

        if checker == "affine" and t.GetName() == "AffineTransform":
            affine = sitk.AffineTransform(t)
            params = affine.GetParameters()

            new_parameters = (params[4], params[5], 0.0)
            new_center = (*affine.GetCenter(), 0)

            new_matrix = [
                params[0], params[1], 0.0,
                params[2], params[3], 0.0,
                0.0, 0.0, 1.0
            ]

        elif checker != "affine" and t.GetName() == "Euler2DTransform":
            euler = sitk.Euler2DTransform(t)
            params = euler.GetParameters()

            new_parameters = (0, 0, params[0], params[1], params[2], 0)
            new_center = (*euler.GetCenter(), 0)

            # Euler2D hat keine Matrix, ggf. Identität verwenden oder berechnen
            new_matrix = [
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0
            ]

    return (new_center, new_matrix, new_parameters, checker)


# Pfad sichern
def path_save(save_name, OUTPUT_DIR):
    version = 1
    if save_name[0:3] in ["REG" , "2D_"  , "3D_"]:
        if os.path.exists(os.path.join(OUTPUT_DIR, save_name)):
            # Neuen Dateinamen generieren
            while os.path.exists(os.path.join(OUTPUT_DIR, save_name)):
                if version >= 2:     
                    save_name = save_name[:-9] + "_v{"+ str(version)+"}.tif"

                else:
                    save_name = save_name[:-4] + "_v{"+ str(version)+"}.tif" 
                 
                version += 1
            
    return (save_name, version)
    