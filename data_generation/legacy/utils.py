import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

def load_image_masked(img_filename, im_threshold = 15):
    orig = nib.load(img_filename)
    zoom = orig.header.get_zooms()
    if len(zoom) == 4:
        zoom = zoom[:-1]
    orig_data = orig.get_fdata()
    mask = orig_data > im_threshold
    mask = mask.astype(np.uint8)
    orig = orig*mask

    return zoom, orig, mask

def volshow(orig, n=120):
    # Crear un grid de 3 imagenes horizontales
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    # Mostrar la rebanada n de orig en cada imagen
    axes[0].imshow(orig[n, :, :]) # Rebanada en el eje 0
    axes[1].imshow(orig[:, n, :]) # Rebanada en el eje 1
    axes[2].imshow(orig[:, :, n]) # Rebanada en el eje 2
    # Ajustar el espacio entre las imagenes
    plt.tight_layout()
    # Calcular los valores estadísticos de orig
    max_val = np.max(orig) # Valor máximo
    min_val = np.min(orig) # Valor mínimo
    median_val = np.median(orig) # Valor mediano
    mean_val = np.mean(orig) # Valor medio
    # Crear una leyenda con los valores estadísticos
    legend = f"Max: {max_val}, Min: {min_val}, Median: {median_val}, Mean: {mean_val}"
    # Añadir la leyenda a la parte superior de la figura
    fig.suptitle(legend, fontsize=16)
    # Mostrar el grid con la leyenda
    plt.show()

def transform_sagittal(vol, coronal2sagittal=True):
    if coronal2sagittal:
        return np.moveaxis(vol, [0, 1, 2], [2, 1, 0])
    else:
        return np.moveaxis(vol, [0, 1, 2], [2, 1, 0])
def transform_axial(vol, coronal2axial=True):
    if coronal2axial:
        return np.moveaxis(vol, [0, 1, 2], [1, 2, 0])
    else:
        return np.moveaxis(vol, [0, 1, 2], [2, 0, 1])
def transform_coronal(vol, sagittal2coronal=True):
    """
    Function to transform volume into Sagittal axis and back
    :param np.ndarray vol: image volume to transform
    :param bool coronal2sagittal: transform from coronal to sagittal = True (default),
                                transform from sagittal to coronal = False
    :return: np.ndarray: transformed image volume
    """
    if sagittal2coronal:
        return np.moveaxis(vol, [0, 1, 2], [2, 0, 1])
    else:
        return np.moveaxis(vol, [1, 0, 2], [0, 1, 2])