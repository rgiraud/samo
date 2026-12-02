
import os
import time
import numpy as np
import skimage.segmentation
import skimage.morphology as morph
from skimage.io import imsave

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

import utils
from dataset import BSDS


VERBOSE = True

points_mode = 'grid'
#points_mode = 'gt_center'

if points_mode not in ('grid', 'gt_center'):
    raise ValueError('points_mode should be `grid` or `gt_center`')
    
DATASET = 'BSD_sp_noise'
DATASET = 'KITTI'

sam_model_path = '../spam/SPAM/SAM/sam_vit_h_4b8939.pth'
out_dir = './results/'+DATASET+'/sam_label_maps'
if not os.path.exists(out_dir):
    os.makedirs(out_dir)


def segment_with_sam(sam_model, image, area_threshold, points_per_side, point_grids=None, ):
    if points_per_side is not None:
        mask_generator = SamAutomaticMaskGenerator(sam_model,
                                                   points_per_side=points_per_side,
                                                   min_mask_region_area=area_threshold)
    elif point_grids is not None:
        mask_generator = SamAutomaticMaskGenerator(sam_model,
                                                   point_grids=point_grids,
                                                   min_mask_region_area=area_threshold)
    masks = mask_generator.generate(image)
    return masks


def process_segmentation(image, sam_masks, area_threshold, selem):
    # Filter main objects and unlabeled regions
    sam_onehot, unlabeled = utils.sammasks2onehot(sam_masks, return_unlabeled=True)
    filter_objects_mask = utils.filter_objects(sam_onehot, area_threshold=area_threshold)
    main_objects = sam_onehot[filter_objects_mask]
    main_objects_union = np.any(main_objects, axis=0)
    unlabeled = ~main_objects_union
    assert np.all(main_objects_union != unlabeled) # fully labeled and no intersection

    # Greedily remove overlapping of unlabeled and objects sorted by increasing area
    bg_objects = np.vstack((unlabeled[np.newaxis], main_objects[::-1]))
    greedy_label_map = np.argmax(bg_objects, axis=0)
    greedy_objects = utils.labelmap2onehot(greedy_label_map)

    # Filter background and main objects into artefacts
    filtered_objects = []
    artefacts = np.zeros(image.shape[:2], dtype=np.uint8)
    for obj in greedy_objects:
        # Filter object: object and artefacts by morphology
        obj_filtered = morph.opening(obj, footprint=selem) * 1  #, mode='constant'
        artefacts += (obj - obj_filtered) * 1
        if np.all(obj_filtered == 0):
            continue
        # Filter object: CC and area threshold
        objs_cc, objs_artefact = utils.filter_objects_cc(obj_filtered, area_threshold)
        if len(objs_cc) > 0:
            filtered_objects.append(objs_cc) # keep different main CC
        if len(objs_artefact) > 0:
            artefacts += objs_artefact.sum(axis=0) # merge CC into artefacts map
    if len(filtered_objects) > 0:
        filtered_objects = [np.vstack([n for n in filtered_objects])]

    # Filter artefacts: morpho, CC and area threshold
    if np.any(artefacts != 0):
        objs_artefacts = morph.opening(artefacts, footprint=selem) * 1  #, mode='constant'
        artefacts_filtered = artefacts - objs_artefacts
        if np.any(objs_artefacts != 0):
            objs_cc, objs_artefact = utils.filter_objects_cc(objs_artefacts, area_threshold)
            if len(objs_cc) > 0:
                filtered_objects.append(objs_cc)
            if len(objs_artefact) > 0:
                artefacts_filtered += objs_artefact.sum(axis=0)
    else:
        artefacts_filtered = artefacts

    filtered_objects = np.vstack([n for n in filtered_objects])
    n_objects = filtered_objects.shape[0]
    if n_objects == 0:
        print('No objects found after processing.')
        return

    label_map = utils.onehot2labelmap(filtered_objects, start_label=1)
    label_map[artefacts_filtered == 1] = 0

    assert np.all(filtered_objects.reshape(n_objects, -1).sum(axis=1) > area_threshold)
    assert np.all(filtered_objects.sum(axis=0) ^ artefacts_filtered)
    assert np.all(filtered_objects.sum(axis=0) <= 1)
    oh = utils.labelmap2onehot(label_map)
    assert np.all(oh.sum(axis=0) == 1)

    return label_map


# Load SAM model
sam_model = sam_model_registry['default'](checkpoint=sam_model_path).to('cuda')

# BSDS Dataset
bsd = BSDS('./BSDS/data', split='test', preprocess=False)
#bsd = BSDS('../SP_NEW/data/NYUV2', split='test', ext='png', preprocess=False)
bsd = BSDS('../SP_NEW/data/'+DATASET, split='test', ext='png', preprocess=False)
#bsd = BSDS('../SP_NEW/data/BSD_sp_noise', split='test', ext='png', preprocess=False)


for k, (image) in enumerate(bsd):

    print(k)

    h, w = image.shape[:2]
    image_fname = bsd.images_list[k].split('/')[-1]
    print(f'[{k+1:03d}/{len(bsd)}] {image_fname}')

    # Number of superpixels should be proportional to sqrt(hw)
    # Area threshold should be inversely proportional to expected area of superpixels hw / n_sp
    # Input points for SAM should be sqrt(n_sp) to have n_sp input points
    # Structuring element of arbitrary size
    n_sp = int(np.sqrt(h * w))
    area_threshold = int((h * w) / n_sp) / 4
    points_per_side = 32 #32 #32 #int(np.sqrt(n_sp))
    selem = morph.square(5)

    if points_mode == 'grid':
        # SAM segmentation
        image_fname = image_fname.split('.')[0]
        name_save_map = f'{out_dir}/{image_fname}_{n_sp}.npy'
        print(name_save_map)
        if (1): #not os.path.exists(name_save_map)):
            tic = time.time()
            print('caca')
            sam_masks = segment_with_sam(sam_model, image, area_threshold, points_per_side, area_threshold)
            toc = time.time()
            if VERBOSE:
                print(f'Time to segment: {toc - tic:.2f} s')
            # Segmentation processing
            tic = time.time()
            label_map = process_segmentation(image, sam_masks, area_threshold, selem)
            np.save(name_save_map, label_map)
            toc = time.time()
            if VERBOSE:
                print(f'Time to process: {toc - tic:.2f} s')
                
        else:
            print('pipi')

    # elif points_mode == 'gt_center':
    #     for a, annotation in enumerate(annotations):
    #         # SAM segmentation
    #         tic = time.time()
    #         center_points = utils.center_points(utils.labelmap2onehot(annotation))
    #         sam_masks = segment_with_sam(sam_model, image, area_threshold, points_per_side=None, point_grids=[center_points[:, ::-1] / [w, h]])
    #         toc = time.time()
    #         if VERBOSE:
    #             print(f'Time to segment: {toc - tic:.2f} s')
    #         # Segmentation processing
    #         tic = time.time()
    #         label_map = process_segmentation(image, sam_masks, area_threshold, selem)
    #         image_fname = image_fname.split('.')[0]
    #         #np.save(f'{out_dir}/{image_fname}_{a:02d}_{n_sp}.npy', label_map)
    #         np.save(f'{out_dir}/{image_fname}_{a:02d}_{n_sp}.npy', label_map)
    #         toc = time.time()
    #         if VERBOSE:
    #             print(f'Time to process: {toc - tic:.2f} s')
